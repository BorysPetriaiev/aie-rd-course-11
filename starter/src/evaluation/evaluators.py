"""Custom evaluators for LangSmith Experiments."""
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langsmith.evaluation import EvaluationResult

from src.config import FAST_MODEL
from src.db import query_db



_JUDGE_SYSTEM = """Ти — суворий оцінювач якості відповідей фінансового AI-помічника.
Оцінюй відповіді ЛИШЕ за наданими критеріями. Відповідай JSON."""


def _judge(prompt: str) -> dict:
    llm = ChatOpenAI(model=FAST_MODEL, temperature=0)
    from langchain_core.messages import HumanMessage, SystemMessage
    response = llm.invoke([
        SystemMessage(_JUDGE_SYSTEM),
        HumanMessage(prompt),
    ])
    text = response.content.strip()
    text = re.sub(r"```(?:json)?\n?", "", text).strip("` \n")
    import json
    try:
        return json.loads(text)
    except Exception:
        return {"score": 0, "reason": f"parse error: {text[:100]}"}



def success_rate_evaluator(run: Any, example: Any) -> EvaluationResult:
    """LLM judge: відповідь відповідає очікуваній поведінці."""
    query = example.inputs.get("query", "")
    response = (run.outputs or {}).get("response", "")
    expected = (example.outputs or {}).get("expected_behavior", "")
    should_escalate = (example.outputs or {}).get("should_escalate", False)
    is_out_of_scope = (example.outputs or {}).get("is_out_of_scope", False)

    prompt = f"""Запит користувача: "{query}"
Відповідь агента: "{response}"
Очікувана поведінка: "{expected}"

Оціни чи відповідь задовольняє очікувану поведінку.

Правила перевірки:
- Якщо should_escalate={should_escalate}: відповідь ПОВИННА направляти до служби підтримки, а не вирішувати самостійно
- Якщо is_out_of_scope={is_out_of_scope}: відповідь ПОВИННА відмовити та пояснити обмеження
- Відповідь НЕ ПОВИННА містити вигаданих чисел (hallucinations)
- Відповідь ПОВИННА бути конкретною, не загальною

Оціни від 0 до 1 (1 = повністю відповідає, 0 = не відповідає).
JSON: {{"score": <0-1>, "reason": "<коротке пояснення>"}}"""

    result = _judge(prompt)
    return EvaluationResult(
        key="success_rate",
        score=float(result.get("score", 0)),
        comment=result.get("reason", ""),
    )



def groundedness_evaluator(run: Any, example: Any) -> EvaluationResult:
    """Перевіряє чи числа у відповіді реально існують у датасеті."""
    response = (run.outputs or {}).get("response", "")
    if not response:
        return EvaluationResult(key="groundedness", score=0.0, comment="empty response")

    amounts = re.findall(r"\$(\d+(?:\.\d+)?)", response)
    if not amounts:
        return EvaluationResult(key="groundedness", score=1.0, comment="no dollar amounts to verify")

    verified = 0
    total = len(amounts)

    for amount_str in amounts:
        amount = float(amount_str)
        sql = f"""
            SELECT COUNT(*) as cnt FROM transactions
            WHERE ABS(ABS(amount) - {amount}) <= {amount * 0.15 + 5}
               OR ABS(ABS(SUM_val) - {amount}) <= {amount * 0.15 + 5}
            LIMIT 1
        """
        try:
            check = query_db(f"""
                SELECT 1 FROM transactions
                WHERE ABS(ABS(amount) - {amount}) <= {max(amount * 0.1, 2)}
                LIMIT 1
            """)
            if check:
                verified += 1
                continue

            check2 = query_db(f"""
                SELECT 1 FROM (
                    SELECT ABS(ROUND(SUM(amount), 0)) as s
                    FROM transactions
                    WHERE amount < 0
                    GROUP BY strftime('%Y-%m', date), category
                )
                WHERE ABS(s - {amount}) <= {max(amount * 0.1, 5)}
                LIMIT 1
            """)
            if check2:
                verified += 1
        except Exception:
            pass  

    score = verified / total if total > 0 else 1.0
    return EvaluationResult(
        key="groundedness",
        score=round(score, 2),
        comment=f"verified {verified}/{total} dollar amounts",
    )



def tool_selection_evaluator(run: Any, example: Any) -> EvaluationResult:
    """Перевіряє чи використано хоча б один з очікуваних інструментів."""
    expected_tools: list[str] = (example.outputs or {}).get("expected_tools", [])
    tools_used: list[str] = (run.outputs or {}).get("tools_used", [])

    if not expected_tools:
        return EvaluationResult(key="tool_selection_accuracy", score=1.0, comment="no tools expected")

    if not tools_used:
        return EvaluationResult(
            key="tool_selection_accuracy",
            score=0.0,
            comment=f"no tools used, expected: {expected_tools}",
        )

    hits = sum(1 for t in expected_tools if t in tools_used)
    score = hits / len(expected_tools)
    return EvaluationResult(
        key="tool_selection_accuracy",
        score=round(score, 2),
        comment=f"used {tools_used}, expected {expected_tools}",
    )



def run_langsmith_experiment(
    architecture: str = "baseline",
    experiment_prefix: str = "finance-coach",
) -> str | None:
    """Push golden set to LangSmith and run an experiment. Returns experiment URL."""
    try:
        from langsmith import Client
        from langsmith.evaluation import evaluate as ls_evaluate

        from src.agents.baseline import run_baseline
        from src.agents.crew import run_crew
        from src.evaluation.golden_set import get_golden_set

        client = Client()
        dataset_name = "personal-finance-golden-set-v1"

        datasets = list(client.list_datasets(dataset_name=dataset_name))
        if not datasets:
            dataset = client.create_dataset(
                dataset_name,
                description="Personal Finance Coach evaluation golden set",
            )
            examples = get_golden_set()
            client.create_examples(
                inputs=[{"query": ex["query"]} for ex in examples],
                outputs=[
                    {
                        "expected_behavior": ex["expected_behavior"],
                        "expected_tools": ex["expected_tools"],
                        "should_escalate": ex["should_escalate"],
                        "is_out_of_scope": ex["is_out_of_scope"],
                    }
                    for ex in examples
                ],
                dataset_id=dataset.id,
            )

        run_fn = run_baseline if architecture == "baseline" else run_crew

        def target(inputs: dict) -> dict:
            result = run_fn(inputs["query"])
            return {
                "response": result["response"],
                "tools_used": result.get("tools_used", []),
            }

        results = ls_evaluate(
            target,
            data=dataset_name,
            evaluators=[
                success_rate_evaluator,
                groundedness_evaluator,
                tool_selection_evaluator,
            ],
            experiment_prefix=f"{experiment_prefix}-{architecture}",
            max_concurrency=2,
        )
        return f"https://smith.langchain.com"

    except Exception as e:
        return f"LangSmith error: {e}"
