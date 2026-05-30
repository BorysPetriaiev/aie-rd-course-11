import json
import operator
import time
from typing import Annotated, TypedDict

from langchain_community.callbacks.manager import get_openai_callback
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from src.config import CURRENT_CONTEXT_DATE, FAST_MODEL, SMART_MODEL
from src.tools import (
    DATA_TOOLS,
    query_late_night_spending,
    query_monthly_summary,
    query_spending_by_category,
    query_subscriptions,
    run_custom_sql,
)



class FinanceCrewState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    original_query: str
    resolved_query: str  # full self-contained query after context expansion
    data_context: str
    analysis_context: str
    routing: str  # "data_only" | "full" | "escalation" | "out_of_scope"
    calls_trace: Annotated[list[str], operator.add]



_SUPERVISOR_PROMPT = f"""You are an orchestrator for a personal finance agent crew.

Tasks: 1) choose a route, 2) expand the query to a full self-contained version if it depends on context.

Routes:
- "data_only": simple facts — a specific amount, date, top N list
  Examples: "how much on coffee?", "last Netflix transaction?", "top 5 categories?"
- "full": analysis, advice, comparisons, subscriptions, savings, time/pattern questions
  Examples: "where can I save?", "forgotten subscriptions?", "what time do I order delivery?"
- "escalation": suspicious transactions, fraud, unrecognized charge on card
- "out_of_scope": stocks, crypto, other banks' products, anything clearly outside personal finances
- "chitchat": casual acknowledgments with no question — "добре", "дякую", "зрозуміло", "ок", "супер"
- "clarify": query is too ambiguous to answer even with conversation context — need to ask what user means

IMPORTANT routing rules:
- Short follow-up queries ("а минулого?", "а що з цим?") should be expanded using conversation history — route as data_only/full, NOT out_of_scope
- Only use "out_of_scope" when the topic is clearly non-financial (stocks, recipes, weather)
- Use "clarify" when the query is ambiguous AND conversation history doesn't help resolve it
- Use "chitchat" ONLY for pure acknowledgments with zero question intent

CRITICAL — year resolution rules:
- Data covers December 2024 – November 2025. Current date: {CURRENT_CONTEXT_DATE}.
- Months January–November exist ONLY in 2025 (not 2024, since data starts Dec 2024).
- December exists only in 2024.
- When a month is mentioned without a year, always default to 2025 EXCEPT for December (use 2024).
- "last month" = November 2025, "this month" = November 2025.
- Examples: "у жовтні" → "у жовтні 2025", "у березні" → "у березні 2025", "у грудні" → "у грудні 2024".

Respond ONLY with JSON: {{"route": "<route>", "resolved_query": "<full query in Ukrainian>", "reason": "<brief reason>"}}"""

_DATA_AGENT_PROMPT = f"""You are a data retrieval agent for personal finance transactions.
Task: extract exact numbers from the transaction database matching the user's query.
Return structured data — amounts, counts, dates, merchants.
Do NOT give advice. Do NOT analyze patterns. Facts and numbers only.

Data context: December 2024 – November 2025. Current date: {CURRENT_CONTEXT_DATE}."""

_DATA_AGENT_SUMMARY_PROMPT = """You are a data retrieval agent for personal finance transactions.
Provide a CONCISE structured data summary (max 150 words).
Key numbers only: top spending categories with amounts, monthly balance, subscriptions.
Do NOT give advice. Format: bullet points with numbers.

Data context: December 2024 – November 2025."""

_ANALYSIS_AGENT_PROMPT = f"""You are a financial pattern analysis agent.
You receive data from the DataAgent and the original user query.
Task: identify patterns — CONCISELY, max 120 words.
Look for: forgotten subscriptions (large gap between payments), late-night orders (21:00+), weekend spending spike.
Format: 3-4 specific insights with numbers. Do NOT give advice.

Data context: December 2024 – November 2025. Current date: {CURRENT_CONTEXT_DATE}."""

_ADVICE_AGENT_PROMPT = """You are a Personal Finance Coach embedded in a mobile banking app.
Always respond in Ukrainian using informal "ти" address.
You receive financial data and the user's query.
Task: answer ONLY what was asked.

Rules:
- Respond strictly to the query — do not add unsolicited advice from other categories
- Friendly tone, no lecturing
- Numbers only from real data provided
- For factual questions ("how much", "when", "which") — give the fact only, no advice
- For suspicious transactions → direct to customer support
- Total response: max 200 words
- FORMATTING: use this exact structure for savings advice:
  **Category** $X/month
  Action description → save ~$Y/month
- Put a blank line between list items
- Never write text without spaces between words
- Never put text directly after a dash without a space

Savings advice rules (IMPORTANT):
- Think in MONTHLY TOTALS, never per-transaction amounts
- Suggest concrete behavioral changes: "skip 2 delivery orders per week", "cancel Sportlife subscription", "cook at home on weekdays"
- Each saving suggestion = monthly category total + specific action + monthly saving amount
- NEVER divide savings target by transaction count — per-transaction math is not actionable
- Bad example: "reduce average spend by $0.72 per transaction" ← never do this
- Good example: "Delivery $129/month — cut late-night orders (21:00+) in half → save ~$65/month" """

_ESCALATION_RESPONSE = """Схоже, тут є підозріла транзакція або fraud. Це виходить за межі моїх можливостей — вирішує служба підтримки.

**Рекомендовані кроки:**
1. Заблокуй картку: Картки → ця карта → Заблокувати
2. Зверніся до підтримки через чат застосунку — у них окрема процедура для disputed transactions

Якщо хочеш, можу показати останні транзакції по цій картці для пошуку інших підозрілих операцій."""

_OUT_OF_SCOPE_RESPONSE = """Це поза моїми можливостями — я аналізую лише твої особисті транзакції в застосунку.

Можу допомогти з:
- Витратами по категоріях та мерчантах
- Пошуком економії (підписки, доставка, кава)
- Порівнянням місяців / аналізом трендів
- Поточним балансом та прогнозом"""

_CHITCHAT_RESPONSE = "Будь ласка! Якщо є ще питання про фінанси — запитуй."

_CLARIFY_RESPONSE = "Уточни, будь ласка — що саме тебе цікавить? Наприклад: витрати за певний місяць, категорію, або поради щодо економії?"




def supervisor_node(state: FinanceCrewState) -> dict:
    llm = ChatOpenAI(model=FAST_MODEL, temperature=0)

    history_context = ""
    if state.get("messages"):
        recent = state["messages"][-4:]
        history_context = "\n\nКонтекст попередніх повідомлень:\n" + "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content[:200]}"
            for m in recent
        )

    response = llm.invoke([
        SystemMessage(_SUPERVISOR_PROMPT),
        HumanMessage(f"Запит: {state['original_query']}{history_context}"),
    ])

    try:
        data = json.loads(response.content)
        routing = data.get("route", "full")
        resolved_query = data.get("resolved_query") or state.get("resolved_query") or state["original_query"]
    except (json.JSONDecodeError, AttributeError, KeyError):
        routing = "full"
        resolved_query = state.get("resolved_query") or state["original_query"]

    if routing not in ("data_only", "full", "escalation", "out_of_scope", "chitchat", "clarify"):
        routing = "full"

    return {"routing": routing, "resolved_query": resolved_query, "calls_trace": ["supervisor"]}


def _compact_sql_data(query: str) -> str:
    """Pre-fetch and compact SQL data. Fetches category-specific data when query mentions one."""
    import json as _json

    cats_parsed = _json.loads(query_spending_by_category.invoke({}))
    monthly_parsed = _json.loads(query_monthly_summary.invoke({}))
    subs_parsed = _json.loads(query_subscriptions.invoke({}))

    _CATEGORY_KEYWORDS = {
        "delivery": ["доставк", "glovo", "bolt food", "uber eats"],
        "coffee": ["кав", "coffee"],
        "groceries": ["продукт", "grocery", "groceries", "атб", "сільпо"],
        "restaurants": ["ресторан", "їжа", "restaurant"],
        "subscriptions": ["підписк", "subscription", "netflix", "spotify"],
        "transport": ["транспорт", "bolt", "uklon", "transport"],
        "shopping": ["шопінг", "shopping", "покупк"],
    }
    query_lower = query.lower()
    focus_category = next(
        (cat for cat, kws in _CATEGORY_KEYWORDS.items() if any(kw in query_lower for kw in kws)),
        None,
    )

    time_of_day_keywords = ["вдень", "ввечері", "вночі", "вранці", "час", "о котрій",
                            "daytime", "evening", "night", "morning", "after 21"]
    day_of_week_keywords = ["будні", "вихідні", "weekday", "weekend", "субота", "неділя"]
    asks_time_of_day = any(kw in query_lower for kw in time_of_day_keywords)
    asks_day_of_week = any(kw in query_lower for kw in day_of_week_keywords)

    late_args = {"category": focus_category} if focus_category else {}
    late_parsed = _json.loads(query_late_night_spending.invoke(late_args))

    cat_filter = f"AND category = '{focus_category}'" if focus_category else ""
    weekend_parsed = _json.loads(run_custom_sql.invoke({
        "query": f"""
            SELECT
                CASE WHEN CAST(strftime('%w', date) AS INTEGER) IN (0,6)
                     THEN 'weekend' ELSE 'weekday' END as day_type,
                COUNT(*) as transaction_count,
                ROUND(ABS(SUM(amount)), 2) as total_spending,
                ROUND(ABS(AVG(amount)), 2) as avg_per_transaction
            FROM transactions WHERE amount < 0 {cat_filter}
            GROUP BY day_type
        """
    }))

    dataset_months = 12
    top_cats = "\n".join(
        f"  {r['category']}: ${round(r['total'] / dataset_months, 1)}/month avg"
        f" (${r['total']} total over {dataset_months} months, {r['count']} txn)"
        for r in cats_parsed[:7]
    )
    recent_months = "\n".join(
        f"  {r['month']}: витрати=${r['total_expenses']}, дохід=${r['total_income']}, net=${r['net']}"
        for r in monthly_parsed[-3:]
    )
    subs_text = "\n".join(
        f"  {r['merchant']}: ${r['avg_monthly_cost']}/міс, остання: {r['last_payment'][:10]}, "
        f"перша: {r['first_payment'][:10]}"
        for r in subs_parsed
    )
    cat_label = focus_category or "всі категорії"

    time_sections = ""
    if not asks_day_of_week:  
        late_text = "\n".join(
            f"  {r['time_period']}: ${r['total']} ({r['count']} txn)"
            for r in late_parsed
        )
        time_sections += f"ЧАС ДОБИ ({cat_label}) — 'daytime'=до 21:00, 'late_night_21plus'=після 21:00:\n{late_text}\n\n"

    if not asks_time_of_day: 
        weekend_text = "\n".join(
            f"  {r['day_type']}: total=${r['total_spending']} ({r['transaction_count']} txn), "
            f"avg per txn=${r['avg_per_transaction']}"
            for r in weekend_parsed
        )
        time_sections += (
            f"ДЕНЬ ТИЖНЯ ({cat_label}) — weekday=будні (5 днів/тиж), weekend=вихідні (2 дні/тиж):\n"
            f"{weekend_text}\n"
            f"IMPORTANT: use avg_per_transaction for fair comparison, not total (more weekdays exist)\n\n"
        )

    if not time_sections:  
        late_text = "\n".join(
            f"  {r['time_period']}: ${r['total']} ({r['count']} txn)" for r in late_parsed
        )
        weekend_text = "\n".join(
            f"  {r['day_type']}: total=${r['total_spending']} ({r['transaction_count']} txn), "
            f"avg per txn=${r['avg_per_transaction']}"
            for r in weekend_parsed
        )
        time_sections = (
            f"ЧАС ДОБИ ({cat_label}):\n{late_text}\n\n"
            f"ДЕНЬ ТИЖНЯ ({cat_label}) — weekday=будні (5/тиж), weekend=вихідні (2/тиж):\n"
            f"{weekend_text}\n"
            f"IMPORTANT: use avg_per_transaction for fair comparison, not total\n\n"
        )

    credit_payments = _json.loads(run_custom_sql.invoke({
        "query": """
            SELECT date, ABS(amount) as amount
            FROM transactions
            WHERE category = 'credit_payment'
            ORDER BY date
        """
    }))
    credit_text = "\n".join(
        f"  {r['date'][:7]}: ${r['amount']}"
        for r in credit_payments
    )

    return (
        f"ТОП витрат по категоріях (monthly avg):\n{top_cats}\n\n"
        f"Останні 3 місяці:\n{recent_months}\n\n"
        f"Підписки:\n{subs_text}\n\n"
        f"Платежі по кредитній картці (credit_payment) — кожен місяць окремо:\n{credit_text}\n"
        f"(якщо більшість ~$50 — це мінімальний платіж; великі суми $300+ — повна виплата)\n\n"
        f"{time_sections}"
    )


def data_agent_node(state: FinanceCrewState) -> dict:
    routing = state.get("routing", "full")

    if routing == "data_only":
        # ReAct для довільних фактичних запитів
        llm = ChatOpenAI(model=FAST_MODEL, temperature=0)
        agent = create_react_agent(llm, DATA_TOOLS, prompt=_DATA_AGENT_PROMPT)
        result = agent.invoke(
            {"messages": [HumanMessage(state.get("resolved_query") or state["original_query"])]},
            config={"recursion_limit": 6},
        )
        data_context = result["messages"][-1].content
    else:
        # Тільки SQL — без LLM (gatherer без мислення)
        data_context = _compact_sql_data(state.get("resolved_query") or state["original_query"])

    return {"data_context": data_context, "calls_trace": ["data_agent"]}


def _fix_spacing(text: str) -> str:
    import re
    text = re.sub(r'([^\s])—([^\s])', r'\1 — \2', text)        # spaces around em dash
    text = re.sub(r'([^\s])→([^\s])', r'\1 → \2', text)        # spaces around arrow
    text = re.sub(r'(\d)\$', r'\1 $', text)                     # space before $ after digit
    text = re.sub(r'([а-яёіїєґА-ЯЁІЇЄҐ])([А-ЯЁІЇЄҐ])', r'\1 \2', text)  # merged Ukrainian words
    text = re.sub(r'(\d)([а-яёіїєґА-ЯЁІЇЄҐ])', r'\1 \2', text)            # digit glued to word
    text = re.sub(r'([а-яёіїєґА-ЯЁІЇЄҐ])(\d)', r'\1 \2', text)            # word glued to digit
    return text


def analysis_agent_node(state: FinanceCrewState) -> dict:
    llm = ChatOpenAI(model=SMART_MODEL, temperature=0.1)
    response = llm.invoke([
        SystemMessage(_ADVICE_AGENT_PROMPT),
        HumanMessage(
            f"Запит: {state['original_query']}\n\n"
            f"Фінансові дані:\n{state.get('data_context', '')}"
        ),
    ])
    clean_response = _fix_spacing(response.content)
    return {
        "messages": [AIMessage(clean_response)],
        "analysis_context": clean_response,
        "calls_trace": ["analyst_advisor"],
    }


def advice_agent_node(_state: FinanceCrewState) -> dict:
    # pass-through — відповідь вже згенерована в analysis_agent_node
    return {
        "calls_trace": ["advice_agent"],
    }


def simple_response_node(state: FinanceCrewState) -> dict:
    """For data_only queries: return DataAgent result directly with light formatting."""
    llm = ChatOpenAI(model=FAST_MODEL, temperature=0)
    response = llm.invoke([
        SystemMessage(
            "You are a finance assistant. Restate the following data as a short, "
            "friendly response in Ukrainian using informal 'ти'. "
            "No extra commentary — just the fact and brief context."
        ),
        HumanMessage(
            f"Запит: {state['original_query']}\n\nДані: {state.get('data_context', '')}"
        ),
    ])
    return {
        "messages": [AIMessage(response.content)],
        "calls_trace": ["response_formatter"],
    }


def escalation_node(_state: FinanceCrewState) -> dict:
    return {
        "messages": [AIMessage(_ESCALATION_RESPONSE)],
        "calls_trace": ["escalation_handler"],
    }


def out_of_scope_node(_state: FinanceCrewState) -> dict:
    return {
        "messages": [AIMessage(_OUT_OF_SCOPE_RESPONSE)],
        "calls_trace": ["out_of_scope_handler"],
    }


def chitchat_node(_state: FinanceCrewState) -> dict:
    return {
        "messages": [AIMessage(_CHITCHAT_RESPONSE)],
        "calls_trace": ["chitchat_handler"],
    }


def clarify_node(_state: FinanceCrewState) -> dict:
    return {
        "messages": [AIMessage(_CLARIFY_RESPONSE)],
        "calls_trace": ["clarify_handler"],
    }




def route_from_supervisor(state: FinanceCrewState) -> str:
    routing = state.get("routing", "full")
    if routing == "escalation":
        return "escalation"
    if routing == "out_of_scope":
        return "out_of_scope"
    if routing == "chitchat":
        return "chitchat"
    if routing == "clarify":
        return "clarify"
    return "data_agent"


def route_after_data(state: FinanceCrewState) -> str:
    if state.get("routing") == "data_only":
        return "simple_response"
    return "analysis_agent"




def build_crew_graph():
    graph = StateGraph(FinanceCrewState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("data_agent", data_agent_node)
    graph.add_node("analysis_agent", analysis_agent_node)
    graph.add_node("advice_agent", advice_agent_node)
    graph.add_node("simple_response", simple_response_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("chitchat", chitchat_node)
    graph.add_node("clarify", clarify_node)

    graph.add_edge(START, "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "data_agent": "data_agent",
            "escalation": "escalation",
            "out_of_scope": "out_of_scope",
            "chitchat": "chitchat",
            "clarify": "clarify",
        },
    )

    graph.add_conditional_edges(
        "data_agent",
        route_after_data,
        {
            "simple_response": "simple_response",
            "analysis_agent": "analysis_agent",
        },
    )

    graph.add_edge("analysis_agent", "advice_agent")
    graph.add_edge("advice_agent", END)
    graph.add_edge("simple_response", END)
    graph.add_edge("escalation", END)
    graph.add_edge("out_of_scope", END)
    graph.add_edge("chitchat", END)
    graph.add_edge("clarify", END)

    return graph.compile()




def run_crew(query: str, conversation_history: list[dict] | None = None) -> dict:
    from langchain_core.messages import AIMessage as AI, HumanMessage as HM

    crew = build_crew_graph()

    history_messages: list[BaseMessage] = []
    for msg in (conversation_history or []):
        if msg["role"] == "user":
            history_messages.append(HM(msg["content"]))
        elif msg["role"] == "assistant":
            history_messages.append(AI(msg["content"]))

    initial_state: FinanceCrewState = {
        "messages": history_messages,
        "original_query": query,
        "resolved_query": query,
        "data_context": "",
        "analysis_context": "",
        "routing": "",
        "calls_trace": [],
    }

    start = time.time()
    with get_openai_callback() as cb:
        result = crew.invoke(
            initial_state,
            config={"run_name": "crew", "tags": ["crew", "finance-coach"]},
        )
    latency_ms = (time.time() - start) * 1000

    final_msgs = result.get("messages", [])
    final_response = final_msgs[-1].content if final_msgs else "Немає відповіді"

    calls_trace = result.get("calls_trace", [])

    # Supervisor is 1 LLM call out of N total calls — use that share as overhead proxy
    supervisor_token_share = 1 / max(len(calls_trace), 1)
    overhead_pct = round(supervisor_token_share * 100, 1)

    return {
        "response": final_response,
        "latency_ms": round(latency_ms),
        "architecture": "crew",
        "routing": result.get("routing", "unknown"),
        "resolved_query": result.get("resolved_query", query),
        "calls_trace": calls_trace,
        "tokens": {
            "input": cb.prompt_tokens,
            "output": cb.completion_tokens,
            "total": cb.total_tokens,
        },
        "cost_usd": round(cb.total_cost, 6),
        "inter_agent_overhead_pct": overhead_pct,
    }
