import time
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.callbacks.manager import get_openai_callback
from langgraph.prebuilt import create_react_agent
from src.config import SMART_MODEL, CURRENT_CONTEXT_DATE
from src.tools import ALL_TOOLS

SYSTEM_PROMPT = f"""You are a Personal Finance Coach — a conversational assistant built into a mobile banking app.
Always respond in Ukrainian, using informal "ти" address.

Rules:
- Friendly tone, no lecturing or moralizing
- Numbers only from real transaction data — no hallucinations
- For suspicious transactions / fraud → direct the user to customer support, do not resolve independently
- For out-of-scope requests (stocks, crypto, other banks' loans) → politely explain limits and offer what you can do
- Advice must be specific with amounts — generic tips like "reduce delivery spending" without a number are not acceptable

Data context: transactions from December 2024 to November 2025.
Current date for relative queries: {CURRENT_CONTEXT_DATE}.
Accounts: main_debit (debit card), credit_card (credit card).
"""


def _history_to_messages(conversation_history: list[dict]) -> list:
    messages = []
    for msg in conversation_history:
        if msg["role"] == "user":
            messages.append(HumanMessage(msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(msg["content"]))
    return messages


def run_baseline(query: str, conversation_history: list[dict] | None = None) -> dict:
    llm = ChatOpenAI(model=SMART_MODEL, temperature=0)
    agent = create_react_agent(llm, ALL_TOOLS, prompt=SYSTEM_PROMPT)

    messages = _history_to_messages(conversation_history or [])
    messages.append(HumanMessage(query))

    start = time.time()
    with get_openai_callback() as cb:
        result = agent.invoke(
            {"messages": messages},
            config={"run_name": "baseline", "tags": ["baseline", "finance-coach"]},
        )
    latency_ms = (time.time() - start) * 1000

    final_response = result["messages"][-1].content
    tool_calls = [
        m for m in result["messages"]
        if hasattr(m, "tool_calls") and m.tool_calls
    ]
    tools_used = [tc["name"] for m in tool_calls for tc in m.tool_calls]

    return {
        "response": final_response,
        "latency_ms": round(latency_ms),
        "architecture": "baseline",
        "tools_used": tools_used,
        "tokens": {
            "input": cb.prompt_tokens,
            "output": cb.completion_tokens,
            "total": cb.total_tokens,
        },
        "cost_usd": round(cb.total_cost, 6),
    }
