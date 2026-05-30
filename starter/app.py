import os
import sys

from dotenv import load_dotenv
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

st.set_page_config(
    page_title="Personal Finance Coach",
    page_icon="💰",
    layout="wide",
)


with st.sidebar:
    st.title("⚙️ Налаштування")
    architecture = st.radio(
        "Архітектура",
        options=["crew", "baseline"],
        format_func=lambda x: "🤖 Multi-agent Crew" if x == "crew" else "⚡ Single-agent Baseline",
        index=0,
    )
    st.caption(
        "**Crew**: Supervisor → DataAgent → AnalysisAgent → AdviceAgent\n\n"
        "**Baseline**: Single ReAct agent з усіма інструментами"
    )
    st.divider()
    if st.button("🗑️ Очистити чат", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Env-перевірка**")
    openai_ok = bool(os.getenv("OPENAI_API_KEY"))
    langsmith_ok = bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))
    st.markdown(f"{'✅' if openai_ok else '❌'} OPENAI_API_KEY")
    st.markdown(f"{'✅' if langsmith_ok else '⚠️'} LANGCHAIN_API_KEY (опціонально)")


chat_tab, eval_tab = st.tabs(["💬 Chat", "📊 Eval"])


with chat_tab:
    st.header("Personal Finance Coach 💰")
    st.caption(
        "Запитуй про свої витрати, підписки, де зекономити. "
        "Дані: транзакції грудень 2024 — листопад 2025."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                trace = msg["trace"]
                with st.expander("🔍 Trace", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("⏱ Latency", f"{trace.get('latency_ms', 0):,} ms")
                    col2.metric("💵 Cost", f"${trace.get('cost_usd', 0):.5f}")
                    col3.metric("🔤 Tokens", f"{trace.get('tokens', {}).get('total', 0):,}")

                    if trace.get("architecture") == "crew":
                        st.markdown(f"**Routing:** `{trace.get('routing', '—')}`")
                        st.markdown(
                            "**Agents called:** "
                            + " → ".join(f"`{c}`" for c in trace.get("calls_trace", []))
                        )
                        st.markdown(
                            f"**Inter-agent overhead:** {trace.get('inter_agent_overhead_pct', 0)}%"
                        )
                    else:
                        tools = trace.get("tools_used", [])
                        if tools:
                            st.markdown("**Tools used:** " + ", ".join(f"`{t}`" for t in tools))

    # Input
    if prompt := st.chat_input("Запитай про свої фінанси... (напр. 'Скільки витратив на каву?')"):
        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Build history for context (exclude system messages)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        # Run agent
        with st.chat_message("assistant"):
            with st.spinner("Думаю..."):
                try:
                    if architecture == "crew":
                        from src.agents.crew import run_crew
                        result = run_crew(prompt, history)
                    else:
                        from src.agents.baseline import run_baseline
                        result = run_baseline(prompt, history)

                    st.markdown(result["response"])

                    trace = {
                        "latency_ms": result.get("latency_ms", 0),
                        "cost_usd": result.get("cost_usd", 0),
                        "tokens": result.get("tokens", {}),
                        "architecture": result.get("architecture"),
                        "routing": result.get("routing", ""),
                        "calls_trace": result.get("calls_trace", []),
                        "tools_used": result.get("tools_used", []),
                        "inter_agent_overhead_pct": result.get("inter_agent_overhead_pct", 0),
                    }

                    with st.expander("🔍 Trace", expanded=False):
                        col1, col2, col3 = st.columns(3)
                        col1.metric("⏱ Latency", f"{trace['latency_ms']:,} ms")
                        col2.metric("💵 Cost", f"${trace['cost_usd']:.5f}")
                        col3.metric("🔤 Tokens", f"{trace['tokens'].get('total', 0):,}")

                        if architecture == "crew":
                            st.markdown(f"**Routing:** `{trace['routing']}`")
                            st.markdown(
                                "**Agents called:** "
                                + " → ".join(f"`{c}`" for c in trace["calls_trace"])
                            )
                            st.markdown(
                                f"**Inter-agent overhead:** {trace['inter_agent_overhead_pct']}%"
                            )
                        else:
                            if trace["tools_used"]:
                                st.markdown(
                                    "**Tools used:** " + ", ".join(f"`{t}`" for t in trace["tools_used"])
                                )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["response"],
                        "trace": trace,
                    })

                except (RuntimeError, ValueError, KeyError) as e:
                    error_text = f"Помилка: {e}"
                    st.error(error_text)
                    st.session_state.messages.append({"role": "assistant", "content": error_text})


with eval_tab:
    st.header("📊 Evaluation — Golden Set (18 задач)")
    st.markdown(
        "Запускає golden set через обидві архітектури та порівнює результати. "
        "**Увага:** займає 3–10 хвилин та витрачає ~$0.10–0.30."
    )

    col_a, col_b = st.columns(2)
    run_baseline_eval = col_a.button("▶ Run Baseline", use_container_width=True)
    run_crew_eval = col_b.button("▶ Run Crew", use_container_width=True)
    run_langsmith_btn = st.button(
        "🚀 Push to LangSmith Experiments (both architectures)",
        use_container_width=True,
        disabled=not langsmith_ok,
    )

    if not langsmith_ok:
        st.info("Додай LANGCHAIN_API_KEY у .env для відправки результатів до LangSmith.")

    def run_local_eval(arch: str) -> list[dict]:
        from src.agents.baseline import run_baseline as _run_baseline
        from src.agents.crew import run_crew as _run_crew
        from src.evaluation.golden_set import get_golden_set

        agent_fn = _run_baseline if arch == "baseline" else _run_crew
        eval_results = []
        golden = get_golden_set()
        progress = st.progress(0, text=f"Running {arch}...")

        for i, example in enumerate(golden):
            progress.progress(
                (i + 1) / len(golden),
                text=f"[{i+1}/{len(golden)}] {example['id']}",
            )
            try:
                output = agent_fn(example["query"])
                eval_results.append({
                    "id": example["id"],
                    "category": example["category"],
                    "query": example["query"],
                    "response": output["response"],
                    "latency_ms": output.get("latency_ms", 0),
                    "cost_usd": output.get("cost_usd", 0),
                    "tokens_total": output.get("tokens", {}).get("total", 0),
                    "architecture": arch,
                })
            except (RuntimeError, ValueError, KeyError) as e:
                eval_results.append({
                    "id": example["id"],
                    "category": example["category"],
                    "query": example["query"],
                    "response": f"ERROR: {e}",
                    "latency_ms": 0,
                    "cost_usd": 0,
                    "tokens_total": 0,
                    "architecture": arch,
                })
        progress.empty()
        return eval_results

    if run_baseline_eval:
        with st.spinner("Запускаю baseline eval..."):
            st.session_state["eval_baseline"] = run_local_eval("baseline")
        st.success("Baseline eval завершено!")

    if run_crew_eval:
        with st.spinner("Запускаю crew eval..."):
            st.session_state["eval_crew"] = run_local_eval("crew")
        st.success("Crew eval завершено!")

    if run_langsmith_btn:
        with st.spinner("Відправляю до LangSmith..."):
            from src.evaluation.evaluators import run_langsmith_experiment
            run_langsmith_experiment("baseline")
            run_langsmith_experiment("crew")
        st.success("Experiments запущено! Дивись результати на [LangSmith](https://smith.langchain.com)")

    import pandas as pd

    baseline_results = st.session_state.get("eval_baseline")
    crew_results = st.session_state.get("eval_crew")

    if baseline_results or crew_results:
        st.divider()
        st.subheader("Результати")

        if baseline_results and crew_results:
            df_b = pd.DataFrame(baseline_results)
            df_c = pd.DataFrame(crew_results)

            # Summary metrics side-by-side
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### ⚡ Baseline")
                st.metric("Avg latency", f"{df_b['latency_ms'].mean():.0f} ms")
                st.metric("Avg cost", f"${df_b['cost_usd'].mean():.5f}")
                st.metric("Total tokens (avg)", f"{df_b['tokens_total'].mean():.0f}")
                st.metric("Total cost", f"${df_b['cost_usd'].sum():.4f}")
            with col2:
                st.markdown("### 🤖 Crew")
                st.metric("Avg latency", f"{df_c['latency_ms'].mean():.0f} ms")
                st.metric("Avg cost", f"${df_c['cost_usd'].mean():.5f}")
                st.metric("Total tokens (avg)", f"{df_c['tokens_total'].mean():.0f}")
                st.metric("Total cost", f"${df_c['cost_usd'].sum():.4f}")

            st.divider()
            st.markdown("### Side-by-side порівняння")
            for ex_b, ex_c in zip(baseline_results, crew_results):
                with st.expander(f"`{ex_b['id']}` [{ex_b['category']}] — {ex_b['query'][:60]}"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Baseline**")
                        st.markdown(ex_b["response"][:500])
                        st.caption(f"⏱ {ex_b['latency_ms']}ms · 💵 ${ex_b['cost_usd']:.5f}")
                    with c2:
                        st.markdown("**Crew**")
                        st.markdown(ex_c["response"][:500])
                        st.caption(f"⏱ {ex_c['latency_ms']}ms · 💵 ${ex_c['cost_usd']:.5f}")

        elif baseline_results:
            df = pd.DataFrame(baseline_results)
            st.dataframe(df[["id", "category", "query", "latency_ms", "cost_usd", "response"]])

        elif crew_results:
            df = pd.DataFrame(crew_results)
            st.dataframe(df[["id", "category", "query", "latency_ms", "cost_usd", "response"]])
