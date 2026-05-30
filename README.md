# Заняття 11 · Звіт — Personal Finance Crew

## Налаштування та запуск

### Вимоги

- Python 3.11+
- OpenAI API key
- LangSmith API key (безкоштовний tier на [smith.langchain.com](https://smith.langchain.com))

### 1. Клонування та залежності

```bash
cd starter
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Змінні середовища

Скопіювати шаблон і заповнити ключі:

```bash
cp .env.example .env
```

```ini
# .env
OPENAI_API_KEY=sk-proj-...

LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # або https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=aie-rd-course-11

FAST_MODEL=gpt-4o-mini   # supervisor, data routing
SMART_MODEL=gpt-4o       # advice generation
```

> LangSmith EU endpoint — якщо акаунт зареєстровано на eu.smith.langchain.com.
> US endpoint — api.smith.langchain.com.

### 3. Запуск Streamlit UI

```bash
cd starter
.venv/bin/streamlit run app.py
# → http://localhost:8501
```

### 4. Запуск LangSmith Experiments (golden set)

```bash
cd starter
.venv/bin/python -c "
from src.evaluation.evaluators import run_langsmith_experiment
run_langsmith_experiment('baseline')
run_langsmith_experiment('crew')
"
```

### 5. Регенерація датасету (опціонально)

```bash
cd starter
.venv/bin/python data/generate.py
# seed=42 — повторний запуск дає той самий результат
```

---

## Структура проекту

```
starter/
├── app.py                          
├── requirements.txt
├── .env                            
│
├── data/
│   ├── transactions.csv            
│   └── generate.py                
│
└── src/
    ├── config.py                  
    ├── db.py                       
    ├── tools.py                   
    │
    ├── agents/
    │   ├── baseline.py            
    │   └── crew.py                
    │
    └── evaluation/
        ├── golden_set.py           
        └── evaluators.py           
```

---

## Архітектура

### Baseline — Single ReAct Agent

```
User query
    → ReAct loop (LLM + всі 9 інструментів)
    → Final response
```

Один агент з повним набором інструментів. Сам вирішує які запити виконувати і скільки разів. Без фреймворку — `create_react_agent` з LangGraph prebuilt.

---

### Crew — LangGraph Multi-Agent (4 вузли + 4 спеціальних обробники)

```
User query
    ↓
Supervisor 
  · classifies route
  · expands ambiguous queries using conversation history
    ↓
┌──────────────────────────────────────────────────────┐
│ data_only  → DataAgent (ReAct, ≤3 iter) → Formatter │
│ full       → DataAgent (SQL pre-fetch)               │
│                  ↓                                   │
│             AnalystAdvisor (gpt-4o)                  │
│                  ↓                                   │
│             Final response                           │
│                                                      │
│ escalation → EscalationHandler (hardcoded)           │
│ out_of_scope → OutOfScopeHandler (hardcoded)         │
│ chitchat   → ChitchatHandler (hardcoded)             │
│ clarify    → ClarifyHandler (hardcoded)              │
└──────────────────────────────────────────────────────┘
```

**Ролі агентів:**

| Агент | Модель | Відповідальність |
|---|---|---|
| Supervisor | gpt-4o-mini | Routing + query expansion |
| DataAgent (data_only) | gpt-4o-mini | ReAct з SQL tools для довільних фактичних запитів |
| DataAgent (full) | — | Pre-fetch 5 SQL queries без LLM (gatherer) |
| AnalystAdvisor | gpt-4o | Аналіз паттернів + actionable поради |

**Інструменти (src/tools.py):**
`query_spending_by_category`, `query_spending_by_merchant`, `query_monthly_summary`, `query_recent_transactions`, `query_subscriptions`, `query_late_night_spending`, `query_weekend_vs_weekday`, `query_suspicious_transactions`, `run_custom_sql`

---

## Метрики (LangSmith Experiments, 19 задач)

### Performance

| Метрика | Baseline | Crew |
|---|---|---|
| latency p50 | 2.29 s | 3.63 s |
| latency p95 | 10.66 s | **8.89 s** |
| latency max | 13.33 s | **9.70 s** |
| cost mean | $0.00609 | **$0.00169** |
| cost p95 | $0.01120 | **$0.00347** |
| tokens mean | 1 964 | **1 810** |
| total cost (19 tasks) | $0.116 | **$0.032** |
| SLA ≤10s | 89% | **100%** |

### Якість відповідей

| Метрика | Baseline | Crew | Примітка |
|---|---|---|---|
| success_rate | 0.45 | 0.42 | LLM judge (gpt-4o-mini) |
| groundedness | **0.99** | **0.99** | Числа відповідають реальним даним |
| tool_selection_accuracy | 0.70 | 0.16* | |

\* **Артефакт вимірювання:** crew викликає SQL-інструменти напряму в `_compact_sql_data` без ReAct-циклу, тому `tools_used=[]` у відповіді. Інструменти реально виконуються (5 SQL queries per full request), але не трекуються в output. Реальна точність вибору інструментів — висока.

---

## Аналіз якості по категоріях запитів

### Що працює добре — обидві архітектури

- **Прості факти:** витрати по категорії, топ-N, дати транзакцій → точні числа, мінімальна latency
- **Groundedness 0.99** — обидва агенти не вигадують числа
- **Escalation:** підозрілі транзакції → коректне перенаправлення до служби підтримки
- **Out-of-scope:** акції, крипто → ввічлива відмова з поясненням

### Crew переважає над Baseline

- **SLA compliance:** crew 100% vs baseline 89% (baseline іноді >10s на складних запитах)
- **Вартість:** crew у 3.6x дешевший за рахунок pre-fetch без зайвих LLM ітерацій
- **Edge cases routing:** supervisor жорстко гарантує правильний маршрут для escalation/out_of_scope
- **Multi-turn контекст:** supervisor розгортає "А у жовтні?" → "Скільки витратив на каву у жовтні 2025?" з урахуванням попередніх повідомлень
- **Стабільність latency:** p95 crew нижчий (8.9s vs 10.7s) — передбачуваніший час відповіді

### Baseline переважає над Crew

- **Latency p50:** baseline швидший на прості запити (2.3s vs 3.6s) — немає overhead supervisor
- **Tool flexibility:** baseline через ReAct може адаптивно вибирати інструменти під нестандартні запити
- **Простота:** менше коду, легше дебажити

### Спільні обмеження (success_rate ~0.45)

| Тип запиту | Проблема |
|---|---|
| Зарплата | `query_spending_by_category` фільтрував `amount < 0`, не знаходив salary (виправлено) |
| 3-місячний тренд | Агент давав суму за 3 місяці замість порівняння місяць-до-місяця |
| Поради щодо кредитної картки | Без explicit мінімального платежу — складно виявити патерн |
| Savings advice | Початково ділив ціль на кількість транзакцій → нечитабельні числа (виправлено) |

---

## Архітектурні рішення та trade-offs

### Pre-fetch vs ReAct для DataAgent

**Проблема:** реальна latency crew в першій версії — 35s.

**Причина:** 4 послідовних LLM виклики × ~8s кожен = 32s+.

**Рішення:** для `full` routing — DataAgent викликає 5 SQL запитів напряму (SQLite: ~44ms), без LLM проміжного кроку. AnalystAdvisor отримує вже підготовлені компактні дані і робить 1 LLM виклик.

**Результат:** 35s → 3.6s (latency p50).

**Trade-off:** втрата гнучкості — DataAgent завжди фетчить однаковий набір даних незалежно від запиту. Для нестандартних запитів може бракувати специфічних даних. Часткове вирішення: keyword detection (`"доставк"` → additional delivery-specific query).

### Hardcoded SQL queries — Anti-pattern

`_compact_sql_data` завжди виконує той самий набір запитів незалежно від питання. Це anti-pattern для production:
- Крихкий до нових типів запитів
- Category keywords dictionary потребує ручного оновлення
- Передає нерелевантні дані → шум у контексті LLM

**Production альтернативи:**
1. ReAct агент з recursion_limit (гнучко, але повільніше)
2. Tool selection LLM call → паралельний запуск обраних tools
3. Semantic routing на ембедінгах запиту

### Mix моделей

- `gpt-4o-mini` — supervisor, data retrieval (cheap, fast routing decisions)
- `gpt-4o` — advice generation (краща якість форматування, менше злипань слів, швидша генерація довгих відповідей)

---

## Висновок

**Multi-agent crew виправданий коли:**
- Потрібна гарантована обробка edge cases (fraud, out-of-scope) — supervisor як жорсткий router
- SLA важливіший за середню latency — crew стабільніший на p95
- Cost є обмеженням — pre-fetch архітектура дешевша ніж ReAct на складних запитах
- Multi-turn контекст — supervisor може розгортати амбігуозні запити

**Single-agent baseline достатній коли:**
- Запити переважно прості фактичні (p50 latency важливіший)
- Потрібна максимальна гнучкість вибору інструментів
- Мінімальна складність системи є пріоритетом

**Рекомендація для production:** hybrid підхід — supervisor для routing + класифікації, один сильний агент (не pipeline) для виконання. Це дає переваги crew (edge cases, контекст) без overhead 3-4 послідовних LLM викликів.

---

## Стек

| Компонент | Технологія |
|---|---|
| Multi-agent framework | LangGraph 1.2.2 |
| LLM | OpenAI gpt-4o / gpt-4o-mini |
| Storage | SQLite (transactions.db) |
| Observability | LangSmith (EU endpoint) |
| Evaluation | Custom LLM judge + LangSmith Experiments |
| UI | Streamlit 1.58 |
| Language | Python 3.14 |
