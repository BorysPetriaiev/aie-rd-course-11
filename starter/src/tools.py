import json
from typing import Optional
from langchain.tools import tool
from src.db import init_db, query_db

init_db()


@tool
def query_spending_by_category(
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    """Get spending totals grouped by category. category: coffee/groceries/restaurants/delivery/
    transport/entertainment/shopping/health/subscriptions/utilities/salary/credit_payment/travel.
    Dates as YYYY-MM-DD. Returns count, total, avg per transaction.
    Note: salary and income categories have positive amounts."""
    income_categories = {"salary"}
    is_income = category in income_categories if category else False
    conditions = ["amount > 0"] if is_income else ["amount < 0"]
    if category:
        conditions.append(f"category = '{category}'")
    if start_date:
        conditions.append(f"date >= '{start_date}'")
    if end_date:
        conditions.append(f"date <= '{end_date}T23:59:59'")
    where = " AND ".join(conditions)
    sql = f"""
        SELECT category,
               COUNT(*) as count,
               ROUND(ABS(SUM(amount)), 2) as total,
               ROUND(ABS(AVG(amount)), 2) as avg_per_transaction
        FROM transactions
        WHERE {where}
        GROUP BY category
        ORDER BY total DESC
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_spending_by_merchant(
    merchant: Optional[str] = None,
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 10,
) -> str:
    """Get spending totals grouped by merchant. merchant is a partial name match (LIKE).
    Dates as YYYY-MM-DD."""
    conditions = ["amount < 0"]
    if merchant:
        conditions.append(f"merchant LIKE '%{merchant}%'")
    if category:
        conditions.append(f"category = '{category}'")
    if start_date:
        conditions.append(f"date >= '{start_date}'")
    if end_date:
        conditions.append(f"date <= '{end_date}T23:59:59'")
    where = " AND ".join(conditions)
    sql = f"""
        SELECT merchant, category,
               COUNT(*) as count,
               ROUND(ABS(SUM(amount)), 2) as total
        FROM transactions
        WHERE {where}
        GROUP BY merchant
        ORDER BY total DESC
        LIMIT {min(limit, 50)}
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_monthly_summary(
    year: Optional[int] = None,
    month: Optional[int] = None,
) -> str:
    """Get monthly income/expense summary. If year+month provided returns that month only.
    Otherwise returns all 12 months. Returns: month, total_expenses, total_income, net."""
    if year and month:
        where = f"WHERE strftime('%Y', date) = '{year}' AND strftime('%m', date) = '{month:02d}'"
    else:
        where = ""
    sql = f"""
        SELECT
            strftime('%Y-%m', date) as month,
            ROUND(SUM(CASE WHEN amount < 0 THEN ABS(amount) ELSE 0 END), 2) as total_expenses,
            ROUND(SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END), 2) as total_income,
            ROUND(SUM(amount), 2) as net
        FROM transactions
        {where}
        GROUP BY month
        ORDER BY month
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_recent_transactions(
    category: Optional[str] = None,
    merchant: Optional[str] = None,
    account: Optional[str] = None,
    limit: int = 10,
) -> str:
    """Get most recent transactions. account: main_debit or credit_card.
    merchant is partial match."""
    conditions = []
    if category:
        conditions.append(f"category = '{category}'")
    if merchant:
        conditions.append(f"merchant LIKE '%{merchant}%'")
    if account:
        conditions.append(f"account = '{account}'")
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
        SELECT date, merchant, amount, currency, category, account
        FROM transactions
        {where}
        ORDER BY date DESC
        LIMIT {min(limit, 50)}
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_subscriptions() -> str:
    """Analyze all subscription transactions: merchant, payment count, avg monthly cost,
    last payment date, first payment date, total spent. Helps identify forgotten subscriptions."""
    sql = """
        SELECT
            merchant,
            COUNT(*) as total_payments,
            ROUND(ABS(AVG(amount)), 2) as avg_monthly_cost,
            MAX(date) as last_payment,
            MIN(date) as first_payment,
            ROUND(ABS(SUM(amount)), 2) as total_spent
        FROM transactions
        WHERE category = 'subscriptions'
        GROUP BY merchant
        ORDER BY avg_monthly_cost DESC
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_late_night_spending(
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    """Compare daytime vs late-night (21:00+) spending. Useful for identifying impulsive purchases.
    Dates as YYYY-MM-DD."""
    conditions = ["amount < 0"]
    if category:
        conditions.append(f"category = '{category}'")
    if start_date:
        conditions.append(f"date >= '{start_date}'")
    if end_date:
        conditions.append(f"date <= '{end_date}T23:59:59'")
    where = " AND ".join(conditions)
    sql = f"""
        SELECT
            CASE WHEN CAST(strftime('%H', date) AS INTEGER) >= 21
                 THEN 'late_night_21plus' ELSE 'daytime' END as time_period,
            COUNT(*) as count,
            ROUND(ABS(SUM(amount)), 2) as total,
            ROUND(ABS(AVG(amount)), 2) as avg_per_transaction
        FROM transactions
        WHERE {where}
        GROUP BY time_period
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_weekend_vs_weekday() -> str:
    """Compare spending patterns between weekdays (Mon-Fri) and weekends (Sat-Sun).
    Returns transaction count, total, and avg per transaction for each day type."""
    sql = """
        SELECT
            CASE WHEN CAST(strftime('%w', date) AS INTEGER) IN (0, 6)
                 THEN 'weekend' ELSE 'weekday' END as day_type,
            COUNT(*) as transaction_count,
            ROUND(ABS(SUM(amount)), 2) as total_spending,
            ROUND(ABS(AVG(amount)), 2) as avg_per_transaction
        FROM transactions
        WHERE amount < 0
        GROUP BY day_type
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def query_suspicious_transactions() -> str:
    """Find potentially suspicious transactions on the credit card (Booking.com, AliExpress,
    or unusually large amounts over $500)."""
    sql = """
        SELECT date, merchant, amount, currency, category, account
        FROM transactions
        WHERE account = 'credit_card'
          AND (
              merchant LIKE '%Booking%'
              OR merchant LIKE '%AliExpress%'
              OR ABS(amount) > 500
          )
        ORDER BY date DESC
        LIMIT 20
    """
    return json.dumps(query_db(sql), ensure_ascii=False)


@tool
def run_custom_sql(query: str) -> str:
    """Execute a custom SELECT query on the transactions table.
    Table: transactions. Columns: date (ISO timestamp), merchant, amount (negative=expense,
    positive=income), currency (USD), category, account (main_debit/credit_card), recurring.
    Only SELECT statements allowed. Max 50 rows returned."""
    q = query.strip()
    if not q.upper().startswith("SELECT"):
        return "Error: only SELECT queries are allowed"
    dangerous = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE"]
    if any(d in q.upper() for d in dangerous):
        return "Error: dangerous SQL keyword detected"
    try:
        return json.dumps(query_db(q)[:50], ensure_ascii=False)
    except Exception as e:
        return f"SQL Error: {e}"


# Tool groups for agent specialization
DATA_TOOLS = [
    query_spending_by_category,
    query_spending_by_merchant,
    query_monthly_summary,
    query_recent_transactions,
    query_subscriptions,
    query_suspicious_transactions,
    run_custom_sql,
]

ANALYSIS_TOOLS = [
    query_late_night_spending,
    query_weekend_vs_weekday,
    query_subscriptions,
    query_spending_by_category,
    query_monthly_summary,
    run_custom_sql,
]

ALL_TOOLS = list({t.name: t for t in DATA_TOOLS + ANALYSIS_TOOLS}.values())
