import sqlite3
import pandas as pd
from pathlib import Path
from src.config import DB_PATH, CSV_PATH


def init_db() -> None:
    db_path = Path(DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='transactions'"
    )
    if not cursor.fetchone():
        df = pd.read_csv(CSV_PATH)
        df.to_sql("transactions", conn, index=False, if_exists="replace")
        conn.commit()
    conn.close()


def query_db(sql: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]
    finally:
        conn.close()
