import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent  # starter/

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# LangSmith uses LANGSMITH_* keys (newer SDK) — also support legacy LANGCHAIN_* names
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY", "")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2", "true")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT", "personal-finance-coach")

os.environ.setdefault("LANGCHAIN_TRACING_V2", LANGSMITH_TRACING)
os.environ.setdefault("LANGCHAIN_API_KEY", LANGSMITH_API_KEY)
os.environ.setdefault("LANGCHAIN_ENDPOINT", LANGSMITH_ENDPOINT)
os.environ.setdefault("LANGCHAIN_PROJECT", LANGSMITH_PROJECT)

FAST_MODEL = os.getenv("FAST_MODEL", "gpt-4o-mini")
SMART_MODEL = os.getenv("SMART_MODEL", "gpt-4o-mini")

DB_PATH = str(BASE_DIR / "data" / "transactions.db")
CSV_PATH = str(BASE_DIR / "data" / "transactions.csv")

DATA_MIN_DATE = "2024-12-01"
DATA_MAX_DATE = "2025-11-30"
CURRENT_CONTEXT_DATE = "2025-11-30"
