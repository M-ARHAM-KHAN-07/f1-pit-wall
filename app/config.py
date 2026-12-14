"""All settings in one place, read from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # landing zone: every API response as received (not committed)
DB_PATH = Path(os.getenv("F1_DB", DATA_DIR / "f1.duckdb"))  # the warehouse
SEASONS = [int(s) for s in os.getenv("SEASONS", "2024,2025,2026").split(",")]
HISTORY_FROM = int(os.getenv("HISTORY_FROM", 2000))  # Jolpica results history starts here

OPENF1 = "https://api.openf1.org/v1"
JOLPICA = "https://api.jolpi.ca/ergast/f1"
USER_AGENT = "f1-pit-wall/1.0 (portfolio project; github.com/M-ARHAM-KHAN-07/f1-pit-wall)"

# LLM (any OpenAI-compatible API: Groq, OpenAI, Ollama...)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
SQL_MODEL = os.getenv("SQL_MODEL", "openai/gpt-oss-120b")

# Analysis assumptions (documented in the README)
FUEL_EFFECT_S_PER_LAP = 0.03   # a car gets ~0.03 s/lap faster as fuel burns off

DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes")
RATE_LIMIT = int(os.getenv("RATE_LIMIT", 30))  # questions per visitor per hour (demo mode only)
