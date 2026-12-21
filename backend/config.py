
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / "config" / ".env")

APP_NAME = "Kay-Home"
APP_VERSION = "1.1.0"

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434"
)

DEFAULT_MODEL = os.getenv(
    "DEFAULT_MODEL",
    "kay:latest"
)

# Runtime context configured for Kay.
CONTEXT_WINDOW = int(
    os.getenv("CONTEXT_WINDOW", "8192")
)

HOST = "127.0.0.1"
PORT = 8001

DATA_DIR = ROOT_DIR / "data"
MONITOR_DB = DATA_DIR / "monitor.db"
