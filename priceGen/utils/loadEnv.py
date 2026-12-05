"""Loads secrets from utils/.env into environment variables (no extra dependency)."""
import os
from pathlib import Path

envFilePath = Path(__file__).parent / ".env"


def loadEnv(path=envFilePath):
    """Read KEY=value lines from the .env file. Variables already set in the shell win."""
    if not Path(path).exists():
        return
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def requireOpenAiKey():
    """Load .env and fail early with a clear message if the key is missing."""
    loadEnv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Add it to utils/.env (see utils/.env.example).")
