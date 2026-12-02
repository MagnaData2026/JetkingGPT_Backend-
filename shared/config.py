"""Central backend/.env loading for all features."""
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_ROOT / ".env"

load_dotenv(ENV_PATH, override=True)
