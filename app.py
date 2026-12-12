"""Root FastAPI entrypoint re-exporting dashboard:app for Vercel/ASGI servers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from dashboard import app  # noqa: E402,F401
