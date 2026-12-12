"""Configuration, environment loading, and model pricing for the AI Marketing Agent."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv, set_key

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

def _writable_runtime_root() -> Path:
    """Use CODE_DIR locally, or /tmp when deployed on read-only serverless filesystems (e.g. Vercel)."""
    if os.environ.get("VERCEL"):
        p = Path(tempfile.gettempdir()) / "ai_marketing_agent"
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        probe = CODE_DIR / ".write_probe"
        probe.touch()
        probe.unlink()
        return CODE_DIR
    except OSError:
        p = Path(tempfile.gettempdir()) / "ai_marketing_agent"
        p.mkdir(parents=True, exist_ok=True)
        return p

_RUNTIME_ROOT = _writable_runtime_root()
TRACES_DIR = CODE_DIR / "traces" if _RUNTIME_ROOT == CODE_DIR else _RUNTIME_ROOT / "traces"
CACHE_DIR = CODE_DIR / "cache" if _RUNTIME_ROOT == CODE_DIR else _RUNTIME_ROOT / "cache"
EVAL_DIR = CODE_DIR / "evaluation" if _RUNTIME_ROOT == CODE_DIR else _RUNTIME_ROOT / "evaluation"
ENV_PATH = REPO_ROOT / ".env"

OUTPUT_CSV_PATH = (REPO_ROOT / "output.csv") if _RUNTIME_ROOT == CODE_DIR else (_RUNTIME_ROOT / "output.csv")
SAMPLE_OUTPUT_CSV_PATH = DATASET_DIR / "sample_output.csv"
MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_PROVIDER = "gemini"

# Approximate USD per 1M tokens for Gemini and Groq models (used for usage_report.md cost estimates)
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-3.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.8-flash": {"input": 0.35, "output": 2.50},
    "gemini-4-hydrogen": {"input": 1.25, "output": 10.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "meta-llama/llama-4-scout-17b-16e-instruct": {"input": 0.11, "output": 0.34},
    "meta-llama/llama-4-maverick-17b-128e-instruct": {"input": 0.20, "output": 0.60},
    "qwen/qwen3-32b": {"input": 0.29, "output": 0.59},
}

AVAILABLE_MODELS = [
    {"id": "gemini-3.5-flash-lite", "provider": "gemini", "label": "Gemini 3.5 Flash-Lite", "tier": "Ultra-fast / low cost"},
    {"id": "gemini-3.5-flash", "provider": "gemini", "label": "Gemini 3.5 Flash", "tier": "Balanced speed, vision & reasoning"},
    {"id": "gemini-3.8-flash", "provider": "gemini", "label": "Gemini 3.8 Flash", "tier": "High-accuracy Flash"},
    {"id": "gemini-4-hydrogen", "provider": "gemini", "label": "Gemini 4 Hydrogen", "tier": "Flagship deep reasoning"},
    {"id": "meta-llama/llama-4-scout-17b-16e-instruct", "provider": "groq", "label": "Groq · Llama 4 Scout 17B", "tier": "Fast multimodal via Groq"},
    {"id": "llama-3.3-70b-versatile", "provider": "groq", "label": "Groq · Llama 3.3 70B Versatile", "tier": "High-accuracy reasoning via Groq"},
    {"id": "qwen/qwen3-32b", "provider": "groq", "label": "Groq · Qwen 3 32B", "tier": "Structured reasoning via Groq"},
]


def load_env() -> None:
    """Load environment variables from workspace .env if present."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)


def get_api_key() -> str:
    """Return configured Gemini API key from environment or .env."""
    load_env()
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def _safe_set_env(key_name: str, value: str) -> None:
    os.environ[key_name] = value
    try:
        if not ENV_PATH.exists():
            ENV_PATH.write_text("", encoding="utf-8")
        set_key(str(ENV_PATH), key_name, value)
    except OSError:
        pass


def save_api_key(api_key: str) -> None:
    """Persist Gemini API key locally to .env (excluded from submission archives)."""
    _safe_set_env("GEMINI_API_KEY", api_key.strip())


def get_groq_api_key() -> str:
    """Return configured Groq API key from environment or .env."""
    load_env()
    return (os.environ.get("GROQ_API_KEY") or "").strip()


def save_groq_api_key(api_key: str) -> None:
    """Persist Groq API key locally to .env (excluded from submission archives)."""
    _safe_set_env("GROQ_API_KEY", api_key.strip())


def get_selected_provider(model: str | None = None) -> str:
    """Infer or return configured LLM provider ('gemini' or 'groq')."""
    if model:
        for m in AVAILABLE_MODELS:
            if m["id"] == model:
                return m["provider"]
        if model.startswith(("llama", "meta-llama", "qwen", "mixtral", "gemma2")):
            return "groq"
    load_env()
    return os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip() or DEFAULT_PROVIDER


def save_selected_provider(provider: str) -> None:
    """Persist selected LLM provider locally to .env."""
    _safe_set_env("LLM_PROVIDER", provider.strip() or DEFAULT_PROVIDER)


def get_selected_model() -> str:
    """Return configured Gemini model name."""
    load_env()
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def save_selected_model(model: str) -> None:
    """Persist selected Gemini model locally to .env."""
    _safe_set_env("GEMINI_MODEL", model.strip() or DEFAULT_MODEL)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for given model and token counts."""
    pricing = MODEL_PRICING_USD_PER_1M.get(model)
    if not pricing:
        for k, v in MODEL_PRICING_USD_PER_1M.get(DEFAULT_MODEL, {"input": 0.30, "output": 2.50}).items():
            pass
        pricing = MODEL_PRICING_USD_PER_1M[DEFAULT_MODEL]
    cost = (input_tokens / 1_000_000.0) * pricing["input"] + (output_tokens / 1_000_000.0) * pricing["output"]
    return round(cost, 6)


def ensure_dirs() -> None:
    """Create runtime trace, cache, and evaluation directories."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
