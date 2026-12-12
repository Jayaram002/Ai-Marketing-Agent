# AI Marketing Strategy & Budget Optimization Agent

Multimodal Gemini AI agent, evaluation suite, and agency operations dashboard for **HackerRank Orchestrate December 2026 — Are the Campaigns Working?**.

## Architecture

- **`code/tools.py`**: Thread-safe SQLite/CSV/Brief retrieval layer enforcing `as_of` temporal cutoffs, superseding report selection, multi-delivery pooling + per-delivery breakdowns, scope eligibility & caps, ad-level limits, A/B comparisons, video segment engagement, and deterministic plan verification.
- **`code/media_utils.py`**: Image loader (with optional spatial crop comparisons) and OpenCV timestamped keyframe extractor for `.mp4` video creatives, paired with local VLM response caching.
- **`code/agent.py`**: Gemini (`google-genai`) tool-calling + Vision-Language multimodal agent with self-verification repair turns, full tool trace persistence (`code/traces/<case_id>.json`), and per-call token/cost accounting.
- **`code/evaluator.py` & `code/evaluation/main.py`**: Whole-agent evaluator auditing **Evidence** (citations, cutoffs, tool usage), **Reasoning** (metric accuracy, pending vs confirmed states, A/B comparison isolation & test feasibility), and **Decision** (eligibility, caps, secondary metric guardrails, budget reconciliation). Generates `evaluation/evaluation.md` and `evaluation/usage_report.md`.
- **`code/dashboard.py` & `code/static/index.html`**: Interactive FastAPI web dashboard for connecting your Gemini API key, exploring all 30 campaigns / 500 scored requests / 37 samples, previewing images & videos, running live AI agent analyses with trace inspection, running full batches, and viewing evaluation & token cost analytics.

## Setup

```bash
pip install -r code/requirements.txt
```

Set your Gemini API key (either via environment variable, `.env` at repo root, or inside the Web Dashboard):

```bash
# PowerShell
$env:GEMINI_API_KEY="your-gemini-api-key"
```

## Run Commands

### Reproduce `output.csv` and Evaluation Reports

```bash
python code/main.py
```

Optional flags:
- `python code/main.py --sample --out sample_run.csv` (run on 37 sample requests)
- `python code/main.py --cases case_36,case_37 --workers 2` (run specific cases)
- `python code/evaluation/main.py` (re-run evaluator on `output.csv` and traces)

### Launch the AI Marketing Agency Dashboard

```bash
python code/dashboard.py
```

Then open `http://127.0.0.1:8000` in your browser to connect your Gemini API key, run cases interactively, inspect media/traces, and export `output.csv`.

## How Comparisons & Evaluation Work

- **Completed A/B tests** (`ab_tests.sqlite` with `reported_on <= as_of`): The agent inspects `assignment_method`, `changed_element`, `held_fixed`, and arm deliveries (pooling multi-delivery arms only when assignment supports it) and credits a creative element only when isolated.
- **Proposed tests**: Specifies `arms`, single `varied` element, `held_fixed`, `decision_rule`, and computes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when prices or deadlines are specified.
- **Nondeterminism**: Model temperature is kept low (`0.1` for tool reasoning, `0.0` for JSON formatting/repairs) and deterministic constraint verification catches any arithmetic or cap errors, though natural-language `rationale` phrasing and VLM visual descriptions may vary slightly across runs.
