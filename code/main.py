"""CLI entry point for running the AI Marketing Agent across scored or sample requests."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import MarketingAgent
from config import (
    DEFAULT_MODEL,
    OUTPUT_CSV_PATH,
    TRACES_DIR,
    ensure_dirs,
    get_api_key,
    get_groq_api_key,
    get_selected_model,
    get_selected_provider,
)
from evaluator import REQUIRED_COLUMNS, evaluate_csv_and_traces
from tools import load_requests


def _compact_json(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"))


def write_plans_to_csv(plans: List[Dict[str, Any]], out_path: Path) -> None:
    """Write campaign plans to CSV with UTF-8, LF line endings, and compact single-line JSON."""
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(REQUIRED_COLUMNS)
        for p in plans:
            unalloc = p.get("unallocated_budget_usd", 0)
            if isinstance(unalloc, float) and unalloc.is_integer():
                unalloc_str: Any = int(unalloc)
            else:
                unalloc_str = unalloc
            writer.writerow([
                p["case_id"],
                _compact_json(p.get("allocations_json", [])),
                unalloc_str,
                _compact_json(p.get("decision_metrics_json", [])),
                _compact_json(p.get("creative_recommendations_json", [])),
                _compact_json(p.get("comparisons_json", [])),
                _compact_json(p.get("evidence_refs_json", [])),
                str(p.get("rationale", "")).replace("\r", " ").replace("\n", " ").strip(),
            ])


def run_batch(
    dataset_kind: str = "scored",
    case_ids: List[str] | None = None,
    model: str | None = None,
    api_key: str | None = None,
    workers: int = 4,
    resume: bool = True,
    out_path: Path = OUTPUT_CSV_PATH,
    evaluate_after: bool = True,
) -> Dict[str, Any]:
    """Run the Gemini Marketing Agent on a batch of requests and write output CSV + evaluation reports."""
    ensure_dirs()
    chosen_model = (model or get_selected_model() or DEFAULT_MODEL).strip()
    provider = get_selected_provider(chosen_model)
    key = (api_key or (get_groq_api_key() if provider == "groq" else get_api_key())).strip()
    if not key:
        raise RuntimeError(
            f"{provider.upper()} API key is not configured. Set it in .env or environment, "
            "or enter it in the Web Dashboard settings."
        )

    requests = load_requests(dataset_kind)
    if case_ids:
        wanted = set(case_ids)
        requests = [r for r in requests if r["case_id"] in wanted]

    results_by_id: Dict[str, Dict[str, Any]] = {}
    pending_reqs: List[Dict[str, Any]] = []

    for r in requests:
        cid = r["case_id"]
        trace_path = TRACES_DIR / f"{cid}.json"
        if resume and trace_path.exists():
            try:
                tr = json.loads(trace_path.read_text(encoding="utf-8"))
                if tr.get("plan") and tr.get("verification", {}).get("valid"):
                    results_by_id[cid] = tr["plan"]
                    continue
            except Exception:
                pass
        pending_reqs.append(r)

    print(
        f"Running {len(pending_reqs)} pending cases (reused {len(results_by_id)} valid cached traces) "
        f"with model={chosen_model}, workers={workers}"
    )

    lock = threading.Lock()
    completed = 0
    errors: List[str] = []

    def _worker(req_row: Dict[str, Any]) -> None:
        nonlocal completed
        cid = req_row["case_id"]
        agent = MarketingAgent(api_key=key, model=chosen_model, provider=provider)
        try:
            trace = agent.run_case(cid, save_trace=True)
            with lock:
                results_by_id[cid] = trace["plan"]
                completed += 1
                if completed % 10 == 0 or completed == len(pending_reqs):
                    print(f"  Completed {completed}/{len(pending_reqs)} pending cases...")
        except Exception as exc:
            with lock:
                errors.append(f"{cid}: {exc}")
                print(f"  [ERROR] {cid}: {exc}")

    if workers <= 1:
        for r in pending_reqs:
            _worker(r)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_worker, pending_reqs))

    ordered_plans = [results_by_id[r["case_id"]] for r in requests if r["case_id"] in results_by_id]
    write_plans_to_csv(ordered_plans, out_path)
    print(f"Wrote {len(ordered_plans)} rows to {out_path}")

    eval_result = None
    if evaluate_after and ordered_plans:
        eval_result = evaluate_csv_and_traces(csv_path=out_path, traces_dir=TRACES_DIR, write_reports=True)
        s = eval_result["summary"]
        print(
            f"Evaluation complete: PASS={s['pass_count']} WARN={s['warn_count']} FAIL={s['fail_count']} "
            f"(total={s['total_cases']})"
        )

    return {
        "written_rows": len(ordered_plans),
        "errors": errors,
        "output_csv": str(out_path),
        "evaluation": eval_result["summary"] if eval_result else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Gemini AI Marketing Agent.")
    parser.add_argument("--sample", action="store_true", help="Run on the 37 sample requests instead of scored 500.")
    parser.add_argument("--cases", type=str, default="", help="Comma-separated case_ids to run.")
    parser.add_argument("--model", type=str, default="", help="Gemini model override (e.g. gemini-2.5-flash).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if valid trace already exists.")
    parser.add_argument("--out", type=str, default=str(OUTPUT_CSV_PATH), help="Output CSV path.")
    args = parser.parse_args()

    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    dataset_kind = "sample" if args.sample else "scored"
    out_path = Path(args.out)

    run_batch(
        dataset_kind=dataset_kind,
        case_ids=case_ids,
        model=args.model or None,
        workers=args.workers,
        resume=not args.no_resume,
        out_path=out_path,
        evaluate_after=True,
    )


if __name__ == "__main__":
    main()
