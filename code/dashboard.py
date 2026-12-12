"""FastAPI server for the AI Marketing Agency Dashboard."""
from __future__ import annotations

import concurrent.futures
import json
import mimetypes
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import MarketingAgent
from config import (
    AVAILABLE_MODELS,
    CODE_DIR,
    DATASET_DIR,
    DEFAULT_MODEL,
    EVAL_DIR,
    OUTPUT_CSV_PATH,
    SAMPLE_OUTPUT_CSV_PATH,
    TRACES_DIR,
    ensure_dirs,
    get_api_key,
    get_groq_api_key,
    get_selected_model,
    get_selected_provider,
    save_api_key,
    save_groq_api_key,
    save_selected_model,
    save_selected_provider,
)
from evaluator import evaluate_csv_and_traces
from main import write_plans_to_csv
from media_utils import extract_video_frames, resolve_media_path
from tools import (
    get_ab_tests_and_video_segments,
    get_campaign_brief,
    get_creatives_for_case,
    get_performance_report,
    get_request_by_id,
    load_requests,
    load_sample_outputs,
)

ensure_dirs()
STATIC_DIR = CODE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Marketing Strategist Dashboard", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory batch job state
_BATCH_LOCK = threading.Lock()
_BATCH_STATE: Dict[str, Any] = {
    "running": False,
    "stop_requested": False,
    "dataset_kind": "scored",
    "model": DEFAULT_MODEL,
    "total": 0,
    "completed": 0,
    "reused": 0,
    "errors": [],
    "started_at": None,
    "finished_at": None,
    "last_case": None,
    "logs": [],
}


class ApiKeyRequest(BaseModel):
    api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    model: Optional[str] = None
    test_connection: bool = True


class RunCaseRequest(BaseModel):
    model: Optional[str] = None


class BatchRunRequest(BaseModel):
    dataset_kind: str = "scored"
    model: Optional[str] = None
    workers: int = 4
    resume: bool = True
    case_limit: Optional[int] = None


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Dashboard UI not found</h1>", status_code=404)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    key = get_api_key()
    groq_key = get_groq_api_key()
    chosen_model = get_selected_model()
    return {
        "api_key_configured": bool(key),
        "api_key_masked": _mask_key(key),
        "groq_api_key_configured": bool(groq_key),
        "groq_api_key_masked": _mask_key(groq_key),
        "selected_provider": get_selected_provider(chosen_model),
        "selected_model": chosen_model,
        "available_models": AVAILABLE_MODELS,
    }


@app.post("/api/settings/api-key")
def set_api_key(payload: ApiKeyRequest) -> Dict[str, Any]:
    clean_gemini = (payload.api_key or "").strip()
    clean_groq = (payload.groq_api_key or "").strip()
    if not clean_gemini and not clean_groq and not payload.model:
        raise HTTPException(status_code=400, detail="Provide at least an API key or model selection.")
    chosen_model = (payload.model or get_selected_model() or DEFAULT_MODEL).strip()
    provider = get_selected_provider(chosen_model)

    latency_ms = None
    test_reply = None
    if payload.test_connection and clean_gemini:
        t0 = time.time()
        try:
            client = genai.Client(api_key=clean_gemini)
            resp = client.models.generate_content(
                model=chosen_model if provider == "gemini" else "gemini-3.5-flash-lite",
                contents="Reply with OK.",
            )
            latency_ms = round((time.time() - t0) * 1000)
            test_reply = (resp.text or "").strip()[:80]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gemini API connection failed: {exc}")

    if clean_gemini:
        save_api_key(clean_gemini)
    if clean_groq:
        save_groq_api_key(clean_groq)
    if payload.model:
        save_selected_model(chosen_model)
        save_selected_provider(provider)

    return {
        "ok": True,
        "api_key_masked": _mask_key(get_api_key()),
        "groq_api_key_masked": _mask_key(get_groq_api_key()),
        "selected_provider": get_selected_provider(chosen_model),
        "selected_model": chosen_model,
        "latency_ms": latency_ms,
        "test_reply": test_reply,
    }


@app.post("/api/settings/model")
def set_model(payload: RunCaseRequest) -> Dict[str, Any]:
    if not payload.model:
        raise HTTPException(status_code=400, detail="Model name is required.")
    save_selected_model(payload.model)
    save_selected_provider(get_selected_provider(payload.model))
    return {"ok": True, "selected_model": get_selected_model(), "selected_provider": get_selected_provider(payload.model)}


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    scored = load_requests("scored")
    sample = load_requests("sample")
    campaigns = sorted({r["campaign_id"] for r in scored + sample})
    objectives: Dict[str, int] = {}
    total_scored_budget = 0.0
    for r in scored:
        objectives[r["objective"]] = objectives.get(r["objective"], 0) + 1
        total_scored_budget += float(r["budget_usd"] or 0)

    trace_files = list(TRACES_DIR.glob("*.json")) if TRACES_DIR.exists() else []
    total_tokens = 0
    total_cost = 0.0
    valid_traces = 0
    for tf in trace_files:
        try:
            t = json.loads(tf.read_text(encoding="utf-8"))
            if t.get("verification", {}).get("valid"):
                valid_traces += 1
            u = t.get("usage") or {}
            total_tokens += int(u.get("total_tokens", 0))
            total_cost += float(u.get("estimated_cost_usd", 0.0))
        except Exception:
            pass

    return {
        "campaigns_count": len(campaigns),
        "scored_count": len(scored),
        "sample_count": len(sample),
        "total_scored_budget_usd": round(total_scored_budget, 2),
        "objectives_breakdown": objectives,
        "traces_count": len(trace_files),
        "valid_traces_count": valid_traces,
        "output_csv_exists": OUTPUT_CSV_PATH.exists(),
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_cost, 6),
        "api_key_configured": bool(get_api_key()),
        "selected_model": get_selected_model(),
    }


@app.get("/api/cases")
def list_cases(dataset_kind: str = "scored", search: str = "", objective: str = "", campaign_id: str = "") -> Dict[str, Any]:
    reqs = load_requests("sample" if dataset_kind == "sample" else "scored")
    sample_outs = load_sample_outputs() if dataset_kind == "sample" else {}
    out_rows: Dict[str, Dict[str, Any]] = {}
    if OUTPUT_CSV_PATH.exists():
        import csv
        with open(OUTPUT_CSV_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                out_rows[row["case_id"]] = row

    items = []
    q = search.strip().lower()
    for r in reqs:
        if objective and r["objective"] != objective:
            continue
        if campaign_id and r["campaign_id"] != campaign_id:
            continue
        if q and q not in r["case_id"].lower() and q not in r["campaign_id"].lower() and q not in r["question"].lower():
            continue
        cid = r["case_id"]
        trace_exists = (TRACES_DIR / f"{cid}.json").exists()
        has_output = cid in out_rows or cid in sample_outs
        items.append({
            "case_id": cid,
            "campaign_id": r["campaign_id"],
            "as_of": r["as_of"],
            "decision_deadline": r["decision_deadline"],
            "budget_usd": float(r["budget_usd"]),
            "objective": r["objective"],
            "secondary_metric": r["secondary_metric"],
            "secondary_operator": r["secondary_operator"],
            "secondary_limit_pct": float(r["secondary_limit_pct"]) if r.get("secondary_limit_pct") else None,
            "question_preview": r["question"][:140] + ("..." if len(r["question"]) > 140 else ""),
            "has_trace": trace_exists,
            "has_output": has_output,
        })
    return {"dataset_kind": dataset_kind, "total": len(items), "cases": items}


@app.get("/api/cases/{case_id}")
def get_case_detail(case_id: str) -> Dict[str, Any]:
    req = get_request_by_id(case_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")

    brief = get_campaign_brief(req["campaign_id"])
    perf = get_performance_report(case_id)
    ab_vid = get_ab_tests_and_video_segments(case_id)
    creatives = get_creatives_for_case(case_id, include_peers=True)

    trace = None
    trace_path = TRACES_DIR / f"{case_id}.json"
    if trace_path.exists():
        try:
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
        except Exception:
            trace = None

    sample_outs = load_sample_outputs()
    sample_plan = None
    if case_id in sample_outs:
        so = sample_outs[case_id]
        sample_plan = {
            "case_id": case_id,
            "allocations_json": json.loads(so["allocations_json"]),
            "unallocated_budget_usd": float(so["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(so["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(so["creative_recommendations_json"]),
            "comparisons_json": json.loads(so["comparisons_json"]),
            "evidence_refs_json": json.loads(so["evidence_refs_json"]),
            "rationale": so["rationale"],
        }

    return {
        "request": req,
        "campaign_brief": brief,
        "performance": perf,
        "ab_tests": ab_vid["ab_tests"],
        "video_segments": ab_vid["video_segments"],
        "creatives": creatives["ads"],
        "trace": trace,
        "sample_reference": sample_plan,
    }


@app.post("/api/cases/{case_id}/run")
def run_single_case(case_id: str, payload: Optional[RunCaseRequest] = None) -> Dict[str, Any]:
    chosen_model = (payload.model if payload and payload.model else None) or get_selected_model()
    provider = get_selected_provider(chosen_model)
    key = get_groq_api_key() if provider == "groq" else get_api_key()
    if not key:
        raise HTTPException(status_code=400, detail=f"{provider.upper()} API key is not configured. Connect it in Settings first.")
    try:
        agent = MarketingAgent(api_key=key, model=chosen_model, provider=provider)
        trace = agent.run_case(case_id, save_trace=True)
        return {"ok": True, "trace": trace}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/media/{media_rel_path:path}")
def serve_media(media_rel_path: str) -> FileResponse:
    mpath = resolve_media_path(media_rel_path)
    if not mpath or not mpath.exists():
        raise HTTPException(status_code=404, detail="Media file not found")
    # Ensure resolved path stays inside dataset/
    if DATASET_DIR.resolve() not in mpath.resolve().parents:
        raise HTTPException(status_code=403, detail="Forbidden")
    mime, _ = mimetypes.guess_type(str(mpath))
    return FileResponse(str(mpath), media_type=mime or "application/octet-stream")


@app.get("/api/video-frames/{media_rel_path:path}")
def get_video_frames_preview(media_rel_path: str) -> Dict[str, Any]:
    import base64
    mpath = resolve_media_path(media_rel_path)
    if not mpath or not mpath.exists() or mpath.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Video file not found")
    frames = extract_video_frames(mpath, max_frames=6, max_dim=480)
    return {
        "frames": [
            {"timestamp": ts, "data_url": f"data:image/jpeg;base64,{base64.b64encode(b).decode('ascii')}"}
            for ts, b in frames
        ]
    }


@app.post("/api/batch/run")
def start_batch_run(payload: BatchRunRequest) -> Dict[str, Any]:
    chosen_model = (payload.model or get_selected_model() or DEFAULT_MODEL).strip()
    provider = get_selected_provider(chosen_model)
    key = get_groq_api_key() if provider == "groq" else get_api_key()
    if not key:
        raise HTTPException(status_code=400, detail=f"{provider.upper()} API key is not configured.")
    with _BATCH_LOCK:
        if _BATCH_STATE["running"]:
            raise HTTPException(status_code=409, detail="A batch run is already in progress.")
    reqs = load_requests("sample" if payload.dataset_kind == "sample" else "scored")
    if payload.case_limit and payload.case_limit > 0:
        reqs = reqs[: payload.case_limit]

    with _BATCH_LOCK:
        _BATCH_STATE.update({
            "running": True,
            "stop_requested": False,
            "dataset_kind": payload.dataset_kind,
            "model": chosen_model,
            "total": len(reqs),
            "completed": 0,
            "reused": 0,
            "errors": [],
            "started_at": time.time(),
            "finished_at": None,
            "last_case": None,
            "logs": [f"Started {payload.dataset_kind} batch ({len(reqs)} cases) with {chosen_model}"],
        })

    def _bg_worker() -> None:
        results_by_id: Dict[str, Dict[str, Any]] = {}
        pending: List[Dict[str, Any]] = []
        for r in reqs:
            cid = r["case_id"]
            tpath = TRACES_DIR / f"{cid}.json"
            if payload.resume and tpath.exists():
                try:
                    tr = json.loads(tpath.read_text(encoding="utf-8"))
                    if tr.get("plan") and tr.get("verification", {}).get("valid"):
                        results_by_id[cid] = tr["plan"]
                        with _BATCH_LOCK:
                            _BATCH_STATE["reused"] += 1
                            _BATCH_STATE["completed"] += 1
                        continue
                except Exception:
                    pass
            pending.append(r)

        def _process_one(r: Dict[str, Any]) -> None:
            with _BATCH_LOCK:
                if _BATCH_STATE["stop_requested"]:
                    return
            cid = r["case_id"]
            try:
                agent = MarketingAgent(api_key=key, model=chosen_model)
                tr = agent.run_case(cid, save_trace=True)
                with _BATCH_LOCK:
                    results_by_id[cid] = tr["plan"]
                    _BATCH_STATE["completed"] += 1
                    _BATCH_STATE["last_case"] = cid
                    _BATCH_STATE["logs"].append(
                        f"[{_BATCH_STATE['completed']}/{_BATCH_STATE['total']}] {cid} "
                        f"({'PASS' if tr['verification']['valid'] else 'REPAIR_WARN'}) "
                        f"{tr['usage']['total_tokens']} tok"
                    )
                    if len(_BATCH_STATE["logs"]) > 150:
                        _BATCH_STATE["logs"] = _BATCH_STATE["logs"][-150:]
            except Exception as exc:
                with _BATCH_LOCK:
                    _BATCH_STATE["completed"] += 1
                    _BATCH_STATE["errors"].append(f"{cid}: {exc}")
                    _BATCH_STATE["logs"].append(f"[ERROR] {cid}: {exc}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(payload.workers, 8))) as ex:
            list(ex.map(_process_one, pending))

        ordered = [results_by_id[r["case_id"]] for r in reqs if r["case_id"] in results_by_id]
        if ordered and payload.dataset_kind == "scored":
            write_plans_to_csv(ordered, OUTPUT_CSV_PATH)
            evaluate_csv_and_traces(csv_path=OUTPUT_CSV_PATH, traces_dir=TRACES_DIR, write_reports=True)
        elif ordered and payload.dataset_kind == "sample":
            sample_out = CODE_DIR / "sample_run_output.csv"
            write_plans_to_csv(ordered, sample_out)
            evaluate_csv_and_traces(csv_path=sample_out, traces_dir=TRACES_DIR, write_reports=True)

        with _BATCH_LOCK:
            _BATCH_STATE["running"] = False
            _BATCH_STATE["finished_at"] = time.time()
            _BATCH_STATE["logs"].append(f"Batch finished. Wrote {len(ordered)} plans.")

    threading.Thread(target=_bg_worker, daemon=True).start()
    return {"ok": True, "state": _BATCH_STATE}


@app.post("/api/batch/stop")
def stop_batch_run() -> Dict[str, Any]:
    with _BATCH_LOCK:
        _BATCH_STATE["stop_requested"] = True
        _BATCH_STATE["logs"].append("Stop requested — finishing active workers...")
    return {"ok": True}


@app.get("/api/batch/status")
def get_batch_status() -> Dict[str, Any]:
    with _BATCH_LOCK:
        return dict(_BATCH_STATE)


@app.post("/api/evaluation/run")
def run_evaluation(target: str = "output") -> Dict[str, Any]:
    if target == "sample":
        rep = evaluate_csv_and_traces(csv_path=SAMPLE_OUTPUT_CSV_PATH, traces_dir=TRACES_DIR, write_reports=False)
    else:
        if not OUTPUT_CSV_PATH.exists():
            raise HTTPException(status_code=404, detail="output.csv does not exist yet. Run the agent first.")
        rep = evaluate_csv_and_traces(csv_path=OUTPUT_CSV_PATH, traces_dir=TRACES_DIR, write_reports=True)
    return rep


@app.get("/api/usage")
def get_usage_summary() -> Dict[str, Any]:
    trace_files = sorted(TRACES_DIR.glob("*.json")) if TRACES_DIR.exists() else []
    by_model: Dict[str, Dict[str, Any]] = {}
    cases_usage: List[Dict[str, Any]] = []
    tot_calls = tot_in = tot_out = tot_tok = tot_cache = 0
    tot_cost = 0.0
    for tf in trace_files:
        try:
            t = json.loads(tf.read_text(encoding="utf-8"))
            u = t.get("usage") or {}
            tot_calls += int(u.get("model_calls", 0))
            tot_in += int(u.get("input_tokens", 0))
            tot_out += int(u.get("output_tokens", 0))
            tot_tok += int(u.get("total_tokens", 0))
            tot_cache += int(u.get("cache_hits", 0))
            tot_cost += float(u.get("estimated_cost_usd", 0.0))
            cases_usage.append({
                "case_id": t.get("case_id"),
                "model": t.get("model"),
                "model_calls": u.get("model_calls", 0),
                "input_tokens": u.get("input_tokens", 0),
                "output_tokens": u.get("output_tokens", 0),
                "total_tokens": u.get("total_tokens", 0),
                "estimated_cost_usd": u.get("estimated_cost_usd", 0.0),
                "cache_hits": u.get("cache_hits", 0),
                "elapsed_sec": t.get("elapsed_sec", 0),
            })
            for m, mb in (u.get("by_model") or {}).items():
                agg = by_model.setdefault(
                    m, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0}
                )
                agg["calls"] += int(mb.get("calls", 0))
                agg["input_tokens"] += int(mb.get("input_tokens", 0))
                agg["output_tokens"] += int(mb.get("output_tokens", 0))
                agg["total_tokens"] += int(mb.get("total_tokens", 0))
                agg["estimated_cost_usd"] = round(agg["estimated_cost_usd"] + float(mb.get("estimated_cost_usd", 0.0)), 6)
        except Exception:
            pass
    return {
        "traced_cases": len(cases_usage),
        "total_calls": tot_calls,
        "input_tokens": tot_in,
        "output_tokens": tot_out,
        "total_tokens": tot_tok,
        "cache_hits": tot_cache,
        "estimated_cost_usd": round(tot_cost, 6),
        "by_model": by_model,
        "cases": cases_usage,
    }


@app.get("/api/download/output.csv")
def download_output_csv() -> FileResponse:
    if not OUTPUT_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="output.csv has not been generated yet.")
    return FileResponse(str(OUTPUT_CSV_PATH), media_type="text/csv", filename="output.csv")


@app.get("/healthz")
def healthz() -> Dict[str, bool]:
    return {"ok": True}


@app.get("/api/reports/{name}")
def get_markdown_report(name: str) -> Dict[str, Any]:
    if name not in ("evaluation.md", "usage_report.md"):
        raise HTTPException(status_code=404, detail="Unknown report")
    p = EVAL_DIR / name
    if not p.exists():
        return {"exists": False, "content": ""}
    return {"exists": True, "content": p.read_text(encoding="utf-8")}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    print(f"Starting AI Marketing Strategist Dashboard at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
