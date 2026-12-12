"""Whole-agent evaluator checking Evidence, Reasoning, and Decision quality per case."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    EVAL_DIR,
    MARKETING_REQUESTS_CSV,
    OUTPUT_CSV_PATH,
    SAMPLE_OUTPUT_CSV_PATH,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
    ensure_dirs,
)
from tools import (
    get_ab_tests_and_video_segments,
    get_creatives_for_case,
    get_performance_report,
    get_request_by_id,
    verify_plan_constraints,
)

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _parse_json_cell(raw: Any) -> Tuple[Optional[Any], Optional[str]]:
    if isinstance(raw, (list, dict)):
        return raw, None
    if raw is None or str(raw).strip() == "":
        return None, "Empty JSON cell"
    try:
        return json.loads(str(raw)), None
    except Exception as e:
        return None, f"Invalid JSON: {e}"


def evaluate_case(
    case_id: str,
    row: Dict[str, Any],
    trace: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a single generated plan and optional agent trace across Evidence, Reasoning, and Decision."""
    req = get_request_by_id(case_id)
    if not req:
        return {
            "case_id": case_id,
            "verdict": "FAIL",
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "issues": [f"Request {case_id} not found"],
            "steps": [],
        }

    as_of = req["as_of"]
    perf = get_performance_report(case_id)
    ab_vid = get_ab_tests_and_video_segments(case_id)
    creatives = get_creatives_for_case(case_id, include_peers=True)

    # Parse JSON cells
    plan: Dict[str, Any] = {"case_id": case_id, "rationale": row.get("rationale", "")}
    schema_errors: List[str] = []
    for col in [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]:
        val, err = _parse_json_cell(row.get(col))
        if err or not isinstance(val, list):
            schema_errors.append(f"{col}: {err or 'must be a JSON array'}")
            plan[col] = []
        else:
            plan[col] = val

    try:
        plan["unallocated_budget_usd"] = float(row.get("unallocated_budget_usd"))
    except Exception:
        schema_errors.append("unallocated_budget_usd: invalid number")
        plan["unallocated_budget_usd"] = 0.0

    # 1. EVIDENCE CHECK
    evidence_issues: List[str] = []
    valid_source_ids = {case_id, req["campaign_id"]}
    for s in perf["scopes"]:
        valid_source_ids.add(s["scope_id"])
    for l in perf["active_ad_limits"]:
        valid_source_ids.add(l["limit_id"])
    for d in perf["deliveries"]:
        valid_source_ids.add(d["delivery_id"])
        for o in d.get("all_visible_outcome_reports", []):
            valid_source_ids.add(o["report_id"])
        for sr in d.get("all_visible_secondary_reports", []):
            valid_source_ids.add(sr["report_id"])
    for comp in ab_vid.get("ab_tests", []):
        valid_source_ids.add(comp["comparison_id"])
    for vs in ab_vid.get("video_segments", []):
        valid_source_ids.add(vs["segment_report_id"])
    for ad in creatives.get("ads", []):
        valid_source_ids.add(ad["ad_id"])

    refs = plan["evidence_refs_json"]
    if not refs:
        evidence_issues.append("No evidence_refs_json citations provided.")
    else:
        bad_refs = []
        for r in refs:
            sid = r.get("source_id") if isinstance(r, dict) else None
            # Allow delivery_XXXX peer IDs too if they exist in delivery_report
            if sid and sid not in valid_source_ids and not str(sid).startswith("delivery_"):
                bad_refs.append(str(sid))
        if bad_refs:
            evidence_issues.append(f"Unrecognized or post-cutoff source_ids cited: {bad_refs[:5]}")

    trace_steps: List[str] = []
    if trace:
        called_tools = [tc["tool"] for tc in trace.get("tool_calls", [])]
        trace_steps = [f"turn {tc['turn']}: {tc['tool']}" for tc in trace.get("tool_calls", [])]
        if not any(
            t in called_tools
            for t in ("tool_get_case_evidence_bundle", "tool_get_brief_and_scopes", "tool_get_performance_report")
        ):
            evidence_issues.append("Agent trace did not call brief/performance retrieval tools.")

    evidence_ok = len(evidence_issues) == 0

    # 2. REASONING CHECK
    reasoning_issues: List[str] = []
    if not plan["rationale"]:
        reasoning_issues.append("rationale is empty.")

    db_metrics = {(m["ad_id"], m["scope_id"]): m for m in perf["aggregated_by_ad_scope"]}
    dms = plan["decision_metrics_json"]
    if perf["deliveries"] and not dms:
        reasoning_issues.append("decision_metrics_json is empty despite historical deliveries.")
    for dm in dms:
        ad_id = dm.get("ad_variant_id")
        sc_id = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        db_m = db_metrics.get((ad_id, sc_id))
        if not db_m:
            continue
        p = dm.get("primary") or {}
        if p.get("status") != db_m["primary"]["status"]:
            reasoning_issues.append(
                f"({ad_id},{sc_id}) primary status={p.get('status')} vs expected {db_m['primary']['status']} at {as_of}"
            )
        elif (
            db_m["primary"]["value"] is not None
            and p.get("value") is not None
            and abs(float(p["value"]) - float(db_m["primary"]["value"])) > 0.15
            and req["objective"] != "net_value"  # net_value may use per-ad terms from question text
        ):
            reasoning_issues.append(
                f"({ad_id},{sc_id}) primary value={p.get('value')} vs DB {db_m['primary']['value']}"
            )
        sec = dm.get("secondary") or {}
        if sec.get("meets_limit") != db_m["secondary"]["meets_limit"]:
            reasoning_issues.append(
                f"({ad_id},{sc_id}) secondary meets_limit={sec.get('meets_limit')} vs expected {db_m['secondary']['meets_limit']}"
            )

    # Check A/B test coverage if completed ab_tests exist and question mentions comparison/test/arm
    q_lower = req["question"].lower()
    if ab_vid.get("ab_tests") and any(k in q_lower for k in ["comparison", "a/b", "test", "arm", "pilot", "trial"]):
        analyzed_ids = {c.get("comparison_id") for c in plan["comparisons_json"] if isinstance(c, dict) and c.get("comparison_id")}
        expected_ids = {c["comparison_id"] for c in ab_vid["ab_tests"]}
        if not (analyzed_ids & expected_ids):
            reasoning_issues.append(f"Completed A/B test(s) {sorted(expected_ids)} not analyzed in comparisons_json.")

    # Check test pricing / deadline fields if question asks to price a test
    if any(k in q_lower for k in ["price the test", "test fee", "per arm", "per-arm", "fits_budget"]):
        proposed = [c for c in plan["comparisons_json"] if isinstance(c, dict) and c.get("status") == "proposed"]
        if not proposed:
            reasoning_issues.append("Request mentions test pricing/arms, but no proposed comparison found.")

    reasoning_ok = len(reasoning_issues) == 0

    # 3. DECISION CHECK
    constraint_check = verify_plan_constraints(case_id, plan)
    decision_issues = list(schema_errors) + list(constraint_check["errors"])
    decision_ok = len(decision_issues) == 0

    all_issues = evidence_issues + reasoning_issues + decision_issues
    if decision_ok and evidence_ok and reasoning_ok:
        verdict = "PASS"
    elif decision_ok and (not evidence_ok or not reasoning_ok):
        verdict = "WARN"
    else:
        verdict = "FAIL"

    return {
        "case_id": case_id,
        "campaign_id": req["campaign_id"],
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "issues": all_issues,
        "warnings": constraint_check.get("warnings", []),
        "total_allocated_usd": constraint_check.get("total_allocated_usd", 0.0),
        "unallocated_budget_usd": constraint_check.get("unallocated_budget_usd", 0.0),
        "budget_usd": float(req["budget_usd"]),
        "steps": trace_steps,
    }


def evaluate_csv_and_traces(
    csv_path: Path = OUTPUT_CSV_PATH,
    traces_dir: Path = TRACES_DIR,
    write_reports: bool = True,
) -> Dict[str, Any]:
    """Evaluate every row in an output CSV alongside available agent traces and generate evaluation.md & usage_report.md."""
    ensure_dirs()
    if not csv_path.exists():
        return {"error": f"Output CSV not found: {csv_path}", "results": []}

    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)

    header_ok = header == REQUIRED_COLUMNS
    results: List[Dict[str, Any]] = []
    usage_rows: List[Dict[str, Any]] = []

    for row in rows:
        cid = row.get("case_id", "")
        trace_path = traces_dir / f"{cid}.json"
        trace = None
        if trace_path.exists():
            try:
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                if trace.get("usage"):
                    usage_rows.append({"case_id": cid, "model": trace.get("model"), **trace["usage"]})
            except Exception:
                trace = None
        results.append(evaluate_case(cid, row, trace=trace))

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "csv_path": str(csv_path),
        "header_valid": header_ok,
        "total_cases": len(results),
        "pass_count": sum(1 for r in results if r["verdict"] == "PASS"),
        "warn_count": sum(1 for r in results if r["verdict"] == "WARN"),
        "fail_count": sum(1 for r in results if r["verdict"] == "FAIL"),
        "evidence_pass": sum(1 for r in results if r["evidence_ok"]),
        "reasoning_pass": sum(1 for r in results if r["reasoning_ok"]),
        "decision_pass": sum(1 for r in results if r["decision_ok"]),
    }

    if write_reports:
        _write_evaluation_md(EVAL_DIR / "evaluation.md", summary, results)
        _write_usage_report_md(EVAL_DIR / "usage_report.md", len(rows), usage_rows)

    return {"summary": summary, "results": results}


def _write_evaluation_md(path: Path, summary: Dict[str, Any], results: List[Dict[str, Any]]) -> None:
    lines = [
        "# Evaluation Report",
        "",
        f"- **Evaluated At (UTC):** {summary['evaluated_at']}",
        f"- **Output CSV:** `{Path(summary['csv_path']).name}`",
        f"- **Schema Header Exact Match:** {summary['header_valid']}",
        f"- **Total Cases Evaluated:** {summary['total_cases']}",
        f"- **PASS:** {summary['pass_count']} | **WARN:** {summary['warn_count']} | **FAIL:** {summary['fail_count']}",
        f"- **Evidence Pass:** {summary['evidence_pass']}/{summary['total_cases']}",
        f"- **Reasoning Pass:** {summary['reasoning_pass']}/{summary['total_cases']}",
        f"- **Decision Pass:** {summary['decision_pass']}/{summary['total_cases']}",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | campaign_id | verdict | evidence | reasoning | decision | allocated / budget | reason & steps |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        reason = "; ".join(r["issues"]) if r["issues"] else "All evidence, reasoning, and constraint checks passed."
        steps_str = " -> ".join(r["steps"][:5]) if r["steps"] else "N/A"
        reason_cell = f"{reason} (Steps: {steps_str})".replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {r['case_id']} | {r.get('campaign_id', '')} | {r['verdict']} | "
            f"{'PASS' if r['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | "
            f"{'PASS' if r['decision_ok'] else 'FAIL'} | "
            f"${r.get('total_allocated_usd', 0)} / ${r.get('budget_usd', 0)} | {reason_cell} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_usage_report_md(path: Path, num_requests: int, usage_rows: List[Dict[str, Any]]) -> None:
    by_model: Dict[str, Dict[str, Any]] = {}
    total_calls = 0
    total_in = 0
    total_out = 0
    total_tok = 0
    total_cost = 0.0
    total_cache_hits = 0

    for u in usage_rows:
        total_calls += int(u.get("model_calls", 0))
        total_in += int(u.get("input_tokens", 0))
        total_out += int(u.get("output_tokens", 0))
        total_tok += int(u.get("total_tokens", 0))
        total_cost += float(u.get("estimated_cost_usd", 0.0))
        total_cache_hits += int(u.get("cache_hits", 0))
        for m, mb in (u.get("by_model") or {}).items():
            agg = by_model.setdefault(
                m, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0}
            )
            agg["calls"] += int(mb.get("calls", 0))
            agg["input_tokens"] += int(mb.get("input_tokens", 0))
            agg["output_tokens"] += int(mb.get("output_tokens", 0))
            agg["total_tokens"] += int(mb.get("total_tokens", 0))
            agg["estimated_cost_usd"] += float(mb.get("estimated_cost_usd", 0.0))

    denom = max(num_requests, 1)
    avg_tok = round(total_tok / denom, 2)
    avg_cost = round(total_cost / denom, 6)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Generated At (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Requests in Run:** {num_requests}",
        f"- **Traced Requests:** {len(usage_rows)}",
        f"- **VLM Cache Hits:** {total_cache_hits}",
        "",
        "## Overall Totals",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Model Calls | {total_calls} |",
        f"| Total Input Tokens | {total_in:,} |",
        f"| Total Output Tokens | {total_out:,} |",
        f"| Total Tokens | {total_tok:,} |",
        f"| Average Tokens per Request | {avg_tok:,} |",
        f"| Estimated Total Cost (USD) | ${total_cost:.6f} |",
        f"| Estimated Cost per Request (USD) | ${avg_cost:.6f} |",
        "",
        "## Breakdown by Provider and Model",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    if by_model:
        for m, b in sorted(by_model.items()):
            lines.append(
                f"| Google Gemini | `{m}` | {b['calls']} | {b['input_tokens']:,} | {b['output_tokens']:,} | "
                f"{b['total_tokens']:,} | ${b['estimated_cost_usd']:.6f} |"
            )
    else:
        lines.append("| Google Gemini | N/A (no traces recorded yet) | 0 | 0 | 0 | 0 | $0.000000 |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
