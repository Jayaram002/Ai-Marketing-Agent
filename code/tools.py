"""Evidence retrieval, SQLite query, creative lookup, and verification tools for the AI Marketing Agent."""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    BRIEFS_DIR,
    DATASET_DIR,
    MARKETING_REQUESTS_CSV,
    SAMPLE_OUTPUT_CSV_PATH,
    SAMPLE_REQUESTS_CSV,
)
from media_utils import get_video_metadata, resolve_media_path


def _id_num(val: str) -> int:
    m = re.search(r"(\d+)$", val or "")
    return int(m.group(1)) if m else 0


def _connect_ro(db_name: str) -> sqlite3.Connection:
    path = DATASET_DIR / db_name
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def load_requests(dataset_kind: str = "scored") -> List[Dict[str, Any]]:
    """Load marketing requests from scored or sample CSV."""
    path = SAMPLE_REQUESTS_CSV if dataset_kind == "sample" else MARKETING_REQUESTS_CSV
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_request_by_id(case_id: str) -> Optional[Dict[str, Any]]:
    """Find a marketing request in scored or sample CSV by case_id."""
    for kind, path in [("scored", MARKETING_REQUESTS_CSV), ("sample", SAMPLE_REQUESTS_CSV)]:
        if not path.exists():
            continue
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["case_id"] == case_id:
                    row["_dataset_kind"] = kind
                    return row
    return None


def load_sample_outputs() -> Dict[str, Dict[str, Any]]:
    """Load worked sample outputs keyed by case_id."""
    if not SAMPLE_OUTPUT_CSV_PATH.exists():
        return {}
    with open(SAMPLE_OUTPUT_CSV_PATH, encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def get_campaign_brief(campaign_id: str) -> Dict[str, Any]:
    """Retrieve the campaign brief markdown matching campaign_id."""
    if not BRIEFS_DIR.exists():
        return {"campaign_id": campaign_id, "error": "campaign_briefs directory not found"}
    pattern = re.compile(rf"`{re.escape(campaign_id)}`")
    for md_path in sorted(BRIEFS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        if pattern.search(text):
            return {
                "campaign_id": campaign_id,
                "brief_file": md_path.name,
                "content": text,
            }
    return {"campaign_id": campaign_id, "error": f"No brief found for {campaign_id}"}


def get_scopes_and_limits(case_id: str, as_of: str) -> Dict[str, Any]:
    """Retrieve all scopes for case_id and effective ad limits up to as_of."""
    with _connect_ro("case_scopes.sqlite") as conn:
        scopes = _rows_to_dicts(
            conn.execute("SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
        )
    scopes.sort(key=lambda s: _id_num(s["scope_id"]))
    scope_ids = [s["scope_id"] for s in scopes]

    active_limits: Dict[Tuple[str, str], Dict[str, Any]] = {}
    all_limit_rows: List[Dict[str, Any]] = []
    if scope_ids:
        ph = ",".join("?" * len(scope_ids))
        with _connect_ro("ad_limits.sqlite") as conn:
            rows = _rows_to_dicts(
                conn.execute(f"SELECT * FROM ad_limits WHERE scope_id IN ({ph})", scope_ids).fetchall()
            )
        for row in rows:
            eff = row.get("effective_on") or ""
            rep = row.get("reported_on") or ""
            is_visible = (eff <= as_of) and (rep <= as_of)
            row["visible_at_cutoff"] = is_visible
            all_limit_rows.append(row)
            if is_visible:
                key = (row["scope_id"], row["ad_id"])
                prev = active_limits.get(key)
                if prev is None or (eff, rep, _id_num(row["limit_id"])) > (
                    prev.get("effective_on") or "",
                    prev.get("reported_on") or "",
                    _id_num(prev["limit_id"]),
                ):
                    active_limits[key] = row

    return {
        "case_id": case_id,
        "as_of": as_of,
        "scopes": scopes,
        "active_ad_limits": list(active_limits.values()),
        "all_ad_limit_history": sorted(all_limit_rows, key=lambda r: _id_num(r["limit_id"])),
    }


def _evaluate_secondary(
    value: Optional[float], operator: str, limit_pct: Optional[float]
) -> Optional[bool]:
    if value is None or limit_pct is None:
        return None
    if operator == "<=":
        return value <= limit_pct + 1e-9
    if operator == ">=":
        return value >= limit_pct - 1e-9
    if operator == "<":
        return value < limit_pct
    if operator == ">":
        return value > limit_pct
    return None


def _compute_delivery_metrics(
    delivery: Dict[str, Any],
    as_of: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: Optional[float],
    objective: str,
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
    out_rows: List[Dict[str, Any]],
    sec_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute metrics for a single delivery using only reports visible at as_of."""
    visible_outs = [r for r in out_rows if (r.get("reported_on") or "") <= as_of]
    latest_by_event: Dict[str, Dict[str, Any]] = {}
    for r in visible_outs:
        ev = r["event"]
        prev = latest_by_event.get(ev)
        if prev is None or ((r.get("reported_on") or ""), _id_num(r["report_id"])) > (
            (prev.get("reported_on") or ""),
            _id_num(prev["report_id"]),
        ):
            latest_by_event[ev] = r

    # Future reports for context on pending state (do not leak future numbers as confirmed!)
    future_outs = [r for r in out_rows if (r.get("reported_on") or "") > as_of and r["event"] == success_event]

    outcome_rep = latest_by_event.get(success_event)
    funnel_events = {
        ev: {
            "report_id": rep["report_id"],
            "count": rep["count"],
            "reported_on": rep["reported_on"],
            "settles_on": rep["settles_on"],
            "measurement_definition": rep.get("measurement_definition"),
        }
        for ev, rep in latest_by_event.items()
        if rep.get("stage") == "funnel"
    }

    qualifying_outcomes: Optional[int] = None
    primary_status = "unavailable"
    outcome_expected_on: Optional[str] = None
    outcome_report_id: Optional[str] = None
    outcome_definition: Optional[str] = None

    if outcome_rep:
        outcome_report_id = outcome_rep["report_id"]
        outcome_definition = outcome_rep.get("measurement_definition")
        if outcome_rep["count"] is not None:
            qualifying_outcomes = int(outcome_rep["count"])
            primary_status = "confirmed"
        else:
            primary_status = "pending"
            outcome_expected_on = outcome_rep.get("settles_on")
    elif future_outs:
        earliest = min(future_outs, key=lambda r: r.get("reported_on") or "9999-99-99")
        primary_status = "pending"
        outcome_expected_on = earliest.get("reported_on")

    spend = float(delivery["spend_usd"] or 0.0)
    primary_val: Optional[float] = None
    primary_unit = "USD"
    if primary_status == "confirmed" and qualifying_outcomes is not None:
        if objective == "cost_per_outcome":
            primary_unit = "USD"
            if qualifying_outcomes > 0:
                primary_val = round(spend / qualifying_outcomes, 2)
            else:
                primary_status = "unavailable"
        elif objective == "max_confirmed_outcomes":
            primary_unit = "count"
            primary_val = qualifying_outcomes
        elif objective == "net_value":
            primary_unit = "USD"
            if outcome_value_usd is not None:
                inc = float(incentive_cost_usd or 0.0)
                primary_val = round(qualifying_outcomes * (outcome_value_usd - inc) - spend, 2)
            else:
                # Per-ad value may be in the request question text
                primary_val = None

    # Secondary metric
    visible_secs = [r for r in sec_rows if (r.get("reported_on") or "") <= as_of]
    latest_by_metric: Dict[str, Dict[str, Any]] = {}
    for r in visible_secs:
        m = r["metric"]
        prev = latest_by_metric.get(m)
        if prev is None or ((r.get("reported_on") or ""), _id_num(r["report_id"])) > (
            (prev.get("reported_on") or ""),
            _id_num(prev["report_id"]),
        ):
            latest_by_metric[m] = r

    sec_rep = latest_by_metric.get(secondary_metric)
    future_secs = [r for r in sec_rows if (r.get("reported_on") or "") > as_of and r["metric"] == secondary_metric]

    sec_val: Optional[float] = None
    sec_status = "unavailable"
    sec_num: Optional[int] = None
    sec_den: Optional[int] = None
    sec_window: Optional[int] = None
    sec_expected_on: Optional[str] = None
    sec_report_id: Optional[str] = None

    if sec_rep:
        sec_report_id = sec_rep["report_id"]
        sec_window = sec_rep.get("window_days")
        sec_den = int(sec_rep["denominator"]) if sec_rep.get("denominator") is not None else None
        if sec_rep.get("numerator") is not None and sec_den and sec_den > 0:
            sec_num = int(sec_rep["numerator"])
            sec_val = round((sec_num / sec_den) * 100.0, 2)
            sec_status = "confirmed"
        elif sec_rep.get("numerator") is None:
            sec_status = "pending"
            sec_expected_on = sec_rep.get("settles_on")
        else:
            sec_status = "unavailable"
    elif future_secs:
        earliest = min(future_secs, key=lambda r: r.get("reported_on") or "9999-99-99")
        sec_status = "pending"
        sec_expected_on = earliest.get("reported_on")

    meets_limit = _evaluate_secondary(sec_val, secondary_operator, secondary_limit_pct)

    return {
        "delivery_id": delivery["delivery_id"],
        "scope_id": delivery["scope_id"],
        "ad_id": delivery["ad_id"],
        "delivery_date": delivery["delivery_date"],
        "impressions": delivery["impressions"],
        "clicks": delivery["clicks"],
        "interactions": delivery["interactions"],
        "video_starts": delivery["video_starts"],
        "spend_usd": spend,
        "qualifying_outcomes": qualifying_outcomes,
        "outcome_report_id": outcome_report_id,
        "outcome_definition": outcome_definition,
        "outcome_expected_on": outcome_expected_on,
        "primary": {
            "name": objective,
            "value": primary_val,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": {
            "name": secondary_metric,
            "value": sec_val,
            "numerator": sec_num,
            "denominator": sec_den,
            "window_days": sec_window,
            "unit": "percent",
            "status": sec_status,
            "expected_on": sec_expected_on,
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": meets_limit,
            "report_id": sec_report_id,
        },
        "funnel_events": funnel_events,
        "all_visible_outcome_reports": visible_outs,
        "all_visible_secondary_reports": visible_secs,
    }


def get_performance_report(case_id: str) -> Dict[str, Any]:
    """Retrieve complete scope, delivery, outcome, and secondary performance metrics for a case at as_of."""
    req = get_request_by_id(case_id)
    if not req:
        return {"error": f"Request not found for {case_id}"}

    as_of = req["as_of"]
    objective = req["objective"]
    success_event = req["success_event"]
    outcome_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    inc_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else None
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"]) if req.get("secondary_limit_pct") else None

    scopes_info = get_scopes_and_limits(case_id, as_of)
    scopes = scopes_info["scopes"]
    scope_map = {s["scope_id"]: s for s in scopes}
    scope_ids = list(scope_map.keys())

    if not scope_ids:
        return {
            "case_id": case_id,
            "as_of": as_of,
            "scopes": [],
            "ad_limits": [],
            "deliveries": [],
            "aggregated_by_ad_scope": [],
        }

    ph = ",".join("?" * len(scope_ids))
    with _connect_ro("delivery_report.sqlite") as conn:
        deliveries = _rows_to_dicts(
            conn.execute(f"SELECT * FROM delivery_report WHERE scope_id IN ({ph})", scope_ids).fetchall()
        )
    deliveries.sort(key=lambda d: _id_num(d["delivery_id"]))
    del_ids = [d["delivery_id"] for d in deliveries]

    out_by_del: Dict[str, List[Dict[str, Any]]] = {}
    sec_by_del: Dict[str, List[Dict[str, Any]]] = {}
    if del_ids:
        ph_d = ",".join("?" * len(del_ids))
        with _connect_ro("outcome_reports.sqlite") as conn:
            for r in _rows_to_dicts(
                conn.execute(f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph_d})", del_ids).fetchall()
            ):
                out_by_del.setdefault(r["delivery_id"], []).append(r)
        with _connect_ro("secondary_reports.sqlite") as conn:
            for r in _rows_to_dicts(
                conn.execute(f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph_d})", del_ids).fetchall()
            ):
                sec_by_del.setdefault(r["delivery_id"], []).append(r)

    delivery_metrics: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in deliveries:
        dm = _compute_delivery_metrics(
            delivery=d,
            as_of=as_of,
            success_event=success_event,
            secondary_metric=sec_metric,
            secondary_operator=sec_op,
            secondary_limit_pct=sec_limit,
            objective=objective,
            outcome_value_usd=outcome_val,
            incentive_cost_usd=inc_cost,
            out_rows=out_by_del.get(d["delivery_id"], []),
            sec_rows=sec_by_del.get(d["delivery_id"], []),
        )
        sc = scope_map.get(d["scope_id"], {})
        dm["scope_region"] = sc.get("region")
        dm["scope_eligible"] = sc.get("eligible")
        dm["scope_max_spend_usd"] = sc.get("max_spend_usd")
        delivery_metrics.append(dm)
        grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(dm)

    limit_map = {(l["scope_id"], l["ad_id"]): l for l in scopes_info["active_ad_limits"]}

    aggregated: List[Dict[str, Any]] = []
    for (ad_id, scope_id), items in grouped.items():
        sc = scope_map[scope_id]
        ad_lim = limit_map.get((scope_id, ad_id))
        if len(items) == 1:
            row = dict(items[0])
            row["delivery_ids"] = [row["delivery_id"]]
            row["ad_limit"] = ad_lim
            aggregated.append(row)
        else:
            # Pool deliveries for summary while preserving per_delivery breakdown for audit
            total_spend = round(sum(x["spend_usd"] for x in items), 2)
            all_confirmed_out = all(x["primary"]["status"] == "confirmed" for x in items)
            total_out = sum(x["qualifying_outcomes"] for x in items) if all_confirmed_out else None
            p_status = "confirmed" if all_confirmed_out else (
                "pending" if any(x["primary"]["status"] == "pending" for x in items) else "unavailable"
            )
            p_val = None
            p_unit = items[0]["primary"]["unit"]
            if p_status == "confirmed" and total_out is not None:
                if objective == "cost_per_outcome":
                    p_val = round(total_spend / total_out, 2) if total_out > 0 else None
                    if total_out == 0:
                        p_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    p_val = total_out
                elif objective == "net_value" and outcome_val is not None:
                    inc = float(incentive_cost_usd or 0.0)
                    p_val = round(total_out * (outcome_val - inc) - total_spend, 2)

            all_conf_sec = all(x["secondary"]["status"] == "confirmed" for x in items)
            s_num = sum(x["secondary"]["numerator"] for x in items) if all_conf_sec else None
            s_den = sum(x["secondary"]["denominator"] for x in items) if all_conf_sec else None
            s_val = round((s_num / s_den) * 100.0, 2) if (all_conf_sec and s_den and s_den > 0) else None
            s_status = "confirmed" if s_val is not None else (
                "pending" if any(x["secondary"]["status"] == "pending" for x in items) else "unavailable"
            )
            aggregated.append({
                "delivery_id": items[0]["delivery_id"],
                "delivery_ids": [x["delivery_id"] for x in items],
                "scope_id": scope_id,
                "ad_id": ad_id,
                "scope_region": sc.get("region"),
                "scope_eligible": sc.get("eligible"),
                "scope_max_spend_usd": sc.get("max_spend_usd"),
                "ad_limit": ad_lim,
                "spend_usd": total_spend,
                "qualifying_outcomes": total_out,
                "primary": {"name": objective, "value": p_val, "unit": p_unit, "status": p_status},
                "secondary": {
                    "name": sec_metric,
                    "value": s_val,
                    "numerator": s_num,
                    "denominator": s_den,
                    "unit": "percent",
                    "status": s_status,
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": _evaluate_secondary(s_val, sec_op, sec_limit),
                },
                "per_delivery_breakdown": items,
            })

    return {
        "case_id": case_id,
        "as_of": as_of,
        "budget_usd": float(req["budget_usd"]),
        "objective": objective,
        "outcome_value_usd": outcome_val,
        "incentive_cost_usd": inc_cost,
        "secondary_metric": sec_metric,
        "secondary_operator": sec_op,
        "secondary_limit_pct": sec_limit,
        "scopes": scopes,
        "active_ad_limits": scopes_info["active_ad_limits"],
        "deliveries": delivery_metrics,
        "aggregated_by_ad_scope": aggregated,
    }


def get_ab_tests_and_video_segments(case_id: str) -> Dict[str, Any]:
    """Retrieve completed A/B comparisons and video segment engagement metrics visible at as_of."""
    req = get_request_by_id(case_id)
    if not req:
        return {"error": f"Request not found for {case_id}"}
    as_of = req["as_of"]

    perf = get_performance_report(case_id)
    del_by_id = {d["delivery_id"]: d for d in perf["deliveries"]}
    del_ids = list(del_by_id.keys())
    if not del_ids:
        return {"case_id": case_id, "as_of": as_of, "ab_tests": [], "video_segments": []}

    ph = ",".join("?" * len(del_ids))
    with _connect_ro("ab_tests.sqlite") as conn:
        ab_rows = _rows_to_dicts(
            conn.execute(f"SELECT * FROM ab_tests WHERE delivery_id IN ({ph})", del_ids).fetchall()
        )
    visible_ab = [r for r in ab_rows if (r.get("reported_on") or "") <= as_of]

    # Group by comparison_id and also fetch all arms of those comparison_ids in case an arm had another delivery
    comp_ids = sorted({r["comparison_id"] for r in visible_ab}, key=_id_num)
    grouped_comps: List[Dict[str, Any]] = []
    if comp_ids:
        ph_c = ",".join("?" * len(comp_ids))
        with _connect_ro("ab_tests.sqlite") as conn:
            full_ab_rows = _rows_to_dicts(
                conn.execute(f"SELECT * FROM ab_tests WHERE comparison_id IN ({ph_c})", comp_ids).fetchall()
            )
        for cid in comp_ids:
            arms_rows = [r for r in full_ab_rows if r["comparison_id"] == cid and (r.get("reported_on") or "") <= as_of]
            arms_by_id: Dict[str, List[Dict[str, Any]]] = {}
            for r in arms_rows:
                did = r["delivery_id"]
                d_info = del_by_id.get(did)
                entry = dict(r)
                if d_info:
                    entry["delivery_metrics"] = {
                        "ad_id": d_info["ad_id"],
                        "scope_id": d_info["scope_id"],
                        "scope_region": d_info.get("scope_region"),
                        "delivery_date": d_info["delivery_date"],
                        "spend_usd": d_info["spend_usd"],
                        "impressions": d_info["impressions"],
                        "clicks": d_info["clicks"],
                        "qualifying_outcomes": d_info["qualifying_outcomes"],
                        "primary": d_info["primary"],
                        "secondary": d_info["secondary"],
                    }
                arms_by_id.setdefault(r["arm_id"], []).append(entry)
            grouped_comps.append({"comparison_id": cid, "arms": arms_by_id})

    with _connect_ro("video_segment_metrics.sqlite") as conn:
        vid_rows = _rows_to_dicts(
            conn.execute(f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph})", del_ids).fetchall()
        )
    visible_vid = []
    for r in sorted(vid_rows, key=lambda x: (_id_num(x["delivery_id"]), x["segment_start_ms"])):
        if (r.get("reported_on") or "") <= as_of:
            starts = r.get("playbacks_at_start") or 0
            clicks = r.get("cta_clicks") or 0
            r["cta_clicks_per_100_playbacks"] = round((clicks / starts) * 100.0, 2) if starts > 0 else None
            r["start_sec"] = round(r["segment_start_ms"] / 1000.0, 2)
            r["end_sec"] = round(r["segment_end_ms"] / 1000.0, 2)
            d_info = del_by_id.get(r["delivery_id"], {})
            r["ad_id"] = d_info.get("ad_id")
            r["scope_id"] = d_info.get("scope_id")
            visible_vid.append(r)

    return {
        "case_id": case_id,
        "as_of": as_of,
        "ab_tests": grouped_comps,
        "video_segments": visible_vid,
    }


def get_creatives_for_case(case_id: str, include_peers: bool = True) -> Dict[str, Any]:
    """Retrieve ad catalog entries (copy, CTA, media paths, campaign & peer ads) for a case."""
    req = get_request_by_id(case_id)
    if not req:
        return {"error": f"Request not found for {case_id}"}
    campaign_id = req["campaign_id"]

    with _connect_ro("ads.sqlite") as conn:
        if include_peers:
            ads = _rows_to_dicts(
                conn.execute("SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()
            )
        else:
            ads = _rows_to_dicts(
                conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign'", (campaign_id,)
                ).fetchall()
            )
    ads.sort(key=lambda a: _id_num(a["ad_id"]))

    for ad in ads:
        mpath = resolve_media_path(ad.get("media_path") or "")
        ad["media_exists"] = bool(mpath and mpath.exists())
        ad["media_type"] = (
            "video" if (ad.get("media_path") or "").lower().endswith(".mp4")
            else ("image" if (ad.get("media_path") or "").lower().endswith((".jpg", ".jpeg", ".png", ".webp")) else "none")
        )
        if ad["media_exists"] and ad["media_type"] == "video":
            ad["video_metadata"] = get_video_metadata(mpath)

    return {"case_id": case_id, "campaign_id": campaign_id, "ads": ads}


def lookup_delivery_or_peer(
    delivery_ids: Optional[List[str]] = None,
    campaign_id: Optional[str] = None,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Look up specific delivery IDs (including peer deliveries with case_id IS NULL) or peer deliveries for a campaign."""
    results: List[Dict[str, Any]] = []
    dels: List[Dict[str, Any]] = []

    with _connect_ro("delivery_report.sqlite") as conn:
        if delivery_ids:
            ph = ",".join("?" * len(delivery_ids))
            dels = _rows_to_dicts(
                conn.execute(f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph})", delivery_ids).fetchall()
            )
        elif campaign_id:
            with _connect_ro("ads.sqlite") as aconn:
                peer_ads = [
                    r["ad_id"]
                    for r in aconn.execute(
                        "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source != 'campaign'", (campaign_id,)
                    ).fetchall()
                ]
            if peer_ads:
                ph = ",".join("?" * len(peer_ads))
                dels = _rows_to_dicts(
                    conn.execute(f"SELECT * FROM delivery_report WHERE ad_id IN ({ph})", peer_ads).fetchall()
                )

    if not dels:
        return {"deliveries": []}

    s_ids = list({d["scope_id"] for d in dels})
    d_ids = [d["delivery_id"] for d in dels]
    ad_ids = list({d["ad_id"] for d in dels})

    ph_s = ",".join("?" * len(s_ids))
    ph_d = ",".join("?" * len(d_ids))
    ph_a = ",".join("?" * len(ad_ids))

    with _connect_ro("case_scopes.sqlite") as conn:
        scopes = {r["scope_id"]: dict(r) for r in conn.execute(f"SELECT * FROM case_scopes WHERE scope_id IN ({ph_s})", s_ids)}
    with _connect_ro("ads.sqlite") as conn:
        ads = {r["ad_id"]: dict(r) for r in conn.execute(f"SELECT * FROM ads WHERE ad_id IN ({ph_a})", ad_ids)}
    with _connect_ro("outcome_reports.sqlite") as conn:
        outs = _rows_to_dicts(conn.execute(f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph_d})", d_ids).fetchall())
    with _connect_ro("secondary_reports.sqlite") as conn:
        secs = _rows_to_dicts(conn.execute(f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph_d})", d_ids).fetchall())

    for d in dels:
        did = d["delivery_id"]
        d_outs = [o for o in outs if o["delivery_id"] == did and (not as_of or (o.get("reported_on") or "") <= as_of)]
        d_secs = [s for s in secs if s["delivery_id"] == did and (not as_of or (s.get("reported_on") or "") <= as_of)]
        results.append({
            "delivery": d,
            "scope": scopes.get(d["scope_id"]),
            "ad": ads.get(d["ad_id"]),
            "outcome_reports": d_outs,
            "secondary_reports": d_secs,
        })
    return {"deliveries": results}


def verify_plan_constraints(case_id: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically verify budget reconciliation, scope eligibility, scope caps, ad limits, and secondary limits."""
    req = get_request_by_id(case_id)
    if not req:
        return {"valid": False, "errors": [f"Unknown case_id {case_id}"]}

    budget = float(req["budget_usd"])
    as_of = req["as_of"]
    perf = get_performance_report(case_id)
    scope_map = {s["scope_id"]: s for s in perf["scopes"]}
    limit_map = {(l["scope_id"], l["ad_id"]): l for l in perf["active_ad_limits"]}
    metric_map = {(m["ad_id"], m["scope_id"]): m for m in perf["aggregated_by_ad_scope"]}

    errors: List[str] = []
    warnings: List[str] = []

    allocs = plan.get("allocations_json") or []
    unalloc = plan.get("unallocated_budget_usd")
    if unalloc is None:
        errors.append("unallocated_budget_usd is missing.")
        unalloc = 0.0
    else:
        unalloc = float(unalloc)

    total_alloc = 0.0
    scope_totals: Dict[str, float] = {}
    seen_pairs = set()

    for a in allocs:
        ad_id = a.get("ad_variant_id")
        sc_obj = a.get("scope") or {}
        sc_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        amt = float(a.get("allocation_usd") or 0.0)
        if amt <= 0:
            errors.append(f"Allocation for ({ad_id}, {sc_id}) must be > 0 (got {amt}).")
        if (ad_id, sc_id) in seen_pairs:
            errors.append(f"Duplicate allocation for ({ad_id}, {sc_id}).")
        seen_pairs.add((ad_id, sc_id))

        sc = scope_map.get(sc_id)
        if not sc:
            errors.append(f"Scope {sc_id} does not belong to {case_id}.")
            continue
        if sc.get("eligible") != 1:
            errors.append(f"Scope {sc_id} ({sc.get('region')}) is NOT eligible (eligible={sc.get('eligible')}).")
        sc_cap = sc.get("max_spend_usd")
        if sc_cap is not None and float(sc_cap) <= 0:
            errors.append(f"Scope {sc_id} ({sc.get('region')}) has max_spend_usd={sc_cap}.")

        ad_lim = limit_map.get((sc_id, ad_id))
        if ad_lim is not None and ad_lim.get("max_spend_usd") is not None:
            lim_cap = float(ad_lim["max_spend_usd"])
            if amt > lim_cap + 1e-6:
                errors.append(
                    f"Allocation ${amt} for ({ad_id}, {sc_id}) exceeds ad_limit max_spend_usd=${lim_cap} ({ad_lim.get('reason')})."
                )

        m = metric_map.get((ad_id, sc_id))
        if not m:
            warnings.append(f"No historical delivery found for ({ad_id}, {sc_id}) in {case_id}.")
        else:
            if m["primary"]["status"] != "confirmed":
                errors.append(f"Funded ({ad_id}, {sc_id}) has primary status={m['primary']['status']} at {as_of}.")
            if m["secondary"]["meets_limit"] is not True:
                errors.append(
                    f"Funded ({ad_id}, {sc_id}) fails or has unconfirmed secondary limit: "
                    f"value={m['secondary']['value']}, status={m['secondary']['status']}, meets_limit={m['secondary']['meets_limit']}."
                )

        total_alloc += amt
        scope_totals[sc_id] = scope_totals.get(sc_id, 0.0) + amt

    for sc_id, sc_sum in scope_totals.items():
        sc = scope_map.get(sc_id)
        if sc and sc.get("max_spend_usd") is not None:
            cap = float(sc["max_spend_usd"])
            if sc_sum > cap + 1e-6:
                errors.append(f"Total allocation ${sc_sum} in {sc_id} ({sc.get('region')}) exceeds scope cap ${cap}.")

    if abs((total_alloc + unalloc) - budget) > 1e-4:
        errors.append(
            f"Budget mismatch: allocations (${total_alloc}) + unallocated (${unalloc}) = ${total_alloc + unalloc} != budget (${budget})."
        )
    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd cannot be negative ({unalloc}).")

    # Verify decision_metrics_json values match DB metrics to prevent cross-ad swaps
    for dm in (plan.get("decision_metrics_json") or []):
        if not isinstance(dm, dict):
            continue
        ad_id = dm.get("ad_variant_id")
        sc_id = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        db_m = metric_map.get((ad_id, sc_id))
        if not db_m:
            continue
        p = dm.get("primary") or {}
        if p.get("status") != db_m["primary"]["status"]:
            errors.append(f"decision_metrics ({ad_id},{sc_id}) primary.status={p.get('status')} != DB {db_m['primary']['status']}.")
        elif (
            db_m["primary"]["value"] is not None
            and p.get("value") is not None
            and req["objective"] != "net_value"
            and abs(float(p["value"]) - float(db_m["primary"]["value"])) > 0.15
        ):
            errors.append(f"decision_metrics ({ad_id},{sc_id}) primary.value={p.get('value')} != DB {db_m['primary']['value']}.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_allocated_usd": round(total_alloc, 2),
        "unallocated_budget_usd": round(unalloc, 2),
        "budget_usd": budget,
    }
