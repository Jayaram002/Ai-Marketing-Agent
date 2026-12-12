"""Gemini-powered Multimodal AI Marketing Agent with tool calling, VLM media inspection, and self-verification."""
from __future__ import annotations

import base64
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from google import genai
from google.genai import types
from openai import OpenAI

from config import (
    DEFAULT_MODEL,
    TRACES_DIR,
    ensure_dirs,
    estimate_cost_usd,
    get_api_key,
    get_groq_api_key,
    get_selected_model,
    get_selected_provider,
)
from media_utils import (
    extract_video_frames,
    get_cached_media_analysis,
    load_image_for_vlm,
    resolve_media_path,
    save_cached_media_analysis,
)
from tools import (
    get_ab_tests_and_video_segments,
    get_campaign_brief,
    get_creatives_for_case,
    get_performance_report,
    get_request_by_id,
    get_scopes_and_limits,
    lookup_delivery_or_peer,
    verify_plan_constraints,
)

SYSTEM_PROMPT = """You are a senior AI Marketing Strategist & Media Budget Planner at a performance marketing agency.
Given a client's marketing request (identified by `case_id`), you must retrieve the client's brief, scope eligibility & caps, ad-level limits, delivery & outcome performance visible at `as_of`, completed A/B tests, video segment metrics, and ad creatives (including multimodal inspection of images/videos when relevant), and produce an evidence-backed campaign plan in exact JSON format.

STRICT RULES:
1. TEMPORAL CUTOFF (`as_of`): Use ONLY evidence visible on or before `as_of` (`reported_on <= as_of`, `effective_on <= as_of`). Reports with `count=null`, `numerator=null`, or `reported_on > as_of` are `pending` (or `unavailable` if missing/zero denominator). NEVER fund an ad+scope based on pending or post-cutoff results.
2. ELIGIBILITY, CAPS & LIMITS:
   - Only allocate to scopes with `eligible == 1` and `max_spend_usd > 0` (or unlimited if null).
   - Total allocations inside any `scope_id` MUST NOT exceed `scope.max_spend_usd`. NEVER output duplicate rows for the same `(ad_variant_id, scope_id)` pair. If all eligible passing slots reach their caps and budget remains, put the remainder in `unallocated_budget_usd`!
   - Any allocation for `(ad_id, scope_id)` MUST NOT exceed `active_ad_limit.max_spend_usd` (if an active limit exists). Read `ad_limit.reason` carefully (e.g., indivisible/all-or-nothing block pricing, policy blocks, or inventory caps).
   - IMPORTANT: Historical `spend_usd` is what the ad already spent in the past test — do NOT cap your new allocation at historical `spend_usd`! Allocate up to `min(remaining_budget, remaining_scope_cap, ad_limit_cap)` for the winning passing placement(s) in objective rank order (unless the question specifies an indivisible block or test reserve).
   - Total `sum(allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd` exactly.
   - In `decision_metrics_json`, copy `spend_usd`, `qualifying_outcomes`, `primary.value/status`, and `secondary.value/numerator/denominator/status/meets_limit` verbatim from `aggregated_by_ad_scope` for each `(ad_id, scope_id)` — never swap rows between ads.
3. SECONDARY LIMIT PROTECTION:
   - Only fund `(ad_id, scope_id)` placements where the secondary metric has `status == "confirmed"` and `meets_limit == True` under `secondary_operator` (`<=` or `>=`) and `secondary_limit_pct`.
4. PRIMARY OBJECTIVE OPTIMIZATION:
   - `cost_per_outcome`: prefer lower `spend_usd / qualifying_outcomes` among eligible passing placements.
   - `max_confirmed_outcomes`: maximize confirmed outcomes (within scope/ad caps and budget).
   - `net_value`: maximize net value (`qualifying_outcomes * (unit_value - incentive_cost) - spend_usd`). Watch for per-ad signed contribution terms or offer credits stated in the request `question`! Rank placements by net contribution per dollar of spend when splitting limited budget across scopes.
5. CREATIVES & MULTIMODAL INSPECTION:
   - Always call `tool_get_creatives` and, whenever the question references creative visuals, images, stills, videos, timestamps, framing, addresses, wording/copy, peer ads, or creative edits/tests, call `tool_inspect_creative_media` to inspect the actual copy and visual image/video frames!
   - When citing video segments, use exact `MM:SS-MM:SS` timestamps from the video/segment metrics.
   - Peer ads (`ad_source != 'campaign'`) can inspire ideas or serve as benchmarks ONLY when goal, audience, offer, and measurement window are comparable.
6. A/B COMPARISONS & PROPOSED TESTS:
   - For completed `ab_tests` (`reported_on <= as_of`), check `assignment_method` (whether randomization was clean or confounded), `changed_element`, `held_fixed`, and whether multi-delivery arms can be pooled. Give a specific creative element credit ONLY if the test isolated it.
   - When proposing a future A/B test (`status: "proposed"`, `comparison_id: null`), state `arms`, `varied` (single isolated change), `held_fixed`, and `decision_rule` (incorporating primary metric + secondary limit).
   - If the request gives test prices/fees, compute `estimated_cost_usd` (both arms + any one-time fees), `available_for_test_usd` (budget left after rollout = `unallocated_budget_usd`), and `fits_budget` (boolean). Do NOT deduct proposed test cost from `unallocated_budget_usd` or put proposed tests in `allocations_json`. If the request gives a test result deadline, include `fits_deadline` (boolean) accounting for delivery + reporting/review window!
7. OUTPUT SCHEMA:
   Your final answer MUST be a single valid JSON object (no markdown fences) with these exact keys:
   - `allocations_json`: list of `{"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}` containing ONLY funded placements with `allocation_usd > 0` (omit unfunded/$0/rejected placements).
   - `unallocated_budget_usd`: number
   - `decision_metrics_json`: list of `{"ad_variant_id": str, "scope": {"scope_id": str}, "spend_usd": number|null, "qualifying_outcomes": int|null, "primary": {"name": str, "value": number|null, "unit": str, "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected"}, "secondary": {"name": str, "value": number|null, "numerator": int|null, "denominator": int|null, "unit": "percent", "status": str, "operator": str, "limit": number, "meets_limit": bool|null}}` covering every evaluated ad+scope placement in the case.
   - `creative_recommendations_json`: list of `{"ad_variant_id": str|null, "element": str, "proposed_change": str, "reference": str|null, "reason": str, "source_id": str|null}` (use `[]` if not applicable).
   - `comparisons_json`: list of analyzed/proposed comparison objects (`status`: strictly `"analyzed"` or `"proposed"`, `comparison_id`, `arms` as list of strings, `varied` as list of strings, `held_fixed` as list of strings, `finding` for analyzed or `decision_rule` for proposed, plus `estimated_cost_usd`/`available_for_test_usd`/`fits_budget`/`fits_deadline` when asked). Use `[]` if none.
   - `evidence_refs_json`: list of `{"source_id": str, "detail": str}` citing the real `case_id`, `scope_id`, `delivery_id`, `outcome-report_...`, `secondary-report_...`, `ad-limit_...`, `ab-test_...`, `video-segment_...`, or `ad_...` records you relied on.
   - `rationale`: concise 2-5 sentence explanation answering all parts of the client's question, referencing concrete numbers, limits, pending states, and what would change the plan.
"""


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from model response text."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


class UsageAccumulator:
    """Tracks model calls, token counts, cache hits, and estimated USD cost."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.cache_hits: int = 0

    def record(self, model: str, purpose: str, response: Any, provider: str = "gemini") -> None:
        um = getattr(response, "usage_metadata", None)
        if um is not None:
            in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
            tot_tok = int(getattr(um, "total_token_count", in_tok + out_tok) or (in_tok + out_tok))
        else:
            # OpenAI / Groq usage object
            u = getattr(response, "usage", None)
            in_tok = int(getattr(u, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(u, "completion_tokens", 0) or 0)
            tot_tok = int(getattr(u, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
        self.calls.append({
            "provider": provider,
            "model": model,
            "purpose": purpose,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "estimated_cost_usd": estimate_cost_usd(model, in_tok, out_tok),
        })

    def summary(self) -> Dict[str, Any]:
        total_in = sum(c["input_tokens"] for c in self.calls)
        total_out = sum(c["output_tokens"] for c in self.calls)
        total_tok = sum(c["total_tokens"] for c in self.calls)
        total_cost = round(sum(c["estimated_cost_usd"] for c in self.calls), 6)
        by_model: Dict[str, Dict[str, Any]] = {}
        for c in self.calls:
            m = c["model"]
            b = by_model.setdefault(
                m, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0}
            )
            b["calls"] += 1
            b["input_tokens"] += c["input_tokens"]
            b["output_tokens"] += c["output_tokens"]
            b["total_tokens"] += c["total_tokens"]
            b["estimated_cost_usd"] = round(b["estimated_cost_usd"] + c["estimated_cost_usd"], 6)
        return {
            "model_calls": len(self.calls),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": total_tok,
            "estimated_cost_usd": total_cost,
            "cache_hits": self.cache_hits,
            "by_model": by_model,
        }


class MarketingAgent:
    """Multimodal AI Marketing Agent supporting Google Gemini and Groq with tool calling & self-verification."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> None:
        self.model = (model or get_selected_model() or DEFAULT_MODEL).strip()
        self.provider = (provider or get_selected_provider(self.model)).strip().lower()
        if self.provider == "groq":
            self.api_key = (api_key or get_groq_api_key()).strip()
            if not self.api_key:
                raise ValueError("Groq API key is not configured. Set GROQ_API_KEY or connect it in the Dashboard.")
            self.client = None
            self.groq_client = OpenAI(api_key=self.api_key, base_url="https://api.groq.com/openai/v1")
            gemini_key = get_api_key()
            self.vision_client = genai.Client(api_key=gemini_key) if gemini_key else None
        else:
            self.api_key = (api_key or get_api_key()).strip()
            if not self.api_key:
                raise ValueError("Gemini API key is not configured. Set GEMINI_API_KEY or connect it in the Dashboard.")
            self.client = genai.Client(api_key=self.api_key)
            self.groq_client = None
            self.vision_client = self.client
        ensure_dirs()

    def _generate_with_retry(
        self,
        contents: Any,
        config: types.GenerateContentConfig,
        max_retries: int = 5,
        use_vision_client: bool = False,
    ) -> Any:
        """Call Gemini generate_content with backoff on transient 429/503 errors."""
        cli = self.vision_client if use_vision_client else self.client
        vmodel = self.model if self.provider == "gemini" else "gemini-3.5-flash-lite"
        for attempt in range(max_retries):
            try:
                return cli.models.generate_content(
                    model=vmodel if use_vision_client else self.model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                msg = str(exc)
                is_rate = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                is_unavail = "503" in msg or "UNAVAILABLE" in msg
                if (is_rate or is_unavail) and attempt < max_retries - 1:
                    # Check if daily quota is exhausted vs per-minute quota
                    if "PerDay" in msg or "GenerateRequestsPerDay" in msg:
                        raise
                    delay = 4.0 * (attempt + 1)
                    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                    if m:
                        delay = min(65.0, float(m.group(1)) + 1.5)
                    elif is_rate:
                        delay = 14.0
                    time.sleep(delay)
                    continue
                raise

    def _groq_chat_with_retry(self, model: str, messages: List[Dict[str, Any]], max_retries: int = 5, **kwargs: Any) -> Any:
        """Call Groq OpenAI-compatible chat.completions.create with 429/503 retry backoff."""
        for attempt in range(max_retries):
            try:
                return self.groq_client.chat.completions.create(model=model, messages=messages, **kwargs)
            except Exception as exc:
                msg = str(exc)
                if ("429" in msg or "503" in msg or "rate_limit" in msg.lower()) and attempt < max_retries - 1:
                    time.sleep(min(45.0, 5.0 * (attempt + 1)))
                    continue
                raise

    def _run_groq_loop(
        self,
        case_id: str,
        user_prompt: str,
        tool_map: Dict[str, Callable[..., Any]],
        usage: UsageAccumulator,
        tool_trace: List[Dict[str, Any]],
        emit: Callable[[Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        """Execute multi-turn tool calling & repair loop using Groq OpenAI-compatible API."""
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": "tool_get_case_evidence_bundle",
                    "description": "Retrieve complete case brief, scopes, active ad limits, performance, A/B tests, video segments, and creative metadata.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_lookup_deliveries",
                    "description": "Look up specific delivery IDs (e.g. peer deliveries).",
                    "parameters": {
                        "type": "object",
                        "properties": {"delivery_ids": {"type": "array", "items": {"type": "string"}}},
                        "required": ["delivery_ids"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_inspect_creative_media",
                    "description": "Inspect image or video frames of an ad creative using Vision.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ad_id": {"type": "string"},
                            "focus_question": {"type": "string"},
                            "target_timestamps_ms": {"type": "array", "items": {"type": "integer"}},
                            "top_crop_pct": {"type": "integer"},
                        },
                        "required": ["ad_id", "focus_question"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_verify_draft_plan",
                    "description": "Verify draft JSON plan against budget, caps, limits, and eligibility.",
                    "parameters": {
                        "type": "object",
                        "properties": {"plan_json": {"type": "string"}},
                        "required": ["plan_json"],
                    },
                },
            },
        ]

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        final_text = ""
        for turn in range(10):
            resp = self._groq_chat_with_retry(
                model=self.model,
                messages=messages,
                tools=openai_tools,
                temperature=0.1,
            )
            usage.record(self.model, f"agent_turn_{turn+1}", resp, provider="groq")
            msg = resp.choices[0].message
            assistant_dict: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_dict)

            if not msg.tool_calls:
                final_text = msg.content or ""
                break

            for tc in msg.tool_calls:
                fname = tc.function.name
                try:
                    fargs = json.loads(tc.function.arguments or "{}")
                except Exception:
                    fargs = {}
                emit({"type": "tool_call", "case_id": case_id, "tool": fname, "args": fargs})
                fn = tool_map.get(fname)
                try:
                    result = fn(**fargs) if fn else {"error": f"Unknown tool {fname}"}
                except Exception as exc:
                    result = {"error": str(exc)}
                res_str = json.dumps(result, ensure_ascii=False, default=str)
                tool_trace.append({
                    "turn": turn + 1,
                    "tool": fname,
                    "args": fargs,
                    "result_preview": res_str[:1200] + ("..." if len(res_str) > 1200 else ""),
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": res_str,
                })

        plan = _extract_json_object(final_text)
        if plan is None:
            messages.append({
                "role": "user",
                "content": "Output ONLY the final campaign plan as a single valid JSON object matching the schema. No markdown.",
            })
            resp = self._groq_chat_with_retry(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            usage.record(self.model, "json_format_turn", resp, provider="groq")
            plan = _extract_json_object(resp.choices[0].message.content or "") or {}

        verification = verify_plan_constraints(case_id, plan)
        for repair_idx in range(2):
            if verification["valid"]:
                break
            repair_prompt = (
                f"Your draft plan failed verification:\n{json.dumps(verification['errors'], indent=2)}\n"
                "Fix the plan strictly using confirmed evidence at as_of, respecting all caps, limits, NO duplicate (ad_variant_id, scope_id) pairs, "
                "and exact budget reconciliation. Return ONLY the corrected valid JSON object."
            )
            messages.append({"role": "user", "content": repair_prompt})
            resp = self._groq_chat_with_retry(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            usage.record(self.model, f"repair_turn_{repair_idx+1}", resp, provider="groq")
            repaired = _extract_json_object(resp.choices[0].message.content or "")
            if repaired:
                plan = repaired
                verification = verify_plan_constraints(case_id, plan)
        return {"plan": plan, "verification": verification}

    def _inspect_media_vlm(
        self,
        ad_id: str,
        media_path_str: str,
        focus_question: str,
        target_timestamps_ms: Optional[List[int]] = None,
        top_crop_pct: Optional[int] = None,
        usage: Optional[UsageAccumulator] = None,
    ) -> Dict[str, Any]:
        """Inspect an image or video creative using Gemini Vision, with local caching."""
        mpath = resolve_media_path(media_path_str)
        if not mpath or not mpath.exists():
            return {"ad_id": ad_id, "media_path": media_path_str, "error": "Media file not found on disk."}

        ts_key = ",".join(str(t) for t in sorted(target_timestamps_ms or []))
        cache_key = f"{self.model}|{ad_id}|{media_path_str}|{ts_key}|{top_crop_pct}|{focus_question}"
        cached = get_cached_media_analysis(cache_key)
        if cached:
            if usage:
                usage.cache_hits += 1
            cached["from_cache"] = True
            return cached

        parts: List[types.Part] = []
        ext = mpath.suffix.lower()
        media_kind = "video" if ext == ".mp4" else "image"

        if media_kind == "image":
            img_data = load_image_for_vlm(mpath, include_top_crop_pct=top_crop_pct)
            parts.append(types.Part.from_bytes(data=img_data["full_bytes"], mime_type="image/jpeg"))
            prompt = (
                f"Inspect this marketing ad image for {ad_id} ({mpath.name}, {img_data['width']}x{img_data['height']}).\n"
                f"Focus question: {focus_question}\n"
                "Describe concisely and accurately:\n"
                "1. Main subject, objects, product count (e.g. 1 cup vs 2 cups), people, setting/background.\n"
                "2. ALL visible text, headlines, prices, offers, badges, disclaimers, store addresses, or URLs (quote exact text and note whether text sits in top vs bottom region).\n"
                "3. Any visual compliance or creative details relevant to the focus question."
            )
            if "top_crop_bytes" in img_data:
                parts.append(types.Part.from_bytes(data=img_data["top_crop_bytes"], mime_type="image/jpeg"))
                prompt += f"\nImage 2 is the top {top_crop_pct}% crop of Image 1. Compare what remains visible vs cropped out."
            parts.append(types.Part.from_text(text=prompt))
        else:
            frames = extract_video_frames(mpath, target_timestamps_ms=target_timestamps_ms, max_frames=6)
            if not frames:
                return {"ad_id": ad_id, "media_path": media_path_str, "error": "Could not extract frames from video."}
            ts_list = [ts for ts, _ in frames]
            for _, fbytes in frames:
                parts.append(types.Part.from_bytes(data=fbytes, mime_type="image/jpeg"))
            prompt = (
                f"Inspect these {len(frames)} timestamped frames ({', '.join(ts_list)}) from ad video {ad_id} ({mpath.name}).\n"
                f"Focus question: {focus_question}\n"
                "Describe concisely and accurately by timestamp:\n"
                "1. Opening scene (00:00) vs later scenes and product/demo/CTA timing.\n"
                "2. Exact on-screen text, captions, UI shots, offers, or buttons visible at each timestamp.\n"
                "3. Creative details relevant to the focus question (e.g. which segment shows the product demo or CTA)."
            )
            parts.append(types.Part.from_text(text=prompt))

        if self.vision_client is not None:
            resp = self._generate_with_retry(
                contents=parts,
                config=types.GenerateContentConfig(temperature=0.1),
                use_vision_client=True,
            )
            if usage:
                usage.record(self.model if self.provider == "gemini" else "gemini-3.5-flash-lite", f"vlm_inspect:{ad_id}", resp, provider="gemini")
            analysis_text = resp.text or ""
        elif self.groq_client is not None:
            # Multimodal OpenAI-compatible call via Groq Vision
            v_content: List[Dict[str, Any]] = []
            if media_kind == "image":
                img_data = load_image_for_vlm(mpath, include_top_crop_pct=top_crop_pct)
                b64 = base64.b64encode(img_data["full_bytes"]).decode("ascii")
                v_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                if "top_crop_bytes" in img_data:
                    b64c = base64.b64encode(img_data["top_crop_bytes"]).decode("ascii")
                    v_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64c}"}})
            else:
                frames = extract_video_frames(mpath, target_timestamps_ms=target_timestamps_ms, max_frames=5)
                for _, fbytes in frames:
                    b64 = base64.b64encode(fbytes).decode("ascii")
                    v_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            v_content.append({"type": "text", "text": prompt})
            v_model = "meta-llama/llama-4-scout-17b-16e-instruct"
            gresp = self._groq_chat_with_retry(
                model=v_model,
                messages=[{"role": "user", "content": v_content}],
                temperature=0.1,
            )
            if usage:
                usage.record(v_model, f"vlm_inspect:{ad_id}", gresp, provider="groq")
            analysis_text = gresp.choices[0].message.content or ""
        else:
            analysis_text = "No vision-capable client available."
        result = {
            "ad_id": ad_id,
            "media_path": media_path_str,
            "media_kind": media_kind,
            "visual_analysis": analysis_text,
            "from_cache": False,
        }
        save_cached_media_analysis(cache_key, result)
        return result

    def run_case(
        self,
        case_id: str,
        save_trace: bool = True,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run the full AI marketing agent workflow for a single case_id."""
        t0 = time.time()
        req = get_request_by_id(case_id)
        if not req:
            raise ValueError(f"Case {case_id} not found in marketing_requests.csv or sample_marketing_requests.csv")

        usage = UsageAccumulator()
        tool_trace: List[Dict[str, Any]] = []
        vlm_inspections: List[Dict[str, Any]] = []

        def emit(ev: Dict[str, Any]) -> None:
            if on_event:
                on_event(ev)

        # Define tool functions bound to this case & usage tracker
        def tool_get_case_evidence_bundle() -> Dict[str, Any]:
            """Retrieve the complete case bundle at as_of: brief, scopes, active ad limits, performance metrics, A/B tests, video segments, and creative metadata."""
            return {
                "request": req,
                "campaign_brief": get_campaign_brief(req["campaign_id"]),
                "performance_and_limits": get_performance_report(case_id),
                "ab_tests_and_video_segments": get_ab_tests_and_video_segments(case_id),
                "creatives": get_creatives_for_case(case_id, include_peers=True),
            }

        def tool_get_brief_and_scopes() -> Dict[str, Any]:
            """Retrieve the campaign brief markdown, all case scopes (eligibility & caps), and active ad limits as of cutoff."""
            brief = get_campaign_brief(req["campaign_id"])
            scopes = get_scopes_and_limits(case_id, req["as_of"])
            return {"request": req, "campaign_brief": brief, "scopes_and_limits": scopes}

        def tool_get_performance_report() -> Dict[str, Any]:
            """Retrieve delivery, funnel, outcome, and secondary metric reports visible at as_of, aggregated by (ad_id, scope_id) and per delivery."""
            return get_performance_report(case_id)

        def tool_get_ab_tests_and_video_segments() -> Dict[str, Any]:
            """Retrieve completed A/B tests and video segment playback/CTA metrics visible at as_of."""
            return get_ab_tests_and_video_segments(case_id)

        def tool_get_creatives(include_peers: bool = True) -> Dict[str, Any]:
            """Retrieve ad copy, CTA labels, ad_source (campaign vs peer), and media paths for this campaign."""
            return get_creatives_for_case(case_id, include_peers=include_peers)

        def tool_lookup_deliveries(delivery_ids: List[str]) -> Dict[str, Any]:
            """Look up specific delivery IDs (useful when the question names a specific peer or reference delivery_id)."""
            return lookup_delivery_or_peer(delivery_ids=delivery_ids, as_of=req["as_of"])

        def tool_inspect_creative_media(
            ad_id: str,
            focus_question: str,
            target_timestamps_ms: Optional[List[int]] = None,
            top_crop_pct: Optional[int] = None,
        ) -> Dict[str, Any]:
            """Inspect the actual image or video frames of an ad creative using Gemini Vision."""
            creatives = get_creatives_for_case(case_id, include_peers=True)
            ad_row = next((a for a in creatives.get("ads", []) if a["ad_id"] == ad_id), None)
            if not ad_row:
                return {"error": f"Ad {ad_id} not found for campaign {req['campaign_id']}"}
            res = self._inspect_media_vlm(
                ad_id=ad_id,
                media_path_str=ad_row.get("media_path") or "",
                focus_question=focus_question,
                target_timestamps_ms=target_timestamps_ms,
                top_crop_pct=top_crop_pct,
                usage=usage,
            )
            res["ad_copy"] = ad_row.get("ad_copy")
            res["cta"] = ad_row.get("cta")
            res["ad_source"] = ad_row.get("ad_source")
            res["brand"] = ad_row.get("brand")
            vlm_inspections.append(res)
            return res

        def tool_verify_draft_plan(plan_json: str) -> Dict[str, Any]:
            """Deterministically verify a draft JSON campaign plan against budget, scope caps, ad limits, eligibility, and secondary limits."""
            try:
                parsed = json.loads(plan_json)
            except Exception as e:
                return {"valid": False, "errors": [f"Invalid JSON: {e}"]}
            return verify_plan_constraints(case_id, parsed)

        tool_map: Dict[str, Callable[..., Any]] = {
            "tool_get_case_evidence_bundle": tool_get_case_evidence_bundle,
            "tool_get_brief_and_scopes": tool_get_brief_and_scopes,
            "tool_get_performance_report": tool_get_performance_report,
            "tool_get_ab_tests_and_video_segments": tool_get_ab_tests_and_video_segments,
            "tool_get_creatives": tool_get_creatives,
            "tool_lookup_deliveries": tool_lookup_deliveries,
            "tool_inspect_creative_media": tool_inspect_creative_media,
            "tool_verify_draft_plan": tool_verify_draft_plan,
        }

        user_prompt = (
            f"Analyze marketing request `{case_id}` (campaign `{req['campaign_id']}`) and produce the final campaign plan JSON.\n\n"
            f"Request fields:\n"
            f"- as_of (cutoff): {req['as_of']}\n"
            f"- decision_deadline: {req['decision_deadline']}\n"
            f"- budget_usd: {req['budget_usd']}\n"
            f"- objective: {req['objective']}\n"
            f"- success_event: {req['success_event']}\n"
            f"- outcome_value_usd: {req.get('outcome_value_usd') or 'N/A'}\n"
            f"- incentive_cost_usd: {req.get('incentive_cost_usd') or 'N/A'}\n"
            f"- secondary_metric: {req['secondary_metric']} ({req['secondary_operator']} {req['secondary_limit_pct']}%)\n"
            f"- question: {req['question']}\n\n"
            "Instructions:\n"
            "1. Call `tool_get_case_evidence_bundle` first to retrieve all briefs, scopes, limits, performance, A/B tests, video segments, and creative metadata in one step.\n"
            "2. If the question mentions a specific external delivery_id (e.g. a peer delivery), call `tool_lookup_deliveries`. If creative visuals, images, stills, videos, timestamps, framing, addresses, or peer creatives matter, call `tool_inspect_creative_media`.\n"
            "3. Respond with ONLY the final valid JSON object (no markdown fences). Deterministic verification runs automatically on your output."
        )

        if self.provider == "groq":
            groq_out = self._run_groq_loop(case_id, user_prompt, tool_map, usage, tool_trace, emit)
            plan = groq_out["plan"]
            verification = groq_out["verification"]
        else:
            contents: List[types.Content] = [
                types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
            ]
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=list(tool_map.values()),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                temperature=0.1,
            )

            final_text = ""
            for turn in range(10):
                resp = self._generate_with_retry(
                    contents=contents,
                    config=config,
                )
                usage.record(self.model, f"agent_turn_{turn+1}", resp, provider="gemini")
                cand = resp.candidates[0] if resp.candidates else None
                if not cand or not cand.content:
                    break
                contents.append(cand.content)

                fn_calls = [p.function_call for p in (cand.content.parts or []) if p.function_call]
                if not fn_calls:
                    final_text = resp.text or ""
                    break

                fn_response_parts: List[types.Part] = []
                for fc in fn_calls:
                    fname = fc.name
                    fargs = dict(fc.args) if fc.args else {}
                    emit({"type": "tool_call", "case_id": case_id, "tool": fname, "args": fargs})
                    fn = tool_map.get(fname)
                    if not fn:
                        result: Any = {"error": f"Unknown tool {fname}"}
                    else:
                        try:
                            result = fn(**fargs)
                        except Exception as exc:
                            result = {"error": str(exc)}
                    res_str = json.dumps(result, ensure_ascii=False, default=str)
                    tool_trace.append({
                        "turn": turn + 1,
                        "tool": fname,
                        "args": fargs,
                        "result_preview": res_str[:1200] + ("..." if len(res_str) > 1200 else ""),
                    })
                    fn_response_parts.append(
                        types.Part.from_function_response(name=fname, response={"result": result})
                    )
                contents.append(types.Content(role="user", parts=fn_response_parts))

            plan = _extract_json_object(final_text)

            if plan is None:
                fmt_prompt = (
                    "Output ONLY the final campaign plan as a single valid JSON object matching the required schema "
                    "(allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, "
                    "comparisons_json, evidence_refs_json, rationale). No markdown fences."
                )
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=fmt_prompt)]))
                resp = self._generate_with_retry(
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                usage.record(self.model, "json_format_turn", resp, provider="gemini")
                plan = _extract_json_object(resp.text or "") or {}

            verification = verify_plan_constraints(case_id, plan)
            for repair_idx in range(2):
                if verification["valid"]:
                    break
                repair_prompt = (
                    f"Your draft plan failed deterministic verification with these errors:\n"
                    f"{json.dumps(verification['errors'], indent=2)}\n"
                    "Fix the plan strictly using ONLY confirmed evidence at as_of, respecting all eligibility, scope caps, "
                    "ad limits, secondary limits, NO duplicate (ad_variant_id, scope_id) pairs, and exact budget reconciliation "
                    "(sum(allocations) + unallocated_budget_usd == budget_usd). Put any remainder above caps in unallocated_budget_usd. "
                    "Return ONLY the corrected valid JSON object."
                )
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=repair_prompt)]))
                resp = self._generate_with_retry(
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                usage.record(self.model, f"repair_turn_{repair_idx+1}", resp, provider="gemini")
                repaired = _extract_json_object(resp.text or "")
                if repaired:
                    plan = repaired
                    verification = verify_plan_constraints(case_id, plan)

        normalized_plan = self._normalize_plan(case_id, req, plan)
        usage_summary = usage.summary()
        elapsed = round(time.time() - t0, 2)

        trace_obj = {
            "case_id": case_id,
            "campaign_id": req["campaign_id"],
            "model": self.model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": elapsed,
            "tool_calls": tool_trace,
            "vlm_inspections": vlm_inspections,
            "verification": verification,
            "usage": usage_summary,
            "plan": normalized_plan,
        }

        if save_trace:
            ensure_dirs()
            trace_path = TRACES_DIR / f"{case_id}.json"
            trace_path.write_text(json.dumps(trace_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        return trace_obj

    @staticmethod
    def _normalize_plan(case_id: str, req: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure exact CSV output schema types and defaults without modifying real decisions."""
        allocs = plan.get("allocations_json")
        if not isinstance(allocs, list):
            allocs = []
        unalloc = plan.get("unallocated_budget_usd")
        if unalloc is None:
            unalloc = float(req["budget_usd"])
        dms = plan.get("decision_metrics_json")
        if not isinstance(dms, list):
            dms = []
        crs = plan.get("creative_recommendations_json")
        if not isinstance(crs, list):
            crs = []
        cmps = plan.get("comparisons_json")
        if not isinstance(cmps, list):
            cmps = []
        norm_cmps = []
        for c in cmps:
            if not isinstance(c, dict):
                continue
            cc = dict(c)
            if cc.get("status") == "completed":
                cc["status"] = "analyzed"
            for list_key in ("arms", "varied", "held_fixed"):
                val = cc.get(list_key)
                if isinstance(val, str):
                    cc[list_key] = [x.strip() for x in val.split(",") if x.strip()] if "," in val else [val]
                elif not isinstance(val, list):
                    cc[list_key] = []
            norm_cmps.append(cc)
        cmps = norm_cmps
        refs = plan.get("evidence_refs_json")
        if not isinstance(refs, list):
            refs = []
        rationale = str(plan.get("rationale") or "").strip()

        return {
            "case_id": case_id,
            "allocations_json": allocs,
            "unallocated_budget_usd": unalloc,
            "decision_metrics_json": dms,
            "creative_recommendations_json": crs,
            "comparisons_json": cmps,
            "evidence_refs_json": refs,
            "rationale": rationale,
        }
