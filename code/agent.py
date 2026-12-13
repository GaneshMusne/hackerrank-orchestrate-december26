"""Gemini campaign planning agent with rate limiting, model rotation, verification, and tracing."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from data_layer import DatasetStore, MarketingRequest
from media_cache import MediaCache
from tools import tool_get_case_evidence, tool_get_creative_context
from verifier import verify_plan


# --- Pydantic output schema matching dataset/output_json.md ---


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetric(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: str  # confirmed | pending | unavailable | partial_window | projected


class SecondaryMetric(BaseModel):
    name: str
    value: float | None
    unit: str
    status: str
    operator: str
    limit: float
    meets_limit: bool | None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: str | None
    element: str
    reference: str | None = None
    proposed_change: str
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    status: str  # analyzed | proposed
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class PlanOutput(BaseModel):
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


SYSTEM_PROMPT = """You are a senior marketing agency media planner.
Given a client request, campaign brief, and pre-retrieved evidence (strictly filtered to reported_on <= as_of), produce a campaign allocation plan in JSON.

CRITICAL RULES:
1. BUDGET & CAPS:
   - sum(allocations[].allocation_usd) + unallocated_budget_usd MUST equal request.budget_usd.
   - Only fund scopes where eligible is true and max_spend_usd > 0.
   - Allocate up to each scope/ad's effective_max_spend_usd (NOT historical spend_usd!), while keeping total allocations <= request.budget_usd.
   - When request.budget_usd is less than the sum of eligible scope caps, fund the better-performing eligible scope up to its cap first, then allocate remaining budget to the next best eligible scope.
   - Always fund the best eligible passing ad(s) when available; never leave allocations empty ([]) when eligible scopes with max_spend_usd > 0 have confirmed passing ads, unless the question/limits explicitly prohibit funding.
   - Check all_ad_limits[].reason carefully: some limits describe indivisible block prices (cannot partially fund) or later effective dates (> as_of) or caption-only placement restrictions.
   - Leave unsupported or cap-constrained remainder in unallocated_budget_usd.
2. OBJECTIVES & SAFETY LIMIT:
   - Optimize request.objective:
     * cost_per_outcome: lower primary.value is better.
     * max_confirmed_outcomes: higher primary.value is better.
     * net_value: higher primary.value is better.
   - NEVER fund an (ad, scope) whose secondary.meets_limit is false.
   - Do not fund a pending secondary variant when a confirmed passing variant is required/available, or when the question asks to use only confirmed evidence at cutoff.
   - Use deterministic_scope_summary as your primary guide for the top-ranked passing ad and cap in each eligible scope, and verify against the question's specific constraints.
3. CREATIVE & A/B COMPARISONS:
   - When the question asks for a creative recommendation, video timestamp, or new brief, populate creative_recommendations using exact video_segment_metrics timestamps (e.g. "00:03–00:04" for 3000–4000 ms), ad_copy, or media_analysis details.
   - When ab_tests has a completed comparison, include it in comparisons with status="analyzed", its exact comparison_id and arm_ids, and explain both primary & secondary results in finding.
   - When the question asks to propose a test, include status="proposed", comparison_id=null, short arm names, varied, held_fixed, and decision_rule. If test prices or deadlines are given in the question, include estimated_cost_usd, available_for_test_usd, fits_budget, and fits_deadline.
   - Keep unallocated_budget_usd based ONLY on rollout allocations (do not subtract proposed test cost from rollout budget).
4. EVIDENCE & RATIONALE:
   - Include all relevant (ad, scope) pairs in decision_metrics using the EXACT primary and secondary values and statuses from computed_deliveries—never invent or alter those numbers.
   - Cite ONLY exact source_ids present in the input payload (case_id, campaign_id, scope_id, ad_id, delivery_id, outcome_report_id, secondary_report_id, limit_id, comparison_id, segment_report_id) in evidence_refs. Never invent IDs or cite prompt section names like "creatives" or "deterministic_scope_summary".
   - Check peer_deliveries (when present) for competitor/peer benchmark context; never allocate rollout funds to peer ads or peer scopes.
   - Write a concise, accurate rationale answering every part of the client's question.
"""


# Approximate public pricing (USD per 1M tokens) for usage reporting; free-tier billed $0 but tracked at standard list rates for estimation
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "gemini-3.5-flash-lite": {"rpm": 13, "rpd": 490, "in_per_1m": 0.075, "out_per_1m": 0.30},
    "gemini-3.1-flash-lite": {"rpm": 13, "rpd": 490, "in_per_1m": 0.075, "out_per_1m": 0.30},
    "gemini-3.8-flash": {"rpm": 4, "rpd": 18, "in_per_1m": 0.15, "out_per_1m": 0.60},
    "gemini-4-hydrogen": {"rpm": 4, "rpd": 18, "in_per_1m": 0.30, "out_per_1m": 1.20},
    "gemini-3.6-flash": {"rpm": 4, "rpd": 18, "in_per_1m": 0.15, "out_per_1m": 0.60},
    "gemini-3-flash": {"rpm": 4, "rpd": 18, "in_per_1m": 0.15, "out_per_1m": 0.60},
}


class ModelRatePool:
    """Thread-safe RPM + RPD tracker and model selector."""

    def __init__(self, primary_models: list[str], escalation_models: list[str]) -> None:
        self.primary_models = primary_models
        self.escalation_models = escalation_models
        self._lock = threading.Lock()
        self._timestamps: dict[str, deque[float]] = {m: deque() for m in MODEL_CONFIGS}
        self._daily_counts: dict[str, int] = {m: 0 for m in MODEL_CONFIGS}
        self._cooldown_until: dict[str, float] = {m: 0.0 for m in MODEL_CONFIGS}
        self._exhausted: set[str] = set()

    def mark_exhausted(self, model: str) -> None:
        with self._lock:
            self._exhausted.add(model)

    def cooldown(self, model: str, seconds: float) -> None:
        with self._lock:
            self._cooldown_until[model] = max(self._cooldown_until.get(model, 0.0), time.monotonic() + seconds)

    def acquire(self, prefer_escalation: bool = False) -> str:
        candidates = (
            self.escalation_models + self.primary_models
            if prefer_escalation
            else self.primary_models + self.escalation_models
        )
        while True:
            wait_sec = 0.0
            with self._lock:
                now = time.monotonic()
                for m in candidates:
                    if m in self._exhausted:
                        continue
                    cfg = MODEL_CONFIGS.get(m, {"rpm": 5, "rpd": 20})
                    if self._daily_counts[m] >= cfg["rpd"]:
                        self._exhausted.add(m)
                        continue
                    cd_rem = self._cooldown_until.get(m, 0.0) - now
                    if cd_rem > 0:
                        wait_sec = cd_rem if wait_sec == 0.0 else min(wait_sec, cd_rem)
                        continue
                    q = self._timestamps[m]
                    while q and now - q[0] >= 60.0:
                        q.popleft()
                    if len(q) < cfg["rpm"]:
                        q.append(now)
                        self._daily_counts[m] += 1
                        return m
                    rpm_wait = 60.0 - (now - q[0]) + 0.2
                    wait_sec = rpm_wait if wait_sec == 0.0 else min(wait_sec, rpm_wait)
                if all(m in self._exhausted for m in candidates):
                    raise RuntimeError("All configured Gemini models have reached their daily quota.")
            time.sleep(min(wait_sec, 5.0) if wait_sec > 0 else 1.0)


def _compact_evidence_for_prompt(evidence: dict[str, Any], creatives: list[dict[str, Any]]) -> dict[str, Any]:
    """Strip redundant raw fields to keep prompt tokens lean while preserving all facts."""
    lean_deliveries = []
    for d in evidence["computed_deliveries"]:
        out_r = d.get("outcome_report")
        sec_r = d.get("secondary_report")
        lim = d.get("ad_limit")
        lean_deliveries.append(
            {
                "delivery_id": d["delivery_id"],
                "ad_id": d["ad_id"],
                "scope_id": d["scope_id"],
                "region": d["region"],
                "eligible": d["eligible"],
                "delivery_date": d["delivery_date"],
                "spend_usd": d["spend_usd"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "qualifying_outcomes": d["qualifying_outcomes"],
                "outcome_report_id": out_r["report_id"] if out_r else None,
                "funnel_reports": [
                    {"report_id": fr["report_id"], "event": fr["event"], "count": fr["count"]}
                    for fr in d.get("funnel_reports", [])
                ],
                "secondary_report_id": sec_r["report_id"] if sec_r else None,
                "secondary_counts": (
                    f"{sec_r['numerator']}/{sec_r['denominator']} ({sec_r['window_days']}d)"
                    if sec_r
                    else None
                ),
                "secondary_settles_on": sec_r["settles_on"] if sec_r else None,
                "primary": d["primary"],
                "secondary": d["secondary"],
                "effective_max_spend_usd": d["effective_max_spend_usd"],
                "active_limit_id": lim["limit_id"] if lim else None,
            }
        )

    lean_creatives = [
        {k: v for k, v in c.items() if v is not None and v != ""}
        for c in creatives
    ]

    # Build deterministic sorted candidate summary per eligible scope
    obj = evidence["request"]["objective"]
    reverse_sort = obj in ("max_confirmed_outcomes", "net_value")
    scope_summary = []
    for sc in evidence["scopes"]:
        if not sc.get("eligible") or (sc.get("max_spend_usd") or 0) <= 0:
            continue
        sid = sc["scope_id"]
        passing = [
            d for d in lean_deliveries
            if d["scope_id"] == sid
            and d["secondary"].get("meets_limit") is True
            and d["primary"].get("status") == "confirmed"
            and d["primary"].get("value") is not None
        ]
        passing.sort(key=lambda d: d["primary"]["value"], reverse=reverse_sort)
        scope_summary.append(
            {
                "scope_id": sid,
                "region": sc.get("region"),
                "scope_max_spend_usd": sc.get("max_spend_usd"),
                "ranked_passing_ads": [
                    {
                        "ad_id": d["ad_id"],
                        "primary_value": d["primary"]["value"],
                        "secondary_value": d["secondary"]["value"],
                        "effective_max_spend_usd": d["effective_max_spend_usd"],
                    }
                    for d in passing
                ],
            }
        )

    payload: dict[str, Any] = {
        "request": evidence["request"],
        "campaign_brief": evidence["campaign_brief"],
        "deterministic_scope_summary": scope_summary,
        "scopes": evidence["scopes"],
        "computed_deliveries": lean_deliveries,
        "all_ad_limits": evidence["all_ad_limits"],
        "ab_tests": evidence["ab_tests"],
        "video_segment_metrics": evidence["video_segment_metrics"],
        "creatives": lean_creatives,
    }
    if evidence.get("peer_deliveries"):
        payload["peer_deliveries"] = evidence["peer_deliveries"]
    return payload


class CampaignAgent:
    """Runs case planning with tool trace logging, verification, and usage accounting."""

    def __init__(
        self,
        store: DatasetStore,
        media_cache: MediaCache,
        api_key: str | None = None,
        primary_models: list[str] | None = None,
        escalation_models: list[str] | None = None,
        traces_dir: Path | None = None,
    ) -> None:
        self.store = store
        self.media_cache = media_cache
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._client: genai.Client | None = None
        self.pool = ModelRatePool(
            primary_models=primary_models or ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
            escalation_models=escalation_models or ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"],
        )
        self.traces_dir = traces_dir or (Path(__file__).resolve().parent / "traces")
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self._usage_lock = threading.Lock()
        self.usage_by_model: dict[str, dict[str, int]] = {}

    def _record_usage(self, model: str, in_tok: int, out_tok: int) -> None:
        with self._usage_lock:
            stat = self.usage_by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            stat["calls"] += 1
            stat["input_tokens"] += in_tok
            stat["output_tokens"] += out_tok

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self._api_key:
                raise ValueError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _call_gemini(self, prompt_text: str, prefer_escalation: bool = False) -> tuple[dict[str, Any], str, int, int]:
        client = self._get_client()
        last_err: Exception | None = None
        for attempt in range(8):
            model = self.pool.acquire(prefer_escalation=prefer_escalation)
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=PlanOutput,
                        temperature=0.0,
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                self._record_usage(model, in_tok, out_tok)
                parsed = PlanOutput.model_validate(json.loads(resp.text)).model_dump()
                return parsed, model, in_tok, out_tok
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc).lower()
                if "404" in msg or "not_found" in msg or "is not found" in msg:
                    self.pool.mark_exhausted(model)
                    continue
                if "quota" in msg or "resource_exhausted" in msg or "429" in msg:
                    if "daily" in msg or "per day" in msg:
                        self.pool.mark_exhausted(model)
                    else:
                        self.pool.cooldown(model, 20.0)
                    time.sleep(min(15.0, 2 ** attempt))
                elif "503" in msg or "unavailable" in msg or "overloaded" in msg or "high demand" in msg:
                    self.pool.cooldown(model, min(30.0, 10.0 * (attempt + 1)))
                    time.sleep(min(10.0, 2 ** attempt))
                else:
                    time.sleep(2.0)
        raise RuntimeError(f"Gemini call failed after retries: {last_err}")

    def solve_case(self, req: MarketingRequest) -> dict[str, Any]:
        """Execute deterministic tools, call Gemini, verify invariants, and save trace."""
        trace_steps: list[dict[str, Any]] = []

        evidence = tool_get_case_evidence(self.store, req)
        trace_steps.append(
            {
                "tool": "get_case_evidence",
                "args": {"case_id": req.case_id, "as_of": req.as_of},
                "summary": {
                    "scopes": len(evidence["scopes"]),
                    "deliveries": len(evidence["computed_deliveries"]),
                    "ab_tests": len(evidence["ab_tests"]),
                    "video_segments": len(evidence["video_segment_metrics"]),
                },
            }
        )

        creatives = tool_get_creative_context(evidence, self.media_cache)
        trace_steps.append(
            {
                "tool": "get_creative_context",
                "args": {"campaign_id": req.campaign_id},
                "summary": {"ads_count": len(creatives)},
            }
        )

        payload = _compact_evidence_for_prompt(evidence, creatives)
        base_prompt = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

        plan, model_used, in_tok, out_tok = self._call_gemini(base_prompt, prefer_escalation=False)
        errors = verify_plan(evidence, plan)
        trace_steps.append(
            {
                "step": "llm_plan_attempt_1",
                "model": model_used,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "verifier_errors": errors,
            }
        )

        if errors:
            retry_prompt = (
                f"{base_prompt}\n\n"
                f"Your previous JSON failed verification with these exact errors:\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\nFix every error and return the corrected JSON."
            )
            plan, model_used_2, in_tok_2, out_tok_2 = self._call_gemini(retry_prompt, prefer_escalation=True)
            errors = verify_plan(evidence, plan)
            trace_steps.append(
                {
                    "step": "llm_plan_retry",
                    "model": model_used_2,
                    "input_tokens": in_tok_2,
                    "output_tokens": out_tok_2,
                    "verifier_errors": errors,
                }
            )

        plan["case_id"] = req.case_id
        trace_record = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "steps": trace_steps,
            "final_verifier_errors": errors,
            "final_plan": plan,
        }
        (self.traces_dir / f"{req.case_id}.json").write_text(
            json.dumps(trace_record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return plan

    def save_usage_summary(self, num_requests: int, out_path: Path | None = None) -> dict[str, Any]:
        path = out_path or (self.traces_dir / "usage_summary.json")
        # Aggregate across all saved per-case traces so resumed runs report full totals
        agg: dict[str, dict[str, int]] = {}
        for tf in sorted(self.traces_dir.glob("case_*.json")):
            try:
                tdata = json.loads(tf.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            for step in tdata.get("steps", []):
                if "model" in step:
                    m = step["model"]
                    st = agg.setdefault(m, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
                    st["calls"] += 1
                    st["input_tokens"] += int(step.get("input_tokens", 0) or 0)
                    st["output_tokens"] += int(step.get("output_tokens", 0) or 0)

        source_usage = agg if agg else self.usage_by_model
        total_calls = 0
        total_in = 0
        total_out = 0
        total_cost = 0.0
        breakdown = {}
        for m, st in sorted(source_usage.items()):
            cfg = MODEL_CONFIGS.get(m, {"in_per_1m": 0.10, "out_per_1m": 0.40})
            cost = (st["input_tokens"] / 1_000_000) * cfg["in_per_1m"] + (
                st["output_tokens"] / 1_000_000
            ) * cfg["out_per_1m"]
            breakdown[m] = {
                **st,
                "total_tokens": st["input_tokens"] + st["output_tokens"],
                "estimated_cost_usd": round(cost, 6),
            }
            total_calls += st["calls"]
            total_in += st["input_tokens"]
            total_out += st["output_tokens"]
            total_cost += cost

        summary = {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "avg_tokens_per_request": round((total_in + total_out) / max(num_requests, 1), 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / max(num_requests, 1), 6),
            "by_model": breakdown,
        }
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
