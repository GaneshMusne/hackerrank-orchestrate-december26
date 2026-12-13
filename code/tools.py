"""Tool functions used by the campaign planning agent and recorded in traces."""

from __future__ import annotations

from typing import Any

from data_layer import DatasetStore, MarketingRequest
from media_cache import MediaCache


def tool_get_case_evidence(store: DatasetStore, req: MarketingRequest) -> dict[str, Any]:
    """Retrieve brief, eligible scopes, cutoff-filtered deliveries, metrics, limits, and A/B tests."""
    return store.build_case_evidence(req)


def tool_get_creative_context(
    evidence: dict[str, Any],
    media_cache: MediaCache,
) -> list[dict[str, Any]]:
    """Return ad copy, CTAs, and cached multimodal descriptions for all ads in the case."""
    enriched: list[dict[str, Any]] = []
    for ad in evidence.get("ads", []):
        mpath = ad.get("media_path", "")
        cached_media = media_cache.get(mpath) if mpath else None
        enriched.append(
            {
                "ad_id": ad["ad_id"],
                "ad_source": ad["ad_source"],
                "brand": ad["brand"],
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": mpath,
                "media_analysis": cached_media,
            }
        )
    return enriched


def tool_check_allocation_invariants(
    evidence: dict[str, Any],
    allocations: list[dict[str, Any]],
    unallocated_budget_usd: float,
) -> list[str]:
    """Deterministically verify budget reconciliation, eligibility, caps, and secondary limits."""
    errors: list[str] = []
    req = evidence["request"]
    budget = float(req["budget_usd"])

    if unallocated_budget_usd < -1e-6:
        errors.append(f"unallocated_budget_usd is negative: {unallocated_budget_usd}")

    total_alloc = sum(float(a.get("allocation_usd", 0) or 0) for a in allocations)
    if abs((total_alloc + float(unallocated_budget_usd)) - budget) > 0.01:
        errors.append(
            f"Budget mismatch: allocations ({total_alloc}) + unallocated ({unallocated_budget_usd}) != budget ({budget})"
        )

    scope_map = {s["scope_id"]: s for s in evidence.get("scopes", [])}
    deliv_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in evidence.get("computed_deliveries", []):
        deliv_by_key.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    scope_spend: dict[str, float] = {}
    for alloc in allocations:
        aid = alloc.get("ad_variant_id")
        scope_obj = alloc.get("scope") or {}
        sid = scope_obj.get("scope_id")
        amt = float(alloc.get("allocation_usd", 0) or 0)

        if amt <= 0:
            errors.append(f"Non-positive allocation {amt} for ({aid}, {sid})")
            continue

        if sid not in scope_map:
            errors.append(f"Unknown scope_id {sid} for case {req['case_id']}")
            continue

        sc = scope_map[sid]
        if not sc.get("eligible"):
            errors.append(f"Funded ineligible scope {sid}")

        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
        if sc.get("max_spend_usd") is not None and scope_spend[sid] > sc["max_spend_usd"] + 0.01:
            errors.append(
                f"Scope {sid} total allocation {scope_spend[sid]} exceeds scope max_spend_usd {sc['max_spend_usd']}"
            )

        matched_delivs = deliv_by_key.get((aid, sid), [])
        for d in matched_delivs:
            sec = d.get("secondary", {})
            if sec.get("meets_limit") is False:
                errors.append(
                    f"Funded ({aid}, {sid}) failed secondary limit: {sec.get('value')} {sec.get('operator')} {sec.get('limit')}"
                )
            eff_cap = d.get("effective_max_spend_usd")
            if eff_cap is not None and amt > eff_cap + 0.01:
                errors.append(
                    f"Funded ({aid}, {sid}) allocation {amt} exceeds effective_max_spend_usd {eff_cap}"
                )
            lim = d.get("ad_limit")
            if lim:
                if lim.get("remaining_capacity") == 0:
                    errors.append(f"Funded ({aid}, {sid}) has remaining_capacity == 0 ({lim.get('limit_id')})")
                reason_low = (lim.get("reason") or "").lower()
                if ("indivisible" in reason_low or "no partial" in reason_low) and lim.get("max_spend_usd") is not None:
                    req_amt = float(lim["max_spend_usd"])
                    if abs(amt - req_amt) > 0.01:
                        errors.append(
                            f"Funded ({aid}, {sid}) allocation {amt} violates indivisible block price {req_amt} ({lim.get('limit_id')})"
                        )

    q_low = (req.get("question") or "").lower()
    if "at most one" in q_low and any(k in q_low for k in ("block", "reservation", "alternative")):
        if len(allocations) > 1:
            errors.append(f"Question restricts booking to at most one block/reservation, got {len(allocations)} allocations")

    return errors


def tool_allowed_source_ids(evidence: dict[str, Any]) -> set[str]:
    """Return the complete set of valid, cutoff-safe source_ids belonging to this case."""
    req = evidence["request"]
    allowed: set[str] = {req["case_id"], req["campaign_id"]}
    for s in evidence.get("scopes", []):
        allowed.add(s["scope_id"])
    for a in evidence.get("ads", []):
        allowed.add(a["ad_id"])
    for d in evidence.get("computed_deliveries", []):
        allowed.add(d["delivery_id"])
        if d.get("outcome_report"):
            allowed.add(d["outcome_report"]["report_id"])
        if d.get("secondary_report"):
            allowed.add(d["secondary_report"]["report_id"])
        for fr in d.get("funnel_reports", []):
            allowed.add(fr["report_id"])
    for pd in evidence.get("peer_deliveries", []):
        allowed.add(pd["delivery_id"])
        if pd.get("scope") and pd["scope"].get("scope_id"):
            allowed.add(pd["scope"]["scope_id"])
        for r in pd.get("outcome_reports", []):
            allowed.add(r["report_id"])
        for r in pd.get("secondary_reports", []):
            allowed.add(r["report_id"])
        for v in pd.get("video_segments", []):
            allowed.add(v["segment_report_id"])
    for lim in evidence.get("all_ad_limits", []):
        allowed.add(lim["limit_id"])
    for ab in evidence.get("ab_tests", []):
        allowed.add(ab["comparison_id"])
        allowed.add(ab["arm_id"])
        allowed.add(ab["delivery_id"])
    for rid in evidence.get("ab_extra_report_ids", []):
        allowed.add(rid)
    for v in evidence.get("video_segment_metrics", []):
        allowed.add(v["segment_report_id"])
    return allowed
