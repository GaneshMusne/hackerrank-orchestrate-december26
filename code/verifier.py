"""Deterministic verifier for generated campaign plans."""

from __future__ import annotations

from typing import Any

from tools import tool_allowed_source_ids, tool_check_allocation_invariants


def verify_plan(evidence: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    """Return a list of invariant/schema error strings; empty list means valid."""
    errors: list[str] = []

    required_keys = (
        "allocations",
        "unallocated_budget_usd",
        "decision_metrics",
        "creative_recommendations",
        "comparisons",
        "evidence_refs",
        "rationale",
    )
    for k in required_keys:
        if k not in plan:
            errors.append(f"Missing required key: {k}")

    if errors:
        return errors

    allocations = plan["allocations"]
    unallocated = plan["unallocated_budget_usd"]
    if not isinstance(allocations, list):
        errors.append("allocations must be a list")
    elif not isinstance(unallocated, (int, float)):
        errors.append("unallocated_budget_usd must be numeric")
    else:
        errors.extend(tool_check_allocation_invariants(evidence, allocations, float(unallocated)))

    if not isinstance(plan["decision_metrics"], list):
        errors.append("decision_metrics must be a list")
    else:
        by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in evidence.get("computed_deliveries", []):
            by_key.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
        for dm in plan["decision_metrics"]:
            aid = dm.get("ad_variant_id")
            sid = (dm.get("scope") or {}).get("scope_id")
            if (aid, sid) in by_key:
                candidates = by_key[(aid, sid)]
                got_p = (dm.get("primary") or {}).get("value")
                got_s = (dm.get("secondary") or {}).get("value")
                matched_any = False
                for exp in candidates:
                    exp_p = exp["primary"]["value"]
                    exp_s = exp["secondary"]["value"]
                    p_ok = exp_p is None or got_p is None or abs(float(got_p) - float(exp_p)) <= 0.05
                    s_ok = exp_s is None or got_s is None or abs(float(got_s) - float(exp_s)) <= 0.05
                    if p_ok and s_ok:
                        matched_any = True
                        break
                if not matched_any:
                    errors.append(
                        f"decision_metrics mismatch for ({aid},{sid}): got primary={got_p}/sec={got_s}"
                    )
    if not isinstance(plan["creative_recommendations"], list):
        errors.append("creative_recommendations must be a list")
    if not isinstance(plan["comparisons"], list):
        errors.append("comparisons must be a list")
    else:
        for idx, comp in enumerate(plan["comparisons"]):
            for lf in ("arms", "varied", "held_fixed"):
                if not isinstance(comp.get(lf), list):
                    errors.append(f"comparisons[{idx}].{lf} must be a list of strings")

    if not isinstance(plan["evidence_refs"], list) or len(plan["evidence_refs"]) == 0:
        errors.append("evidence_refs must be a non-empty list")
    else:
        allowed_ids = tool_allowed_source_ids(evidence)
        for idx, er in enumerate(plan["evidence_refs"]):
            sid = er.get("source_id") if isinstance(er, dict) else None
            if not sid or sid not in allowed_ids:
                errors.append(
                    f"evidence_refs[{idx}].source_id '{sid}' is not a valid cutoff-safe ID for this case"
                )

    if not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        errors.append("rationale must be a non-empty string")

    return errors
