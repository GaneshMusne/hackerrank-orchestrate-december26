"""Evaluator for generated campaign plans across Evidence, Reasoning, and Decision."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
_PARENT_ROOT = CODE_DIR.parent
REPO_ROOT = _PARENT_ROOT if (_PARENT_ROOT / "dataset").exists() else Path.cwd()
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_layer import DatasetStore, MarketingRequest, load_requests  # noqa: E402
from tools import tool_allowed_source_ids, tool_check_allocation_invariants  # noqa: E402


def evaluate_case(
    req: MarketingRequest,
    row: dict[str, str],
    store: DatasetStore,
    traces_dir: Path,
) -> dict[str, Any]:
    """Evaluate a single output.csv row on Evidence, Reasoning, and Decision."""
    evidence = store.build_case_evidence(req)
    ev_issues: list[str] = []
    reason_issues: list[str] = []
    dec_issues: list[str] = []

    try:
        allocations = json.loads(row["allocations_json"])
        unallocated = float(row["unallocated_budget_usd"])
        decision_metrics = json.loads(row["decision_metrics_json"])
        creative_recs = json.loads(row["creative_recommendations_json"])
        comparisons = json.loads(row["comparisons_json"])
        evidence_refs = json.loads(row["evidence_refs_json"])
        rationale = row["rationale"]
    except Exception as exc:  # noqa: BLE001
        return {
            "case_id": req.case_id,
            "verdict": "FAIL",
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "reason": f"Malformed JSON/CSV row: {exc}",
            "steps": "parse_row",
        }

    # 1. Evidence checks
    if not evidence_refs:
        ev_issues.append("Empty evidence_refs_json")
    else:
        allowed_ids = tool_allowed_source_ids(evidence)
        for er in evidence_refs:
            sid = er.get("source_id") if isinstance(er, dict) else None
            if not sid or sid not in allowed_ids:
                ev_issues.append(f"Invalid or out-of-scope source_id '{sid}'")
    trace_path = traces_dir / f"{req.case_id}.json"
    if not trace_path.exists():
        ev_issues.append("Missing agent trace file")

    # 2. Reasoning checks (metric accuracy vs deterministic data_layer)
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in evidence["computed_deliveries"]:
        by_key.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    for dm in decision_metrics:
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
                exp = candidates[0]
                reason_issues.append(
                    f"Metric mismatch for ({aid},{sid}): got primary={got_p}/sec={got_s}, "
                    f"expected one of {[(c['primary']['value'], c['secondary']['value']) for c in candidates]}"
                )

    if not rationale.strip():
        reason_issues.append("Empty rationale")

    # 3. Decision checks (budget, eligibility, caps, secondary limits)
    dec_issues.extend(tool_check_allocation_invariants(evidence, allocations, unallocated))

    ev_ok = len(ev_issues) == 0
    reason_ok = len(reason_issues) == 0
    dec_ok = len(dec_issues) == 0
    verdict = "PASS" if (ev_ok and reason_ok and dec_ok) else "FAIL"
    all_notes = ev_issues + reason_issues + dec_issues
    reason_text = "All evidence, reasoning, and decision checks passed." if verdict == "PASS" else "; ".join(all_notes)

    return {
        "case_id": req.case_id,
        "verdict": verdict,
        "evidence_ok": ev_ok,
        "reasoning_ok": reason_ok,
        "decision_ok": dec_ok,
        "reason": reason_text,
        "steps": "get_case_evidence -> get_creative_context -> llm_plan -> verifier",
    }


def write_evaluation_md(results: list[dict[str, Any]], out_path: Path) -> None:
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    failed = len(results) - passed
    lines = [
        "# Evaluation Report",
        "",
        f"- **Total scored cases:** {len(results)}",
        f"- **Passed:** {passed}",
        f"- **Failed:** {failed}",
        "",
        "| case_id | verdict | evidence | reasoning | decision | steps | reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r['case_id']} | {r['verdict']} | "
            f"{'PASS' if r['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | "
            f"{'PASS' if r['decision_ok'] else 'FAIL'} | "
            f"{r['steps']} | {r['reason'].replace('|', '/')} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_usage_report_md(summary_path: Path, out_path: Path) -> None:
    if not summary_path.exists():
        out_path.write_text("# Token Usage and Cost Report\n\nNo usage_summary.json found.\n", encoding="utf-8")
        return
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests in run:** {s['num_requests']}",
        f"- **Total model calls:** {s['total_calls']}",
        f"- **Total input tokens:** {s['total_input_tokens']:,}",
        f"- **Total output tokens:** {s['total_output_tokens']:,}",
        f"- **Total tokens:** {s['total_tokens']:,}",
        f"- **Average tokens per request:** {s['avg_tokens_per_request']:,}",
        f"- **Estimated total cost (USD):** ${s['estimated_total_cost_usd']:.6f}",
        f"- **Estimated cost per request (USD):** ${s['estimated_cost_per_request_usd']:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, m in s.get("by_model", {}).items():
        lines.append(
            f"| Google Gemini | `{model_name}` | {m['calls']} | {m['input_tokens']:,} | "
            f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.6f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated output.csv")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--requests", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "output.csv")
    args = parser.parse_args()

    req_path = args.requests or (args.dataset / "marketing_requests.csv")
    reqs = load_requests(req_path)
    with args.csv.open("r", encoding="utf-8", newline="") as f:
        rows_by_id = {r["case_id"]: r for r in csv.DictReader(f)}

    store = DatasetStore(args.dataset)
    try:
        results = []
        for req in reqs:
            row = rows_by_id.get(req.case_id)
            if row is None:
                results.append(
                    {
                        "case_id": req.case_id,
                        "verdict": "FAIL",
                        "evidence_ok": False,
                        "reasoning_ok": False,
                        "decision_ok": False,
                        "reason": "Missing row in output CSV",
                        "steps": "lookup_row",
                    }
                )
            else:
                results.append(evaluate_case(req, row, store, CODE_DIR / "traces"))
    finally:
        store.close()

    write_evaluation_md(results, EVAL_DIR / "evaluation.md")
    write_usage_report_md(CODE_DIR / "traces" / "usage_summary.json", EVAL_DIR / "usage_report.md")
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    print(f"Evaluated {len(results)} cases: {passed} PASS, {len(results) - passed} FAIL")


if __name__ == "__main__":
    main()
