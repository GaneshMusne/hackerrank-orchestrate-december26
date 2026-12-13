"""CSV writer adhering strictly to the output.csv contract."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


CSV_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _format_num(val: float | int) -> int | float:
    fval = float(val)
    if fval.is_integer():
        return int(fval)
    return round(fval, 2)


def write_output_csv(plans: list[dict[str, Any]], output_path: Path) -> None:
    """Write campaign plans to output.csv using UTF-8 and LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        for p in plans:
            allocs = [
                {**a, "allocation_usd": _format_num(a["allocation_usd"])}
                for a in p["allocations"]
            ]
            writer.writerow(
                [
                    p["case_id"],
                    _compact_json(allocs),
                    _format_num(p["unallocated_budget_usd"]),
                    _compact_json(p["decision_metrics"]),
                    _compact_json(p["creative_recommendations"]),
                    _compact_json(p["comparisons"]),
                    _compact_json(p["evidence_refs"]),
                    p["rationale"].replace("\r\n", " ").replace("\n", " ").strip(),
                ]
            )
