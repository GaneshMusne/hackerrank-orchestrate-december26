"""Deterministic SQLite & brief retrieval layer with strict as_of cutoff enforcement."""

from __future__ import annotations

import csv
import glob
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_PARENT_DATASET = Path(__file__).resolve().parent.parent / "dataset"
DEFAULT_DATASET_DIR = _PARENT_DATASET if _PARENT_DATASET.exists() else Path.cwd() / "dataset"


@dataclass(frozen=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


def _to_float_or_none(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    return float(val)


def load_requests(csv_path: Path) -> list[MarketingRequest]:
    """Load marketing requests from a CSV file."""
    requests: list[MarketingRequest] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"],
                    campaign_id=row["campaign_id"],
                    question=row["question"],
                    as_of=row["as_of"],
                    decision_deadline=row["decision_deadline"],
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"],
                    success_event=row["success_event"],
                    outcome_value_usd=_to_float_or_none(row.get("outcome_value_usd")),
                    incentive_cost_usd=_to_float_or_none(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"],
                    secondary_operator=row["secondary_operator"],
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests


def load_campaign_briefs(briefs_dir: Path) -> dict[str, str]:
    """Load all campaign brief markdown files keyed by campaign_id."""
    briefs: dict[str, str] = {}
    pattern = re.compile(r"\*\*Campaign ID\*\*\s+`(campaign_\d+)`")
    for path_str in sorted(glob.glob(str(briefs_dir / "*.md"))):
        text = Path(path_str).read_text(encoding="utf-8")
        match = pattern.search(text)
        if match:
            briefs[match.group(1)] = text
    return briefs


class DatasetStore:
    """Read-only interface to the 8 SQLite databases and campaign briefs."""

    def __init__(self, dataset_dir: Path = DEFAULT_DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs = load_campaign_briefs(self.dataset_dir / "campaign_briefs")
        self._conns: dict[str, sqlite3.Connection] = {}

    def _conn(self, db_name: str) -> sqlite3.Connection:
        if db_name not in self._conns:
            db_path = self.dataset_dir / f"{db_name}.sqlite"
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conns[db_name] = conn
        return self._conns[db_name]

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        rows = self._conn(db_name).execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        return self._query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self._query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) "
            f"AND delivery_date <= ? ORDER BY delivery_id",
            (*scope_ids, as_of),
        )

    def get_outcome_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) "
            f"AND reported_on <= ? ORDER BY delivery_id, event, reported_on DESC",
            (*delivery_ids, as_of),
        )

    def get_secondary_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) "
            f"AND reported_on <= ? ORDER BY delivery_id, metric, reported_on DESC",
            (*delivery_ids, as_of),
        )

    def get_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self._query(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) "
            f"AND reported_on <= ? ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC",
            (*scope_ids, as_of),
        )

    def get_ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_rows = self._query(
            "ab_tests",
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({placeholders}) "
            f"AND reported_on <= ?",
            (*delivery_ids, as_of),
        )
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_placeholders = ",".join("?" for _ in comp_ids)
        return self._query(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({c_placeholders}) "
            f"AND reported_on <= ? ORDER BY comparison_id, arm_id",
            (*comp_ids, as_of),
        )

    def get_video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) "
            f"AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
            (*delivery_ids, as_of),
        )

    def get_ads_for_campaign(self, campaign_id: str, ad_ids: list[str]) -> list[dict[str, Any]]:
        if ad_ids:
            placeholders = ",".join("?" for _ in ad_ids)
            return self._query(
                "ads",
                f"SELECT * FROM ads WHERE campaign_id = ? OR ad_id IN ({placeholders}) ORDER BY ad_id",
                (campaign_id, *ad_ids),
            )
        return self._query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        )

    def build_case_evidence(self, req: MarketingRequest) -> dict[str, Any]:
        """Assemble the complete, cutoff-safe evidence packet for a single request."""
        scopes = self.get_case_scopes(req.case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        scope_map = {s["scope_id"]: s for s in scopes}

        deliveries = self.get_deliveries(scope_ids, req.as_of)
        delivery_ids = [d["delivery_id"] for d in deliveries]

        outcome_rows = self.get_outcome_reports(delivery_ids, req.as_of)
        secondary_rows = self.get_secondary_reports(delivery_ids, req.as_of)
        ad_limits = self.get_ad_limits(scope_ids, req.as_of)
        ab_tests = self.get_ab_tests(delivery_ids, req.as_of)
        video_segments = self.get_video_segments(delivery_ids, req.as_of)

        # Include any extra delivery_ids referenced in ab_tests (e.g. cross-case arm)
        ab_deliv_ids = [r["delivery_id"] for r in ab_tests if r["delivery_id"] not in delivery_ids]
        if ab_deliv_ids:
            placeholders = ",".join("?" for _ in ab_deliv_ids)
            extra_delivs = self._query(
                "delivery_report",
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders}) AND delivery_date <= ?",
                (*ab_deliv_ids, req.as_of),
            )
            extra_outcomes = self.get_outcome_reports(ab_deliv_ids, req.as_of)
            extra_secondary = self.get_secondary_reports(ab_deliv_ids, req.as_of)
        else:
            extra_delivs, extra_outcomes, extra_secondary = [], [], []

        all_ad_ids = sorted(
            {d["ad_id"] for d in deliveries + extra_delivs}
            | {lim["ad_id"] for lim in ad_limits}
        )
        ads = self.get_ads_for_campaign(req.campaign_id, all_ad_ids)

        # Retrieve peer benchmark deliveries (case_scopes.case_id IS NULL) or explicit delivery_XXXX mentions
        peer_ad_ids = [a["ad_id"] for a in ads if a.get("ad_source") == "peer"]
        explicit_deliv_ids = re.findall(r"\bdelivery_\d+\b", req.question)
        known_delivs = set(delivery_ids) | set(ab_deliv_ids)
        peer_delivs_raw: list[dict[str, Any]] = []
        if peer_ad_ids:
            ph = ",".join("?" for _ in peer_ad_ids)
            peer_delivs_raw.extend(
                self._query(
                    "delivery_report",
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*peer_ad_ids, req.as_of),
                )
            )
        missing_explicit = [did for did in explicit_deliv_ids if did not in known_delivs and all(p["delivery_id"] != did for p in peer_delivs_raw)]
        if missing_explicit:
            ph = ",".join("?" for _ in missing_explicit)
            peer_delivs_raw.extend(
                self._query(
                    "delivery_report",
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*missing_explicit, req.as_of),
                )
            )
        # Keep only deliveries not already in client scopes
        seen_pd = set(known_delivs)
        peer_delivs_filtered = []
        for pd in peer_delivs_raw:
            if pd["delivery_id"] not in seen_pd:
                seen_pd.add(pd["delivery_id"])
                peer_delivs_filtered.append(pd)

        peer_deliveries: list[dict[str, Any]] = []
        if peer_delivs_filtered:
            pd_ids = [p["delivery_id"] for p in peer_delivs_filtered]
            pd_scope_ids = sorted({p["scope_id"] for p in peer_delivs_filtered})
            sc_ph = ",".join("?" for _ in pd_scope_ids)
            pd_scopes = {
                s["scope_id"]: s
                for s in self._query(
                    "case_scopes",
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({sc_ph})",
                    tuple(pd_scope_ids),
                )
            }
            pd_outcomes = self.get_outcome_reports(pd_ids, req.as_of)
            pd_secondary = self.get_secondary_reports(pd_ids, req.as_of)
            pd_vsegs = self.get_video_segments(pd_ids, req.as_of)

            latest_pd_out: dict[tuple[str, str], dict[str, Any]] = {}
            for r in pd_outcomes:
                latest_pd_out.setdefault((r["delivery_id"], r["event"]), r)
            latest_pd_sec: dict[tuple[str, str], dict[str, Any]] = {}
            for r in pd_secondary:
                latest_pd_sec.setdefault((r["delivery_id"], r["metric"]), r)

            for pd in peer_delivs_filtered:
                pdid = pd["delivery_id"]
                psc = pd_scopes.get(pd["scope_id"], {})
                out_list = [r for (rdid, _), r in latest_pd_out.items() if rdid == pdid]
                sec_list = [r for (rdid, _), r in latest_pd_sec.items() if rdid == pdid]
                vseg_list = [v for v in pd_vsegs if v["delivery_id"] == pdid]
                peer_deliveries.append(
                    {
                        "delivery_id": pdid,
                        "ad_id": pd["ad_id"],
                        "scope": psc,
                        "delivery_date": pd["delivery_date"],
                        "spend_usd": pd["spend_usd"],
                        "impressions": pd["impressions"],
                        "clicks": pd["clicks"],
                        "interactions": pd["interactions"],
                        "video_starts": pd["video_starts"],
                        "outcome_reports": out_list,
                        "secondary_reports": sec_list,
                        "video_segments": vseg_list,
                    }
                )

        # Latest outcome/secondary snapshot per (delivery_id, event/metric)
        latest_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
        for row in outcome_rows + extra_outcomes:
            key = (row["delivery_id"], row["event"])
            if key not in latest_outcomes:
                latest_outcomes[key] = row

        latest_secondary: dict[tuple[str, str], dict[str, Any]] = {}
        for row in secondary_rows + extra_secondary:
            key = (row["delivery_id"], row["metric"])
            if key not in latest_secondary:
                latest_secondary[key] = row

        # Effective ad_limits per (scope_id, ad_id) where effective_on <= as_of
        effective_limits: dict[tuple[str, str], dict[str, Any]] = {}
        for lim in ad_limits:
            if lim["effective_on"] <= req.as_of:
                key = (lim["scope_id"], lim["ad_id"])
                if key not in effective_limits:
                    effective_limits[key] = lim

        # Compute per-delivery metrics
        computed_deliveries = []
        for d in deliveries:
            did = d["delivery_id"]
            sid = d["scope_id"]
            aid = d["ad_id"]
            scope_info = scope_map[sid]

            out_rep = latest_outcomes.get((did, req.success_event))
            sec_rep = latest_secondary.get((did, req.secondary_metric))

            outcomes_count = out_rep["count"] if out_rep else None
            primary_metric = _compute_primary(req, d["spend_usd"], outcomes_count, out_rep)
            secondary_metric = _compute_secondary(req, sec_rep)

            # Effective spend cap: min of scope cap and active ad_limit cap (if present)
            scope_cap = scope_info.get("max_spend_usd")
            ad_lim = effective_limits.get((sid, aid))
            ad_cap = ad_lim.get("max_spend_usd") if ad_lim else None
            caps = [c for c in (scope_cap, ad_cap) if c is not None]
            effective_cap = min(caps) if caps else None

            funnel_reports = [
                r for (rdid, _), r in latest_outcomes.items()
                if rdid == did and r["stage"] == "funnel"
            ]

            computed_deliveries.append(
                {
                    "delivery_id": did,
                    "ad_id": aid,
                    "scope_id": sid,
                    "region": scope_info.get("region"),
                    "country": scope_info.get("country"),
                    "eligible": bool(scope_info.get("eligible")),
                    "delivery_date": d["delivery_date"],
                    "spend_usd": d["spend_usd"],
                    "impressions": d["impressions"],
                    "clicks": d["clicks"],
                    "interactions": d["interactions"],
                    "video_starts": d["video_starts"],
                    "qualifying_outcomes": outcomes_count,
                    "outcome_report": out_rep,
                    "funnel_reports": funnel_reports,
                    "secondary_report": sec_rep,
                    "primary": primary_metric,
                    "secondary": secondary_metric,
                    "scope_max_spend_usd": scope_cap,
                    "ad_limit": ad_lim,
                    "effective_max_spend_usd": effective_cap,
                }
            )

        return {
            "request": {
                "case_id": req.case_id,
                "campaign_id": req.campaign_id,
                "question": req.question,
                "as_of": req.as_of,
                "decision_deadline": req.decision_deadline,
                "budget_usd": req.budget_usd,
                "objective": req.objective,
                "success_event": req.success_event,
                "outcome_value_usd": req.outcome_value_usd,
                "incentive_cost_usd": req.incentive_cost_usd,
                "secondary_metric": req.secondary_metric,
                "secondary_operator": req.secondary_operator,
                "secondary_limit_pct": req.secondary_limit_pct,
            },
            "campaign_brief": self.briefs.get(req.campaign_id, ""),
            "scopes": scopes,
            "computed_deliveries": computed_deliveries,
            "peer_deliveries": peer_deliveries,
            "all_ad_limits": ad_limits,
            "ab_tests": ab_tests,
            "ab_extra_report_ids": [r["report_id"] for r in extra_outcomes + extra_secondary],
            "video_segment_metrics": video_segments,
            "ads": ads,
        }


def _compute_primary(
    req: MarketingRequest,
    spend_usd: float,
    outcomes: int | None,
    out_rep: dict[str, Any] | None,
) -> dict[str, Any]:
    obj = req.objective
    if obj == "cost_per_outcome":
        unit = "USD"
        if out_rep is None:
            return {"name": obj, "value": None, "unit": unit, "status": "unavailable"}
        if outcomes is None:
            return {"name": obj, "value": None, "unit": unit, "status": "pending"}
        if outcomes == 0:
            return {"name": obj, "value": None, "unit": unit, "status": "unavailable"}
        return {"name": obj, "value": round(spend_usd / outcomes, 2), "unit": unit, "status": "confirmed"}

    if obj == "max_confirmed_outcomes":
        unit = "count"
        if out_rep is None:
            return {"name": obj, "value": None, "unit": unit, "status": "unavailable"}
        if outcomes is None:
            return {"name": obj, "value": None, "unit": unit, "status": "pending"}
        return {"name": obj, "value": int(outcomes), "unit": unit, "status": "confirmed"}

    if obj == "net_value":
        unit = "USD"
        if out_rep is None:
            return {"name": obj, "value": None, "unit": unit, "status": "unavailable"}
        if outcomes is None:
            return {"name": obj, "value": None, "unit": unit, "status": "pending"}
        val_per_outcome = req.outcome_value_usd or 0.0
        inc_cost = req.incentive_cost_usd or 0.0
        net = round(outcomes * (val_per_outcome - inc_cost) - spend_usd, 2)
        return {"name": obj, "value": net, "unit": unit, "status": "confirmed"}

    return {"name": obj, "value": None, "unit": "unknown", "status": "unavailable"}


def _compute_secondary(req: MarketingRequest, sec_rep: dict[str, Any] | None) -> dict[str, Any]:
    base = {
        "name": req.secondary_metric,
        "value": None,
        "unit": "percent",
        "status": "unavailable",
        "operator": req.secondary_operator,
        "limit": req.secondary_limit_pct,
        "meets_limit": None,
    }
    if sec_rep is None:
        return base
    num = sec_rep["numerator"]
    den = sec_rep["denominator"]
    if num is None:
        base["status"] = "pending"
        return base
    if den is None or den == 0:
        base["status"] = "unavailable"
        return base
    pct = round((num / den) * 100.0, 2)
    if req.secondary_operator == "<=":
        meets = pct <= req.secondary_limit_pct
    elif req.secondary_operator == ">=":
        meets = pct >= req.secondary_limit_pct
    else:
        meets = None
    base["value"] = pct
    base["status"] = "confirmed"
    base["meets_limit"] = meets
    return base
