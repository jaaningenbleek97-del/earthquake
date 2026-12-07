"""Issue, archive, and auto-score Strategy Desk cards (especially 3-day cards) across all 144 strategies."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from eqpred.eval.decluster import LABEL_V2, fresh_hits
from eqpred.eval.evalues import e_process
from eqpred.eval.honest import week_mask
from eqpred.eval.skill import information_gain
from eqpred.eval.strategy_desk import (
    DEFAULT_TAPE,
    LABELS,
    STRATEGIES,
    STRATEGY_CATEGORIES,
    TAPE_FOR_LABEL,
    _best_factor,
    _gain,
    _predict,
    all_strategies,
    load_tape,
    resolve_strategy,
    strategy_category,
)
from eqpred.eval.strategy_signals import build_strategy_signals, load_strategy_signals
from eqpred.eval.vote_freeze import reporting_lag
from eqpred.ingest.run import effective_catalog_end, latest_raw
from eqpred.paths import data_dir
from eqpred.records import iso
from eqpred.regions import REGIONS, canonical_region_key
from eqpred.safe_io import file_lock, write_json
from eqpred.stamp import parse_utc, utc_ts


def cards_dir(root: Path | None = None) -> Path:
    folder = data_dir(root) / "eval" / "strategy_cards"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def ledger_path(root: Path | None = None) -> Path:
    return cards_dir(root) / "ledger.jsonl"


def latest_cards_path(horizon: int = 3, root: Path | None = None) -> Path:
    return cards_dir(root) / f"latest_{int(horizon)}d.json"


def score_path(root: Path | None = None) -> Path:
    return cards_dir(root) / "score.json"


def _plain_chance(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "—"
    pct = p * 100.0
    if pct < 1.0:
        return "less than 1 in 100"
    return f"{round(pct):g} in 100"


def _read_ledger(root: Path | None = None) -> list[dict[str, Any]]:
    path = ledger_path(root)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        out.append(json.loads(line))
    return out


def _card_key(card: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        str(card.get("strategy") or ""),
        int(card.get("horizon_days") or 0),
        str(card.get("region") or ""),
        str(card.get("issue_day") or ""),
    )


def issue_strategy_cards(
    horizon: int = 3,
    strategies: Sequence[str] | None = None,
    tape_name: str | None = None,
    issue_day: str | None = None,
    root: Path | None = None,
    min_gap_days: int = 0,
) -> dict[str, Any]:
    """Generate today's cards across all registered Strategy Desk rules & signals, appending new rows to the ledger."""
    from eqpred.eval.saved_strategies import _cards as build_tape_cards

    horizon = int(horizon)
    req_tape = tape_name or TAPE_FOR_LABEL[2]
    tape = load_tape(root, name=req_tape) or load_tape(root, name=DEFAULT_TAPE)
    if tape is None:
        raise FileNotFoundError(f"Strategy tape {req_tape!r} is not built yet.")

    meta = tape["meta"]
    if str(horizon) not in (meta.get("horizons") or {}):
        raise ValueError(f"Horizon {horizon}d is missing from tape {tape['requested_name']!r}.")

    if load_strategy_signals(root) is None:
        build_strategy_signals(root=root, tape_name=tape["requested_name"])

    built, matrix, days = build_tape_cards(horizon, tape["npz"], meta, root=root)
    if len(days) == 0:
        raise ValueError("Tape has zero calendar days.")

    if issue_day:
        req_ts = utc_ts(issue_day).normalize()
        idx_cand = int(np.searchsorted(days, req_ts, side="right")) - 1
        target_idx = max(0, min(idx_cand, len(days) - 1))
    else:
        target_idx = len(days) - 1
    actual_issue = days[target_idx]
    actual_day_str = actual_issue.date().isoformat()
    valid_from = iso(actual_issue)
    valid_to = iso(actual_issue + pd.Timedelta(days=horizon))
    now_iso = iso(datetime.now(timezone.utc))

    wanted_set = set(strategies) if strategies is not None else None
    strategy_list = [(sid, lbl) for sid, lbl in all_strategies(root) if wanted_set is None or sid in wanted_set]

    if int(min_gap_days) > 0:
        existing_rows = _read_ledger(root)
        prior_days = [
            utc_ts(str(row["issue_day"])).normalize()
            for row in existing_rows
            if int(row.get("horizon_days") or 0) == horizon
            and row.get("issue_day")
            and (wanted_set is None or row.get("strategy") in wanted_set)
        ]
        if prior_days:
            latest_existing = max(prior_days)
            delta_days = int((actual_issue.normalize() - latest_existing) / pd.Timedelta(days=1))
            if 0 <= delta_days < int(min_gap_days):
                return {
                    "issued_at": now_iso,
                    "issue_day": actual_day_str,
                    "horizon_days": horizon,
                    "tape": tape["requested_name"],
                    "n_strategies": len(strategy_list),
                    "n_cards": 0,
                    "n_appended": 0,
                    "skipped_gap": True,
                    "last_issue_day": latest_existing.date().isoformat(),
                    "cards": [],
                }

    # Prepare default optimal shrink/odds factors once from bundle.
    bundle = [{"model": c["model"], "c": c["c"], "y": c["y"], "val": c["val"]} for c in built]
    default_shrink = _best_factor("shrink", bundle)
    default_odds = _best_factor("odds", bundle)

    exam_mask = week_mask(
        np.asarray(days >= pd.Timestamp(meta.get("holdout_start") or "2009-01-01", tz="UTC"))
        & np.asarray(days + pd.Timedelta(days=horizon) <= days[-1]),
        stride=horizon,
        fallback=False,
    )

    cards: list[dict[str, Any]] = []

    for sid, label in strategy_list:
        kind, share, n0, lag = resolve_strategy(sid, 0.2, 50.0, 0)
        sk = default_shrink if kind == "shrink" else 1.0
        od = default_odds if kind == "odds" else 1.0
        category = strategy_category(sid, root)
        for card in built:
            card.pop("_mapping_mode", None)
            pred, _check = _predict(
                kind,
                card,
                card["model"],
                matrix,
                sk,
                od,
                share,
                n0,
                5,
                3,
                40,
                lag,
            )
            p_raw = float(pred[target_idx])
            c_raw = float(card["c"][target_idx])
            if not np.isfinite(p_raw) or not np.isfinite(c_raw):
                fin = np.flatnonzero(np.isfinite(pred) & np.isfinite(card["c"]))
                if fin.size == 0:
                    continue
                last_f = int(fin[-1])
                p_raw = float(pred[last_f])
                c_raw = float(card["c"][last_f])
            reh_gain = _gain(pred, card["y"], card["c"], exam_mask)
            cards.append(
                {
                    "card_id": f"{sid}:{horizon}d:{card['region']}:{actual_day_str}",
                    "written_at": now_iso,
                    "issued_at": valid_from,
                    "issue_day": actual_day_str,
                    "valid_from": valid_from,
                    "valid_to": valid_to,
                    "horizon_days": horizon,
                    "strategy": sid,
                    "label": label,
                    "category": category,
                    "region": card["region"],
                    "place": LABELS.get(card["region"], card["region"]),
                    "magnitude_min": float(card["mag"]),
                    "p": round(p_raw, 6),
                    "climatology_p": round(c_raw, 6),
                    "delta_p": round(p_raw - c_raw, 6),
                    "chance_plain": _plain_chance(p_raw),
                    "usual_plain": _plain_chance(c_raw),
                    "mapping_mode": card.get("_mapping_mode") or "core_rule",
                    "rehearsal_gain": None if reh_gain is None else round(float(reh_gain), 4),
                    "tape": tape["requested_name"],
                    "prospective": bool(now_iso[:10] <= actual_day_str),
                }
            )

    lpath = ledger_path(root)
    n_appended = 0
    with file_lock(lpath):
        existing = _read_ledger(root)
        seen = {_card_key(row) for row in existing}
        new_rows = [row for row in cards if _card_key(row) not in seen]
        if new_rows:
            with lpath.open("a", encoding="utf-8") as handle:
                for row in new_rows:
                    handle.write(json.dumps(row) + "\n")
            n_appended = len(new_rows)

    payload = {
        "issued_at": now_iso,
        "issue_day": actual_day_str,
        "horizon_days": horizon,
        "tape": tape["requested_name"],
        "n_strategies": len(strategy_list),
        "n_cards": len(cards),
        "n_appended": n_appended,
        "cards": cards,
    }
    write_json(latest_cards_path(horizon, root), payload)
    return payload


def score_strategy_cards(root: Path | None = None) -> dict[str, Any]:
    """Auto-score every closed card in the Strategy Cards ledger using LABEL_V2 with reporting lag."""
    rows = _read_ledger(root)
    now_iso = iso(datetime.now(timezone.utc))
    if not rows:
        report = {
            "scored_at": now_iso,
            "label_version": LABEL_V2,
            "n": 0,
            "n_closed": 0,
            "n_waiting": 0,
            "n_hits": 0,
            "by_strategy": [],
            "by_region": [],
        }
        write_json(score_path(root), report)
        return report

    quakes = latest_raw("usgs.comcat", root)
    quakes["observed_at"] = parse_utc(quakes["observed_at"])
    catalog_end = effective_catalog_end(quakes, root)

    groups: dict[tuple[str, float, int], list[int]] = {}
    parsed: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        valid_to = utc_ts(row["valid_to"])
        issued_at = utc_ts(row["issued_at"])
        mag = float(row["magnitude_min"])
        horizon = int(row["horizon_days"])
        lag = reporting_lag(mag)
        closed = catalog_end is not None and (valid_to + lag <= catalog_end)
        try:
            rkey: str | None = canonical_region_key(str(row["region"]))
        except KeyError:
            rkey = None
        item = {**row, "closed": bool(closed), "hit": None, "_issued": issued_at, "_rkey": rkey}
        parsed.append(item)
        if closed and rkey in REGIONS:
            groups.setdefault((rkey, mag, horizon), []).append(idx)

    for (rkey, mag, horizon), idxs in groups.items():
        days = pd.DatetimeIndex([parsed[i]["_issued"].normalize() for i in idxs])
        hits = fresh_hits(quakes, REGIONS[rkey], mag, days, horizon, label_version=LABEL_V2)
        for i, h in zip(idxs, hits, strict=True):
            parsed[i]["hit"] = bool(h)

    def _agg(bucket: list[dict[str, Any]], horizon_days: int) -> dict[str, Any]:
        closed_rows = [r for r in bucket if r["closed"] and r["hit"] is not None]
        n_closed = len(closed_rows)
        n_wait = len(bucket) - n_closed
        n_hits = sum(1 for r in closed_rows if r["hit"])
        if n_closed == 0:
            return {
                "n_cards": len(bucket),
                "n_closed": 0,
                "n_waiting": n_wait,
                "n_hits": 0,
                "hit_rate": None,
                "mean_p": float(np.mean([float(r["p"]) for r in bucket])),
                "usual_rate": float(np.mean([float(r["climatology_p"]) for r in bucket])),
                "brier": None,
                "usual_brier": None,
                "information_gain": None,
                "beats_usual": None,
                "e_value": 1.0,
                "log_e": 0.0,
                "max_e": 1.0,
                "n_non_overlap": 0,
                "n_losses": 0,
                "e_status": "neutral",
            }
        p = np.asarray([float(r["p"]) for r in closed_rows], dtype=float)
        c = np.asarray([float(r["climatology_p"]) for r in closed_rows], dtype=float)
        y = np.asarray([1.0 if r["hit"] else 0.0 for r in closed_rows], dtype=float)
        brier = float(np.mean((p - y) ** 2))
        u_brier = float(np.mean((c - y) ** 2))
        ig_raw = information_gain(p, y, c)
        ig = None if ig_raw is None else float(ig_raw)
        issue_days = [str(r.get("issue_day") or str(r.get("issued_at") or "")[:10]) for r in closed_rows]
        e_stats = e_process(p, y, c, horizon_days=horizon_days, issue_days=issue_days)
        return {
            "n_cards": len(bucket),
            "n_closed": n_closed,
            "n_waiting": n_wait,
            "n_hits": n_hits,
            "hit_rate": n_hits / n_closed,
            "mean_p": float(np.mean(p)),
            "usual_rate": float(np.mean(c)),
            "brier": brier,
            "usual_brier": u_brier,
            "information_gain": ig,
            "beats_usual": None if ig is None else bool(brier < u_brier and ig > 0.0),
            **e_stats,
        }

    by_strat_buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    by_reg_buckets: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for r in parsed:
        by_strat_buckets.setdefault((str(r["strategy"]), int(r["horizon_days"])), []).append(r)
        by_reg_buckets.setdefault((str(r["strategy"]), int(r["horizon_days"]), str(r["region"])), []).append(r)

    by_strategy = []
    for (sid, h), bucket in sorted(by_strat_buckets.items()):
        sample = bucket[0]
        by_strategy.append(
            {
                "strategy": sid,
                "label": sample.get("label"),
                "category": sample.get("category"),
                "horizon_days": h,
                **_agg(bucket, h),
            }
        )

    from eqpred.eval.evalues import ebh_adjust

    s3_indices = [i for i, row in enumerate(by_strategy) if int(row.get("horizon_days") or 0) == 3]
    if s3_indices:
        adj_list = ebh_adjust([float(by_strategy[i].get("e_value") or 1.0) for i in s3_indices], alpha=0.05)
        for idx, adj in zip(s3_indices, adj_list, strict=True):
            by_strategy[idx].update(adj)
    for row in by_strategy:
        row.setdefault("e_adj", round(float(row.get("e_value") or 1.0), 4))
        row.setdefault("ebh_discovery", False)

    adj_by_strat_h = {
        (str(row["strategy"]), int(row["horizon_days"])): {
            "e_adj": row["e_adj"],
            "ebh_discovery": bool(row["ebh_discovery"]),
        }
        for row in by_strategy
    }

    by_region = []
    for (sid, h, reg), bucket in sorted(by_reg_buckets.items()):
        sample = bucket[0]
        adj_meta = adj_by_strat_h.get((sid, h), {"e_adj": 1.0, "ebh_discovery": False})
        by_region.append(
            {
                "strategy": sid,
                "label": sample.get("label"),
                "category": sample.get("category"),
                "horizon_days": h,
                "region": reg,
                "place": sample.get("place"),
                "magnitude_min": sample.get("magnitude_min"),
                **_agg(bucket, h),
                **adj_meta,
            }
        )

    n_closed_all = sum(1 for r in parsed if r["closed"])
    n_hits_all = sum(1 for r in parsed if r["closed"] and r["hit"])
    top_e = sorted(by_strategy, key=lambda row: float(row.get("e_value") or 1.0), reverse=True)[:15]
    n_ebh = sum(1 for row in by_strategy if row.get("ebh_discovery"))
    report = {
        "scored_at": now_iso,
        "label_version": LABEL_V2,
        "n": len(parsed),
        "n_closed": n_closed_all,
        "n_waiting": len(parsed) - n_closed_all,
        "n_hits": n_hits_all,
        "n_ebh_discoveries": n_ebh,
        "top_e_values": top_e,
        "by_strategy": by_strategy,
        "by_region": by_region,
    }
    write_json(score_path(root), report)
    return report


def load_strategy_cards_latest(horizon: int = 3, root: Path | None = None) -> dict[str, Any] | None:
    path = latest_cards_path(horizon, root)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_strategy_cards_score(root: Path | None = None) -> dict[str, Any] | None:
    path = score_path(root)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
