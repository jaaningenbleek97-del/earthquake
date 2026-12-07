"""Hikurangi-7 / Antigravity review triage — reproduce the four blocking concerns.

Independent local checks of the archived Antigravity review
(`data/eval/research/hikurangi7_antigravity_readback/local_earthquake_tests_review_reply.md`).
Each concern is reproduced with a minimal isolated fixture against the *live*
module under test, and cross-checked against a saved receipt where one exists.

Concerns
--------
1. Outcome clock: a window is labelled by earthquake occurrence time
   (`observed_at`) but closed/certified by an availability/query clock.  Three
   clocks (point-in-time at window close, run-wide ``as_of``, report-clock
   membership) give three different verdicts for one window.
2. Maturity proxy in ``carbon_timing_v2.timing_report``:
   ``max(available_at) - max(available_at - observed_at)`` reduces to
   ``max(observed_at)`` and buys ~0 buffer instead of the reporting lag.  The
   correct closure clock is the successful-query frontier plus the lag.
3. Davidson Significant-Window prefix bound: ``significant_windows`` writes
   ``on[idx-half:idx+half+1]`` and interpolates SPF gaps forward, so the raw
   calendar is not 2-day-causal.  The issued feature is still causal because it
   is shifted by the 40-day SPF publication lag — but the quoted 38-day slack is
   wrong.
4. Synthetic detection-power oracle: one-sided ``refute_edge`` cannot see a
   negative-polarity precursor; the event sample is thinned to isolated events
   and every kept event carries a 100 %-prevalence, fixed 14-day positive bump.

Read-only with respect to live artefacts: no ledger, prediction batch, model,
recipe, schedule or frozen research output is written.  Outputs land only under
``data/eval/research/hikurangi7_antigravity_triage_v1/``.

Run: ``.venv/Scripts/python.exe scripts/research/hikurangi7_antigravity_triage.py``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "eval" / "research" / "hikurangi7_antigravity_triage_v1"
RESEARCH = REPO / "scripts" / "research"

import sys

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(RESEARCH))


def _utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp if stamp.tzinfo is not None else stamp.tz_localize("UTC")


def _quakes(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            {
                "event_id": pd.Series(dtype=str),
                "observed_at": pd.Series(dtype="datetime64[ns, UTC]"),
                "available_at": pd.Series(dtype="datetime64[ns, UTC]"),
                "magnitude": pd.Series(dtype=float),
                "lat": pd.Series(dtype=float),
                "lon": pd.Series(dtype=float),
            }
        )
    for col in ("observed_at", "available_at"):
        frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed")
    frame["magnitude"] = frame["magnitude"].astype(float)
    return frame


# ---------------------------------------------------------------------------
# 1. Outcome clock: occurrence vs availability
# ---------------------------------------------------------------------------


def clock_fixture(late_hours: float = 864.0) -> dict:
    """One window, one in-window event whose first report is late.

    Returns the three defensible verdicts for the *same* window:
    point-in-time at window close, run-wide ``as_of`` (carbon_grading_v2), and
    report-clock membership (catalog_card._as_reported).
    """
    from carbon_grading_v2 import grade_calls
    from eqpred.eval.nearmiss import grade_card
    from eqpred.regions import REGIONS

    issue = _utc("2020-01-01")
    end = issue + pd.Timedelta(days=7)
    observed = _utc("2020-01-06 12:00")
    available = observed + pd.Timedelta(hours=late_hours)
    quakes = _quakes(
        [
            {
                "event_id": "e1",
                "observed_at": observed,
                "available_at": available,
                "magnitude": 5.2,
                "lat": -39.0,
                "lon": 177.0,
                "place": "fixture",
            }
        ]
    )
    calls = [
        {
            "original_id": "clock",
            "region": "hikurangi",
            "issue_day": "2020-01-01",
            "horizon_days": 7,
            "magnitude_min": 5.0,
        }
    ]

    def run(as_of):
        coverage = {
            "coverage_end": _utc(as_of),
            "source_extents": {"usgs.comcat": _utc(as_of)},
        }
        graded = grade_calls(calls, quakes, coverage, verify=False)
        return graded["rows"][0]["first_shock_v2"]

    point_in_time = run(end + pd.Timedelta(hours=24))
    late_knowledge = run(available + pd.Timedelta(hours=1))

    # Report clock: grade_card after _as_reported moves observed_at to available_at.
    report_clock = grade_card(
        {
            "valid_from": issue.isoformat(),
            "valid_to": end.isoformat(),
            "magnitude_min": 5.0,
            "region": REGIONS["hikurangi"],
        },
        pd.DataFrame(
            {
                "observed_at": [available],
                "magnitude": [5.2],
                "lat": [-39.0],
                "lon": [177.0],
            }
        ),
    )["hit"]
    return {
        "window": [issue.isoformat(), end.isoformat()],
        "event": {
            "observed_at": observed.isoformat(),
            "available_at": available.isoformat(),
            "lag_hours": round((available - observed).total_seconds() / 3600.0, 3),
        },
        "as_of_at_window_close_grading": point_in_time,
        "run_wide_as_of_after_publication": late_knowledge,
        "report_clock_membership": "hit" if report_clock else "miss",
        "correct_certified_verdict": "unknown",
        "three_way_disagreement": len(
            {point_in_time, late_knowledge, "hit" if report_clock else "miss"}
        )
        > 1,
    }


def clock_flip_rate_real() -> dict:
    """Real Hikurangi M5+ label flips between occurrence and report clock."""
    from eqpred.catalog import load_comcat
    from eqpred.regions import REGIONS, in_bbox

    com = load_comcat(REPO)
    box = com.loc[in_bbox(com, REGIONS["hikurangi"])].copy()
    box["obs"] = pd.to_datetime(box["observed_at"], utc=True, format="mixed")
    box["av"] = pd.to_datetime(box["available_at"], utc=True, format="mixed")
    box = box.loc[box["magnitude"] >= 5.0]
    frontier = _utc("2026-12-02T18:00:22Z")
    box = box.loc[(box["av"] <= frontier) & (box["obs"] >= _utc("2019-01-01"))]

    def hits(times, starts, horizon):
        t = np.sort(pd.to_datetime(times, utc=True).dt.tz_localize(None).to_numpy())
        s = pd.DatetimeIndex(starts).tz_localize(None).to_numpy()
        e = s + np.timedelta64(int(horizon), "D")
        return (np.searchsorted(t, e, "left") - np.searchsorted(t, s, "left")) > 0

    out = {"events": int(len(box)), "obs_min": str(box["obs"].min()), "obs_max": str(box["obs"].max())}
    for horizon in (7, 30):
        starts = pd.date_range("2019-01-01", "2026-11-30", freq=f"{horizon}D", tz="UTC")
        occ = hits(box["obs"], starts, horizon)
        rep = hits(box["av"], starts, horizon)
        flips = int((occ != rep).sum())
        out[f"h{horizon}"] = {
            "windows": int(len(starts)),
            "occurrence_positives": int(occ.sum()),
            "report_positives": int(rep.sum()),
            "flips": flips,
            "flip_share_of_windows": round(flips / len(starts), 4),
            "flip_share_of_positives": round(flips / max(int(occ.sum()), 1), 4),
            "occurrence_only": int((occ & ~rep).sum()),
            "report_only": int((~occ & rep).sum()),
        }
    lag_h = (box["av"] - box["obs"]).dt.total_seconds() / 3600.0
    out["first_availability_lag_hours"] = {
        "median": float(lag_h.median()),
        "p90": float(lag_h.quantile(0.90)),
        "max": float(lag_h.max()),
        "share_gt_24h": round(float((lag_h > 24.0).mean()), 4),
    }
    return out


def late_version_miss_fixture() -> dict:
    """A real in-window event unavailable at the window's own close.

    A window closed at ``end + 24 h`` is graded ``miss`` by carbon_grading_v2
    because the run-wide ``as_of`` excludes the event — the correct verdict is
    ``unknown``, not ``miss``.
    """
    from carbon_grading_v2 import grade_calls

    quakes = _quakes(
        [
            {
                "event_id": "late",
                "observed_at": "2020-01-06 12:00",
                "available_at": "2020-02-10 12:00",
                "magnitude": 5.2,
                "lat": -39.0,
                "lon": 177.0,
            }
        ]
    )
    calls = [
        {
            "original_id": "late",
            "region": "hikurangi",
            "issue_day": "2020-01-01",
            "horizon_days": 7,
            "magnitude_min": 5.0,
        }
    ]
    coverage = {
        "coverage_end": _utc("2020-01-20"),
        "source_extents": {"usgs.comcat": _utc("2020-01-20")},
    }
    row = grade_calls(calls, quakes, coverage, verify=False)["rows"][0]
    return {
        "maturity_reason": row["maturity"]["reason"],
        "verdict_when_graded_before_publication": row["first_shock_v2"],
        "correct_verdict": "unknown",
        "false_miss": row["first_shock_v2"] == "miss",
    }


def coverage_clock_fixture() -> dict:
    """``coverage_end = min(observed_max, queried_through)`` uses the last event."""
    observed_max = _utc("2020-01-10 00:00")
    queried = _utc("2020-01-12 00:00")
    return {
        "observed_max": observed_max.isoformat(),
        "queried_through": queried.isoformat(),
        "carbon_style_coverage_end": min(observed_max, queried).isoformat(),
        "query_frontier": queried.isoformat(),
        "lost_hours_in_a_quiet_tail": round((queried - min(observed_max, queried)).total_seconds() / 3600.0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Canceling maturity proxy
# ---------------------------------------------------------------------------


def maturity_proxy_fixture() -> dict:
    """Reproduce ``max(available) - max(available - observed) == max(observed)``."""
    from carbon_timing_v2 import maturity_mask

    observed = pd.date_range("2020-01-01", "2020-01-10", freq="1D", tz="UTC")
    lag_days = 2.0
    available = observed + pd.Timedelta(days=lag_days)
    avail_end = available.max()
    measured_lag = float((available - observed).total_seconds().max() / 86400.0)
    conservative_end = avail_end - pd.Timedelta(days=measured_lag)
    starts = pd.DatetimeIndex(["2019-12-11", "2019-12-12", "2019-12-13"], tz="UTC")
    buggy = maturity_mask(starts, conservative_end, horizon=30)
    # Correct closure: the successful query frontier, less the reporting lag.
    frontier = _utc("2020-01-10 12:00")
    correct = maturity_mask(starts, frontier, horizon=30, availability_lag_days=lag_days)
    return {
        "max_observed": observed.max().isoformat(),
        "max_available": avail_end.isoformat(),
        "measured_lag_days": measured_lag,
        "conservative_end": conservative_end.isoformat(),
        "cancels_to_max_observed": bool(conservative_end == observed.max()),
        "buffer_before_max_observed_hours": round(
            (observed.max() - conservative_end).total_seconds() / 3600.0, 3
        ),
        "mature_starts_buggy": int(buggy.sum()),
        "mature_starts_correct": int(correct.sum()),
        "false_mature_starts": int((buggy & ~correct).sum()),
    }


def maturity_saved_receipt() -> dict:
    """Saved timing_masks.json numbers, re-arithmetic'd."""
    path = REPO / "data" / "eval" / "research" / "carbon_timing_v2" / "timing_masks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cat = data["catalogue"]
    effective = _utc(cat["effective_end"])
    available = _utc(cat["available_end"])
    conservative = _utc(cat["conservative_end"])
    return {
        "effective_end": effective.isoformat(),
        "available_end": available.isoformat(),
        "conservative_end": conservative.isoformat(),
        "available_end_minus_effective_end_hours": round(
            (available - effective).total_seconds() / 3600.0, 2
        ),
        "effective_end_minus_conservative_end_hours": round(
            (effective - conservative).total_seconds() / 3600.0, 2
        ),
        "intended_lag_hours": 48.0,
        "mature_days_legacy": cat["mature_days_legacy_end"],
        "mature_days_conservative": cat["mature_days_conservative"],
        "tie_is_calendar_flooring": bool(
            cat["mature_days_legacy_end"] == cat["mature_days_conservative"]
        ),
        "correct_frontier_less_lag": (
            _utc("2026-12-02T18:00:22Z") - pd.Timedelta(hours=48)
        ).isoformat(),
        "correct_mature_days": int(
            (
                pd.date_range("1964-01-01", "2026-12-02", freq="1D", tz="UTC")
                + pd.Timedelta(days=30)
                <= (_utc("2026-12-02T18:00:22Z") - pd.Timedelta(hours=48))
            ).sum()
        ),
        "mature_days_overstated_vs_correct": int(
            cat["mature_days_conservative"]
            - (
                pd.date_range("1964-01-01", "2026-12-02", freq="1D", tz="UTC")
                + pd.Timedelta(days=30)
                <= (_utc("2026-12-02T18:00:22Z") - pd.Timedelta(hours=48))
            ).sum()
        ),
    }


# ---------------------------------------------------------------------------
# 3. Davidson prefix / change bound
# ---------------------------------------------------------------------------


def _spf_frame(days: pd.DatetimeIndex, peak_at: pd.Timestamp, amp: float, sigma: float) -> pd.DataFrame:
    t = np.arange(len(days), dtype=float)
    base = 10.0 * np.sin(2.0 * np.pi * t / 27.0)
    delta_days = (days - peak_at).total_seconds().to_numpy() / 86_400.0
    bump = amp * np.exp(-0.5 * (delta_days / sigma) ** 2)
    return pd.DataFrame(
        {
            "observed_at": days,
            "spf_north_ut": base + bump,
            "spf_south_ut": base,
            # A non-zero constant average field suppresses the un-gated
            # average-field zero-crossing branch, isolating the peak window.
            "spf_average_ut": np.ones(len(days), dtype=float),
        }
    )


def davidson_prefix_fixture() -> dict:
    """Measure the raw-calendar prefix lookahead of ``significant_windows``."""
    from carbon_timing_v2 import prefix_lookahead
    from eqpred.features.davidson import significant_windows

    days = pd.date_range("2010-01-01", "2020-12-31", freq="1D", tz="UTC")
    peak = _utc("2018-06-01")
    spf = _spf_frame(days, peak, amp=300.0, sigma=4.0)
    measured = {}
    for offset in (0, 1, 3, 5, 9, 13, 15):
        cut = peak - pd.Timedelta(days=offset)
        measured[str(offset)] = prefix_lookahead(spf, cut.strftime("%Y-%m-%d"), train_end=None, margin_days=0)
    max_look = max(v["max_lookahead_days"] for v in measured.values())

    # Issued order: +40 d shift, then fit-only budget.  Truncating the raw
    # source at cut-40 must leave issued flags up to cut unchanged.
    from carbon_timing_v2 import issued_prefix_check

    issued = issued_prefix_check(
        spf, _quakes([]), (peak + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
        train_end=None, shift_days=40, margin_days=0,
    )
    return {
        "raw_prefix_by_cut_offset": {
            k: {
                "cut": v["cut"],
                "max_lookahead_days": v["max_lookahead_days"],
                "lookahead_consistent_with_2d": v["lookahead_consistent"],
            }
            for k, v in measured.items()
        },
        "raw_max_lookahead_days": int(max_look),
        "peak_half_plus_extra": 8 + 6,
        "centered_read_days": 2,
        "information_lookahead_days": 8 + 6 + 2,
        "interpolation_limit_days_from_code": 15,
        "review_bound_2d_refuted": bool(max_look > 2),
        "review_24d_upper_bound_reproduced": bool(max_look >= 24),
        "issued_prefix_at_peak_plus_5d": issued,
        "issued_shift_absorbs_raw_lookahead": bool(
            issued["differing_days"] == 0 and issued["max_lookahead_days"] == 0
        ),
        "minimum_issued_slack_days": 40 - int(max_look),
        "minimum_issued_slack_information_days": 40 - (8 + 6 + 2),
    }


def davidson_saved_receipt() -> dict:
    path = REPO / "data" / "eval" / "research" / "carbon_timing_v2" / "battery_v2.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    replay = data["causal_replay"]
    return {
        "saved_raw_prefix_max_lookahead": [p["max_lookahead_days"] for p in replay["windows_prefix"]],
        "saved_raw_prefix_cuts": [p["cut"] for p in replay["windows_prefix"]],
        "saved_issued_prefix_max_lookahead": [p["max_lookahead_days"] for p in replay["issued_prefix"]],
        "test_passes_at_three_quiet_cuts": all(p["lookahead_consistent"] for p in replay["windows_prefix"]),
        "spf_shift_is_availability": replay.get("shift_is_availability"),
        "shift_days": replay["availability_lag"]["shift_days"],
    }


# ---------------------------------------------------------------------------
# 4. Synthetic detection-power oracle
# ---------------------------------------------------------------------------


def _oracle_days() -> pd.DatetimeIndex:
    return pd.date_range("2000-01-01", "2010-12-31", freq="1D", tz="UTC")


def sign_fixture() -> dict:
    """A perfect negative-polarity precursor must be recovered by a power oracle."""
    from causal_refute import refute_edge
    from detection_power_v2 import gaussian_sigma, injection, support_half_width

    days = _oracle_days()
    n = len(days)
    centres = np.array([400.0, 900.0, 1400.0, 1900.0, 2400.0])
    sigma = gaussian_sigma(7.0)
    half = support_half_width(sigma)
    y2 = np.zeros(n, dtype=float)
    for c in centres:
        y2[int(round(c))] = 1.0
    amp = 1.0
    results = {}
    for sign in (+1, -1):
        x = sign * injection(n, centres, amp, sigma)
        verdict = refute_edge(x, days, y2, None)
        results["positive" if sign > 0 else "negative"] = {
            "verdict": verdict["verdict"],
            "refuted_by": verdict["refuted_by"],
            "auroc_dev_v2": verdict["auroc_dev_v2"],
        }
    return {
        "amplitude_sigma": amp,
        "support_half_width_days": round(half, 3),
        "results": results,
        "negative_polarity_recovered": results["negative"]["verdict"] == "SURVIVED",
        "negative_polarity_zero_recovery": results["negative"]["verdict"] != "SURVIVED",
    }


def selection_fixture() -> dict:
    """Pairwise-disjoint support selection thins clustered events."""
    from detection_power_v2 import gaussian_sigma, select_nonoverlapping, support_half_width

    half = support_half_width(gaussian_sigma(7.0))
    centres = np.array([100.0, 103.0, 106.0, 120.0, 140.0, 141.0, 160.0])
    sel = select_nonoverlapping(centres, half)
    return {
        "input_events": int(len(centres)),
        "kept": int(len(sel["kept"])),
        "dropped": int(sel["dropped"]),
        "drop_share": round(sel["dropped"] / len(centres), 3),
        "support_half_width_days": round(half, 3),
        "kept_centres": [float(c) for c in sel["kept"]],
    }


def prevalence_fixture() -> dict:
    """AUROC dilution when the same bump precedes only a fraction of events."""
    from causal_refute import _auroc, refute_edge
    from detection_power_v2 import gaussian_sigma, injection

    days = _oracle_days()
    n = len(days)
    centres = np.array([400.0, 700.0, 1000.0, 1300.0, 1600.0, 1900.0, 2200.0, 2500.0])
    sigma = gaussian_sigma(7.0)
    y = np.zeros(n, dtype=float)
    for c in centres:
        y[int(round(c))] = 1.0
    develop = np.asarray((days >= pd.Timestamp("2000-01-01", tz="UTC")) & (days < pd.Timestamp("2009-01-01", tz="UTC")))
    out = {}
    for prevalence in (1.0, 0.5, 0.25):
        covered = centres[: max(1, int(round(len(centres) * prevalence)))]
        x = injection(n, covered, 2.0, sigma)
        auroc = _auroc(x[develop], y[develop])
        verdict = refute_edge(x, days, y, None)
        out[f"{int(prevalence * 100)}pct"] = {
            "events_with_bump": int(len(covered)),
            "events_labelled": int(len(centres)),
            "auroc_dev_v2": None if auroc is None else round(float(auroc), 4),
            "verdict": verdict["verdict"],
            "refuted_by": verdict["refuted_by"],
        }
    return {
        "fixed_amplitude_sigma": 2.0,
        "fixed_centres": int(len(centres)),
        "results": out,
        "auroc_falls_with_prevalence": (
            out["100pct"]["auroc_dev_v2"] is not None
            and out["25pct"]["auroc_dev_v2"] is not None
            and out["25pct"]["auroc_dev_v2"] < out["100pct"]["auroc_dev_v2"]
        ),
    }


def oracle_saved_receipt() -> dict:
    path = REPO / "data" / "eval" / "research" / "detection_power_v2" / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for rid, region in data["regions"].items():
        carriers = {}
        for carrier, cfg in region["carriers"].items():
            if not isinstance(cfg, dict):
                continue
            aligned = cfg.get("aligned") or {}
            clean = cfg.get("clean") or {}
            carriers[carrier] = {
                "clean_verdict": clean.get("verdict"),
                "clean_auroc": clean.get("auroc_dev_v2"),
                "floor_amp_sigma": aligned.get("floor_amp_sigma"),
                "recovery_rate": aligned.get("recovery_rate"),
                "n_centres": aligned.get("n_centres"),
                "auroc_at_floor": next(
                    (p["auroc_dev_v2"] for p in aligned.get("curve", [])
                     if p.get("verdict") == "SURVIVED"),
                    None,
                ),
                "auroc_later_at_floor": next(
                    (p["auroc_later_v2"] for p in aligned.get("curve", [])
                     if p.get("verdict") == "SURVIVED"),
                    None,
                ),
            }
        rows[rid] = {
            "develop_events": region["n_develop_events"],
            "aligned_centres": region["n_aligned_centres"],
            "dropped_overlap": region["n_dropped_overlap"],
            "drop_share": round(
                region["n_dropped_overlap"] / max(region["n_develop_events"], 1), 4
            ),
            "carriers": carriers,
        }
    return {
        "regions": rows,
        "params": data["params"],
        "event_rows": data.get("event_times_rows"),
        "all_kept_rows_fixed_lead": _all_fixed_lead(data),
    }


def _all_fixed_lead(data: dict) -> bool | None:
    # event_times_rows is a count in the saved receipt; the per-row table lives
    # in results.json only when written.  Report "unverifiable" rather than True.
    return None


# ---------------------------------------------------------------------------
# Ranking and run
# ---------------------------------------------------------------------------


def rank_findings(sections: dict) -> list[dict]:
    return [
        {
            "rank": 1,
            "finding": "Outcome-clock boundary (occurrence label vs availability closure)",
            "verified": sections["clock"]["fixture"]["three_way_disagreement"],
            "effect": "blocks any claim that a closed 7-day Hikurangi window was knowable at its close; "
            "a single run-wide as_of lets later reports create hits and lets a late report turn a "
            "true unknown into a miss",
            "action": "define label on observed_at, closure on queried_through + max reporting lag; "
            "carry per-window as_of",
        },
        {
            "rank": 2,
            "finding": "Canceling maturity proxy in carbon_timing_v2",
            "verified": sections["maturity"]["fixture"]["cancels_to_max_observed"],
            "effect": "the replay certifies 2 extra start days as mature and reports 38 days of slack "
            "that does not exist; the Davidson/SPF battery is not the Phase-0 closure rule",
            "action": "use queried_through + lag; do not reuse timing_masks as a closure certificate",
        },
        {
            "rank": 3,
            "finding": "Synthetic oracle one-sidedness and 100%-prevalence isolated-event design",
            "verified": sections["oracle"]["sign"]["negative_polarity_zero_recovery"]
            and sections["oracle"]["prevalence"]["auroc_falls_with_prevalence"],
            "effect": "the published detection floor cannot bound a negative-polarity, intermittent or "
            "variable-lead driver; using it to retire such a driver would be a false negative",
            "action": "do not cite the oracle floor as a prior on driver detectability; if reused, "
            "inject both signs and dilute prevalence",
        },
        {
            "rank": 4,
            "finding": "Davidson raw-calendar prefix bound",
            "verified": sections["davidson"]["fixture"]["review_bound_2d_refuted"],
            "effect": "the 2-day bound and 38-day slack are wrong, but the +40 d issued feature absorbs "
            "the raw lookahead; current holdout alarm is not contaminated",
            "action": "correct the docs/tests; keep the issued +40 d shift and a >=16-day slack check",
        },
    ]


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    sections = {
        "clock": {
            "fixture": clock_fixture(),
            "late_version_miss": late_version_miss_fixture(),
            "coverage_clock": coverage_clock_fixture(),
            "real_hikurangi": clock_flip_rate_real(),
        },
        "maturity": {
            "fixture": maturity_proxy_fixture(),
            "saved_receipt": maturity_saved_receipt(),
        },
        "davidson": {
            "fixture": davidson_prefix_fixture(),
            "saved_receipt": davidson_saved_receipt(),
        },
        "oracle": {
            "sign": sign_fixture(),
            "selection": selection_fixture(),
            "prevalence": prevalence_fixture(),
            "saved_receipt": oracle_saved_receipt(),
        },
    }
    payload = {
        "study": "hikurangi7_antigravity_triage_v1",
        "generated_at": started.isoformat(),
        "read_only": True,
        "review_source": "data/eval/research/hikurangi7_antigravity_readback/local_earthquake_tests_review_reply.md",
        "attribution_note": (
            "The archived reply does not record the composer/model that produced it. "
            "Findings are reproduced here from the local checkout; nothing is attributed "
            "to a particular model selection."
        ),
        "sections": sections,
        "ranking": rank_findings(sections),
        "runtime_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    payload["content_sha256_without_digest"] = digest
    path = OUT / "results.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload["ranking"], indent=1))
    print(f"wrote {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write results.json")
    args = parser.parse_args()
    if args.emit:
        run()
    else:
        print(json.dumps({
            "clock": clock_fixture(),
            "late_version_miss": late_version_miss_fixture(),
            "maturity": maturity_proxy_fixture(),
            "davidson": davidson_prefix_fixture(),
            "oracle_sign": sign_fixture(),
            "oracle_selection": selection_fixture(),
        }, indent=1, default=str))


if __name__ == "__main__":
    main()
