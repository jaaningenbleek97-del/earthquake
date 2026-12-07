"""Carbon timing v2 — offline repairs for overlap handling and Davidson vintage.

Two independent defects are repaired here, both as **versioned research output**:

1. Overlapping windows. `honest.week_mask` silently returns the daily mask when
   the strided sample is under `MIN_WEEKLY`, and its stride is positional, so an
   unsorted or duplicated feature calendar can pick two mornings whose 30-day
   labels overlap. The repair selects on the *date* axis (sorted, unique, greedy
   with `day >= last + horizon`), drops label windows that cannot close inside
   the catalogue's availability, and reports a thin sample as underpowered
   instead of filling it with overlapping days.

2. Davidson threshold vintage and lag. `battery.davidson_test` calls
   `significant_windows` without `train_end`, so the p95 / peak quantiles are
   computed over the record being scored, and it applies neither the +40 d
   publication shift nor the fit-only 20 % alert budget that `build_features`
   issues. The replay here locks the vintage, applies the shift in the issued
   order (shift, then budget), and is checked for prefix causality so the
   report can say whether it is an *exact recipe emulation* of the issued
   feature or only a *causally proved replay* of it.

Read-only with respect to live artefacts: no ledger, prediction batch, model,
recipe, schedule or frozen research output is touched. Only the two exports in
`data/eval/research/carbon_timing_v2/` are written.

Run: `.venv/Scripts/python.exe scripts/research/carbon_timing_v2.py`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "data" / "eval" / "research" / "carbon_timing_v2"

HORIZON_DAYS = 30
MIN_INDEPENDENT = 25
TRAIN_END = "2018-12-31"
HOLDOUT_START = "2019-01-01"
SPF_SHIFT_DAYS = 40
CENTERED_LOOKAHEAD_DAYS = 2  # `_local_extrema` compares values[i-2:i+3]


# ---------------------------------------------------------------------------
# 1. Overlap and maturity
# ---------------------------------------------------------------------------


def strict_nonoverlap(
    days,
    candidates,
    horizon: int = HORIZON_DAYS,
    min_keep: int = MIN_INDEPENDENT,
) -> dict:
    """Select one morning per horizon on the date axis.

    `days` must be chronologically sorted (non-decreasing); duplicate rows are
    collapsed to one day before selection. Selection is greedy from the first
    candidate day, keeping a day only when it is at least `horizon` days after
    the previous kept day, so no two kept labels share a day — unlike
    `mask[::stride]`, which strides *positions* and therefore overlaps when the
    index is not a sorted unique daily calendar.
    """
    index = pd.DatetimeIndex(days)
    cand = np.asarray(candidates, dtype=bool)
    if len(index) != len(cand):
        raise ValueError("days and candidates must have the same length")
    if not index.is_monotonic_increasing:
        raise ValueError(
            "days must be chronologically sorted and non-decreasing before "
            "window selection; an unsorted calendar cannot be strided by position"
        )

    by_day = pd.Series(cand, index=index).groupby(level=0).any().sort_index()
    kept: list[pd.Timestamp] = []
    last: pd.Timestamp | None = None
    horizon_delta = pd.Timedelta(days=int(horizon))
    for day, is_candidate in by_day.items():
        if not bool(is_candidate):
            continue
        if last is None or (day - last) >= horizon_delta:
            kept.append(pd.Timestamp(day))
            last = pd.Timestamp(day)

    gaps = [int((b - a).days) for a, b in zip(kept, kept[1:])]
    positional = int(np.flatnonzero(cand)[:: max(int(horizon), 1)].size)
    return {
        "candidates_rows": int(len(cand)),
        "duplicate_days": int(len(cand) - len(index.unique())),
        "candidate_days": int(by_day.sum()),
        "kept": len(kept),
        "kept_days": [d.strftime("%Y-%m-%d") for d in kept],
        "min_gap_days": int(min(gaps)) if gaps else None,
        "max_gap_days": int(max(gaps)) if gaps else None,
        "overlap_violations": int(sum(1 for g in gaps if g < horizon)),
        "horizon_days": int(horizon),
        "min_keep": int(min_keep),
        "insufficient": len(kept) < int(min_keep),
        "power_limited": len(kept) < int(min_keep),
        "fallback_used": False,
        "positional_stride_kept": positional,
        "positional_stride_would_overlap": positional > len(kept),
    }


def maturity_mask(
    days,
    coverage_end,
    horizon: int = HORIZON_DAYS,
    availability_lag_days: float = 0.0,
) -> np.ndarray:
    """True where the label window `[day, day + horizon)` closes inside coverage.

    `coverage_end` should be the *availability* end of the catalogue, not the
    last observed event: a label is only conservative once every event it could
    contain has been published. `availability_lag_days` tightens the cut by the
    publication lag (ComCat is 1-2 days behind `observed_at`).
    """
    index = pd.DatetimeIndex(days)
    end = pd.Timestamp(coverage_end)
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    cut = end - pd.Timedelta(days=float(availability_lag_days))
    return np.asarray(index + pd.Timedelta(days=int(horizon)) <= cut, dtype=bool)


def label_cooccurrence(days, candidates, horizon: int = HORIZON_DAYS) -> dict:
    """How many candidate mornings share one 30-day label window.

    This is the power cost of the overlap fallback: a window that contains k
    candidate mornings still gives at most one independent observation.
    """
    index = pd.DatetimeIndex(days)
    mask = np.asarray(candidates, dtype=bool)
    selected = pd.DatetimeIndex(index[mask]).unique().sort_values()
    if selected.size == 0:
        return {
            "candidate_days": 0,
            "mean_candidates_per_window": None,
            "max_candidates_per_window": 0,
            "independent_windows": 0,
        }
    counts = []
    for day in selected:
        counts.append(
            int(((selected >= day) & (selected < day + pd.Timedelta(days=horizon))).sum())
        )
    counts_arr = np.asarray(counts)
    mean = float(counts_arr.mean())
    return {
        "candidate_days": int(selected.size),
        "mean_candidates_per_window": round(mean, 2),
        "max_candidates_per_window": int(counts_arr.max()),
        "independent_windows": int(np.ceil(selected.size / max(mean, 1.0))),
    }


def spearman_detectable(n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest |rho| a Spearman test of size n would detect at the given power."""
    from scipy.stats import norm

    if n <= 3:
        return 1.0
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return round(float(np.tanh(z / np.sqrt(n - 3))), 3)


# ---------------------------------------------------------------------------
# 2. Davidson vintage, shift and fit-only budget
# ---------------------------------------------------------------------------


def issued_alarm(
    windows,
    strength,
    train_end: str = TRAIN_END,
    shift_days: int = SPF_SHIFT_DAYS,
    order: str = "shift_then_budget",
):
    """Apply the issued recipe to a raw-calendar window series.

    `order="shift_then_budget"` is the order `build_features` uses: move each
    raw day to its publication day (+40 d), then keep the strongest window days
    until 20 % of the *training era* is covered. `order="budget_then_shift"` is
    kept as a pinned comparator because the two orders do not agree.
    """
    from eqpred.features.davidson import apply_train_budget

    win = pd.Series(np.asarray(windows, dtype=bool), index=pd.DatetimeIndex(windows.index))
    stren = pd.Series(np.asarray(strength, dtype=float), index=pd.DatetimeIndex(strength.index))
    shift = pd.Timedelta(days=int(shift_days))
    if order == "shift_then_budget":
        win.index = win.index + shift
        stren.index = stren.index + shift
        out, cut = apply_train_budget(win, stren, train_end)
    elif order == "budget_then_shift":
        out, cut = apply_train_budget(win, stren, train_end)
        out = out.copy()
        out.index = out.index + shift
    else:
        raise ValueError(f"unknown order: {order}")
    return out.astype(bool), float(cut)


def availability_lag_equality(spf: pd.DataFrame, shift_days: int = SPF_SHIFT_DAYS) -> dict:
    """Check the +40 d shift *is* the publication lag, not a free parameter."""
    from eqpred.stamp import parse_utc

    frame = spf.copy()
    observed = parse_utc(frame["observed_at"])
    available = parse_utc(frame["available_at"])
    lag = (available - observed).dt.total_seconds() / 86_400.0
    mismatched = int((lag - float(shift_days)).abs().gt(1e-6).sum())
    return {
        "rows_checked": int(len(frame)),
        "shift_days": int(shift_days),
        "lag_min_days": round(float(lag.min()), 4) if len(lag) else None,
        "lag_max_days": round(float(lag.max()), 4) if len(lag) else None,
        "mismatched_rows": mismatched,
        "equal": mismatched == 0,
        "meaning": (
            "shift_days equals available_at - observed_at on every row"
            if mismatched == 0
            else "the shift is an approximation; availability must be used directly"
        ),
    }


def prefix_lookahead(
    spf: pd.DataFrame,
    cut: str,
    train_end: str | None = TRAIN_END,
    margin_days: int = 10,
) -> dict:
    """Raw-calendar prefix test: how far before `cut` do flags stay identical?"""
    from eqpred.features.davidson import significant_windows
    from eqpred.stamp import parse_utc

    cut_ts = pd.Timestamp(cut, tz="UTC")
    full = significant_windows(spf, None, version="v2", train_end=train_end)
    part_spf = spf.loc[parse_utc(spf["observed_at"]) <= cut_ts].copy()
    part = significant_windows(part_spf, None, version="v2", train_end=train_end)
    full.index = pd.DatetimeIndex(full.index)
    part.index = pd.DatetimeIndex(part.index)
    common = full.index.intersection(part.index)
    diff = full.reindex(common).to_numpy(bool) != part.reindex(common).to_numpy(bool)
    diff_days = common[diff]
    limit = cut_ts - pd.Timedelta(days=int(margin_days))
    before = common[common <= limit]
    diffs_before = int(
        (full.reindex(before).to_numpy(bool) != part.reindex(before).to_numpy(bool)).sum()
    )
    max_look = int(max((cut_ts - d).days for d in diff_days)) if diff_days.size else 0
    return {
        "cut": str(cut),
        "train_end": str(train_end),
        "margin_days": int(margin_days),
        "common_days": int(common.size),
        "differing_days": int(diff.sum()),
        "max_lookahead_days": max_look,
        "days_before_margin": int(before.size),
        "differing_days_before_margin": diffs_before,
        "prefix_invariant_before_margin": diffs_before == 0,
        "lookahead_consistent": max_look <= CENTERED_LOOKAHEAD_DAYS,
        "note": "`_local_extrema` reads values[i-2:i+3]; a flag on day t may use t+2, "
        "so 2 days of slack are required before any truncation cut.",
    }


def issued_series(
    spf: pd.DataFrame,
    quakes: pd.DataFrame | None,
    train_end: str = TRAIN_END,
    shift_days: int = SPF_SHIFT_DAYS,
    order: str = "shift_then_budget",
) -> tuple[pd.Series, float]:
    from eqpred.features.davidson import field_strength, significant_windows

    windows = significant_windows(spf, quakes, version="v2", train_end=train_end)
    strength = field_strength(spf)
    return issued_alarm(windows, strength, train_end, shift_days=shift_days, order=order)


def build_calendar_alarm(
    windows,
    strength,
    calendar_days,
    train_end: str = TRAIN_END,
    shift_days: int = SPF_SHIFT_DAYS,
) -> tuple[pd.Series, float]:
    """Exact `build_features` order: shift, reindex to the feature calendar, budget.

    The reindex happens *before* `apply_train_budget`, so the budget's
    denominator is the whole feature calendar — including pre-SPF padding days
    that can never be window days. That is the recipe the issued feature column
    actually uses, and it is materially wider than budgeting on the SPF
    calendar alone.
    """
    from eqpred.features.davidson import apply_train_budget

    win = pd.Series(np.asarray(windows, dtype=bool), index=pd.DatetimeIndex(windows.index))
    stren = pd.Series(np.asarray(strength, dtype=float), index=pd.DatetimeIndex(strength.index))
    shift = pd.Timedelta(days=int(shift_days))
    win.index = win.index + shift
    stren.index = stren.index + shift
    cal = pd.DatetimeIndex(calendar_days)
    win = win.reindex(cal).fillna(False)
    stren = stren.reindex(cal)
    out, cut = apply_train_budget(win, stren, train_end)
    return out.astype(bool), float(cut)


def issued_prefix_check(
    spf: pd.DataFrame,
    quakes: pd.DataFrame,
    cut: str,
    train_end: str = TRAIN_END,
    shift_days: int = SPF_SHIFT_DAYS,
    margin_days: int = 3,
) -> dict:
    """Issued-calendar prefix test with the shift accounted for.

    An issued flag on day `t` is derived from raw day `t - 40`, which itself may
    read two days forward. Truncating the raw sources at `cut - 40` must
    therefore leave issued flags up to `cut - 3` unchanged; comparing up to
    `cut` without that margin would report a false leak.
    """
    from eqpred.stamp import parse_utc

    cut_ts = pd.Timestamp(cut, tz="UTC")
    raw_cut = cut_ts - pd.Timedelta(days=int(shift_days))
    spf_part = spf.loc[parse_utc(spf["observed_at"]) <= raw_cut].copy()
    q_part = quakes.loc[parse_utc(quakes["observed_at"]) <= raw_cut].copy()
    full, _ = issued_series(spf, quakes, train_end, shift_days)
    part, _ = issued_series(spf_part, q_part, train_end, shift_days)
    full.index = pd.DatetimeIndex(full.index)
    part.index = pd.DatetimeIndex(part.index)
    common = full.index.intersection(part.index)
    diff_days = common[full.reindex(common).to_numpy(bool) != part.reindex(common).to_numpy(bool)]
    before = common[common <= cut_ts - pd.Timedelta(days=int(margin_days))]
    diffs_before = int(
        (full.reindex(before).to_numpy(bool) != part.reindex(before).to_numpy(bool)).sum()
    )
    max_look = int(max((cut_ts - d).days for d in diff_days)) if diff_days.size else 0
    return {
        "cut": str(cut),
        "raw_truncated_at": str(raw_cut),
        "common_days": int(common.size),
        "differing_days": int(diff_days.size),
        "max_lookahead_days": max_look,
        "margin_days": int(margin_days),
        "days_before_margin": int(before.size),
        "differing_days_before_margin": diffs_before,
        "prefix_invariant_before_margin": diffs_before == 0,
    }


def score_series(
    flags: pd.Series,
    m8,
    holdout_start: str = HOLDOUT_START,
    coverage_end=None,
) -> dict:
    """Score one alarm series on one holdout calendar with maturity reported."""
    series = pd.Series(np.asarray(flags, dtype=bool), index=pd.DatetimeIndex(flags.index))
    hold = pd.Timestamp(holdout_start, tz="UTC")
    win = series.loc[series.index >= hold]
    if win.empty:
        return {"holdout_start": holdout_start, "holdout_days": 0, "error": "no holdout days"}
    mature = np.ones(len(win), dtype=bool)
    if coverage_end is not None:
        mature = maturity_mask(win.index, coverage_end, horizon=HORIZON_DAYS)
    mature_days = int(mature.sum())
    events = pd.DatetimeIndex(m8)
    events = events[events >= hold]
    aligned = series.reindex(events).fillna(False).to_numpy(bool)
    n_m8 = int(events.size)
    in_win = int(aligned.sum())
    if coverage_end is not None and n_m8:
        end = pd.Timestamp(coverage_end)
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        m8_mature = int((events + pd.Timedelta(days=HORIZON_DAYS) <= end).sum())
    else:
        m8_mature = n_m8
    rng = np.random.default_rng(7)
    flags_mature = win.to_numpy(bool)[mature]
    draws = max(m8_mature, 1)
    if flags_mature.size and n_m8:
        sim = np.array(
            [rng.choice(flags_mature, size=draws, replace=True).sum() for _ in range(2000)]
        )
        p_value = float(np.mean(sim >= in_win))
    else:
        p_value = 1.0
    return {
        "holdout_start": holdout_start,
        "holdout_end": win.index.max().strftime("%Y-%m-%d"),
        "holdout_days": int(win.size),
        "mature_days": mature_days,
        "time_in_alarm": round(float(win.mean()), 4),
        "time_in_alarm_mature": round(float(np.mean(flags_mature)), 4) if flags_mature.size else None,
        "n_m8": n_m8,
        "m8_mature": m8_mature,
        "m8_in_window": in_win,
        "hit_rate": None if n_m8 == 0 else round(in_win / n_m8, 4),
        "monte_carlo_p_ge_observed": p_value,
        "monte_carlo_draw_days": int(flags_mature.size),
        "monte_carlo_with_replacement": True,
        "caveat": "day-level draws ignore serial dependence; read as the battery's own test, not a calibrated p",
    }


def compare_flags(replay: pd.Series, feature: pd.Series, ignore_after=None) -> dict:
    """Compare a replayed alarm with the issued feature column."""
    a = pd.Series(np.asarray(replay, dtype=bool), index=pd.DatetimeIndex(replay.index))
    b = pd.Series(np.asarray(feature, dtype=bool), index=pd.DatetimeIndex(feature.index))
    common = a.index.intersection(b.index).sort_values()
    if ignore_after is not None:
        cut = pd.Timestamp(ignore_after)
        if cut.tzinfo is None:
            cut = cut.tz_localize("UTC")
        compared = common[common <= cut]
    else:
        compared = common
    av = a.reindex(compared).to_numpy(bool)
    bv = b.reindex(compared).to_numpy(bool)
    over = int((av & ~bv).sum())
    under = int((~av & bv).sum())
    return {
        "compared_days": int(compared.size),
        "compared_from": compared.min().strftime("%Y-%m-%d") if compared.size else None,
        "compared_to": compared.max().strftime("%Y-%m-%d") if compared.size else None,
        "mismatch_days": over + under,
        "over_flag_days": over,
        "under_flag_days": under,
        "tail_only_days": int(common.size - compared.size),
        "replay_alarm_days": int(av.sum()),
        "feature_alarm_days": int(bv.sum()),
    }


# ---------------------------------------------------------------------------
# 3. Real-data exports
# ---------------------------------------------------------------------------


def _ts(value):
    from eqpred.stamp import parse_utc

    return parse_utc(value)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(root: Path | None = None) -> dict:
    from eqpred.ingest.run import latest_raw_path
    from eqpred.paths import feature_dir

    entries = {}
    for source in ("usgs.comcat", "wilcox.spf"):
        path = latest_raw_path(source, root)
        entries[source] = {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
            "sha256": _sha256(path),
        }
    feat = feature_dir(root) / "global_daily.parquet"
    entries["global_daily"] = {
        "path": str(feat),
        "bytes": int(feat.stat().st_size),
        "mtime_utc": datetime.fromtimestamp(feat.stat().st_mtime, tz=timezone.utc).isoformat(),
        "sha256": _sha256(feat),
    }
    return entries


def timing_report(root: Path | None = None) -> dict:
    from eqpred.eval.honest import era_masks, week_mask
    from eqpred.ingest.run import effective_catalog_end, latest_raw
    from eqpred.paths import feature_dir

    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet", columns=["issue_time"])
    days = pd.DatetimeIndex(_ts(feat["issue_time"]))
    quakes = latest_raw("usgs.comcat", root)
    observed = _ts(quakes["observed_at"])
    end = effective_catalog_end(quakes, root)
    available = _ts(quakes["available_at"]) if "available_at" in quakes.columns else observed
    avail_end = available.max()
    availability_lag = float((available - observed).dt.total_seconds().div(86_400).max())

    # Conservative end: the latest *published* event time. `available_at` runs up
    # to two days behind `observed_at`, so subtract the measured lag before
    # asking whether a 30-day label window is fully inside the catalogue.
    conservative_end = avail_end - pd.Timedelta(days=availability_lag)
    closed = days + pd.Timedelta(days=HORIZON_DAYS) <= conservative_end
    legacy_closed = days + pd.Timedelta(days=HORIZON_DAYS) <= end
    discover, confirm, replay, confirm_start = era_masks(days, closed, TRAIN_END, HOLDOUT_START)

    eras = {}
    for name, mask in (("discover", discover), ("confirm", confirm), ("replay", replay)):
        mask = np.asarray(mask, dtype=bool)
        strict = strict_nonoverlap(days, mask, horizon=HORIZON_DAYS, min_keep=MIN_INDEPENDENT)
        eras[name] = {
            **strict,
            "candidate_days_legacy_week_mask": int(mask.sum()),
            "legacy_default_kept": int(week_mask(mask, stride=HORIZON_DAYS).sum()),
            "labels_per_window": label_cooccurrence(days, mask),
        }

    confirm_strict = eras["confirm"]
    return {
        "study": "carbon_timing_v2",
        "export": "timing_masks",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "read_only": True,
        "live_paths_written": [],
        "rules": {
            "horizon_days": HORIZON_DAYS,
            "min_keep": MIN_INDEPENDENT,
            "selection": "greedy on the date axis, sorted, deduplicated, day >= last + horizon",
            "fallback": "none; a short sample is reported as power-limited",
            "maturity": "day + horizon <= max(available_at) - measured publication lag; legacy used effective_catalog_end",
        },
        "calendar": {
            "rows": int(len(days)),
            "unique_days": int(days.unique().size),
            "duplicate_days": int(len(days) - days.unique().size),
            "sorted": bool(days.is_monotonic_increasing),
            "first": days.min().strftime("%Y-%m-%d"),
            "last": days.max().strftime("%Y-%m-%d"),
        },
        "catalogue": {
            "effective_end": end.isoformat(),
            "available_end": avail_end.isoformat(),
            "availability_lag_max_days": round(availability_lag, 3),
            "conservative_end": conservative_end.isoformat(),
            "mature_days_legacy_end": int(np.asarray(legacy_closed, dtype=bool).sum()),
            "mature_days_conservative": int(np.asarray(closed, dtype=bool).sum()),
            "maturity_lag_days": round(availability_lag, 3),
        },
        "confirm_start": str(confirm_start),
        "eras": eras,
        "confirm_power": {
            "kept_mornings": confirm_strict["kept"],
            "insufficient": confirm_strict["insufficient"],
            "labels_per_window_mean": eras["confirm"]["labels_per_window"]["mean_candidates_per_window"],
            "legacy_overlapping_days": eras["confirm"]["legacy_default_kept"],
            "legacy_effective_inflation": round(
                eras["confirm"]["legacy_default_kept"] / max(confirm_strict["kept"], 1), 2
            ),
            "spearman_min_detectable_abs_rho": spearman_detectable(confirm_strict["kept"]),
            "spearman_note": "two-sided alpha 0.05, power 0.80, Fisher z approximation",
            "scoring_skipped": True,
            "scoring_skip_reason": "36 non-overlapping confirm mornings; no new hunt score is informative at this power",
        },
    }


def davidson_report(
    root: Path | None = None,
    holdout_start: str = HOLDOUT_START,
    train_end: str = TRAIN_END,
    shift_days: int = SPF_SHIFT_DAYS,
) -> dict:
    from eqpred.features.davidson import V2, apply_train_budget, field_strength, significant_windows
    from eqpred.ingest.run import effective_catalog_end, latest_raw
    from eqpred.paths import feature_dir

    spf = latest_raw("wilcox.spf", root)
    quakes = latest_raw("usgs.comcat", root)
    spf["observed_at"] = _ts(spf["observed_at"])
    quakes["observed_at"] = _ts(quakes["observed_at"])
    spf_end = spf["observed_at"].max().floor("D")
    cov_end = effective_catalog_end(quakes, root)
    avail_end = _ts(quakes["available_at"]).max() if "available_at" in quakes.columns else cov_end
    lag_days = float(
        (_ts(quakes["available_at"]) - _ts(quakes["observed_at"])).dt.total_seconds().max() / 86_400.0
    ) if "available_at" in quakes.columns else 0.0
    conservative_end = avail_end - pd.Timedelta(days=lag_days)
    m8 = pd.DatetimeIndex(quakes.loc[quakes["magnitude"] >= 8.0, "observed_at"].dt.floor("D"))

    raw_none = significant_windows(spf, quakes, version="v2", train_end=None)
    raw_locked = significant_windows(spf, quakes, version="v2", train_end=train_end)
    strength = field_strength(spf)

    variants: dict[str, pd.Series] = {
        "battery_no_train_end": raw_none,
        "locked_train_end": raw_locked,
        "fit_budget_no_shift": apply_train_budget(raw_locked, strength, train_end)[0],
    }
    issued, cut = issued_alarm(raw_locked, strength, train_end, shift_days, "shift_then_budget")
    budget_then_shift, cut_alt = issued_alarm(raw_locked, strength, train_end, shift_days, "budget_then_shift")
    variants["issued_shift_then_budget_spf_calendar"] = issued
    variants["budget_then_shift"] = budget_then_shift

    feats = pd.read_parquet(
        feature_dir(root) / "global_daily.parquet",
        columns=["issue_time", "spf_significant_window"],
    )
    feature_flags = pd.Series(
        feats["spf_significant_window"].to_numpy(float) > 0.5,
        index=pd.DatetimeIndex(_ts(feats["issue_time"])),
        name="feature_spf_significant_window",
    )
    variants["issued_feature_column"] = feature_flags

    calendar_days = pd.DatetimeIndex(feature_flags.index)
    build_alarm, cut_build = build_calendar_alarm(raw_locked, strength, calendar_days, train_end, shift_days)
    variants["issued_build_calendar_exact"] = build_alarm
    train_cut = pd.Timestamp(train_end, tz="UTC")
    shifted_locked = pd.Series(
        raw_locked.to_numpy(bool),
        index=pd.DatetimeIndex(raw_locked.index) + pd.Timedelta(days=int(shift_days)),
    )
    budget_denominator = {
        "feature_calendar_train_days": int((calendar_days < train_cut).sum()),
        "feature_calendar_train_days_before_spf_calendar": int(
            (calendar_days < pd.DatetimeIndex(shifted_locked.index).min()).sum()
        ),
        "eligible_train_window_days": int(shifted_locked.loc[shifted_locked.index < train_cut].sum()),
        "n_keep_on_padded_calendar": int(np.floor(0.2 * (calendar_days < train_cut).sum())),
        "n_keep_on_spf_calendar": int(
            np.floor(
                0.2
                * (pd.DatetimeIndex(shifted_locked.index) < train_cut).sum()
            )
        ),
        "cutoff_padded_calendar": round(cut_build, 3),
        "cutoff_spf_calendar": round(cut, 3),
        "holdout_alarm_padded_calendar": None,  # filled after scoring
        "holdout_alarm_spf_calendar": None,
        "note": (
            "apply_train_budget divides max_frac by *calendar* days, so pre-SPF padding that can "
            "never be a window day still increases n_keep and lowers the strength cutoff"
        ),
    }

    comparison_end = spf_end  # the audit's cut: the holdout ends where raw SPF ends
    scored = {}
    for name, series in variants.items():
        series = pd.Series(np.asarray(series, dtype=bool), index=pd.DatetimeIndex(series.index))
        trimmed = series.loc[series.index <= comparison_end]
        scored[name] = score_series(trimmed, m8, holdout_start, coverage_end=conservative_end)

    extension = {}
    for name in ("issued_build_calendar_exact", "issued_shift_then_budget_spf_calendar", "budget_then_shift"):
        series = pd.Series(variants[name].to_numpy(bool), index=pd.DatetimeIndex(variants[name].index))
        extra = series.loc[series.index > comparison_end]
        if extra.empty:
            continue
        late_m8 = m8[m8 > comparison_end]
        extension[name] = {
            "days": int(extra.size),
            "from": extra.index.min().strftime("%Y-%m-%d"),
            "to": extra.index.max().strftime("%Y-%m-%d"),
            "time_in_alarm": round(float(extra.mean()), 4),
            "n_m8": int(late_m8.size),
            "m8_in_window": int(series.reindex(late_m8).fillna(False).sum()),
        }

    budget_denominator["holdout_alarm_padded_calendar"] = scored["issued_build_calendar_exact"]["time_in_alarm"]
    budget_denominator["holdout_alarm_spf_calendar"] = scored["issued_shift_then_budget_spf_calendar"]["time_in_alarm"]

    emulation = compare_flags(variants["issued_build_calendar_exact"], feature_flags)
    prefix_windows = [
        prefix_lookahead(spf, cut_, train_end=train_end, margin_days=CENTERED_LOOKAHEAD_DAYS + 1)
        for cut_ in ("2019-06-01", "2022-01-01", "2025-01-01")
    ]
    prefix_issued = [
        issued_prefix_check(spf, quakes, cut_, train_end=train_end, shift_days=shift_days, margin_days=3)
        for cut_ in ("2019-06-01", "2022-01-01", "2025-01-01")
    ]
    max_look = int(prefix_windows[0]["max_lookahead_days"]) if prefix_windows else None
    lookahead_ok = all(p["lookahead_consistent"] for p in prefix_windows) and all(
        p["prefix_invariant_before_margin"] for p in prefix_issued
    )

    lag = availability_lag_equality(spf, shift_days)
    return {
        "study": "carbon_timing_v2",
        "export": "battery_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "read_only": True,
        "live_paths_written": [],
        "supersedes_for_repair": "the davidson_spf_m8_v2 row of data/eval/battery.json (left untouched)",
        "recipe": {
            "version": "v2",
            "train_end": train_end,
            "shift_days": shift_days,
            "shift_order": "shift_then_budget (build_features order)",
            "budget": "apply_train_budget, fit only on windows whose shifted day < train_end",
            "train_end_passed_to_significant_windows": True,
            "peak_half": V2["peak_half"],
            "peak_extra_max": V2["peak_extra"],
            "reversal_half": V2["reversal_half"],
            "forward_spread_days": int(V2["peak_half"] + V2["peak_extra"]),
            "centered_lookahead_days": CENTERED_LOOKAHEAD_DAYS,
            "issued_slack_days": int(shift_days - CENTERED_LOOKAHEAD_DAYS),
        },
        "budget_cutoffs": {
            "issued_shift_then_budget": round(cut, 3),
            "budget_then_shift": round(cut_alt, 3),
            "order_changes_alarm_days": int(
                (
                    variants["issued_shift_then_budget_spf_calendar"].to_numpy(bool)
                    != budget_then_shift.reindex(variants["issued_shift_then_budget_spf_calendar"].index)
                    .fillna(False)
                    .to_numpy(bool)
                ).sum()
            ),
        },
        "budget_denominator": budget_denominator,
        "cut": {
            "holdout_start": holdout_start,
            "comparison_end": comparison_end.strftime("%Y-%m-%d"),
            "comparison_end_reason": "raw SPF ends here; every variant is scored on this same calendar",
            "m8_threshold": 8.0,
            "time_in_alarm": "mean of daily flags over the holdout",
            "catalogue_effective_end": cov_end.isoformat(),
            "catalogue_available_end": avail_end.isoformat(),
            "catalogue_conservative_end": conservative_end.isoformat(),
            "catalogue_availability_lag_days": round(lag_days, 3),
        },
        "scores": scored,
        "issued_extension_after_raw_spf_end": extension,
        "exact_recipe_emulation": {
            **emulation,
            "matches_feature_column": emulation["mismatch_days"] == 0,
            "feature_days_after_replay_end_are_zero": bool(
                feature_flags.loc[feature_flags.index > pd.DatetimeIndex(issued.index).max()].sum() == 0
            ),
            "meaning": (
                "byte-for-byte reproduction of build_features' spf_significant_window on the shared calendar"
                if emulation["mismatch_days"] == 0
                else "recipe differs from the issued feature on the days shown; use the prefix proof, not emulation"
            ),
        },
        "causal_replay": {
            "availability_lag": lag,
            "shift_is_availability": lag["equal"],
            "windows_prefix": prefix_windows,
            "issued_prefix": prefix_issued,
            "observed_max_lookahead_days": max_look,
            "structural_lookahead_bound_days": CENTERED_LOOKAHEAD_DAYS,
            "prefix_causal_with_margins": lookahead_ok,
            "verdict": (
                "issued flag on day t uses raw SPF <= t-40 (+2 d centered extrema), i.e. >= 38 days of slack; "
                "the forward spread of a window past its peak is ahead-looking alarm, not future data"
                if lookahead_ok
                else "prefix test did not close; treat the replay as recipe emulation only"
            ),
        },
        "inputs": provenance(root),
        "notes": [
            "battery.py passes train_end=None, so its p95/peak quantiles are computed over the holdout it scores.",
            "build_features applies the +40 d shift before the fit-only budget; the reverse order changes the alarm.",
            "the Monte Carlo p uses day-level resampling, as battery.py does; it is not a serial-dependence-aware p-value.",
        ],
    }


def run(out_dir: Path | None = None, quick: bool = False, root: Path | None = None) -> dict:
    out = Path(out_dir) if out_dir is not None else OUT_DEFAULT
    out.mkdir(parents=True, exist_ok=True)
    timing = timing_report(root)
    (out / "timing_masks.json").write_text(json.dumps(timing, indent=2, default=str), encoding="utf-8")
    result = {"timing": timing, "battery": None}
    if not quick:
        battery = davidson_report(root)
        (out / "battery_v2.json").write_text(json.dumps(battery, indent=2, default=str), encoding="utf-8")
        result["battery"] = battery
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--quick", action="store_true", help="timing export only")
    args = ap.parse_args()
    result = run(Path(args.out), quick=args.quick)
    timing = result["timing"]
    for name, era in timing["eras"].items():
        print(
            f"{name:>9}: candidates={era['candidate_days']:>6} kept={era['kept']:>4} "
            f"insufficient={era['insufficient']} min_gap={era['min_gap_days']}"
        )
    if result["battery"]:
        for name, row in result["battery"]["scores"].items():
            print(
                f"{name:>28}: alarm={row['time_in_alarm']:.4f} "
                f"m8={row['m8_in_window']}/{row['n_m8']} mature_days={row['mature_days']}"
            )
        print(f"emulation mismatches: {result['battery']['exact_recipe_emulation']['mismatch_days']}")
        print(f"prefix causal: {result['battery']['causal_replay']['prefix_causal_with_margins']}")
    print(f"out: {Path(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
