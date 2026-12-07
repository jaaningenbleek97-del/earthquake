"""Tests for the v2 detection-power oracle (actual event-time injection).

Pure-function tests run without the archive; the two integration tests use the
checkout tapes and are skipped when they are absent.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "detection_power_v2.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("detection_power_v2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


dp = _load_module()


def _days(n: int, start: str = "1964-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


# ---------------------------------------------------------------- event clocks
def test_event_index_uses_utc_calendar_day_floor():
    days = _days(40)
    ts = pd.DatetimeIndex([
        "1964-01-06 23:59:59+00:00",
        "1964-01-01 00:00:00+00:00",
        "1964-01-11 00:00:00+00:00",
    ])
    assert dp.event_index(ts, days).tolist() == [5, 0, 10]


def test_event_index_flags_out_of_grid_without_wrap():
    days = _days(10)
    ts = pd.DatetimeIndex(["1963-12-31 12:00:00+00:00", "1964-01-11 00:00:00+00:00"])
    idx = dp.event_index(ts, days)
    assert idx.tolist() == [-1, 10]
    # callers must drop these, never modulo them onto the other end of the grid
    assert not dp.in_grid(idx, len(days)).any()


def test_pre_event_centres_never_reach_the_event_day():
    days = _days(200)
    events = np.array([5, 60, 120, 150])
    sigma = dp.gaussian_sigma(7.0)
    centres, verdict = dp.pre_event_centres(events, lead=14.0, sigma=sigma, n=len(days))
    assert verdict["kept"] == 3
    for c, e in zip(centres, verdict["kept_events"]):
        assert c + dp.SUPPORT_SIGMAS * sigma < e  # support ends before the event day
        assert c - dp.SUPPORT_SIGMAS * sigma >= 0.0  # support starts inside the grid
    # the day-5 event has no legal pre-event support inside the grid
    assert verdict["dropped_events"] == [5]
    assert verdict["reason"][5] == "support_before_grid"


def test_short_lead_with_wide_bump_is_rejected():
    """L=3 with W=7 FWHM has support past the event: not a pre-event injection."""
    sigma = dp.gaussian_sigma(7.0)
    assert 3.0 + dp.SUPPORT_SIGMAS * sigma > 0.0  # after the event day
    events = np.array([100])
    centres, verdict = dp.pre_event_centres(events, lead=3.0, sigma=sigma, n=300)
    assert len(centres) == 0
    assert verdict["reason"][100] == "support_reaches_event"


# ------------------------------------------------------------------- kernel
def test_injection_does_not_wrap_at_either_end():
    n = 120
    sigma = dp.gaussian_sigma(7.0)
    half = dp.support_half_width(sigma)
    low = dp.injection(n, np.array([2.0]), amp=5.0, sigma=sigma)
    high = dp.injection(n, np.array([float(n - 2)]), amp=5.0, sigma=sigma)
    assert not np.any(low[-int(2 * half + 2):])  # no mass wrapped to the far end
    assert not np.any(high[: int(2 * half + 2)])
    assert low[:3].sum() > 0 and high[-3:].sum() > 0


def test_injection_has_no_mass_on_or_after_the_event_day():
    n = 400
    sigma = dp.gaussian_sigma(7.0)
    events = np.array([120, 240, 360])
    centres, verdict = dp.pre_event_centres(events, lead=14.0, sigma=sigma, n=n)
    for c, e in zip(centres, verdict["kept_events"]):
        x = dp.injection(n, np.array([c]), amp=3.0, sigma=sigma)
        assert np.all(x[int(e):] == 0.0)
        assert np.all(x[: int(c - dp.support_half_width(sigma))] == 0.0)


def test_injection_amplitude_scales_linearly():
    n = 400
    sigma = dp.gaussian_sigma(7.0)
    centres = np.array([100.0])
    a = dp.injection(n, centres, amp=1.0, sigma=sigma)
    b = dp.injection(n, centres, amp=2.0, sigma=sigma)
    assert np.allclose(b, 2.0 * a)


# --------------------------------------------------------------- non-overlap
def test_nonoverlap_selection_is_strict_and_greedy():
    sigma = dp.gaussian_sigma(7.0)
    half = dp.support_half_width(sigma)
    centres = np.array([100.0, 100.0 + half, 100.0 + 3 * half, 100.0 + 3.5 * half])
    kept = dp.nonoverlap_mask(centres, half)
    # intervals touching at an endpoint do not count as disjoint
    assert kept.tolist() == [True, False, True, False]
    c = centres[kept]
    gaps = np.diff(c) - 2 * half
    assert np.all(gaps > 0)


def test_nonoverlap_reports_dropped_count():
    sigma = dp.gaussian_sigma(7.0)
    half = dp.support_half_width(sigma)
    centres = np.repeat(np.array([100.0]), 5)
    out = dp.select_nonoverlapping(centres, half)
    assert len(out["kept"]) == 1 and out["dropped"] == 4


# ------------------------------------------------------------- scoring helpers
def test_floor_and_recovery_rate():
    curve = [
        {"amp": 0.1, "verdict": "refuted"},
        {"amp": 0.5, "verdict": "refuted"},
        {"amp": 1.0, "verdict": "SURVIVED"},
        {"amp": 2.0, "verdict": "SURVIVED"},
    ]
    assert dp.floor_amp(curve) == 1.0
    assert dp.recovery_rate(curve) == 0.5
    assert dp.floor_amp([{"amp": 1.0, "verdict": "refuted"}]) is None


def test_standardise_ignores_nan_and_flat_series():
    x = np.array([1.0, 2.0, np.nan, 3.0])
    z = dp.standardise(x)
    assert np.isfinite(z).all()
    assert abs(float(np.nanmean(z)) ) < 1e-9
    assert np.allclose(dp.standardise(np.full(5, 2.0)), 0.0)


def test_matched_random_centres_keep_count_and_separation():
    rng = np.random.default_rng(7)
    half = 12.0
    c = dp.matched_random_centres(n=2000, count=20, half=half, lo=0.0, hi=1999.0, rng=rng)
    assert len(c) == 20
    assert np.all(np.diff(np.sort(c)) > 2 * half)


def test_selection_keeps_centre_event_pairing():
    """The CSV pairs a centre with its own event, not with an earlier kept one."""
    sigma = dp.gaussian_sigma(7.0)
    half = dp.support_half_width(sigma)
    events = np.array([100, 105, 160])
    centres_all, verdict = dp.pre_event_centres(events, lead=14.0, sigma=sigma, n=400)
    sel = dp.select_nonoverlapping(centres_all, half)
    kept_centres = centres_all[sel["mask"]]
    kept_events = np.asarray(verdict["kept_events"])[sel["mask"]]
    assert kept_events.tolist() == [100, 160]
    assert np.allclose(kept_centres + 14.0, kept_events)


def test_decluster_gate_flags_a_larger_earlier_parent_only_when_causal():
    import pandas as pd

    base = pd.Timestamp("2000-01-01", tz="UTC")
    parents = pd.DataFrame({
        "observed_at": [base, base + pd.Timedelta(days=5), base + pd.Timedelta(days=5)],
        "available_at": [base, base + pd.Timedelta(days=6), base + pd.Timedelta(days=4)],
        "magnitude": [6.0, 5.0, 5.0],
        "lon": [170.0, 170.1, 100.0],
        "lat": [-40.0, -40.1, 20.0],
    })
    child = parents.iloc[[1]].copy()
    ev = {"mains": child}
    gate = dp._decluster_gate(ev, parents)
    assert gate["n_aftershock_violations"] == 1 and not gate["passed"]
    # the child was reported before the parent was available: not an aftershock
    parents2 = parents.copy()
    parents2.loc[0, "available_at"] = base + pd.Timedelta(days=9)
    gate2 = dp._decluster_gate(ev, parents2)
    assert gate2["n_aftershock_violations"] == 0 and gate2["passed"]


# --------------------------------------------------- old-method offset audit
def test_run_ends_and_offset_stats_quantify_old_approximation():
    y = np.zeros(200)
    y[10:40] = 1  # one run covers two events
    y[70:100] = 1
    ends = dp.run_ends(y)
    assert ends.tolist() == [39, 99]
    events = np.array([10, 25, 39, 70, 99])
    stats = dp.offset_stats(events, ends)
    assert stats["n_events"] == 5
    assert stats["signed_offsets"] == [29, 14, 0, 29, 0]
    assert stats["median_offset_days"] == 14.0
    assert stats["max_offset_days"] == 29
    assert stats["events_within_7_days"] == 2


# ------------------------------------------------------------------ integration
TAPE2 = ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"


@pytest.mark.skipif(not TAPE2.exists(), reason="v2 tape not built")
def test_reconstructed_labels_match_tape_on_closed_days():
    from eqpred.catalog import load_comcat
    from eqpred.eval.strategy_desk import TAPE_FOR_LABEL, load_tape
    from eqpred.stamp import parse_utc

    tape = load_tape(None, name=TAPE_FOR_LABEL[2])
    meta = tape["meta"]
    days = _days(int(meta["days"]), meta["start"])
    cat = load_comcat(None)
    cat["observed_at"] = parse_utc(cat["observed_at"])
    closed = np.asarray(days + pd.Timedelta(days=30) <= days[-1])
    for region, mag in dp.MAGS.items():
        ev = dp.derive_events(cat, region, mag, days)
        hits = dp.hits_from_events(ev["mains"], region, mag, days, 30)
        y = np.asarray(tape["npz"][f"30_{region}_y"], dtype=bool)
        assert np.array_equal(hits[closed], y[closed]), region
        assert ev["n_out_of_grid"] < 50


@pytest.mark.skipif(not TAPE2.exists(), reason="v2 tape not built")
def test_derived_events_are_idempotent_under_v2_declustering():
    from eqpred.catalog import load_comcat
    from eqpred.stamp import parse_utc

    days = _days(22978)
    cat = load_comcat(None)
    cat["observed_at"] = parse_utc(cat["observed_at"])
    ev = dp.derive_events(cat, "hikurangi", 5.0, days)
    again = dp.derive_events(cat, "hikurangi", 5.0, days)
    assert np.array_equal(ev["event_idx"], again["event_idx"])
    assert len(ev["event_idx"]) > 0
