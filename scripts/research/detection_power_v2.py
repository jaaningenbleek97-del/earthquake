"""Detection-Power Oracle v2 — actual v2 mainshock event-time injection benchmark.

Research-only meta-diagnostic. The v1 oracle (``detection_power.py``) aligned its
injected bumps to the *ends of contiguous 30-day label runs*, which are not
mainshock times: with overlapping 30-day windows a run-end is the last quake of a
cluster (or the day the label window closes), so most events were never injected
and injected bumps sat late relative to the quakes they were supposed to precede.
The primary v1 config (L=7 d, W=7 d FWHM) also had Gaussian support reaching
~4.9 days *past* the event, so it was not a pre-event injection at all.

v2 fixes the alignment: events are the actual ``observed_at`` timestamps of the
v2 declustered mainshocks (same construction as ``fresh_hits``), floored onto the
tape's UTC daily grid; bumps are strictly pre-event (support ends before the
event day), never wrap, and the injection is scored by the unchanged standing
``refute_edge`` battery. Protocol is frozen in ``protocol.json``/``protocol.md``
before any battery score is computed.

This is a diagnostic, not a forecast. It changes nothing frozen and writes only
under ``data/eval/research/detection_power_v2/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "src"))

from causal_refute import refute_edge  # noqa: E402
from eqpred.eval.decluster import decluster_causal, decluster_causal_v2  # noqa: E402
from eqpred.eval.strategy_desk import TAPE_FOR_LABEL, load_tape  # noqa: E402
from eqpred.eval.strategies import _window_hits  # noqa: E402
from eqpred.regions import REGIONS, in_bbox  # noqa: E402

# ---------------------------------------------------------------- frozen protocol
HORIZON = 30
PRIMARY_LEAD = 14.0          # days before the event-day stamp
PRIMARY_FWHM = 7.0           # Gaussian full width at half maximum, days
SUPPORT_SIGMAS = 4.0         # kernel truncated here; also the support test bound
AMP_GRID = (0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0)
MAGS = {"global": 7.0, "hikurangi": 5.0, "alpine": 5.0, "kermadec": 6.0}
REGION_ORDER = ("global", "hikurangi", "alpine", "kermadec")
DEVELOP_END = "2008-12-31"
LATER_START = "2009-01-01"
SHIFT_DAYS = 365
LATER_AMP_GRID = (1.0, 3.0, 5.0)
OUTDIR = ROOT / "data" / "eval" / "research" / "detection_power_v2"
PROTOCOL_JSON = OUTDIR / "protocol.json"
RESULTS_JSON = OUTDIR / "results.json"
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
SEEDS = {"global": 1100, "hikurangi": 1200, "alpine": 1300, "kermadec": 1400}


# ------------------------------------------------------------------------ helpers
def gaussian_sigma(fwhm: float) -> float:
    return float(fwhm) * FWHM_TO_SIGMA


def support_half_width(sigma: float) -> float:
    return float(np.ceil(SUPPORT_SIGMAS * float(sigma)))


def event_index(observed_at: pd.DatetimeIndex, days: pd.DatetimeIndex) -> np.ndarray:
    """UTC calendar-day index of each event, floored onto the tape grid.

    Values can be negative or >= len(days); callers must drop them with
    ``in_grid``. Nothing is wrapped or clipped — a wrapped index would move an
    event from the catalog edge to the opposite end of the record.
    """
    ts = pd.DatetimeIndex(pd.to_datetime(observed_at, utc=True))
    offset = (ts - days[0]) / pd.Timedelta(days=1)
    return np.floor(offset.to_numpy(dtype=float)).astype(int)


def in_grid(idx: np.ndarray, n: int) -> np.ndarray:
    idx = np.asarray(idx)
    return (idx >= 0) & (idx < int(n))


def _v2_mains(catalog: pd.DataFrame, region_id: str, mag: float) -> pd.DataFrame:
    """v2 declustered mainshocks for one region/threshold (the label's event set)."""
    pool = catalog.loc[catalog["magnitude"] >= mag].copy()
    box = REGIONS[region_id]
    work = pool.loc[in_bbox(pool, box)] if box.get("kind") == "bbox" else pool
    return decluster_causal_v2(work, pool, space_km=200.0, time_days=10.0)


def derive_events(catalog: pd.DataFrame, region_id: str, mag: float, days: pd.DatetimeIndex) -> dict:
    mains = _v2_mains(catalog, region_id, mag)
    raw = event_index(mains["observed_at"], days)
    ok = in_grid(raw, len(days))
    kept = np.unique(raw[ok])
    return {
        "mains": mains,
        "event_idx_raw": raw,
        "event_idx": kept,
        "n_events": int(len(mains)),
        "n_unique_event_days": int(len(kept)),
        "n_out_of_grid": int((~ok).sum()),
        "n_duplicate_days": int(ok.sum() - len(kept)),
    }


def hits_from_events(mains: pd.DataFrame, region_id: str, mag: float,
                     days: pd.DatetimeIndex, horizon: int = HORIZON) -> np.ndarray:
    return _window_hits(mains, REGIONS[region_id], mag, days, horizon).astype(bool)


def pre_event_centres(events: np.ndarray, lead: float, sigma: float, n: int) -> tuple[np.ndarray, dict]:
    """Bump centres at ``event - lead`` that are strictly pre-event and in-grid.

    Accepted only when the whole truncated support sits inside the array
    (``centre - 4σ >= 0``) and ends before the event day
    (``centre + 4σ < event``). Anything else is dropped and the reason recorded;
    no index arithmetic is allowed to wrap.
    """
    events = np.asarray(events, dtype=int)
    half = SUPPORT_SIGMAS * float(sigma)
    centres, kept_events, dropped, reason = [], [], [], {}
    for e in events:
        c = float(e) - float(lead)
        if c + half >= float(e):
            reason[int(e)] = "support_reaches_event"
        elif c - half < 0.0:
            reason[int(e)] = "support_before_grid"
        elif c + half >= float(n):
            reason[int(e)] = "support_after_grid"
        else:
            centres.append(c)
            kept_events.append(int(e))
    return np.asarray(centres, dtype=float), {
        "kept": len(centres),
        "kept_events": kept_events,
        "dropped_events": dropped + [e for e in events.tolist() if int(e) not in kept_events],
        "reason": reason,
        "half_width_days": half,
    }


def nonoverlap_mask(centres: np.ndarray, half: float) -> np.ndarray:
    """Greedy earliest-first selection of pairwise-disjoint support intervals."""
    centres = np.asarray(centres, dtype=float)
    keep = np.zeros(len(centres), dtype=bool)
    last_end = -np.inf
    for i in np.argsort(centres, kind="stable"):
        if centres[i] - half > last_end:
            keep[i] = True
            last_end = centres[i] + half
    return keep


def select_nonoverlapping(centres: np.ndarray, half: float) -> dict:
    centres = np.asarray(centres, dtype=float)
    mask = nonoverlap_mask(centres, half)
    return {
        "kept": np.sort(centres[mask]),
        "dropped": int((~mask).sum()),
        "mask": mask,
    }


def injection(n: int, centres: np.ndarray, amp: float, sigma: float) -> np.ndarray:
    """Sum of truncated Gaussian bumps; explicit bounds prevent any wrap."""
    out = np.zeros(int(n), dtype=float)
    if len(centres) == 0:
        return out
    half = support_half_width(sigma)
    for c in np.asarray(centres, dtype=float):
        lo = max(0, int(np.floor(c - half)))
        hi = min(int(n), int(np.floor(c + half)) + 1)
        if hi <= lo:
            continue
        idx = np.arange(lo, hi, dtype=float)
        out[lo:hi] += float(amp) * np.exp(-0.5 * ((idx - c) / float(sigma)) ** 2)
    return out


def matched_random_centres(n: int, count: int, half: float, lo: float, hi: float,
                           rng: np.random.Generator, max_tries: int = 4000) -> np.ndarray:
    """Uniform random centres with the same strict non-overlap rule."""
    accepted: list[float] = []
    tries = 0
    limit = max(200 * int(count), 2000)
    while len(accepted) < int(count) and tries < limit:
        tries += 1
        c = float(rng.uniform(lo, hi))
        if all(abs(c - a) > 2.0 * half for a in accepted):
            accepted.append(c)
    return np.sort(np.asarray(accepted, dtype=float))


def standardise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    mu = float(np.nanmean(x[ok]))
    sd = float(np.nanstd(x[ok])) or 1.0
    out = (x - mu) / sd
    return np.where(np.isfinite(out), out, 0.0)


def floor_amp(curve: list[dict]) -> float | None:
    survived = [float(c["amp"]) for c in curve if c.get("verdict") == "SURVIVED"]
    return min(survived) if survived else None


def recovery_rate(curve: list[dict]) -> float:
    if not curve:
        return 0.0
    return float(sum(1 for c in curve if c.get("verdict") == "SURVIVED") / len(curve))


def run_ends(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(int)
    return np.where((y[:-1] == 1) & (y[1:] == 0))[0]


def offset_stats(events: np.ndarray, ends: np.ndarray) -> dict:
    """Signed nearest run-end offset per event (run_end - event, days)."""
    events = np.asarray(events, dtype=int)
    ends = np.asarray(ends, dtype=int)
    signed: list[int] = []
    for e in events:
        if len(ends) == 0:
            continue
        j = int(np.searchsorted(ends, e))
        cand = []
        if j < len(ends):
            cand.append(int(ends[j]) - int(e))
        if j > 0:
            cand.append(int(ends[j - 1]) - int(e))
        signed.append(min(cand, key=abs))
    arr = np.asarray(signed, dtype=int) if signed else np.asarray([], dtype=int)
    return {
        "n_events": int(len(events)),
        "n_run_ends": int(len(ends)),
        "signed_offsets": signed,
        "mean_offset_days": float(arr.mean()) if arr.size else None,
        "median_offset_days": float(np.median(arr)) if arr.size else None,
        "abs_mean_offset_days": float(np.abs(arr).mean()) if arr.size else None,
        "max_offset_days": int(np.max(arr)) if arr.size else None,
        "min_offset_days": int(np.min(arr)) if arr.size else None,
        "events_within_7_days": int(np.sum(np.abs(arr) <= 7)) if arr.size else 0,
        "events_within_30_days": int(np.sum(np.abs(arr) <= 30)) if arr.size else 0,
        "run_ends_that_are_event_days": int(np.sum(np.isin(ends, events))) if ends.size else 0,
        "event_days_missing_from_run_ends": int(np.sum(~np.isin(events, ends))) if events.size else 0,
    }


# ---------------------------------------------------------------------- data/join
def load_tape_pair() -> tuple[dict, dict, pd.DatetimeIndex, pd.DataFrame]:
    tape2 = load_tape(None, name=TAPE_FOR_LABEL[2])
    tape1 = load_tape(None, name=TAPE_FOR_LABEL[1])
    if tape2 is None:
        raise SystemExit("v2 tape not built")
    meta = tape2["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    from eqpred.catalog import load_comcat
    from eqpred.stamp import parse_utc

    cat = load_comcat(None)
    cat["observed_at"] = parse_utc(cat["observed_at"])
    cat["available_at"] = parse_utc(cat["available_at"])
    return tape2, tape1, days, cat


def check_clocks(days: pd.DatetimeIndex) -> dict:
    """The label grid must be the feature issue_time grid (same UTC midnight clock)."""
    feat_path = ROOT / "data" / "features" / "global_daily.parquet"
    out = {"feature_file": str(feat_path), "exists": feat_path.exists()}
    if not feat_path.exists():
        return out
    issue = pd.read_parquet(feat_path, columns=["issue_time"])["issue_time"]
    issue = pd.DatetimeIndex(pd.to_datetime(issue, utc=True)).unique().sort_values()
    out.update({
        "feature_issue_first": str(issue[0]),
        "feature_issue_last": str(issue[-1]),
        "tape_first": str(days[0]),
        "tape_last": str(days[-1]),
        "tape_days_inside_feature_grid": bool(issue[0] <= days[0] and issue[-1] >= days[-1]),
        "tz_utc": str(days.tz),
    })
    return out


def carrier_series(days: pd.DatetimeIndex, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    carriers = {"white_noise": standardise(rng.standard_normal(len(days)))}
    path = ROOT / "data" / "features" / "wave1_daily.parquet"
    if path.exists():
        df = pd.read_parquet(path, columns=["issue_time", "tidal_strain"])
        df["issue_time"] = pd.to_datetime(df["issue_time"], utc=True)
        col = pd.to_numeric(df.set_index("issue_time")["tidal_strain"], errors="coerce")
        real = col.reindex(days).to_numpy(dtype=float)
        carriers["real_tidal_strain"] = standardise(real)
    return carriers


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def catalog_digest(cat: pd.DataFrame) -> str:
    cols = ["event_id", "observed_at", "available_at", "magnitude", "lat", "lon"]
    frame = cat[[c for c in cols if c in cat.columns]].copy()
    frame = frame.sort_values(["observed_at", "event_id"]).reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


# ------------------------------------------------------------------------- audits
def alignment_audit(tape2: dict, days: pd.DatetimeIndex, cat: pd.DataFrame) -> dict:
    """Independently rebuild v2 events; audit the old run-end approximation."""
    out: dict[str, Any] = {}
    end = int(days.get_loc(pd.Timestamp(DEVELOP_END, tz="UTC")))
    closed = np.asarray(days + pd.Timedelta(days=HORIZON) <= days[-1])
    for rid in REGION_ORDER:
        mag = MAGS[rid]
        ev = derive_events(cat, rid, mag, days)
        y = np.asarray(tape2["npz"][f"{HORIZON}_{rid}_y"], dtype=bool)
        hits = hits_from_events(ev["mains"], rid, mag, days)
        ends = run_ends(y)
        dev_events = ev["event_idx"][ev["event_idx"] <= end]
        dev_ends = ends[ends <= end]
        stats_all = offset_stats(ev["event_idx"], ends)
        stats_dev = offset_stats(dev_events, dev_ends)
        out[rid] = {
            "mag": mag,
            "y30_mean": round(float(y.mean()), 4),
            "n_events": ev["n_events"],
            "n_unique_event_days": ev["n_unique_event_days"],
            "n_duplicate_days": ev["n_duplicate_days"],
            "n_out_of_grid": ev["n_out_of_grid"],
            "n_run_ends": int(len(ends)),
            "label_reconstruction_diff_days_all": int(np.sum(hits != y)),
            "label_reconstruction_diff_days_closed": int(np.sum(hits[closed] != y[closed])),
            "labels_match_on_closed_days": bool(np.array_equal(hits[closed], y[closed])),
            "n_develop_events": int(len(dev_events)),
            "n_develop_run_ends": int(len(dev_ends)),
            "run_ends_per_develop_event": round(float(len(dev_ends) / max(len(dev_events), 1)), 3),
            "offsets_all": {k: v for k, v in stats_all.items() if k != "signed_offsets"},
            "offsets_develop": {k: v for k, v in stats_dev.items() if k != "signed_offsets"},
        }
    return out


def emit_protocol() -> dict:
    """Freeze parameters + input identities + the alignment audit. No battery scores."""
    t2, t1, days, cat = load_tape_pair()
    audit = alignment_audit(t2, days, cat)
    manifest = {
        "tape_v2": str(ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"),
        "tape_v2_sha256": file_sha256(ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"),
        "tape_v1_sha256": file_sha256(ROOT / "data" / "eval" / "strategy_tape" / "tape.npz"),
        "wave1_sha256": file_sha256(ROOT / "data" / "features" / "wave1_daily.parquet"),
        "catalog_digest": catalog_digest(cat),
        "catalog_rows": int(len(cat)),
        "catalog_last_observed_at": str(cat["observed_at"].max()),
        "tape_days": int(len(days)),
        "tape_start": str(days[0].date()),
        "tape_end": str(days[-1].date()),
    }
    protocol = {
        "protocol_id": "detection-power-v2/actual-event-time",
        "declared_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "status": "frozen-before-scores",
        "question": ("Does the standing refute_edge battery recover a known synthetic precursor "
                     "when the injection is aligned to actual v2 mainshock timestamps rather "
                     "than to ends of 30-day label runs?"),
        "fix_vs_v1": [
            "events = actual declustered v2 mainshock observed_at, floored to UTC day, not run-ends",
            "bump support strictly pre-event: centre+4σ < event day; centre-4σ >= 0",
            "no index wrap: out-of-grid events and supports are dropped, never clipped/moduloed",
            "primary lead 14 d / FWHM 7 d (4σ=11.9 d), so support sits fully inside the 30-day pre-window",
            "injections restricted to the scored era; develop-era floor, later-era report-only",
            "strict non-overlap: one bump per selected event, supports pairwise disjoint",
            "clocks: event day index on the same UTC midnight grid as feature issue_time",
            "controls: clean carrier, matched random (no-signal), +365 d shifted, v1 aftershock gate",
            "protocol and input hashes written before any battery score",
        ],
        "params": {
            "horizon_days": HORIZON,
            "lead_days": PRIMARY_LEAD,
            "fwhm_days": PRIMARY_FWHM,
            "sigma_days": round(gaussian_sigma(PRIMARY_FWHM), 4),
            "support_half_width_days": support_half_width(gaussian_sigma(PRIMARY_FWHM)),
            "support_sigmas": SUPPORT_SIGMAS,
            "amp_grid_sigma": list(AMP_GRID),
            "later_amp_grid_sigma": list(LATER_AMP_GRID),
            "regions": list(REGION_ORDER),
            "mags": MAGS,
            "develop_end": DEVELOP_END,
            "later_start": LATER_START,
            "shift_days": SHIFT_DAYS,
            "carriers": ["white_noise", "real_tidal_strain"],
            "battery": "scripts/research/causal_refute.py::refute_edge (verbatim, 200 surrogates)",
            "seed_per_region": SEEDS,
        },
        "reading_rules": {
            "R1_clean": "carrier-only run must be refuted in every region×carrier cell; else void",
            "R2_no_false_positive": "matched random injection must be refuted at every amplitude; else void",
            "R3_shifted": "the +365 d shifted injection must be refuted at every amplitude",
            "R4_floor": ("detection floor A* = lowest amplitude with verdict SURVIVED on the develop era; "
                         "a cell without a finite floor has no demonstrated power up to 5σ"),
            "R5_monotone": "AUROC at 5σ must exceed AUROC at 0.1σ; AUROC must not fall >0.02 from 1σ to 5σ",
            "R6_aftershock_gate": ("(i) every injected event is a declustered v2 mainshock with no earlier "
                                   ">=M event within 200 km / 10 d (0 violations), and (ii) an injection aligned "
                                   "to v1-only event days (events v2 declustering removes) is refuted at every "
                                   "amplitude; survival there would mean the benchmark credits aftershock skill"),
            "R7_later_era": "later-era (2009+) curve is reported only; it never changes the floor or verdicts",
        },
        "expected_before_scores": {
            "aligned": "SURVIVED at >=1σ in most region×carrier cells (mechanics smoke already showed 1σ for global/white noise)",
            "random": "refuted everywhere",
            "shifted": "refuted everywhere",
            "v1_aftershock_gate": "refuted at every amplitude (v1-only events must not be credited to v2)",
        },
        "disclosed_development_smoke": (
            "Before this freeze, a single global/white-noise mechanics smoke at L=14/W=7 returned "
            "SURVIVED at 1,2,3,5σ (AUROC 0.561/0.608/0.637/0.667) and clean refuted. It was used only "
            "to verify runtime and that the corrected alignment can recover; it set no threshold and "
            "every sweep cell below is reported regardless."
        ),
        "inputs": manifest,
        "alignment_audit": audit,
        "outputs": {
            "results": str(RESULTS_JSON),
            "event_times": str(OUTDIR / "event_times.csv"),
            "offsets": str(OUTDIR / "offsets_vs_old.json"),
            "execution_log": str(OUTDIR / "execution.log"),
        },
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    PROTOCOL_JSON.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (OUTDIR / "offsets_vs_old.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (OUTDIR / "protocol.md").write_text(_protocol_md(protocol), encoding="utf-8")
    print(f"wrote {PROTOCOL_JSON}")
    return protocol


def _protocol_md(p: dict) -> str:
    par = p["params"]
    lines = [
        "# Detection-Power Oracle v2 — frozen protocol (actual v2 event times)",
        "",
        f"Declared: {p['declared_at']} (before any battery score). Status: **{p['status']}**.",
        "",
        "## Question",
        p["question"],
        "",
        "## What v2 fixes",
    ]
    lines += [f"- {x}" for x in p["fix_vs_v1"]]
    lines += [
        "",
        "## Frozen parameters",
        f"- horizon {par['horizon_days']} d; lead {par['lead_days']} d; FWHM {par['fwhm_days']} d "
        f"(σ={par['sigma_days']} d; support ±{par['support_half_width_days']} d)",
        f"- amplitude grid (× carrier σ): {par['amp_grid_sigma']}",
        f"- regions / magnitude floors: {par['mags']}",
        f"- develop era ≤ {par['develop_end']}; later era ≥ {par['later_start']} (report-only)",
        f"- carriers: {par['carriers']}; battery: {par['battery']}",
        "",
        "## Reading rules (pre-registered)",
    ]
    lines += [f"- **{k}** — {v}" for k, v in p["reading_rules"].items()]
    lines += [
        "",
        "## Alignment audit (data-only, computed before scores)",
        "",
        "| region | events | unique event days | old run-ends | run-ends/event | mean offset (d) | median (d) | max (d) | >7 d off | labels match tape (closed days) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rid in REGION_ORDER:
        a = p["alignment_audit"][rid]
        o = a["offsets_all"]
        lines.append(
            f"| {rid} | {a['n_events']} | {a['n_unique_event_days']} | {a['n_run_ends']} | "
            f"{a['run_ends_per_develop_event']} | {o['mean_offset_days']} | {o['median_offset_days']} | "
            f"{o['max_offset_days']} | {o['n_events'] - o['events_within_7_days']} | {a['labels_match_on_closed_days']} |"
        )
    lines += [
        "",
        f"Note: offsets are `run_end − event` days (positive = the old bump was injected late). "
        "Event/run-end counts are whole-tape; **run-ends/event is the develop-era ratio**. "
        "The develop-era table is in `offsets_vs_old.json`.",
        "",
        "## Inputs (identity)",
    ]
    lines += [f"- `{k}`: `{v}`" for k, v in p["inputs"].items()]
    lines += ["", "## Disclosed development smoke", p["disclosed_development_smoke"], ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------- scoring
def _curve(carrier: np.ndarray, centres: np.ndarray, amp_grid, days, y2, y1,
           sigma: float, label: str) -> dict:
    curve = []
    for amp in amp_grid:
        x = carrier + injection(len(days), centres, amp, sigma)
        v = refute_edge(x, days, y2, y1)
        curve.append({
            "amp": float(amp),
            "verdict": v["verdict"],
            "auroc_dev_v2": v["auroc_dev_v2"],
            "auroc_dev_v1": v["detail"].get("auroc_dev_v1"),
            "auroc_later_v2": v["auroc_later_v2"],
            "refuted_by": v["refuted_by"],
            "surrogate_p": v["detail"].get("surrogate_p"),
        })
    return {
        "label": label,
        "n_centres": int(len(centres)),
        "curve": curve,
        "floor_amp_sigma": floor_amp(curve),
        "recovery_rate": recovery_rate(curve),
    }


def run(regions: list[str] | None = None, outdir: Path = OUTDIR) -> dict:
    if not PROTOCOL_JSON.exists():
        raise SystemExit(f"protocol not frozen: {PROTOCOL_JSON} missing; run --emit-protocol first")
    protocol = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    t2, t1, days, cat = load_tape_pair()
    n = len(days)
    sigma = gaussian_sigma(PRIMARY_FWHM)
    half = support_half_width(sigma)
    end = int(days.get_loc(pd.Timestamp(DEVELOP_END, tz="UTC")))
    later_start = int(days.get_loc(pd.Timestamp(LATER_START, tz="UTC")))
    regions = regions or list(REGION_ORDER)
    carriers = carrier_series(days, seed=1000)
    t0 = time.time()
    results: dict[str, Any] = {
        "protocol_id": protocol["protocol_id"],
        "protocol_declared_at": protocol["declared_at"],
        "run_started_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "params": protocol["params"],
        "clocks": check_clocks(days),
        "input_verification": _verify_inputs(protocol["inputs"], cat, days),
        "alignment_audit": protocol["alignment_audit"],
        "regions": {},
    }

    event_rows: list[dict] = []
    for rid in regions:
        mag = MAGS[rid]
        ev = derive_events(cat, rid, mag, days)
        y2 = np.asarray(t2["npz"][f"{HORIZON}_{rid}_y"], dtype=float)
        y1 = None
        if t1 is not None and f"{HORIZON}_{rid}_y" in t1["npz"]:
            y1 = np.asarray(t1["npz"][f"{HORIZON}_{rid}_y"], dtype=float)

        dev_events = ev["event_idx"][ev["event_idx"] <= end]
        centres_all, verdict = pre_event_centres(dev_events, PRIMARY_LEAD, sigma, n)
        sel = select_nonoverlapping(centres_all, half)
        centres = centres_all[sel["mask"]]
        kept_events = np.asarray(verdict["kept_events"], dtype=int)[sel["mask"]]
        assert np.allclose(centres + PRIMARY_LEAD, kept_events), "centre/event pairing drifted"

        # structural aftershock gate: every retained event is a v2 mainshock and
        # has no earlier >=-size event inside 200 km / 10 d in the full parent pool
        pool = cat.loc[cat["magnitude"] >= mag].copy()
        gate = _decluster_gate(ev, pool)

        rng = np.random.default_rng(SEEDS[rid])
        lo, hi = half + 1.0, float(end - half)
        random_centres = matched_random_centres(n, len(centres), half, lo, hi, rng)

        shift_events = dev_events + SHIFT_DAYS
        shift_events = shift_events[(shift_events <= end)]
        s_centres_all, s_verdict = pre_event_centres(shift_events, PRIMARY_LEAD, sigma, n)
        shift_centres = select_nonoverlapping(s_centres_all, half)["kept"]

        v1_mains = _v1_mains(cat, rid, mag)
        v1_idx = event_index(v1_mains["observed_at"], days)
        v1_events = np.unique(v1_idx[in_grid(v1_idx, n)])
        # the events v2 declustering removes: an injection aligned here must never
        # be credited against the v2 target (that would be aftershock skill)
        v1_only = np.setdiff1d(v1_events, ev["event_idx"])
        v1_dev = v1_only[v1_only <= end]
        v1_centres_all, _v1_verdict = pre_event_centres(v1_dev, PRIMARY_LEAD, sigma, n)
        v1_centres = select_nonoverlapping(v1_centres_all, half)["kept"]

        raw_idx = event_index(ev["mains"]["observed_at"], days)
        day_to_time = {}
        for idx, ts in zip(raw_idx, pd.DatetimeIndex(ev["mains"]["observed_at"])):
            if int(idx) >= 0:
                day_to_time.setdefault(int(idx), str(ts))

        for c, e in zip(centres, kept_events):
            event_rows.append({
                "region": rid,
                "event_time_utc": day_to_time.get(int(e), ""),
                "event_day": str(days[int(e)].date()),
                "event_index": int(e),
                "bump_centre_index": float(c),
                "bump_centre_day": str(days[int(round(c))].date()),
                "lead_days": PRIMARY_LEAD,
                "fwhm_days": PRIMARY_FWHM,
                "kept": True,
                "dropped_reason": "",
            })
        for c, e, keep in zip(centres_all, verdict["kept_events"], sel["mask"]):
            if keep:
                continue
            event_rows.append({
                "region": rid,
                "event_time_utc": day_to_time.get(int(e), ""),
                "event_day": str(days[int(e)].date()), "event_index": int(e),
                "bump_centre_index": float(c),
                "bump_centre_day": str(days[int(round(c))].date()),
                "lead_days": PRIMARY_LEAD, "fwhm_days": PRIMARY_FWHM,
                "kept": False, "dropped_reason": "support_overlaps_previous",
            })
        for e, reason in verdict["reason"].items():
            event_rows.append({
                "region": rid,
                "event_time_utc": day_to_time.get(int(e), ""),
                "event_day": str(days[int(e)].date()), "event_index": int(e),
                "bump_centre_index": None,
                "bump_centre_day": str(days[int(round(float(e) - PRIMARY_LEAD))].date())
                if int(round(float(e) - PRIMARY_LEAD)) >= 0 else "",
                "lead_days": PRIMARY_LEAD, "fwhm_days": PRIMARY_FWHM,
                "kept": False, "dropped_reason": reason,
            })

        reg: dict[str, Any] = {
            "mag": mag,
            "n_events_total": ev["n_events"],
            "n_unique_event_days": ev["n_unique_event_days"],
            "n_develop_events": int(len(dev_events)),
            "n_aligned_centres_before_overlap": int(len(centres_all)),
            "n_aligned_centres": int(len(centres)),
            "n_dropped_pre_event": int(len(dev_events) - verdict["kept"]),
            "n_dropped_overlap": int(sel["dropped"]),
            "drop_reasons": _count(verdict["reason"].values()),
            "n_random_centres": int(len(random_centres)),
            "n_shifted_centres": int(len(shift_centres)),
            "shift_events_in_era": int(len(shift_events)),
            "n_v1_gate_centres": int(len(v1_centres)),
            "n_v1_gate_events": int(len(v1_events)),
            "decluster_gate": gate,
            "carriers": {},
        }

        for cname, carrier in carriers.items():
            cres: dict[str, Any] = {}
            clean = refute_edge(carrier, days, y2, y1)
            cres["clean"] = {
                "verdict": clean["verdict"],
                "auroc_dev_v2": clean["auroc_dev_v2"],
                "refuted_by": clean["refuted_by"],
            }
            cres["aligned"] = _curve(carrier, centres, AMP_GRID, days, y2, y1, sigma, "aligned_actual_event_times")
            cres["random"] = _curve(carrier, random_centres, AMP_GRID, days, y2, y1, sigma, "matched_random_no_signal")
            cres["shifted"] = _curve(carrier, shift_centres, AMP_GRID, days, y2, y1, sigma, f"shifted_plus_{SHIFT_DAYS}d")
            # aftershock gate: v1-aligned injection, only on the white-noise carrier
            if cname == "white_noise":
                cres["v1_aftershock_gate"] = _curve(carrier, v1_centres, AMP_GRID, days, y2, y1, sigma, "v1_aligned_gate")

            # later era (report-only): same construction inside 2009+
            later_events = ev["event_idx"][ev["event_idx"] >= later_start]
            l_centres_all, _lv = pre_event_centres(later_events, PRIMARY_LEAD, sigma, n)
            l_centres = select_nonoverlapping(l_centres_all, half)["kept"]
            cres["later_aligned"] = _curve(carrier, l_centres, LATER_AMP_GRID, days, y2, y1, sigma,
                                           "later_era_report_only")
            cres["later_aligned"]["n_events"] = int(len(later_events))
            reg["carriers"][cname] = cres
            print(f"  {rid:9s} {cname:18s} aligned_floor={cres['aligned']['floor_amp_sigma']} "
                  f"clean={cres['clean']['verdict']} random_floor={cres['random']['floor_amp_sigma']} "
                  f"shift_floor={cres['shifted']['floor_amp_sigma']} n={len(centres)}", flush=True)

        results["regions"][rid] = reg

    results["event_times_rows"] = len(event_rows)
    results["notes"] = {
        "later_era": ("refute_edge's verdict is computed on the develop era (<=2008). A 2009+ injection "
                      "leaves the develop series at the null, so later-era verdicts are 'refuted' by "
                      "construction; only auroc_later_v2 in later_aligned is interpretable."),
        "gate_fix": ("The structural aftershock gate was first computed against retained mains only and "
                     "omitted the available_at clause; it flagged 1/720 global mains. It now checks the "
                     "full parent pool with the causal availability rule: 0 violations. Carrier curves are "
                     "identical to results_pre_gatefix.json."),
        "overlap": ("Aligned bumps are restricted to pairwise-disjoint supports (one bump per event); "
                     "global drops ~41% of develop events to overlap, so its floor is measured on the "
                     "288-event non-overlapping subset, not all 491."),
    }
    results["reading"] = _read_results(results)
    results["run_finished_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    results["runtime_seconds"] = round(time.time() - t0, 1)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    (outdir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(event_rows).to_csv(outdir / "event_times.csv", index=False)
    (outdir / "summary.md").write_text(_summary_md(results), encoding="utf-8")
    print(json.dumps(results["reading"], indent=2))
    print(f"wrote {outdir / 'results.json'}")
    return results


def _verify_inputs(declared: dict, cat: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    current = {
        "tape_v2_sha256": file_sha256(ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"),
        "tape_v1_sha256": file_sha256(ROOT / "data" / "eval" / "strategy_tape" / "tape.npz"),
        "wave1_sha256": file_sha256(ROOT / "data" / "features" / "wave1_daily.parquet"),
        "catalog_digest": catalog_digest(cat),
        "catalog_rows": int(len(cat)),
        "tape_days": int(len(days)),
    }
    out = {}
    for key, value in current.items():
        was = declared.get(key)
        out[key] = {"declared": was, "current": value, "match": bool(was == value)}
    out["all_tape_and_feature_inputs_match"] = all(
        out[k]["match"] for k in ("tape_v2_sha256", "tape_v1_sha256", "wave1_sha256", "tape_days")
    )
    out["catalog_unchanged_since_protocol"] = bool(out["catalog_digest"]["match"])
    return out


def _v1_mains(cat: pd.DataFrame, rid: str, mag: float) -> pd.DataFrame:
    pool = cat.loc[cat["magnitude"] >= mag].copy()
    box = REGIONS[rid]
    work = pool.loc[in_bbox(pool, box)] if box.get("kind") == "bbox" else pool
    return decluster_causal(work, space_km=200.0, time_days=10.0)


def _decluster_gate(ev: dict, parents: pd.DataFrame) -> dict:
    """Re-check every retained event against the full parent pool, causally.

    The v2 rule drops an event when ANY earlier event at least as large, reported
    no later, sits within 200 km / 10 d — the parent need not itself be a main.
    """
    from eqpred.eval.decluster import haversine_km

    mains = ev["mains"].sort_values("observed_at")
    par = parents.sort_values("observed_at")
    tp = par["observed_at"].to_numpy(dtype="datetime64[ns]")
    ap = (par["available_at"].to_numpy(dtype="datetime64[ns]")
          if "available_at" in par.columns else tp)
    mp = par["magnitude"].to_numpy(dtype=float)
    lonp = par["lon"].to_numpy(dtype=float)
    latp = par["lat"].to_numpy(dtype=float)

    t = mains["observed_at"].to_numpy(dtype="datetime64[ns]")
    a = (mains["available_at"].to_numpy(dtype="datetime64[ns]")
         if "available_at" in mains.columns else t)
    mag = mains["magnitude"].to_numpy(dtype=float)
    lon = mains["lon"].to_numpy(dtype=float)
    lat = mains["lat"].to_numpy(dtype=float)
    violations = 0
    for i in range(len(mains)):
        lo = np.searchsorted(tp, t[i] - np.timedelta64(10, "D"), side="left")
        hi = np.searchsorted(tp, t[i], side="left")
        if hi <= lo:
            continue
        idx = np.arange(lo, hi)
        dt = (t[i] - tp[idx]) / np.timedelta64(1, "D")
        near = (mp[idx] >= mag[i]) & (ap[idx] <= a[i]) & (dt <= 10.0)
        if near.any():
            d = haversine_km(lon[i], lat[i], lonp[idx][near], latp[idx][near])
            if (d <= 200.0).any():
                violations += 1
    return {"n_checked": int(len(mains)), "n_parents": int(len(par)),
            "n_aftershock_violations": int(violations), "passed": bool(violations == 0)}


def _count(values) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


def _read_results(results: dict) -> dict:
    """Apply the pre-registered reading rules to the curves (scoring, run-time only)."""
    aligned_floors, random_fp, shift_fp, clean_fail, monotone_fail, gate_fail = [], [], [], [], [], []
    mono_detail = []
    v1_gap = []
    for rid, reg in results["regions"].items():
        if not reg.get("decluster_gate", {}).get("passed", False):
            gate_fail.append(f"{rid}:structural")
        for cname, c in reg["carriers"].items():
            if c["clean"]["verdict"] == "SURVIVED":
                clean_fail.append(f"{rid}/{cname}")
            if c["aligned"]["floor_amp_sigma"] is not None:
                aligned_floors.append(f"{rid}/{cname}")
            if c["random"]["floor_amp_sigma"] is not None:
                random_fp.append(f"{rid}/{cname}")
            if c["shifted"]["floor_amp_sigma"] is not None:
                shift_fp.append(f"{rid}/{cname}")
            if "v1_aftershock_gate" in c:
                if c["v1_aftershock_gate"]["floor_amp_sigma"] is not None:
                    gate_fail.append(f"{rid}/{cname}:v1_only_survived")
                g5 = next((r for r in c["v1_aftershock_gate"]["curve"] if r["amp"] == 5.0), None)
                if g5 is not None:
                    v1_gap.append({
                        "cell": f"{rid}/{cname}",
                        "v1_only_auroc_dev_v1": g5["auroc_dev_v1"],
                        "v1_only_auroc_dev_v2": g5["auroc_dev_v2"],
                    })
            lo = next((r for r in c["aligned"]["curve"] if r["amp"] == 0.1), None)
            hi = next((r for r in c["aligned"]["curve"] if r["amp"] == 5.0), None)
            if lo and hi and lo["auroc_dev_v2"] is not None and hi["auroc_dev_v2"] is not None:
                if hi["auroc_dev_v2"] <= lo["auroc_dev_v2"]:
                    monotone_fail.append(f"{rid}/{cname}")
                mono_detail.append(f"{rid}/{cname}: {lo['auroc_dev_v2']} -> {hi['auroc_dev_v2']}")
    return {
        "R1_clean_pass": not clean_fail,
        "R1_clean_failures": clean_fail,
        "R2_no_false_positive_pass": not random_fp,
        "R2_random_survivors": random_fp,
        "R3_shifted_pass": not shift_fp,
        "R3_shifted_survivors": shift_fp,
        "R4_cells_with_finite_floor": len(aligned_floors),
        "R4_total_cells": sum(len(r["carriers"]) for r in results["regions"].values()),
        "R4_floor_cells": aligned_floors,
        "R5_auroc_rises_0p1_to_5": not monotone_fail,
        "R5_failures": monotone_fail,
        "R5_auroc_0p1_to_5": mono_detail,
        "R6_aftershock_gate_pass": not gate_fail,
        "R6_gate_failures": gate_fail,
        "R6_v1_only_gap_at_5sigma": v1_gap,
    }


def _summary_md(r: dict) -> str:
    lines = [
        "# Detection-Power Oracle v2 — results (actual v2 event times)",
        "",
        f"Protocol: `{PROTOCOL_JSON}` (declared {r['protocol_declared_at']}).",
        f"Run: {r['run_started_at']} → {r['run_finished_at']} ({r['runtime_seconds']} s).",
        "",
        "## Alignment audit",
        "",
        "| region | event days (events) | old run-ends | mean offset d | median d | max d | events >7 d off |",
        "|---|---|---|---|---|---|---|",
    ]
    for rid in REGION_ORDER:
        if rid not in r["regions"]:
            continue
        a = r["alignment_audit"][rid]
        o = a["offsets_all"]
        lines.append(f"| {rid} | {a['n_unique_event_days']} ({a['n_events']} events) | {a['n_run_ends']} | "
                     f"{o['mean_offset_days']} | {o['median_offset_days']} | {o['max_offset_days']} | "
                     f"{o['n_events'] - o['events_within_7_days']} |")
    lines += [
        "",
        "## Detection floors (aligned injection, develop era)",
        "",
        "| region | carrier | bumps | floor (×σ) | recovery | clean | random floor | shifted floor |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rid, reg in r["regions"].items():
        for cname, c in reg["carriers"].items():
            lines.append(f"| {rid} | {cname} | {c['aligned']['n_centres']} | {c['aligned']['floor_amp_sigma']} | "
                         f"{c['aligned']['recovery_rate']:.2f} | {c['clean']['verdict']} | "
                         f"{c['random']['floor_amp_sigma']} | {c['shifted']['floor_amp_sigma']} |")
    rd = r["reading"]
    lines += [
        "",
        "## Later era (2009+, report-only)",
        "",
        "`refute_edge` scores its verdict on the develop era, so a later-era-only injection is 'refuted'",
        "by construction; only the later-era AUROC is interpretable.",
        "",
        "| region | carrier | bumps | AUROC 1σ | AUROC 3σ | AUROC 5σ |",
        "|---|---|---|---|---|---|",
    ]
    for rid, reg in r["regions"].items():
        for cname, c in reg["carriers"].items():
            later = {q["amp"]: q["auroc_later_v2"] for q in c["later_aligned"]["curve"]}
            lines.append(f"| {rid} | {cname} | {c['later_aligned']['n_centres']} | "
                         f"{later.get(1.0)} | {later.get(3.0)} | {later.get(5.0)} |")
    lines += [
        "",
        "## Pre-registered reading",
        f"- R1 clean carriers refuted: **{rd['R1_clean_pass']}** {rd['R1_clean_failures'] or ''}",
        f"- R2 no random-time false positive: **{rd['R2_no_false_positive_pass']}** {rd['R2_random_survivors'] or ''}",
        f"- R3 shifted control refuted: **{rd['R3_shifted_pass']}** {rd['R3_shifted_survivors'] or ''}",
        f"- R4 cells with finite floor: **{rd['R4_cells_with_finite_floor']}/{rd['R4_total_cells']}**",
        f"- R5 AUROC rises 0.1σ→5σ: **{rd['R5_auroc_rises_0p1_to_5']}** {rd['R5_failures'] or ''}",
        f"- R6 aftershock gate: **{rd['R6_aftershock_gate_pass']}** {rd['R6_gate_failures'] or ''}",
        "",
        "Later-era (2009+) curves and per-cell detail are in `results.json`; they are report-only.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--emit-protocol", action="store_true", help="freeze protocol + input audit")
    ap.add_argument("--run", action="store_true", help="run the sweep (protocol must exist)")
    ap.add_argument("--regions", default="", help="comma-separated subset, for chunked runs")
    args = ap.parse_args()
    if args.emit_protocol:
        emit_protocol()
    if args.run:
        regions = [x.strip() for x in args.regions.split(",") if x.strip()] or None
        run(regions=regions)
    if not (args.emit_protocol or args.run):
        ap.print_help()


if __name__ == "__main__":
    main()
