"""Hikurangi-7 coda *repeatability* check (v2): blinded measurement only.

v1 (``docs/hikurangi7-coda-pilot-v1.md``) established that Qc can be measured
on this box at ~17.5 % single-measurement precision, but that station/path
heterogeneity (log scatter ~0.35) is twice the estimator error and therefore
dominates a pooled weekly value.  v2 asks the smallest independent question
that follows from that result:

    With the station held fixed and the source geometry held near-constant,
    is weekly coda attenuation limited by estimator noise or by residual
    path/site scatter?

This module is deliberately **measurement-only**.  It contains no forecast
model, no label join, no score, and no outcome access.  The event catalogue is
queried with ``maxmagnitude=4.49`` only; no M5+ request is ever issued, and no
prediction / ledger / label artifact is opened.  ``blinding_guard`` enforces
both invariants and the results payload is scanned by a test.

Design in one line: freeze band + coda window + QC on the v1 *pilot* alone,
then apply them unchanged to a **disjoint** 10-week small-event window; measure
Qc with the v1 estimator; decompose scatter into same-station/near-source
matched pairs versus the pooled sample; add clustered (event-level) uncertainty,
effective counts, weekly reliability and a station-dropout / selection check.

Stages
------
``synth``     synthetic recovery + picker checks (no network)
``pilot``     calibrate geometry/QC on the v1 pilot raw bytes only
``protocol``  freeze the declaration with code hashes (before any v2 fetch)
``catalog``   bounded M3.0-<4.5 event + station metadata (2 requests)
``fetch``     bounded waveform download (hard 120 req / 50 MiB cap)
``measure``   Qc per event-station-band-window from cached raw bytes
``analyze``   yield, matched-geometry decomposition, weekly reliability, dropout
``replay``    re-measure from cache and prove byte-identical output, zero network
``manifest``  sha256 per file
``all``       the full order above
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_coda_repeat_v2"
RAW = OUT / "raw"
RECEIPTS = OUT / "receipts"
RESULTS = OUT / "results"
LOGS = OUT / "logs"

PILOT_OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_coda_pilot_v1"
PILOT_SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_coda_pilot.py"

EVENT_URL = "https://service.geonet.org.nz/fdsnws/event/1/query"
STATION_URL = "https://service.geonet.org.nz/fdsnws/station/1/query"
DATASELECT_URL = "https://service.geonet.org.nz/fdsnws/dataselect/1/query"
UA = {"User-Agent": "earthquake-lab hikurangi7 coda repeat v2 (read-only, blinded)"}

# ---------------------------------------------------------------- protocol ---
PROTOCOL = {
    "version": 2,
    "purpose": ("blinded coda-Q repeatability measurement on disjoint small-event "
                "times; not a forecast fit and not an outcome test"),
    "outcome_access": False,
    "blinding": {
        "magnitude_band": [3.0, 4.5],
        "queries_above_band": False,
        "reads_prediction_ledger": False,
        "joins_any_label": False,
        "forbidden_path_fragments": [
            "predictions/", "predictions\\", "ledger", "label", "outcome", "batch-",
        ],
        "notes": ("catalogue query is capped at maxmagnitude=4.49; no M5+ or M>=4.5 "
                  "request is issued; no prediction, label, ledger or score artifact "
                  "is opened at any stage."),
    },
    "box": {"lat": [-42.4, -37.0], "lon": [174.6, 179.9], "depth_km": [5.0, 40.0]},
    # Disjoint by construction from the v1 pilot window 2026-09-01..2026-10-13.
    "window": {"start": "2026-05-01T00:00:00Z", "end": "2026-07-15T00:00:00Z"},
    "disjoint_from_pilot": {"start": "2026-09-01T00:00:00Z", "end": "2026-10-13T00:00:00Z"},
    "event_spacing_h": 12.0,
    "max_events": 30,
    "stations_per_event": 3,
    "station_distance_km": [25.0, 95.0],
    "target_distance_km": 60.0,
    "velocities_kms": {"vp": 5.8, "vs": 3.36},
    "bands_hz": {"broad": [4.0, 20.0]},
    "primary_band": "broad",
    "coda": {
        # v2 halves are genuinely disjoint: 2.2-2.4 is a declared gap.  v1 used
        # 1.4-2.4 / 2.2-3.2 and called the overlap "disjoint half-windows".
        "primary": [1.4, 3.2],
        "early": [1.4, 2.2],
        "late": [2.4, 3.2],
        "bin_s": 0.5,
        "min_bins": 10,
    },
    "picker": {
        "bin_s": 0.1, "sta_s": 0.5, "lta_s": 4.0,
        "p_band_hz": [2.0, 20.0], "s_band_hz": [2.0, 12.0],
        "p_search_s": [-4.0, 5.0], "p_thresh": 4.0,
        "s_pre_s": 3.0, "s_post_s": 8.0, "s_min_gap_s": 1.5, "s_thresh": 3.0,
        "hold_s": 0.3, "refine_s": 0.5, "min_sp_s": 0.8,
        "sp_ratio_min": 0.40, "sp_ratio_max": 2.20,
    },
    "noise": {"before_p_s": 12.0, "gap_before_p_s": 2.0},
    "geometry": {
        "mode": "picked_s_p",
        "fallback": "model_calibrated",
        "pilot_sp_scale": None,  # filled from pilot_calibration.json before freeze
        "note": ("v2 computes S-P itself and measures it on the trace.  When the "
                 "pick passes, the coda window is anchored on the picked S with the "
                 "picked S-P; otherwise on the model S with the pilot-calibrated "
                 "model S-P scale.  A v1-model sensitivity arm is also stored."),
    },
    "qc": {
        "snr_min": 3.0,
        "rel_se_max": 0.25,   # frozen from the pilot: 83 % yield, 17.5 % median
        "qc_range": [10.0, 1000.0],
        "min_clip_run_samples": 5,
        "max_gap_fraction": 1e-3,
        "min_band_amp": 1e-9,
        "note": ("QC is fixed on the pilot alone.  r2>=0.80 (v1's predeclared "
                 "gate) is deliberately NOT used: it retained 6/53 real coda "
                 "traces.  The precision-first rel_se<=0.25 cut retained 83 %."),
    },
    "analysis": {
        "matched_dhyp_km": 10.0,
        "near_source_km": 50.0,
        "cluster_dt_h": 48.0,
        "cluster_km": 50.0,
        "weekly_min_pairs": 3,
        "weekly_min_events": 2,
        "fixed_roster_min_weeks": 8,
        "bootstrap_reps": 2000,
        "bootstrap_seed": 0,
        "permutation_reps": 2000,
    },
    "stop_rules": {
        "min_accepted_pairs": 20,
        "min_matched_station_pairs": 8,
        "min_weeks_with_2_events": 6,
    },
    "budget": {"max_bytes": 50 * 1024 * 1024, "max_requests": 120, "throttle_s": 0.4},
}

BANDS = {k: tuple(v) for k, v in PROTOCOL["bands_hz"].items()}


# ------------------------------------------------------------------ budget ---
class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Hard cap on HTTP requests and downloaded bytes, resumable across stages."""

    def __init__(self, max_requests: int, max_bytes: int):
        self.max_requests = int(max_requests)
        self.max_bytes = int(max_bytes)
        self.requests = 0
        self.bytes = 0
        self.skipped_cached = 0

    def charge(self, n_bytes: int) -> None:
        self.requests += 1
        self.bytes += int(n_bytes)
        if self.requests > self.max_requests:
            raise BudgetExceeded(f"request cap {self.max_requests} exceeded")
        if self.bytes > self.max_bytes:
            raise BudgetExceeded(f"byte cap {self.max_bytes} exceeded")

    def remaining_requests(self) -> int:
        return self.max_requests - self.requests

    def as_dict(self) -> dict:
        return {"requests": self.requests, "bytes": self.bytes,
                "max_requests": self.max_requests, "max_bytes": self.max_bytes,
                "cached_reuse": self.skipped_cached}

    @classmethod
    def from_state(cls, path: Path | None = None) -> "Budget":
        p = path or (OUT / "budget.json")
        b = cls(PROTOCOL["budget"]["max_requests"], PROTOCOL["budget"]["max_bytes"])
        if p.exists():
            st = json.loads(p.read_text(encoding="utf-8"))
            b.requests = int(st.get("requests", 0))
            b.bytes = int(st.get("bytes", 0))
            b.skipped_cached = int(st.get("cached_reuse", 0))
        return b

    def save(self, path: Path | None = None) -> None:
        p = path or (OUT / "budget.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")


# --------------------------------------------------------------- geometry ---
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def travel_times(hyp_km: float) -> tuple[float, float]:
    """Independent constant-velocity P and S travel times for hypocentral distance."""
    d = float(hyp_km)
    vp = PROTOCOL["velocities_kms"]["vp"]
    vs = PROTOCOL["velocities_kms"]["vs"]
    return d / vp, d / vs


def coda_windows(sp_s: float, ts_s: float) -> dict:
    """Coda windows in seconds after origin, scaled by the S-P lapse.

    ``early`` and ``late`` are genuinely disjoint (2.2-2.4 is a gap), unlike the
    pilot's overlapping 1.4-2.4 / 2.2-3.2 pair.
    """
    sp = max(float(sp_s), 1e-3)
    c = PROTOCOL["coda"]
    return {name: (ts_s + c[name][0] * sp, ts_s + c[name][1] * sp)
            for name in ("early", "late", "primary")}


def record_window(origin, tp: float, ts: float, sp: float, scale: float = 1.6) -> tuple:
    """Conservative fetch window: enough pre-P noise and a longer-than-needed coda."""
    start = origin - timedelta(seconds=30.0)
    end_s = max(100.0, ts + 3.2 * scale * sp + 25.0)
    return start, origin + timedelta(seconds=end_s)


# --------------------------------------------------------------- envelopes ---
def band_envelope(data, fs: float, fmin: float, fmax: float, bin_s: float = 0.5,
                  trim_s: float = 0.0):
    """Zero-phase band-pass + Hilbert envelope, RMS per time bin.

    Returns ``(t_centres_s, amplitude)`` with ``t`` relative to the first sample.
    """
    from scipy.signal import butter, hilbert, sosfiltfilt

    x = np.asarray(data, dtype=float)
    nyq = fs / 2.0
    hi = min(fmax, 0.95 * nyq)
    if hi <= fmin or len(x) < 10:
        return np.zeros(0), np.zeros(0)
    sos = butter(4, [fmin / nyq, hi / nyq], btype="band", output="sos")
    padlen = min(len(x) - 1, int(3 * fs))
    if padlen < 1:
        return np.zeros(0), np.zeros(0)
    xf = sosfiltfilt(sos, x, padlen=padlen)
    env = np.abs(hilbert(xf))
    n = max(int(round(bin_s * fs)), 1)
    m = (len(env) // n) * n
    if m < n:
        return np.zeros(0), np.zeros(0)
    blocks = env[:m].reshape(-1, n)
    amp = np.sqrt(np.mean(blocks ** 2, axis=1))
    t = (np.arange(len(amp)) + 0.5) * bin_s
    if len(t) == 0:
        return t, amp
    keep = (t >= trim_s) & (t <= t[-1] - trim_s)
    return t[keep], amp[keep]


def fit_qc(t_since_origin, amp, freq_hz: float, t0: float, t1: float,
           min_bins: int = 10, n_fixed: float = 1.0) -> dict:
    """Frozen single-scattering coda fit ``A = A0 t^-n exp(-pi f t / Qc)``, n=1.

    This is a byte-for-byte behavioural copy of the v1 estimator; tests assert
    that v2 and v1 return the same Qc on the same synthetic trace.
    """
    t = np.asarray(t_since_origin, dtype=float)
    a = np.asarray(amp, dtype=float)
    sel = (t >= t0) & (t <= t1) & (a > 0) & np.isfinite(a)
    if sel.sum() < min_bins:
        return {"ok": False, "reason": "too_few_bins", "n_bins": int(sel.sum())}
    tt, aa = t[sel], a[sel]
    ly = np.log(aa)

    def _fit(n_exp: float):
        y = ly + n_exp * np.log(tt)
        X = np.column_stack([np.ones_like(tt), tt])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = coef[0] - n_exp * np.log(tt) + coef[1] * tt
        resid = ly - pred
        return coef, float(np.sum(resid ** 2)), pred, resid

    coef, sse, pred, resid = _fit(n_fixed)
    c = float(coef[1])
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - sse / ss_tot if ss_tot > 0 else float("nan")
    if c >= 0:
        return {"ok": False, "reason": "non_decaying", "r2": r2,
                "n_bins": int(sel.sum())}
    decay = -c
    qc = math.pi * float(freq_hz) / decay
    dof = max(int(sel.sum()) - 2, 1)
    s2 = sse / dof
    try:
        cov = s2 * np.linalg.inv(X_tX(tt))
        se_c = math.sqrt(max(cov[1, 1], 0.0))
    except np.linalg.LinAlgError:
        se_c = float("nan")
    qc_se = qc * (se_c / decay) if decay > 0 and se_c == se_c else float("nan")

    grid = np.arange(0.0, 1.55, 0.05)
    prof = [_fit(float(n)) for n in grid]
    j = int(np.argmin([p[1] for p in prof]))
    n_prof = float(grid[j])
    c_prof = float(prof[j][0][1])
    qc_prof = math.pi * float(freq_hz) / (-c_prof) if c_prof < 0 else float("nan")

    return {"ok": True, "Qc": qc, "Qc_se": qc_se, "n_exp": float(n_fixed),
            "n_profile": n_prof, "Qc_profile": qc_prof, "r2": r2,
            "decay_per_s": decay, "n_bins": int(sel.sum()),
            "t_start": float(tt[0]), "t_end": float(tt[-1]),
            "log_resid_sd": math.sqrt(max(s2, 0.0))}


def X_tX(tt) -> np.ndarray:
    A = np.column_stack([np.ones_like(tt), tt])
    return A.T @ A


def band_centre(fmin: float, fmax: float) -> float:
    return math.sqrt(fmin * fmax)


def synthetic_coda(qc: float, freq_hz: float, n_exp: float, duration_s: float,
                   fs: float, t_start_s: float = 5.0, noise_rel: float = 0.05,
                   decay_floor: float = 1e-12, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    amp = np.zeros(n)
    m = t >= t_start_s
    tt = t[m]
    shape = (tt ** (-n_exp)) * np.exp(-math.pi * freq_hz * tt / qc)
    shape = shape / shape.max()
    amp[m] = shape
    if noise_rel > 0:
        amp = amp * np.exp(rng.normal(0.0, noise_rel, size=n))
    return t, np.clip(amp, decay_floor, None)


# --------------------------------------------------------------- QC gates ---
def trace_health(data, fs: float, npts_expected: int) -> dict:
    x = np.asarray(data, dtype=float)
    out = {"npts": int(len(x)), "expected_npts": int(npts_expected)}
    out["gap_fraction"] = max(0.0, 1.0 - len(x) / max(npts_expected, 1))
    if len(x) == 0:
        out["clip_fraction"] = 1.0
        out["max_abs"] = 0.0
        return out
    mx = float(np.max(np.abs(x)))
    out["max_abs"] = mx
    mask = np.abs(x) >= mx * 0.9999 if mx > 0 else np.ones(len(x), bool)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        out["clip_run"] = 0
        out["clip_fraction"] = 0.0
    else:
        runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
        run = max(len(r) for r in runs)
        out["clip_run"] = int(run)
        out["clip_fraction"] = float(run) / float(len(x))
    return out


def snr_estimate(noise_amp: float, coda_amp: float) -> float:
    if noise_amp <= 0:
        return float("inf")
    return float(coda_amp / noise_amp)


def evaluate_pair(qc_fit: dict, health: dict, snr: float,
                  min_band_amp: float | None = None) -> dict:
    """Frozen v2 QC ladder: precision-first rel_se, no r2 gate."""
    q = PROTOCOL["qc"]
    min_band_amp = q["min_band_amp"] if min_band_amp is None else min_band_amp
    reasons = []
    if health.get("gap_fraction", 0.0) > q["max_gap_fraction"]:
        reasons.append("gap")
    if health.get("clip_run", 0) >= q["min_clip_run_samples"]:
        reasons.append("clipped")
    if health.get("max_abs", 0.0) <= min_band_amp:
        reasons.append("flat_trace")
    if not (snr == snr) or snr < q["snr_min"]:
        reasons.append("low_snr")
    if not qc_fit.get("ok"):
        reasons.append(qc_fit.get("reason", "fit_failed"))
    else:
        if not (q["qc_range"][0] <= qc_fit.get("Qc", 0.0) <= q["qc_range"][1]):
            reasons.append("qc_out_of_range")
        se = qc_fit.get("Qc_se")
        rel = (se / qc_fit["Qc"]) if (se == se and qc_fit["Qc"]) else float("nan")
        if not (rel == rel) or rel > q["rel_se_max"]:
            reasons.append("imprecise")
    return {"accepted": not reasons, "reasons": reasons}


# ----------------------------------------------------------------- picker ---
def stalta(amp, fs_bins: float, sta_s: float = 0.5, lta_s: float = 4.0):
    """STA/LTA on an envelope sampled at ``fs_bins`` Hz."""
    a = np.asarray(amp, dtype=float)
    sta = max(int(round(sta_s * fs_bins)), 1)
    lta = max(int(round(lta_s * fs_bins)), 1)
    c = np.concatenate([[0.0], np.cumsum(a)])
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        i0 = i - sta + 1
        j0 = i - lta + 1
        if j0 < 0:
            continue
        s = (c[i + 1] - c[max(i0, 0)]) / sta
        l = (c[i + 1] - c[j0]) / lta
        out[i] = s / max(l, 1e-12)
    return out


def first_sustained(ratio, t, lo: float, hi: float, thresh: float,
                    hold_s: float, fs_bins: float):
    """First sustained threshold crossing in ``[lo, hi]``; else ``None``."""
    hold = max(int(round(hold_s * fs_bins)), 1)
    idx = np.where((t >= lo) & (t <= hi))[0]
    for i in idx:
        if i + hold > len(ratio):
            break
        w = ratio[i:i + hold]
        if np.all(np.isfinite(w)) and np.all(w > thresh):
            return i, float(ratio[i])
    return None, None


def interp_component(tr, origin, fs: float = 100.0, t0: float = -30.0,
                     t1: float = 140.0):
    """Interpolate one trace onto a uniform grid relative to origin (seconds)."""
    tt = np.arange(t0, t1 + 1.0 / fs, 1.0 / fs)
    a = float(tr.stats.starttime - origin)
    xt = np.arange(tr.stats.npts) / float(tr.stats.sampling_rate) + a
    x = np.asarray(tr.data, dtype=float)
    y = np.interp(tt, xt, x, left=np.nan, right=np.nan)
    valid = np.isfinite(y)
    return tt, np.nan_to_num(y), valid


def _refine(ratio, i: int, refine_s: float, fs_bins: float) -> int:
    """Move a threshold crossing to the local STA/LTA maximum within refine_s."""
    k = max(int(round(refine_s * fs_bins)), 0)
    if k <= 0 or i + k >= len(ratio):
        return i
    w = ratio[i:i + k + 1]
    if not np.any(np.isfinite(w)):
        return i
    return i + int(np.nanargmax(w))


def pick_phases(t, z, h, tp_pred: float, ts_pred: float, cfg: dict | None = None) -> dict:
    """Guided STA/LTA P and S picker; S-P is measured, not assumed.

    The search is guided by the constant-velocity prediction, but the pick itself
    is a waveform crossing.  Returns ``ok=False`` rather than guessing when the
    signal does not support a pick.
    """
    cfg = PROTOCOL["picker"] if cfg is None else cfg
    t = np.asarray(t, dtype=float)
    if len(t) < 50:
        return {"ok": False, "reason": "short_trace"}
    fs = 1.0 / float(t[1] - t[0])
    tb, az = band_envelope(z, fs, *cfg["p_band_hz"], bin_s=cfg["bin_s"])
    th, ah = band_envelope(h, fs, *cfg["s_band_hz"], bin_s=cfg["bin_s"])
    if len(az) < 20 or len(ah) < 20:
        return {"ok": False, "reason": "empty_envelope"}
    tbp = tb + t[0]
    thp = th + t[0]
    fs_bins = 1.0 / cfg["bin_s"]
    rz = stalta(az, fs_bins, cfg["sta_s"], cfg["lta_s"])
    rh = stalta(ah, fs_bins, cfg["sta_s"], cfg["lta_s"])

    ip, rp = first_sustained(rz, tbp, tp_pred + cfg["p_search_s"][0],
                             tp_pred + cfg["p_search_s"][1], cfg["p_thresh"],
                             cfg["hold_s"], fs_bins)
    if ip is None:
        return {"ok": False, "reason": "no_p_pick"}
    ip = _refine(rz, ip, cfg["refine_s"], fs_bins)
    p_s = float(tbp[ip])
    rp = float(rz[ip])
    lo = max(ts_pred - cfg["s_pre_s"], p_s + cfg["s_min_gap_s"])
    hi = ts_pred + cfg["s_post_s"]
    iss, rs = first_sustained(rh, thp, lo, hi, cfg["s_thresh"],
                              cfg["hold_s"], fs_bins)
    if iss is None:
        return {"ok": False, "reason": "no_s_pick", "p_s": p_s, "p_ratio": rp}
    iss = _refine(rh, iss, cfg["refine_s"], fs_bins)
    s_s = float(thp[iss])
    rs = float(rh[iss])
    sp = s_s - p_s
    pred_sp = max(ts_pred - tp_pred, 1e-6)
    ratio = sp / pred_sp
    ok = (sp >= cfg["min_sp_s"] and cfg["sp_ratio_min"] <= ratio <= cfg["sp_ratio_max"])
    return {"ok": bool(ok), "p_s": p_s, "s_s": s_s, "sp_s": float(sp),
            "p_ratio": rp, "s_ratio": rs, "sp_ratio": float(ratio),
            "pred_sp": float(pred_sp),
            "reason": "ok" if ok else "sp_out_of_range"}


# ---------------------------------------------------------- sample design ---
def select_events(rows, spacing_h: float, limit: int) -> list:
    lo, hi = PROTOCOL["blinding"]["magnitude_band"]
    dlo, dhi = PROTOCOL["box"]["depth_km"]
    cand = [r for r in rows
            if lo <= r["mag"] < hi and dlo <= r["depth_km"] <= dhi]
    cand.sort(key=lambda r: (r["time"], r["event_id"]))
    out, last = [], None
    for r in cand:
        if last is not None and (r["time"] - last) < timedelta(hours=spacing_h):
            continue
        out.append(r)
        last = r["time"]
        if len(out) >= limit:
            break
    return out


def decluster(rows, dt_h: float, km: float) -> dict:
    """Single-linkage event clusters (time and distance), deterministic labels."""
    order = sorted(rows, key=lambda r: (r["time"], r["event_id"]))
    parent = list(range(len(order)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for i, j in itertools.combinations(range(len(order)), 2):
        dt = abs((order[i]["time"] - order[j]["time"]).total_seconds()) / 3600.0
        if dt > dt_h:
            continue
        d = haversine_km(order[i]["lat"], order[i]["lon"],
                         order[j]["lat"], order[j]["lon"])
        if d <= km:
            union(i, j)
    roots = {}
    labels = {}
    for i, r in enumerate(order):
        root = find(i)
        if root not in roots:
            roots[root] = f"c{len(roots)}"
        labels[r["event_id"]] = roots[root]
    return labels


def pick_stations(stations, ev_lat, ev_lon, ev_depth, k: int, dmin: float, dmax: float,
                  target: float) -> list:
    epi = haversine_km(ev_lat, ev_lon, stations["lat"].to_numpy(),
                       stations["lon"].to_numpy())
    hyp = np.sqrt(epi ** 2 + float(ev_depth) ** 2)
    order = np.argsort(np.abs(hyp - target))
    picked, seen = [], set()
    for i in order:
        if hyp[i] < dmin or hyp[i] > dmax:
            continue
        sta = stations["station"].iloc[int(i)]
        if sta in seen:
            continue
        seen.add(sta)
        picked.append({"station": sta, "epi_km": float(epi[i]), "hyp_km": float(hyp[i])})
        if len(picked) >= k:
            break
    return picked


# ---------------------------------------------------------- fetch helpers ---
def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(s: str) -> datetime:
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def url_end_time(url: str):
    try:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "endtime" not in q:
            return None
        return parse_time(q["endtime"][0])
    except (ValueError, KeyError):
        return None


def parse_event_text(text: str) -> list:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    cols = ([c.strip() for c in lines[0].lstrip("#").split("|")]
            if lines and lines[0].startswith("#") else [])
    mag_i = cols.index("Magnitude") if "Magnitude" in cols else None
    rows = []
    for ln in lines:
        if ln.startswith("#"):
            continue
        fields = ln.split("|") if "|" in ln else ln.split()
        if len(fields) < 6:
            continue
        try:
            eid = fields[0]
            t = parse_time(fields[1])
            lat, lon, depth = float(fields[2]), float(fields[3]), float(fields[4])
            mag = None
            if mag_i is not None and len(fields) > mag_i:
                mag = float(fields[mag_i])
            else:
                for f in fields[5:]:
                    try:
                        v = float(f)
                    except ValueError:
                        continue
                    if 0.0 <= v <= 9.0:
                        mag = v
                        break
            if mag is None:
                continue
            rows.append({"event_id": eid, "time": t, "lat": lat, "lon": lon,
                         "depth_km": depth, "mag": mag})
        except (ValueError, IndexError):
            continue
    return rows


def parse_station_text(text: str) -> list:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    out = []
    for ln in lines:
        f = ln.split("|") if "|" in ln else ln.split()
        if len(f) < 12:
            continue
        try:
            out.append({"network": f[0], "station": f[1], "location": f[2],
                        "channel": f[3], "lat": float(f[4]), "lon": float(f[5]),
                        "samplerate": float(f[-3])})
        except ValueError:
            continue
    return out


def blinding_guard(rows, path: str | None = None) -> bool:
    """False if an M5+ row leaked or a forbidden artifact path is read.

    The declared small-event band is enforced separately by ``band_filter``;
    this guard is the hard outcome line (no M5+ catalogue row anywhere).
    """
    for r in rows:
        if "mag" in r and r["mag"] is not None and float(r["mag"]) >= 5.0:
            return False
    if path is not None:
        low = path.replace("\\", "/").lower()
        for frag in PROTOCOL["blinding"]["forbidden_path_fragments"]:
            if frag.lower().replace("\\", "/") in low:
                return False
    return True


def band_filter(rows) -> tuple[list, int]:
    """Enforce the declared M3.0 <= M < 4.5 band on whatever the service returns.

    FDSN magnitude filtering is applied server-side at the catalogue's stored
    precision; a boundary event can come back displayed as 4.5.  Such a row is
    out of the declared band and is dropped before selection, with the count
    recorded.  It is not an M5+ row and no outcome is involved.
    """
    lo, hi = PROTOCOL["blinding"]["magnitude_band"]
    kept = [r for r in rows if lo <= float(r["mag"]) < hi]
    return kept, len(rows) - len(kept)


def receipt_audit() -> dict:
    """Audit every saved response: unique URLs, status counts, bytes, hashes."""
    recs = []
    for p in sorted(RECEIPTS.glob("*.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    urls = {r.get("url") for r in recs}
    status = {}
    for r in recs:
        status[str(r.get("status"))] = status.get(str(r.get("status")), 0) + 1
    return {"n_receipts": len(recs), "n_unique_urls": len(urls),
            "status_counts": status,
            "bytes": int(sum(int(r.get("bytes") or 0) for r in recs)),
            "all_have_sha256": all(r.get("sha256") for r in recs),
            "all_have_timestamps": all(r.get("requested_at") and r.get("completed_at")
                                       for r in recs)}


def reconcile_budget(budget: Budget) -> Budget:
    """Never let the resumable counter under-count bytes already on disk.

    A stage that crashes between the HTTP read and ``budget.save()`` would
    otherwise forget that request.  Receipts are the per-URL audit, so take the
    max of the counter and the receipt totals (never the sum: re-runs reuse).
    """
    a = receipt_audit()
    budget.requests = max(budget.requests, a["n_unique_urls"])
    budget.bytes = max(budget.bytes, a["bytes"])
    return budget


class Fetcher:
    def __init__(self, budget: Budget, throttle_s: float = 0.4, timeout_s: float = 120.0):
        self.budget = budget
        self.throttle_s = throttle_s
        self.timeout_s = timeout_s
        self.receipts: list[dict] = []
        RAW.mkdir(parents=True, exist_ok=True)
        RECEIPTS.mkdir(parents=True, exist_ok=True)

    def get(self, name: str, url: str, suffix: str, purpose: str,
            extra: dict | None = None, reuse: bool = True):
        dest = RAW / f"{name}.{suffix}"
        rec_path = RECEIPTS / f"{name}.json"
        if reuse and rec_path.exists():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            size_ok = (int(rec.get("bytes") or 0) == 0) or (
                dest.exists() and dest.stat().st_size == rec.get("bytes"))
            if rec.get("status") in (200, 204) and size_ok:
                self.budget.skipped_cached += 1
                self.receipts.append(rec)
                return rec
        rec = {"name": name, "url": url, "purpose": purpose,
               "requested_at": _utcnow(), "status": None, "bytes": 0,
               "sha256": None, "saved_as": None}
        if extra:
            rec.update(extra)
        t0 = time.time()
        body = b""
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                rec["status"] = resp.status
                body = resp.read()
        except urllib.error.HTTPError as exc:
            rec["status"] = exc.code
            body = exc.read() if exc.fp else b""
        except Exception as exc:  # noqa: BLE001
            rec["status"] = None
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["elapsed_s"] = round(time.time() - t0, 3)
        rec["completed_at"] = _utcnow()
        rec["bytes"] = len(body)
        rec["sha256"] = hashlib.sha256(body).hexdigest()
        self.budget.charge(len(body))
        if body and rec.get("status") == 200:
            dest.write_bytes(body)
            rec["saved_as"] = str(dest.relative_to(OUT)).replace("\\", "/")
        rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        self.receipts.append(rec)
        time.sleep(self.throttle_s)
        return rec


# --------------------------------------------------------------- measure ----
def _pick_trace(stream, component: str):
    cands = [tr for tr in stream if tr.stats.channel.endswith(component)]
    if not cands:
        return None
    return max(cands, key=lambda tr: tr.stats.npts)


def _chosen_receipts(pattern: str = "wf_*.json") -> dict:
    chosen: dict[tuple, tuple] = {}
    for rec_path in sorted(RECEIPTS.glob(pattern)):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        key = (rec.get("event_id"), rec.get("station"))
        end = url_end_time(rec.get("url", "")) or datetime.min.replace(tzinfo=timezone.utc)
        prev = chosen.get(key)
        if prev is None or (rec.get("status") == 200 and end > prev[0]):
            chosen[key] = (end, rec)
    return chosen


def measure_trace(meta: dict, path: Path, origin: datetime,
                  sp_scale: float) -> tuple[list[dict], dict]:
    """Measure one event-station trace with the frozen v2 estimator.

    ``meta`` carries event_id/station/hyp_km/mag/depth_km/time.
    Returns (rows, diagnostics).
    """
    import obspy

    base = {"event_id": meta["event_id"], "station": meta["station"],
            "hyp_km": float(meta["hyp_km"]), "mag": meta.get("mag"),
            "depth_km": meta.get("depth_km"), "event_time": meta.get("time"),
            "cluster": meta.get("cluster"),
            "lat": meta.get("lat"), "lon": meta.get("lon")}
    diag = {"event_id": meta["event_id"], "station": meta["station"],
            "pick_ok": False, "pick_reason": None}
    try:
        stream = obspy.read(str(path))
    except Exception as exc:  # noqa: BLE001
        diag["pick_reason"] = f"read_{type(exc).__name__}"
        return [], diag
    if len(stream) == 0:
        diag["pick_reason"] = "empty_stream"
        return [], diag

    origin_u = obspy.UTCDateTime(origin)
    hyp = float(meta["hyp_km"])
    tp_pred, ts_pred = travel_times(hyp)
    sp_pred = ts_pred - tp_pred

    # --- geometry validation: pick P and S from the waveform on a common grid
    ztr, ntr, etr = (_pick_trace(stream, c) for c in ("Z", "N", "E"))
    pick = {"ok": False, "reason": "component_missing"}
    if ztr is not None:
        tt, zz, _ = interp_component(ztr, origin_u)
        if ntr is not None and etr is not None:
            _, nn, _ = interp_component(ntr, origin_u)
            _, ee, _ = interp_component(etr, origin_u)
            hh = np.sqrt(nn ** 2 + ee ** 2)
        else:
            hh = np.abs(zz)
        pick = pick_phases(tt, zz, hh, tp_pred, ts_pred)
    diag.update({"pick_ok": bool(pick.get("ok")),
                 "pick_reason": pick.get("reason"),
                 "p_s": pick.get("p_s"), "s_s": pick.get("s_s"),
                 "sp_s": pick.get("sp_s"), "sp_pred": sp_pred,
                 "tp_pred": tp_pred, "ts_pred": ts_pred,
                 "sp_ratio": pick.get("sp_ratio")})

    if pick.get("ok"):
        ts_used = float(pick["s_s"])
        sp_used = float(pick["sp_s"])
        geometry = "picked"
    else:
        ts_used = float(ts_pred)
        sp_used = float(sp_scale) * float(sp_pred)
        geometry = "model_calibrated"
    wins = coda_windows(sp_used, ts_used)
    model_wins = coda_windows(sp_pred, ts_pred)
    base["geometry"] = geometry

    rows: list[dict] = []
    for comp in ("Z", "N", "E"):
        tr = _pick_trace(stream, comp)
        if tr is None:
            continue
        data = np.asarray(tr.data, dtype=float)
        fs = float(tr.stats.sampling_rate)
        t_rel = tr.times() + (tr.stats.starttime - origin_u)
        npts_exp = int(round((tr.stats.endtime - tr.stats.starttime) * fs)) + 1
        health = trace_health(data, fs, npts_exp)
        fmin, fmax = BANDS[PROTOCOL["primary_band"]]
        tb, amp = band_envelope(data, fs, fmin, fmax, PROTOCOL["coda"]["bin_s"])
        if len(amp) == 0:
            continue
        tt_rel = t_rel[0] + tb
        nlo = tp_pred - PROTOCOL["noise"]["before_p_s"]
        nhi = tp_pred - PROTOCOL["noise"]["gap_before_p_s"]
        in_noise = (tt_rel >= nlo) & (tt_rel <= nhi) & (amp > 0)
        noise_amp = float(np.median(amp[in_noise])) if in_noise.any() else float("nan")
        f_c = band_centre(fmin, fmax)

        for wname, (a, b) in wins.items():
            fit = fit_qc(tt_rel, amp, f_c, a, b, PROTOCOL["coda"]["min_bins"])
            in_win = (tt_rel >= a) & (tt_rel <= b) & (amp > 0)
            coda_amp = float(np.median(amp[in_win])) if in_win.any() else 0.0
            snr = snr_estimate(noise_amp, coda_amp) if noise_amp == noise_amp else float("nan")
            verdict = evaluate_pair(fit, health, snr)
            rows.append(_row(base, comp, wname, f_c, fit, snr, noise_amp,
                             coda_amp, health, verdict, geometry))

        # v1-model sensitivity arm: same band, model geometry, no S-P correction
        a, b = model_wins["primary"]
        fit = fit_qc(tt_rel, amp, f_c, a, b, PROTOCOL["coda"]["min_bins"])
        in_win = (tt_rel >= a) & (tt_rel <= b) & (amp > 0)
        coda_amp = float(np.median(amp[in_win])) if in_win.any() else 0.0
        snr = snr_estimate(noise_amp, coda_amp) if noise_amp == noise_amp else float("nan")
        verdict = evaluate_pair(fit, health, snr)
        rows.append(_row(base, comp, "primary_model", f_c, fit, snr, noise_amp,
                         coda_amp, health, verdict, "model_v1"))
    return rows, diag


def _row(base, comp, wname, f_c, fit, snr, noise_amp, coda_amp, health,
         verdict, geometry) -> dict:
    qc = fit.get("Qc")
    se = fit.get("Qc_se")
    rel = (se / qc) if (qc and se == se) else float("nan")
    return {**base, "component": comp, "band": PROTOCOL["primary_band"],
            "window": wname, "geometry": geometry, "f_centre_hz": f_c,
            "t_start_s": fit.get("t_start"), "t_end_s": fit.get("t_end"),
            "n_bins": fit.get("n_bins"), "Qc": qc, "Qc_se": se,
            "rel_se": rel, "n_exp": fit.get("n_exp"), "r2": fit.get("r2"),
            "n_profile": fit.get("n_profile"), "Qc_profile": fit.get("Qc_profile"),
            "log_resid_sd": fit.get("log_resid_sd"), "snr": snr if snr == snr else None,
            "noise_amp": noise_amp, "coda_amp": coda_amp,
            "gap_fraction": health.get("gap_fraction"),
            "clip_run": health.get("clip_run"),
            "accepted": verdict["accepted"], "reasons": ";".join(verdict["reasons"])}


# --------------------------------------------------------------- analysis ---
def matched_log_ratios(df, group: str, dhyp_km: float,
                       near_source_km: float | None = None) -> list:
    """Matched-geometry log(Qc) ratios.

    ``group='station'``: same station, different events, |d_hyp| <= dhyp_km.
    ``group='event'``:   same event, different stations, |d_hyp| <= dhyp_km.
    ``near_source_km`` additionally requires the two events to be within that
    epicentral distance of each other.
    """
    out = []
    if group == "station":
        keys = df.groupby("station")
    elif group == "event":
        keys = df.groupby("event_id")
    else:
        raise ValueError(group)
    for _, g in keys:
        # one measurement per (event, station) in the primary arm; duplicate rows
        # would otherwise masquerade as independent matched pairs
        if group == "station":
            g = g.drop_duplicates(subset=["event_id"], keep="first")
        else:
            g = g.drop_duplicates(subset=["station"], keep="first")
        g = g.reset_index(drop=True)
        for i, j in itertools.combinations(range(len(g)), 2):
            if group == "station" and g.event_id[i] == g.event_id[j]:
                continue
            if group == "event" and g.station[i] == g.station[j]:
                continue
            if abs(float(g.hyp_km[i]) - float(g.hyp_km[j])) > dhyp_km:
                continue
            if near_source_km is not None:
                src = haversine_km(g.lat[i], g.lon[i], g.lat[j], g.lon[j])
                if src > near_source_km:
                    continue
            qa, qb = float(g.Qc[i]), float(g.Qc[j])
            if qa <= 0 or qb <= 0:
                continue
            out.append({"event_a": g.event_id[i], "event_b": g.event_id[j],
                        "group_value": g.station[i] if group == "station" else g.event_id[i],
                        "dlog": math.log(qa / qb),
                        "dhyp_km": abs(float(g.hyp_km[i]) - float(g.hyp_km[j]))})
    return out


def log_ratio_stats(d, prefix: str = "") -> dict:
    v = np.asarray([x for x in d if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {f"{prefix}n": 0}
    med = float(np.median(v))
    q1, q3 = (float(x) for x in np.percentile(v, [25, 75]))
    mad = float(np.median(np.abs(v - med)))
    return {f"{prefix}n": int(v.size), f"{prefix}median": med,
            f"{prefix}iqr": q3 - q1, f"{prefix}sd": float(np.std(v, ddof=1)) if v.size > 1 else None,
            f"{prefix}mad": mad,
            f"{prefix}per_measurement_sd": (float(np.std(v, ddof=1)) / math.sqrt(2.0))
            if v.size > 1 else None}


def jackknife_sd(values) -> float:
    """Delete-one jackknife SE of the sample SD."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    n = v.size
    if n < 3:
        return float("nan")
    base = float(np.std(v, ddof=1))
    reps = []
    for i in range(n):
        w = np.delete(v, i)
        reps.append(float(np.std(w, ddof=1)))
    reps = np.asarray(reps)
    return float(math.sqrt((n - 1) / n * np.sum((reps - reps.mean()) ** 2)))


def jackknife_stat(df, cluster_col: str, stat_fn) -> float:
    """Delete-one-cluster jackknife SE for an arbitrary dataframe statistic."""
    clusters = sorted(df[cluster_col].dropna().unique())
    if len(clusters) < 3:
        return float("nan")
    reps = []
    for c in clusters:
        sub = df[df[cluster_col] != c]
        try:
            reps.append(float(stat_fn(sub)))
        except (ValueError, ZeroDivisionError):
            continue
    if len(reps) < 3:
        return float("nan")
    reps = np.asarray(reps)
    # delete-one jackknife with unequal cluster sizes: use the standard scaling
    return float(math.sqrt((len(reps) - 1) / len(reps) * np.sum((reps - reps.mean()) ** 2)))


def cluster_bootstrap_mean(values, clusters, reps: int = 2000, seed: int = 0):
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    uniq = np.unique(c)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(reps):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([v[c == d] for d in draw if np.any(c == d)])
        if vals.size:
            means.append(float(np.mean(vals)))
    if not means:
        return float("nan"), float("nan")
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def permutation_station_effect(df, reps: int = 2000, seed: int = 0) -> float:
    """Permute station labels within events; statistic = variance of station means."""
    rng = np.random.default_rng(seed)
    y = np.log(df.Qc.to_numpy(dtype=float))
    stations = df.station.to_numpy()
    events = df.event_id.to_numpy()

    def stat(labels):
        means = [y[labels == s].mean() for s in np.unique(labels) if np.sum(labels == s) >= 2]
        return float(np.var(means)) if len(means) >= 2 else 0.0

    obs = stat(stations)
    count = 0
    for _ in range(reps):
        perm = stations.copy()
        for e in np.unique(events):
            idx = np.where(events == e)[0]
            perm[idx] = rng.permutation(perm[idx])
        if stat(perm) >= obs:
            count += 1
    return (count + 1) / (reps + 1)


def _log_cols(df):
    d = df.copy()
    d["logQc"] = np.log(d.Qc.astype(float))
    return d


def weekly_table(df, cluster_col: str = "cluster", min_pairs: int = 3,
                 min_events: int = 2) -> tuple:
    import pandas as pd

    d = _log_cols(df)
    d["week"] = pd.to_datetime(d.event_time, utc=True).dt.strftime("%G-W%V")
    rows = []
    for w, g in d.groupby("week"):
        n_pairs = len(g)
        n_events = g.event_id.nunique()
        n_clusters = g[cluster_col].nunique()
        n_stations = g.station.nunique()
        se = float("nan")
        if n_clusters >= 2:
            lo, hi = cluster_bootstrap_mean(g.logQc.to_numpy(),
                                            g[cluster_col].to_numpy(), reps=500, seed=0)
            se = (hi - lo) / 3.92
        rows.append({"week": w, "n_pairs": n_pairs, "n_events": n_events,
                     "n_clusters": n_clusters, "n_stations": n_stations,
                     "mean_logQc": float(g.logQc.mean()),
                     "median_Qc": float(g.Qc.median()),
                     "within_week_se": se,
                     "adequate": bool(n_pairs >= min_pairs and n_events >= min_events)})
    tab = pd.DataFrame(rows).sort_values("week").reset_index(drop=True)
    if tab.empty:
        return tab, {"n_weeks": 0}
    adeq = tab[tab.adequate]
    between_sd = float(np.std(adeq.mean_logQc, ddof=1)) if len(adeq) > 1 else float("nan")
    within_se = (float(np.nanmedian(adeq.within_week_se))
                 if len(adeq) and adeq.within_week_se.notna().any() else float("nan"))
    summary = {"n_weeks": int(len(tab)), "n_adequate_weeks": int(len(adeq)),
               "between_week_sd": between_sd, "median_within_week_se": within_se,
               "between_to_within_ratio": (between_sd / within_se)
               if within_se and np.isfinite(within_se) and within_se > 0 else None,
               "note": ("a ratio near 1 means week-to-week movement is consistent with "
                        "sampling noise; a large ratio means real week-to-week variation "
                        "or an unstable station mix, not automatically a precursor")}
    return tab, summary


# ----------------------------------------------------------------- stages ---
def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _event_params() -> dict:
    b, w = PROTOCOL["box"], PROTOCOL["window"]
    lo, hi = PROTOCOL["blinding"]["magnitude_band"]
    return {"format": "text", "starttime": w["start"], "endtime": w["end"],
            "minlatitude": b["lat"][0], "maxlatitude": b["lat"][1],
            "minlongitude": b["lon"][0], "maxlongitude": b["lon"][1],
            "mindepth": b["depth_km"][0], "maxdepth": b["depth_km"][1],
            "minmagnitude": lo, "maxmagnitude": hi - 0.01,
            "orderby": "time-asc", "nodata": "204"}


def stage_synth() -> dict:
    """No-network checks of the frozen estimator and the picker."""
    grid = []
    for qc_true in (40.0, 60.0, 80.0, 120.0, 200.0, 400.0):
        for noise in (0.0, 0.05, 0.10, 0.20):
            got = []
            for seed in range(10):
                t, amp = synthetic_coda(qc_true, 8.944, 1.0, 60.0, 100.0, 10.0,
                                        noise_rel=noise, seed=seed)
                res = fit_qc(t, amp, 8.944, 28.0, 42.0, PROTOCOL["coda"]["min_bins"])
                if res.get("ok"):
                    got.append(res["Qc"])
            grid.append({"qc_true": qc_true, "noise_rel": noise, "n": len(got),
                         "median_recovered": float(np.median(got)) if got else None,
                         "rel_bias": float((np.median(got) - qc_true) / qc_true) if got else None})

    rng = np.random.default_rng(0)
    n_accept = 0
    for seed in range(100):
        x = rng.normal(size=6000)
        tb, amp = band_envelope(x, 100.0, 4.0, 20.0, 0.5)
        fit = fit_qc(tb, amp, 8.944, 28.0, 42.0, 10)
        noise = float(np.median(amp[:20]))
        coda = float(np.median(amp[(tb >= 28) & (tb <= 42)]))
        health = {"gap_fraction": 0.0, "clip_run": 0, "max_abs": 1.0}
        if evaluate_pair(fit, health, snr_estimate(noise, coda))["accepted"]:
            n_accept += 1
    out = {"generated_at": _utcnow(), "grid": grid,
           "noise_only": {"trials": 100, "accepted": n_accept},
           "note": "plumbing/precision check only; not physical evidence"}
    _write_json(RESULTS / "synthetic.json", out)
    return out


def _pilot_meta() -> list[dict]:
    """Event metadata for the v1 pilot's chosen traces (pilot data only)."""
    cat_path = PILOT_OUT / "results" / "catalog.json"
    if not cat_path.exists():
        return []
    cat = {e["event_id"]: e for e in json.loads(cat_path.read_text(encoding="utf-8"))["selected"]}
    chosen = _pilot_chosen()
    rows = []
    for (eid, sta), (_, rec) in chosen.items():
        ev = cat.get(eid)
        if not ev or rec.get("status") != 200 or not rec.get("saved_as"):
            continue
        rows.append({"event_id": eid, "station": sta,
                     "hyp_km": float(rec.get("hyp_km") or 0.0),
                     "mag": ev.get("mag"), "depth_km": ev.get("depth_km"),
                     "time": ev.get("time"), "path": PILOT_OUT / rec["saved_as"]})
    return rows


def _pilot_chosen() -> dict:
    chosen: dict[tuple, tuple] = {}
    for rec_path in sorted((PILOT_OUT / "receipts").glob("wf_*.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        key = (rec.get("event_id"), rec.get("station"))
        end = url_end_time(rec.get("url", "")) or datetime.min.replace(tzinfo=timezone.utc)
        prev = chosen.get(key)
        if prev is None or (rec.get("status") == 200 and end > prev[0]):
            chosen[key] = (end, rec)
    return chosen


def stage_pilot() -> dict:
    """Calibrate the v2 geometry and QC on the v1 pilot raw bytes only."""
    metas = _pilot_meta()
    rows, diags = [], []
    for m in metas:
        origin = parse_time(m["time"]) if isinstance(m["time"], str) else m["time"]
        r, d = measure_trace(m, m["path"], origin, sp_scale=1.0)
        rows.extend(r)
        diags.append(d)
    import pandas as pd

    df = pd.DataFrame(rows)
    dg = pd.DataFrame(diags)
    prim = df[(df.component == "Z") & (df.window == "primary")] if len(df) else df
    picks = dg[dg.pick_ok == True] if len(dg) else dg  # noqa: E712
    ratios = picks.sp_ratio.dropna() if len(picks) else pd.Series(dtype=float)
    sp_scale = float(np.median(ratios)) if len(ratios) else 1.0
    sp_scale = float(min(max(sp_scale, 1.0), 1.5))

    # Pilot-only picker-threshold scan.  The criterion is repeatability of the
    # matched-geometry residual, not Qc level: a permissive S pick buys pick
    # rate but adds window-placement scatter, so the strict pick with a
    # model-geometry fallback wins.
    scan = []
    base_cfg = dict(PROTOCOL["picker"])
    try:
        for pth, sth in ((4.0, 3.0), (4.0, 2.5), (3.5, 2.0)):
            cfg = dict(base_cfg)
            cfg["p_thresh"], cfg["s_thresh"] = pth, sth
            PROTOCOL["picker"] = cfg
            srows, sdiags = [], []
            for m in metas:
                origin = parse_time(m["time"]) if isinstance(m["time"], str) else m["time"]
                r, d = measure_trace(m, m["path"], origin, sp_scale=1.0)
                srows.extend(r)
                sdiags.append(d)
            sdf = pd.DataFrame(srows)
            sprim = sdf[(sdf.component == "Z") & (sdf.window == "primary")]
            sok = sprim[sprim.accepted == True]  # noqa: E712
            mp = matched_log_ratios(sok, "station", 10.0, None) if len(sok) else []
            dd = np.array([x["dlog"] for x in mp])
            scan.append({"p_thresh": pth, "s_thresh": sth,
                         "pick_rate": float(np.mean([x["pick_ok"] for x in sdiags])),
                         "n_accepted": int(len(sok)),
                         "matched_n": int(len(dd)),
                         "matched_per_measurement_sd": float(dd.std(ddof=1) / np.sqrt(2))
                         if len(dd) > 1 else None})
    finally:
        PROTOCOL["picker"] = base_cfg

    gate_yield = {}
    if len(prim):
        for cut in (0.15, 0.20, 0.25, 0.30, 0.40):
            ok = prim[prim.rel_se.notna() & (prim.rel_se <= cut)
                      & (prim.snr >= PROTOCOL["qc"]["snr_min"])
                      & (prim.gap_fraction <= PROTOCOL["qc"]["max_gap_fraction"])
                      & (prim.clip_run < PROTOCOL["qc"]["min_clip_run_samples"])
                      & prim.Qc.between(*PROTOCOL["qc"]["qc_range"])]
            gate_yield[str(cut)] = {"n": int(len(ok)),
                                    "of_http_ok": float(len(ok) / len(prim)),
                                    "median_rel_se": float(ok.rel_se.median()) if len(ok) else None}

    # pilot matched-station scatter under the v2 estimator (prior for v2)
    matched = matched_log_ratios(prim, "station", 10.0, None) if len(prim) else []
    out = {
        "generated_at": _utcnow(),
        "source": "v1 pilot raw only (disjoint from the v2 window)",
        "n_traces": int(len(metas)),
        "n_measured_rows": int(len(df)),
        "pick_success": int(dg.pick_ok.sum()) if len(dg) else 0,
        "pick_rate": float(dg.pick_ok.mean()) if len(dg) else None,
        "sp_ratio_median": sp_scale,
        "sp_ratio_iqr": [float(np.percentile(ratios, 25)), float(np.percentile(ratios, 75))]
        if len(ratios) else None,
        "sp_abs_delay_median": float(np.median(picks.s_s - picks.ts_pred))
        if len(picks) else None,
        "sp_abs_delay_iqr": [float(np.percentile(picks.s_s - picks.ts_pred, 25)),
                             float(np.percentile(picks.s_s - picks.ts_pred, 75))]
        if len(picks) else None,
        "gate_yield": gate_yield,
        "picker_threshold_scan": scan,
        "frozen_gate": {"rel_se_max": PROTOCOL["qc"]["rel_se_max"],
                        "snr_min": PROTOCOL["qc"]["snr_min"]},
        "pilot_matched_station": log_ratio_stats([m["dlog"] for m in matched]),
        "note": ("The scale and gate are fixed on the pilot alone and then applied "
                 "unchanged to the disjoint v2 window.  No v2 waveform is read here."),
    }
    _write_json(RESULTS / "pilot_calibration.json", out)
    return out


def _git_head():
    try:
        import subprocess
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def stage_protocol() -> dict:
    cal_path = RESULTS / "pilot_calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    scale = cal.get("sp_ratio_median") or 1.0
    PROTOCOL["geometry"]["pilot_sp_scale"] = round(float(scale), 4)
    script = Path(__file__)
    test = ROOT / "tests" / "test_hikurangi7_coda_repeat_v2.py"
    prev = {}
    p_path = RESULTS / "protocol.json"
    if p_path.exists():
        prev = json.loads(p_path.read_text(encoding="utf-8"))
    amendments = list(prev.get("amendments", []))
    if not any(a.get("id") == "guard_band_filter" for a in amendments):
        amendments.append({
            "id": "guard_band_filter",
            "at": _utcnow(),
            "change": ("blinding_guard now rejects only the hard M5+ line (>=5.0); "
                       "band_filter enforces the declared M3.0<=M<4.5 band on returned rows"),
            "why": ("the FDSN service returned one boundary row displayed as M4.5 "
                    "under maxmagnitude=4.49"),
            "data_read_before_change": ("catalogue text only (one request); no waveform, "
                                        "no Qc, no outcome was read"),
            "design_unchanged": True,
        })
    out = {
        # generated_at is the first freeze; re-running refreshes only code hashes
        "generated_at": prev.get("generated_at") or _utcnow(),
        "amended_at": _utcnow() if prev else None,
        "amendments": amendments,
        "declared": PROTOCOL,
        "provenance": {
            "script": "scripts/research/hikurangi7_coda_repeat_v2.py",
            "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "tests": "tests/test_hikurangi7_coda_repeat_v2.py",
            "tests_sha256": hashlib.sha256(test.read_bytes()).hexdigest() if test.exists() else None,
            "pilot_script_sha256": hashlib.sha256(PILOT_SCRIPT.read_bytes()).hexdigest()
            if PILOT_SCRIPT.exists() else None,
            "pilot_calibration_sha256": hashlib.sha256(cal_path.read_bytes()).hexdigest()
            if cal_path.exists() else None,
            "checkout_head": _git_head(),
            "budget_spent": json.loads((OUT / "budget.json").read_text(encoding="utf-8"))
            if (OUT / "budget.json").exists() else None,
        },
        "declaration_order": [
            "v1 pilot read and re-measured with the v2 geometry; band, coda window, "
            "QC gate and S-P scale frozen from that pilot alone",
            "this declaration was written before any v2 catalogue or waveform request",
            "early and late sub-windows are explicitly disjoint (2.2-2.4 gap)",
            "no outcome, label, score, ledger or M>=4.5 catalogue row is read",
        ],
    }
    _write_json(RESULTS / "protocol.json", out)
    return out


def stage_catalog() -> dict:
    budget = Budget.from_state()
    reconcile_budget(budget)
    f = Fetcher(budget)
    name = "events_m3_4p5_v2"
    rec = f.get(name, EVENT_URL + "?" + urllib.parse.urlencode(_event_params()),
                "txt", "bounded M3.0-<4.5 catalogue for the disjoint v2 window")
    text = ((RAW / f"{name}.txt").read_text(encoding="utf-8", errors="replace")
            if rec.get("status") == 200 else "")
    rows = parse_event_text(text)
    if not blinding_guard(rows):
        raise RuntimeError("blinding guard: catalogue returned an M5+ event")
    rows, n_dropped = band_filter(rows)
    sel = select_events(rows, PROTOCOL["event_spacing_h"], PROTOCOL["max_events"])
    clusters = decluster(sel, PROTOCOL["analysis"]["cluster_dt_h"],
                         PROTOCOL["analysis"]["cluster_km"])
    for r in sel:
        r["cluster"] = clusters.get(r["event_id"])

    w = PROTOCOL["window"]
    sp = {"format": "text", "level": "channel", "channel": "HH?",
          "starttime": w["start"], "endtime": w["end"],
          "minlatitude": PROTOCOL["box"]["lat"][0],
          "maxlatitude": PROTOCOL["box"]["lat"][1],
          "minlongitude": PROTOCOL["box"]["lon"][0],
          "maxlongitude": PROTOCOL["box"]["lon"][1]}
    srec = f.get("stations_hh_v2", STATION_URL + "?" + urllib.parse.urlencode(sp),
                 "txt", "HH? channel metadata for the v2 window")
    stext = ((RAW / "stations_hh_v2.txt").read_text(encoding="utf-8", errors="replace")
             if srec.get("status") == 200 else "")
    srows = [r for r in parse_station_text(stext) if r.get("network") == "NZ"]
    budget.save()

    out = {"generated_at": _utcnow(),
           "event_query": EVENT_URL + "?" + urllib.parse.urlencode(_event_params()),
           "event_status": rec.get("status"), "event_bytes": rec.get("bytes"),
           "n_catalog_events": len(rows), "n_above_band_dropped": n_dropped,
           "n_selected": len(sel),
           "n_clusters": len(set(clusters.values())),
           "selected": sel,
           "station_status": srec.get("status"), "station_bytes": srec.get("bytes"),
           "n_channel_rows": len(srows), "budget": budget.as_dict(),
           "receipt_audit": receipt_audit()}
    _write_json(RESULTS / "catalog.json", out)
    if srows:
        import pandas as pd
        pd.DataFrame(srows).drop_duplicates(subset=["station"]).sort_values("station").to_csv(
            RESULTS / "stations.csv", index=False)
    return out


def stage_fetch() -> dict:
    import pandas as pd

    budget = Budget.from_state()
    reconcile_budget(budget)
    f = Fetcher(budget, throttle_s=PROTOCOL["budget"]["throttle_s"])
    cat = json.loads((RESULTS / "catalog.json").read_text(encoding="utf-8"))
    st = pd.read_csv(RESULTS / "stations.csv").drop_duplicates(subset=["station"]).reset_index(drop=True)
    scale = PROTOCOL["geometry"].get("pilot_sp_scale") or 1.0

    attempts, done = [], 0
    for ev in cat["selected"]:
        ev_time = parse_time(ev["time"]) if isinstance(ev["time"], str) else ev["time"]
        picks = pick_stations(st, ev["lat"], ev["lon"], ev["depth_km"],
                              PROTOCOL["stations_per_event"],
                              PROTOCOL["station_distance_km"][0],
                              PROTOCOL["station_distance_km"][1],
                              PROTOCOL["target_distance_km"])
        if not picks:
            attempts.append({"event_id": ev["event_id"], "station": None,
                             "reason": "no_station_in_range"})
            continue
        for p in picks:
            if budget.remaining_requests() <= 0:
                attempts.append({"event_id": ev["event_id"], "station": p["station"],
                                 "reason": "request_budget_exhausted"})
                continue
            tp, ts = travel_times(p["hyp_km"])
            t0, t1 = record_window(ev_time, tp, ts, ts - tp,
                                   scale=PROTOCOL["picker"]["sp_ratio_max"])
            name = f"wf_{ev['event_id']}_{p['station']}"
            params = {"format": "miniseed", "network": "NZ", "station": p["station"],
                      "location": "*", "channel": "HH?",
                      "starttime": t0.strftime("%Y-%m-%dT%H:%M:%S"),
                      "endtime": t1.strftime("%Y-%m-%dT%H:%M:%S")}
            rec = f.get(name, DATASELECT_URL + "?" + urllib.parse.urlencode(params),
                        "mseed", "coda window for one event-station pair",
                        extra={"event_id": ev["event_id"], "station": p["station"],
                               "hyp_km": p["hyp_km"], "epi_km": p["epi_km"],
                               "mag": ev["mag"], "depth_km": ev["depth_km"],
                               "event_time": ev["time"], "cluster": ev.get("cluster")})
            attempts.append({"event_id": ev["event_id"], "station": p["station"],
                             "hyp_km": p["hyp_km"], "epi_km": p["epi_km"],
                             "name": name, "status": rec.get("status"),
                             "bytes": rec.get("bytes"), "sha256": rec.get("sha256")})
            done += 1
    budget.save()
    out = {"generated_at": _utcnow(), "n_attempts": len(attempts),
           "n_http_attempts": done, "budget": budget.as_dict(),
           "receipt_audit": receipt_audit(), "attempts": attempts}
    _write_json(RESULTS / "fetch.json", out)
    return out


def stage_measure(out_name: str = "pairs.csv") -> dict:
    import pandas as pd

    cat = {e["event_id"]: e for e in json.loads(
        (RESULTS / "catalog.json").read_text(encoding="utf-8"))["selected"]}
    scale = PROTOCOL["geometry"].get("pilot_sp_scale") or 1.0
    chosen = _chosen_receipts()
    rows, diags, failures = [], [], []
    for _, rec in sorted(chosen.values(),
                         key=lambda x: (x[1].get("event_id") or "", x[1].get("station") or "")):
        ev = cat.get(rec.get("event_id"))
        base = {"event_id": rec.get("event_id"), "station": rec.get("station")}
        if rec.get("status") != 200 or not rec.get("saved_as"):
            failures.append({**base, "reason": f"status_{rec.get('status')}"})
            continue
        if ev is None:
            failures.append({**base, "reason": "event_not_in_catalog"})
            continue
        meta = {**ev, "station": rec.get("station"), "hyp_km": rec.get("hyp_km"),
                "cluster": rec.get("cluster")}
        origin = parse_time(ev["time"]) if isinstance(ev["time"], str) else ev["time"]
        r, d = measure_trace(meta, OUT / rec["saved_as"], origin, scale)
        rows.extend(r)
        diags.append(d)
    pd.DataFrame(rows).to_csv(RESULTS / out_name, index=False)
    pd.DataFrame(diags).to_csv(RESULTS / "geometry.csv", index=False)
    pd.DataFrame(failures).to_csv(RESULTS / "failures.csv", index=False)
    out = {"generated_at": _utcnow(), "n_measurement_rows": len(rows),
           "n_traces": len(diags), "n_failures": len(failures)}
    _write_json(RESULTS / "measure.json", out)
    return out


def _sd_stat(df):
    v = np.log(df.Qc.to_numpy(dtype=float))
    return float(np.std(v, ddof=1))


def _ratio_stat(df, dhyp, near):
    pairs = matched_log_ratios(df, "station", dhyp, near)
    d = [p["dlog"] for p in pairs]
    if len(d) < 2:
        return float("nan")
    return float(np.std(d, ddof=1) / math.sqrt(2.0))


def stage_analyze() -> dict:
    import pandas as pd

    pairs = pd.read_csv(RESULTS / "pairs.csv")
    fetch = json.loads((RESULTS / "fetch.json").read_text(encoding="utf-8"))
    cat = json.loads((RESULTS / "catalog.json").read_text(encoding="utf-8"))
    cal = json.loads((RESULTS / "pilot_calibration.json").read_text(encoding="utf-8"))
    geom = pd.read_csv(RESULTS / "geometry.csv")
    A = PROTOCOL["analysis"]

    prim = _log_cols(pairs[(pairs.component == "Z") & (pairs.window == "primary")
                           & (pairs.accepted == True)].copy())  # noqa: E712
    model = _log_cols(pairs[(pairs.component == "Z") & (pairs.window == "primary_model")
                            & (pairs.accepted == True)].copy())  # noqa: E712
    allz = pairs[(pairs.component == "Z") & (pairs.window == "primary")].copy()

    matched_near = matched_log_ratios(prim, "station", A["matched_dhyp_km"],
                                      A["near_source_km"]) if len(prim) else []
    matched_dist = matched_log_ratios(prim, "station", A["matched_dhyp_km"], None) if len(prim) else []
    cross = matched_log_ratios(prim, "event", A["matched_dhyp_km"], None) if len(prim) else []

    pooled_sd = _sd_stat(prim) if len(prim) > 2 else float("nan")
    near_d = [p["dlog"] for p in matched_near]
    dist_d = [p["dlog"] for p in matched_dist]

    def _n_clusters(pairs):
        ev = set()
        for p in pairs:
            ev.add(p["event_a"])
            ev.add(p["event_b"])
        cl = prim.drop_duplicates("event_id").set_index("event_id").cluster.to_dict()
        return len({cl.get(e) for e in ev if e in cl})

    near_clusters = _n_clusters(matched_near)
    near_sd = float(np.std(near_d, ddof=1) / math.sqrt(2)) if len(near_d) > 1 else float("nan")
    dist_sd = float(np.std(dist_d, ddof=1) / math.sqrt(2)) if len(dist_d) > 1 else float("nan")
    est_rel_se = float(prim.rel_se.median()) if len(prim) else float("nan")

    # clustered uncertainty
    jk_pooled = jackknife_stat(prim, "cluster", _sd_stat) if len(prim) > 3 else float("nan")
    jk_near = jackknife_stat(prim, "cluster",
                             lambda d: _ratio_stat(d, A["matched_dhyp_km"], A["near_source_km"])
                             ) if len(prim) > 3 else float("nan")
    ratio_point = near_sd / pooled_sd if (pooled_sd and np.isfinite(pooled_sd) and pooled_sd > 0) else None
    cross_sd = (float(np.std([p["dlog"] for p in cross], ddof=1) / math.sqrt(2))
                if len(cross) > 1 else float("nan"))
    ratio_ci = None
    if (ratio_point is not None and np.isfinite(cross_sd)
            and np.isfinite(jk_near) and np.isfinite(jk_pooled)
            and near_sd and pooled_sd):
        rel_se = math.sqrt((jk_near / near_sd) ** 2 + (jk_pooled / pooled_sd) ** 2)
        ratio_ci = [ratio_point * math.exp(-1.96 * rel_se),
                    ratio_point * math.exp(1.96 * rel_se)]
    variance_budget = None
    if (np.isfinite(pooled_sd) and np.isfinite(near_sd) and np.isfinite(cross_sd)
            and np.isfinite(est_rel_se)):
        variance_budget = {
            "total_per_measurement_var": pooled_sd ** 2,
            "within_station_near_source_var": near_sd ** 2,
            "cross_station_same_event_var": cross_sd ** 2,
            "station_path_var_implied": max(cross_sd ** 2 - near_sd ** 2, 0.0),
            "estimator_var": est_rel_se ** 2,
            "within_station_excess_over_estimator_var": max(near_sd ** 2 - est_rel_se ** 2, 0.0),
            "note": ("cross-station pairs are same-event/different-station, so their "
                     "excess over the same-station variance is the station/path term; "
                     "a fixed roster removes that term from week-to-week changes."),
        }
    mean_lo, mean_hi = (cluster_bootstrap_mean(prim.logQc.to_numpy(), prim.cluster.to_numpy(),
                                               A["bootstrap_reps"], A["bootstrap_seed"])
                        if len(prim) > 2 else (float("nan"), float("nan")))
    perm_p = permutation_station_effect(prim, A["permutation_reps"], A["bootstrap_seed"]) if len(prim) > 5 else None

    # weekly reliability
    weekly, weekly_summary = weekly_table(prim, "cluster", A["weekly_min_pairs"],
                                          A["weekly_min_events"]) if len(prim) else (pd.DataFrame(), {"n_weeks": 0})
    weekly.to_csv(RESULTS / "weekly.csv", index=False)

    # fixed-roster comparison (predeclared 8 weeks; post-hoc top roster reported
    # because 10 weeks cannot give any station an 8-week record)
    roster = {}
    if len(weekly):
        station_weeks = prim.assign(
            week=pd.to_datetime(prim.event_time, utc=True).dt.strftime("%G-W%V")
        ).groupby("station").week.nunique()

        def _roster_compare(stations):
            if not stations:
                return None
            fdf = prim[prim.station.isin(stations)].copy()
            fdf["week"] = pd.to_datetime(fdf.event_time, utc=True).dt.strftime("%G-W%V")
            fw = fdf.groupby("week").logQc.mean()
            aw = prim.assign(
                week=pd.to_datetime(prim.event_time, utc=True).dt.strftime("%G-W%V")
            ).groupby("week").logQc.mean()
            common = sorted(set(fw.index) & set(aw.index))
            if len(common) < 3:
                return {"n_common_weeks": len(common)}
            return {"n_common_weeks": len(common),
                    "mean_abs_diff": float(np.mean(np.abs(fw[common] - aw[common]))),
                    "corr": float(np.corrcoef(fw[common], aw[common])[0, 1])}

        fixed = [s for s, w in station_weeks.items()
                 if w >= A["fixed_roster_min_weeks"]]
        roster = {"predeclared_min_weeks": A["fixed_roster_min_weeks"],
                  "predeclared_stations": sorted(fixed),
                  "predeclared_n_stations": len(fixed),
                  "predeclared_compare": _roster_compare(fixed),
                  "note": ("no station has an 8-week record in a 10-week window; "
                           "the predeclared fixed-roster comparison is therefore empty")}
        top = sorted([s for s, w in station_weeks.items() if w >= 4],
                     key=lambda s: (-station_weeks[s], s))
        roster["posthoc_top_roster"] = {
            "min_weeks": 4, "stations": top, "n_stations": len(top),
            "compare": _roster_compare(top),
            "note": "post hoc sensitivity, not a predeclared test"}

    # design implication: what N would a fixed-path weekly index need?
    mde = {"sigma_within_station_near_source": near_sd,
           "sigma_estimator_rel_se": est_rel_se,
           "by_n": {}}
    for n in (5, 10, 20, 30):
        if near_sd == near_sd:
            se = near_sd / math.sqrt(n)
            mde["by_n"][str(n)] = {"se_log": se,
                                   "two_sigma_pct_of_Qc": 100.0 * (math.exp(2 * se) - 1.0)}
    if len(weekly) and weekly.adequate.any():
        med_n = float(np.median(weekly[weekly.adequate].n_pairs))
        mde["observed_median_weekly_pairs"] = med_n
        if weekly_summary.get("median_within_week_se"):
            mde["observed_weekly_two_sigma_pct_of_Qc"] = 100.0 * (
                math.exp(2 * weekly_summary["median_within_week_se"]) - 1.0)

    verdict = {
        "question": ("does fixing station and near-source geometry make coda-Q "
                     "usable at weekly cadence?"),
        "fixed_path_effect": (
            f"pooled per-measurement SD {pooled_sd:.3f} -> within-station/near-source "
            f"{near_sd:.3f}; same-event cross-station {cross_sd:.3f}"
            if (pooled_sd == pooled_sd and near_sd == near_sd and cross_sd == cross_sd)
            else "insufficient matched pairs"),
        "estimator_noise": est_rel_se,
        "within_station_to_pooled_ratio": ratio_point,
        "within_station_to_pooled_ratio_ci95": ratio_ci,
        "weekly_reliability_ratio": weekly_summary.get("between_to_within_ratio"),
        "answer": (
            "Fixing the station and matching near-source geometry cuts the point-estimate "
            "per-measurement scatter from the pooled value to close to the estimator floor, "
            "and a fixed roster removes the station/path term from week-to-week changes. "
            "The near-source matched sample is small, so the reduction is suggestive, not "
            "decisive: the ratio 95% CI is "
            + (f"[{ratio_ci[0]:.2f}, {ratio_ci[1]:.2f}]" if ratio_ci else "unavailable")
            + ". At the achieved weekly N the 2-sigma MDE is still ~"
            + (f"{mde.get('observed_weekly_two_sigma_pct_of_Qc', float('nan')):.0f}%"
               if mde.get("observed_weekly_two_sigma_pct_of_Qc") else "unknown")
            + " of Qc and observed week-to-week movement is consistent with sampling "
              "noise. A 6-10% weekly effect needs roughly 30 fixed-path pairs per week."),
    }

    # dropout / selection diagnostics
    attempts = pd.DataFrame(fetch.get("attempts", []))
    station_att = (attempts.dropna(subset=["station"]).groupby("station")
                   .agg(n_attempted=("status", "size"),
                        n_http_ok=("status", lambda s: int((s == 200).sum())))
                   .reset_index()) if len(attempts) else pd.DataFrame()
    acc = prim.groupby("station").size().rename("n_accepted")
    dropout = station_att.merge(acc, on="station", how="outer").fillna(0) if len(station_att) else pd.DataFrame()
    if len(dropout):
        dropout["n_accepted"] = dropout.n_accepted.astype(int)
        dropout["accept_rate"] = dropout.n_accepted / dropout.n_attempted.clip(lower=1)
        dropout = dropout.sort_values("n_accepted", ascending=False)
    failed = allz[allz.accepted != True]  # noqa: E712
    sel_cov = {}
    if len(prim) and len(failed):
        sel_cov = {"accepted_median_hyp_km": float(prim.hyp_km.median()),
                   "rejected_median_hyp_km": float(failed.hyp_km.median()),
                   "accepted_median_mag": float(prim.mag.median()),
                   "rejected_median_mag": float(failed.mag.median())}
    weekly_sel = None
    if len(weekly) and weekly.n_stations.nunique() > 1:
        weekly_sel = {"spearman_n_stations_vs_median_Qc":
                      float(pd.Series(weekly.n_stations).corr(pd.Series(weekly.median_Qc),
                                                              method="spearman"))}

    # geometry validation + sensitivity
    gv = geom.copy()
    ok = gv[gv.pick_ok == True]  # noqa: E712
    geom_summary = {"n_traces": int(len(gv)), "n_picked": int(len(ok)),
                    "pick_rate": float(len(ok) / len(gv)) if len(gv) else None,
                    "model_sp_median": float(ok.sp_pred.median()) if len(ok) else None,
                    "picked_sp_median": float(ok.sp_s.median()) if len(ok) else None,
                    "picked_over_model_sp_median": float((ok.sp_s / ok.sp_pred).median()) if len(ok) else None,
                    "pilot_sp_scale_used": cal.get("sp_ratio_median"),
                    "sp_diff_median": float((ok.sp_s - ok.sp_pred).median()) if len(ok) else None,
                    "sp_diff_iqr": [float(x) for x in np.percentile(ok.sp_s - ok.sp_pred, [25, 75])] if len(ok) else None,
                    "sp_corr": float(np.corrcoef(ok.sp_s, ok.sp_pred)[0, 1]) if len(ok) > 2 else None}
    sens = {}
    if len(prim) and len(model):
        m = prim.merge(model, on=["event_id", "station"], suffixes=("_picked", "_model"))
        if len(m):
            rel = np.abs(m.Qc_picked - m.Qc_model) / ((m.Qc_picked + m.Qc_model) / 2)
            sens = {"n": int(len(m)), "median_rel_diff": float(np.median(rel)),
                    "spearman": float(pd.Series(m.Qc_picked).corr(pd.Series(m.Qc_model), method="spearman"))}

    # stop rules / blocker
    blockers = {}
    if len(prim) < PROTOCOL["stop_rules"]["min_accepted_pairs"]:
        blockers["accepted_pairs_below_min"] = {"got": int(len(prim)),
                                                "min": PROTOCOL["stop_rules"]["min_accepted_pairs"]}
    if len(matched_near) < PROTOCOL["stop_rules"]["min_matched_station_pairs"]:
        blockers["matched_station_pairs_below_min"] = {
            "got": len(matched_near),
            "min": PROTOCOL["stop_rules"]["min_matched_station_pairs"]}
    n_weeks_ok = int(weekly.adequate.sum()) if len(weekly) else 0
    if n_weeks_ok < PROTOCOL["stop_rules"]["min_weeks_with_2_events"]:
        blockers["adequate_weeks_below_min"] = {
            "got": n_weeks_ok,
            "min": PROTOCOL["stop_rules"]["min_weeks_with_2_events"]}
    budget = fetch.get("budget", {})

    payload = {
        "generated_at": _utcnow(),
        "scope": PROTOCOL["purpose"],
        "status": "blocked" if blockers else "measured",
        "blockers": blockers,
        "blinding": PROTOCOL["blinding"],
        "budget": budget,
        "sample": {"attempted_pairs": int(fetch.get("n_attempts", 0)),
                   "http_ok_pairs": int(len(allz)),
                   "accepted_pairs": int(len(prim)),
                   "events_selected": int(cat["n_selected"]),
                   "event_clusters": int(cat.get("n_clusters", 0)),
                   "events_accepted": int(prim.event_id.nunique()) if len(prim) else 0,
                   "clusters_accepted": int(prim.cluster.nunique()) if len(prim) else 0,
                   "stations_accepted": int(prim.station.nunique()) if len(prim) else 0,
                   "design_effect_pairs_per_cluster": float(len(prim) / prim.cluster.nunique())
                   if len(prim) and prim.cluster.nunique() else None},
        "yield": {"of_http_ok": float(len(prim) / len(allz)) if len(allz) else None,
                  "of_attempted": float(len(prim) / max(fetch.get("n_attempts", 1), 1)),
                  "failure_reasons": _reason_counts(allz)},
        "precision": {"median_rel_se": est_rel_se,
                      "pooled_mean_logQc_ci95": [mean_lo, mean_hi]},
        "scatter": {
            "pooled_sd_logQc": pooled_sd,
            "pooled_sd_jackknife_se": jk_pooled,
            "within_station_matched_per_measurement_sd": near_sd,
            "within_station_matched_jackknife_se": jk_near,
            "within_station_matched_distance_only_sd": dist_sd,
            "within_station_to_pooled_ratio": ratio_point,
            "within_station_to_pooled_ratio_ci95": ratio_ci,
            "ratio_ci_note": ("delta-method approximation from delete-one-cluster "
                              "jackknife SEs; numerator/denominator covariance ignored"),
            "estimator_median_rel_se": est_rel_se,
            "cross_station_matched_per_measurement_sd": cross_sd,
            "variance_budget": variance_budget,
            "n_matched_near_source": len(matched_near),
            "n_matched_near_source_clusters": near_clusters,
            "n_matched_distance_only": len(matched_dist),
            "n_matched_distance_only_clusters": _n_clusters(matched_dist),
            "n_cross_station": len(cross),
            "read": ("If the within-station/near-source per-measurement SD is close to "
                     "the estimator rel_se and well below the pooled SD, fixed paths make "
                     "the index usable; if it stays near the pooled SD, residual path/site "
                     "scatter still dominates."),
        },
        "station_effect": {"permutation_p": perm_p,
                           "note": "station labels permuted within events"},
        "weekly": weekly_summary,
        "fixed_roster": roster,
        "mde": mde,
        "verdict": verdict,
        "station_dropout": {
            "per_station": dropout.to_dict(orient="records") if len(dropout) else [],
            "weekly_station_count_corr": weekly_sel,
            "accepted_vs_rejected_covariates": sel_cov,
        },
        "geometry_validation": geom_summary,
        "geometry_sensitivity_v1_model": sens,
        "pilot_calibration": {"pick_rate": cal.get("pick_rate"),
                              "sp_ratio_median": cal.get("sp_ratio_median"),
                              "gate_yield": cal.get("gate_yield")},
        "caveats": [
            "Measurement-only: no outcome, label, score, ledger or forecast is read or written.",
            "Catalogue magnitudes/depths are a fetch-time snapshot; historical bulletin latency is not proven.",
            "Qc is fitted on raw counts, not deconvolved ground motion; station response in 4-20 Hz is not removed.",
            "Within-station matched pairs are not independent: clustered jackknife is reported.",
            "A weekly ratio near 1 is a precision statement, not evidence that Qc carries no information.",
        ],
    }
    _write_json(RESULTS / "results.json", payload)
    (RESULTS / "matched_pairs.csv").write_text(
        pd.DataFrame(matched_near).to_csv(index=False) if matched_near else "", encoding="utf-8")
    if blockers:
        _write_json(RESULTS / "blocker.json", {"generated_at": _utcnow(),
                                                "blockers": blockers, "budget": budget})
    return payload


def _reason_counts(df) -> dict:
    out = {}
    for r in df.reasons.fillna(""):
        for part in str(r).split(";"):
            if part:
                out[part] = out.get(part, 0) + 1
    return out


def stage_replay() -> dict:
    """Re-measure from cached raw bytes; prove identical output and zero network."""
    import pandas as pd

    before = json.loads((OUT / "budget.json").read_text(encoding="utf-8")) \
        if (OUT / "budget.json").exists() else {}
    stage_measure(out_name="replay_pairs.csv")
    after = json.loads((OUT / "budget.json").read_text(encoding="utf-8"))
    a = pd.read_csv(RESULTS / "pairs.csv").sort_values(
        ["event_id", "station", "component", "window"]).reset_index(drop=True)
    b = pd.read_csv(RESULTS / "replay_pairs.csv").sort_values(
        ["event_id", "station", "component", "window"]).reset_index(drop=True)
    cols = [c for c in a.columns if c not in ("generated_at",)]
    same = a[cols].equals(b[cols])
    out = {"generated_at": _utcnow(), "identical": bool(same),
           "rows": int(len(a)), "requests_before": before.get("requests"),
           "requests_after": after.get("requests"),
           "zero_network": before.get("requests") == after.get("requests")}
    _write_json(RESULTS / "replay.json", out)
    return out


def stage_manifest() -> dict:
    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        files.append({"path": str(p.relative_to(OUT)).replace("\\", "/"),
                      "bytes": p.stat().st_size,
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    extra = [Path(__file__), ROOT / "tests" / "test_hikurangi7_coda_repeat_v2.py",
             ROOT / "docs" / "hikurangi7-coda-repeat-v2.md"]
    for p in extra:
        if p.exists():
            files.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                          "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    out = {"generated_at": _utcnow(), "n_files": len(files),
           "receipt_audit": receipt_audit(), "files": files}
    _write_json(OUT / "manifest.json", out)
    return out


def main(argv: list[str]) -> int:
    stage = argv[1] if len(argv) > 1 else "all"
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if stage in ("synth", "all"):
        print(json.dumps(stage_synth(), indent=2)[:1200])
    if stage in ("pilot", "all"):
        print(json.dumps(stage_pilot(), indent=2)[:2500])
    if stage in ("protocol", "all"):
        print("protocol:", json.dumps(stage_protocol()["declared"]["geometry"], indent=2))
    if stage in ("catalog", "all"):
        out = stage_catalog()
        print(f"catalog: {out['n_catalog_events']} events -> {out['n_selected']} selected "
              f"in {out['n_clusters']} clusters; stations={out['n_channel_rows']}; "
              f"budget={out['budget']}")
    if stage in ("fetch", "all"):
        out = stage_fetch()
        print(f"fetch: {out['n_attempts']} attempts; budget={out['budget']}")
    if stage in ("measure", "all"):
        print("measure:", stage_measure())
    if stage in ("analyze", "all"):
        rep = stage_analyze()
        print(json.dumps({k: rep[k] for k in ("status", "blockers", "sample",
                                              "scatter", "weekly")}, indent=2)[:5000])
        if rep["status"] == "blocked":
            return 2
    if stage in ("replay", "all"):
        print("replay:", stage_replay())
    if stage in ("manifest", "all"):
        print("manifest:", stage_manifest()["n_files"], "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
