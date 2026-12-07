"""Hikurangi-7: continuous inter-station ambient-noise dv/v measurement (v2).

Supersedes ``hikurangi7_ambient_noise_v1`` (preserved unchanged).  v1 was a
bounded 120-request / 50 MiB feasibility probe that correctly reported
``BLOCKED-BY-BUDGET``: the declared 1-day-cadence, 21-day-reference + 7-day-current
design needs ~1.7 GB and ~2,016 bounded requests.  Jaan authorised that download.

Stages: protocol -> plan -> smoke -> acquire -> verify -> measure -> report -> manifest.

Outcome blind by construction: the only URLs this script may issue are
``fdsnws/station``, ``fdsnws/dataselect`` and the GeoNet S3 bucket.  Any URL that
looks like a catalogue/label/score endpoint raises ``OutcomeAccess``.

Local-only research artifact: this worker does not commit, push, publish, edit the
schedule or switch branches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_ambient_noise_v2"
RAW = OUT / "raw"
RECEIPTS = OUT / "receipts"
OBJECTS = RECEIPTS / "objects"
LOGS = OUT / "logs"
RESULTS = OUT / "results"
CC_CACHE = RESULTS / "cc_cache"
LEDGER = RECEIPTS / "run.jsonl"

FDSN = "https://service.geonet.org.nz/fdsnws"
S3 = "https://geonet-open-data.s3.ap-southeast-2.amazonaws.com"

BAND = (0.08, 0.5)            # 2-12.5 s period: existing v1 band
CODA = (18.0, 90.0)           # existing v1 coda window
MAX_LAG_S = 120.0
SIGNAL_WIN = (10.0, 90.0)
NOISE_WIN = (95.0, 120.0)

STATIONS = ("PUZ", "URZ", "PXZ", "BFZ", "OXZ", "CVZ")
PAIRS = (
    ("T1", "PUZ", "URZ", 102.3, "northern Hikurangi forearc"),
    ("T2", "PXZ", "BFZ", 89.1, "southern Hikurangi / Wairarapa coast"),
    ("C1", "OXZ", "CVZ", 143.7, "distant control, South Island"),
)

REF_DAYS = 21
CUR_DAYS = 7
TOTAL_DAYS = REF_DAYS + CUR_DAYS

FS_RAW = 100.0
FS_TARGET = 20.0
MIN_HOUR_DUTY = 0.90
MIN_DUTY = 0.95

TARGET_PRECISION = 1.0e-3        # 0.1 %: 2x the largest published Hikurangi SSE dv/v
MIN_SNR = 3.0
MIN_SYMMETRY = 0.3
EPS_MAX = 0.02

THROTTLE_S = 0.75
MAX_REQUESTS = 2100
MAX_BYTES = 2_684_354_560        # 2.5 GiB
MIN_FREE_BYTES = 26_843_545_600  # 25 GiB floor
NO_RETRIES = 0
CHUNK = 1 << 20
MIN_DAY_BYTES = 5_000_000
HTTP_TIMEOUT = 180
BACKLOG_DAYS = 3

UA = {"User-Agent": "eqpred-hikurangi7-ambient-noise-v2/1 (read-only research)"}
FORBIDDEN_URL_TOKENS = ("/event/", "comcat", "label", "ledger", "prediction",
                        "score", "forecast", "fdsnws/event")


# --------------------------------------------------------------------------
# guards and small helpers
# --------------------------------------------------------------------------


class OutcomeAccess(RuntimeError):
    """Raised if a URL could expose a target outcome."""


class BudgetExceeded(RuntimeError):
    """Raised when a request/byte/disk cap would be exceeded."""


class WindowUnavailable(RuntimeError):
    """Raised when no complete 28-day block exists in the archive."""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assert_outcome_blind(url: str) -> None:
    low = url.lower()
    for tok in FORBIDDEN_URL_TOKENS:
        if tok in low:
            raise OutcomeAccess(f"refusing outcome-bearing URL token {tok!r}: {url}")


def free_bytes(path) -> int:
    return int(shutil.disk_usage(str(path)).free)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk: int = CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(chunk)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_sha(obj) -> str:
    return _sha_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


# --------------------------------------------------------------------------
# numeric core
# --------------------------------------------------------------------------


def _as_float(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def coverage(traces, requested_seconds: float, fs: float) -> dict:
    """True sample completeness of a requested window, from actual samples."""
    if requested_seconds <= 0 or fs <= 0:
        return {"duty": 0.0, "n_gaps": 0, "largest_gap_s": requested_seconds,
                "covered_s": 0.0, "n_traces": 0, "expected_samples": 0,
                "actual_samples": 0}
    spans = []
    actual = 0
    for start, samples in traces:
        arr = _as_float(samples)
        if arr.size == 0:
            continue
        dur = arr.size / fs
        spans.append((float(start), float(start) + dur))
        actual += int(arr.size)
    spans.sort()
    covered = 0.0
    gaps = []
    cursor = 0.0
    for a, b in spans:
        a = max(0.0, a)
        b = min(requested_seconds, b)
        if b <= a:
            continue
        if a > cursor + 0.5 / fs:
            gaps.append(a - cursor)
            cursor = a
        start_c = max(a, cursor)
        if b > start_c:
            covered += b - start_c
            cursor = b
    if cursor < requested_seconds - 0.5 / fs:
        gaps.append(requested_seconds - cursor)
    return {
        "duty": float(covered / requested_seconds),
        "n_gaps": int(len(gaps)),
        "largest_gap_s": float(max(gaps)) if gaps else 0.0,
        "covered_s": float(covered),
        "n_traces": int(len(spans)),
        "expected_samples": int(round(requested_seconds * fs)),
        "actual_samples": int(actual),
    }


def _butter_band(x, fs: float, band=BAND, order: int = 4) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    nyq = fs / 2.0
    lo = max(band[0] / nyq, 1e-4)
    hi = min(band[1] / nyq, 0.99)
    if not (0 < lo < hi < 1):
        return _as_float(x)
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfiltfilt(sos, _as_float(x))


def preprocess(x, fs: float, band=BAND) -> np.ndarray:
    """Detrend -> bandpass -> 3xRMS clip -> spectral whitening -> unit RMS."""
    y = _as_float(x)
    if y.size < 16:
        return y
    y = y - np.mean(y)
    y = _butter_band(y, fs, band)
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms <= 0 or not np.isfinite(rms):
        return np.zeros_like(y)
    y = np.clip(y, -3.0 * rms, 3.0 * rms)
    n = len(y)
    spec = np.fft.rfft(y)
    amp = np.abs(spec)
    if amp.size > 8:
        k = max(3, amp.size // 40)
        smooth = np.convolve(amp, np.ones(k) / k, mode="same")
        smooth[smooth <= 1e-12] = 1e-12
        spec = spec / smooth
    y = np.fft.irfft(spec, n=n)
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms > 0:
        y = y / rms
    return y


def cc_lags(n: int, fs: float, max_lag_s: float | None = None) -> np.ndarray:
    return (np.arange(int(n)) - (int(n) - 1) / 2.0) / float(fs)


def cross_correlate(a, b, fs: float, max_lag_s: float = MAX_LAG_S):
    """Normalised cross-correlation on a symmetric lag grid."""
    from scipy.signal import fftconvolve

    aa = _as_float(a) - np.mean(_as_float(a))
    bb = _as_float(b) - np.mean(_as_float(b))
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 0:
        n = int(2 * max_lag_s * fs) + 1
        return np.zeros(n), cc_lags(n, fs)
    full = fftconvolve(bb, aa[::-1], mode="full")
    lags_full = (np.arange(full.size) - (aa.size - 1)) / float(fs)
    keep = np.abs(lags_full) <= max_lag_s + 1e-9
    return full[keep] / denom, lags_full[keep]


def stack(ccs) -> np.ndarray:
    good = [np.asarray(c, dtype=float) for c in ccs if c is not None and len(c) > 0]
    if not good:
        return np.zeros(0)
    w = min(len(c) for c in good)
    return np.mean(np.stack([c[:w] for c in good]), axis=0)


def cc_snr(cc, lags, signal=SIGNAL_WIN, noise=NOISE_WIN) -> float:
    cc = _as_float(cc)
    lags = _as_float(lags)
    sig = np.abs(cc[(lags >= signal[0]) & (lags <= signal[1])])
    noi = np.abs(cc[(lags >= noise[0]) & (lags <= noise[1])])
    if sig.size == 0 or noi.size == 0:
        return 0.0
    base = float(np.sqrt(np.mean(noi ** 2)))
    return float(np.max(sig) / base) if base > 0 else 0.0


def cc_symmetry(cc, lags) -> float:
    """Pearson r between causal and acausal halves (Green's-function check)."""
    cc = _as_float(cc)
    lags = _as_float(lags)
    pos = cc[lags > 0]
    neg = cc[lags < 0][::-1]
    m = min(pos.size, neg.size)
    if m < 8:
        return 0.0
    p = pos[:m] - np.mean(pos[:m])
    n = neg[:m] - np.mean(neg[:m])
    den = float(np.linalg.norm(p) * np.linalg.norm(n))
    return float(np.dot(p, n) / den) if den > 0 else 0.0


def _best_stretch(cur, ref, lags_arr, lo, hi, grid):
    mask = (lags_arr >= lo) & (lags_arr < hi)
    if int(mask.sum()) < 12:
        return None
    sel = lags_arr[mask]
    r = ref[mask] - np.mean(ref[mask])
    rn = float(np.linalg.norm(r))
    if rn <= 0:
        return None
    vals = np.empty(grid.size, dtype=float)
    for i, eps in enumerate(grid):
        s = np.interp(sel * (1.0 + float(eps)), lags_arr, cur, left=0.0, right=0.0)
        s = s - np.mean(s)
        sn = float(np.linalg.norm(s))
        vals[i] = float(np.dot(s, r) / (sn * rn)) if sn > 0 else -2.0
    i = int(np.argmax(vals))
    eps = float(grid[i])
    if 0 < i < grid.size - 1:
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom < 0:
            eps = float(grid[i] + 0.5 * (y0 - y2) / denom * (grid[1] - grid[0]))
    return eps, float(vals[i])


def stretch_dvv(current, reference, fs: float, coda=CODA, eps_max: float = EPS_MAX,
                n_eps: int = 401, lags=None):
    """Stretching dv/v over the coda lag window.

    Returns ``(dvv, err, n_used)``; ``dvv < 0`` means the current stack is slower.
    ``err`` is the spread between the two halves of the coda window.
    """
    cur = _as_float(current)
    ref = _as_float(reference)
    n = min(len(cur), len(ref))
    if n < 32:
        return 0.0, 0.0, 0
    cur, ref = cur[:n], ref[:n]
    lags_arr = cc_lags(n, fs) if lags is None else _as_float(lags)[:n]
    grid = np.linspace(-eps_max, eps_max, n_eps)
    step = float(grid[1] - grid[0]) if n_eps > 1 else eps_max
    whole = _best_stretch(cur, ref, lags_arr, coda[0], coda[1], grid)
    if whole is None:
        return 0.0, 0.0, 0
    eps, _ = whole
    mid = 0.5 * (coda[0] + coda[1])
    halves = [_best_stretch(cur, ref, lags_arr, coda[0], mid, grid),
              _best_stretch(cur, ref, lags_arr, mid, coda[1], grid)]
    used = 1 + sum(1 for h in halves if h is not None)
    err = step
    if all(h is not None for h in halves):
        err = max(abs(halves[0][0] - halves[1][0]) / 2.0, step)
    return -eps, float(err), int(used)


def mwcs_dvv(current, reference, fs: float, coda=CODA, band=BAND,
             win_s: float = 32.0, step_s: float = 4.0) -> dict:
    """Moving-window cross-spectral dv/v (independent estimator to stretching).

    Phase of ``cur`` against ``ref`` in a lag window is linear in frequency with
    slope ``2*pi*eps*t`` for a time stretch ``eps`` at lapse time ``t``.  Returns
    dv/v with the same sign convention as :func:`stretch_dvv` (negative = slower).
    """
    cur = _as_float(current)
    ref = _as_float(reference)
    n = min(len(cur), len(ref))
    cur, ref = cur[:n], ref[:n]
    win = max(32, int(round(win_s * fs)))
    step = max(1, int(round(step_s * fs)))
    center = (n - 1) / 2.0
    i0 = int(round(center + coda[0] * fs))
    i1 = min(int(round(center + coda[1] * fs)), n)
    taper = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / fs)
    fband = (freqs >= band[0]) & (freqs <= band[1])
    ests, weights, cohs = [], [], []
    start = i0
    while start + win <= i1:
        ra = ref[start:start + win]
        rb = cur[start:start + win]
        X = np.fft.rfft((ra - ra.mean()) * taper)
        Y = np.fft.rfft((rb - rb.mean()) * taper)
        cross = Y * np.conj(X)
        px = np.abs(X) ** 2
        py = np.abs(Y) ** 2
        coh = np.abs(cross) ** 2 / (px * py + 1e-30)
        sel = fband & (coh > 0.05) & (px > 0) & (py > 0)
        if int(sel.sum()) >= 6:
            fr = freqs[sel]
            ph = np.unwrap(np.angle(cross[sel]))
            wgt = np.sqrt(coh[sel])
            A = wgt[:, None] * np.column_stack([np.ones(fr.size), fr])
            b = wgt * ph
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            slope = float(coef[1])
            t_center = (start + win / 2.0 - center) / fs
            eps = slope / (2.0 * math.pi * t_center)
            ests.append(eps)
            weights.append(float(np.mean(wgt)))
            cohs.append(float(np.mean(coh[sel])))
        start += step
    if not ests:
        return {"dvv": 0.0, "err": 0.0, "n_windows": 0, "coherence": 0.0}
    ests = np.asarray(ests)
    w = np.asarray(weights)
    order = np.argsort(ests)
    ests_sorted = ests[order]
    w_sorted = w[order]
    cum = np.cumsum(w_sorted)
    med = float(ests_sorted[int(np.searchsorted(cum, 0.5 * cum[-1]))])
    spread = float(np.percentile(ests_sorted, 75) - np.percentile(ests_sorted, 25))
    return {"dvv": med, "err": max(spread / 2.0, 1.0 / (2 * math.pi * coda[1] * fs)),
            "n_windows": int(len(ests)), "coherence": float(np.mean(cohs))}


def correlation_coefficient(current, reference, coda=CODA) -> float:
    """Pearson r between the coda windows of two correlation functions."""
    cur = _as_float(current)
    ref = _as_float(reference)
    n = min(len(cur), len(ref))
    if n < 32:
        return 0.0
    fs = (n - 1) / (2.0 * MAX_LAG_S) if MAX_LAG_S > 0 else 1.0
    lags = cc_lags(n, fs)
    m = (np.abs(lags) >= coda[0]) & (np.abs(lags) <= coda[1])
    a = cur[:n][m]
    b = ref[:n][m]
    if a.size < 16:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 0 else 0.0


def precision_under_dependence(series) -> dict:
    """Naive and dependence-adjusted standard error of a daily mean series."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "sd": None,
                "lag1": None, "n_eff": n, "se_naive": None, "se_adjusted": None}
    sd = float(np.std(x, ddof=1))
    xc = x - x.mean()
    den = float(np.dot(xc, xc))
    r = float(np.dot(xc[:-1], xc[1:]) / den) if den > 0 else 0.0
    r = max(min(r, 0.999), -0.999)
    neff = n * (1.0 - r) / (1.0 + r)
    neff = float(max(1.0, min(float(n), neff)))
    return {
        "n": n,
        "mean": float(np.mean(x)),
        "sd": sd,
        "lag1": r,
        "n_eff": neff,
        "se_naive": sd / math.sqrt(n),
        "se_adjusted": sd / math.sqrt(neff),
    }


def block_bootstrap_ci(series, block: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Moving-block bootstrap CI for the mean (respects serial dependence)."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    b = int(max(1, min(block, n)))
    rng = np.random.default_rng(seed)
    nblocks = int(math.ceil(n / b))
    means = np.empty(n_boot)
    for i in range(n_boot):
        if n > b:
            starts = rng.integers(0, n - b + 1, size=nblocks)
        else:
            starts = np.zeros(nblocks, dtype=int)
        idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
        means[i] = float(np.mean(x[idx]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(np.mean(x)), "lo": float(lo), "hi": float(hi),
            "block": b, "n_boot": int(n_boot)}


def decimate_to(x, fs: float, target: float = FS_TARGET):
    """Anti-aliased integer decimation of a uniformly sampled array."""
    from scipy.signal import resample_poly

    q = max(1, int(round(fs / target)))
    y = resample_poly(np.asarray(x, dtype=float), 1, q)
    return y, fs / q


# --------------------------------------------------------------------------
# budget, receipts, verification
# --------------------------------------------------------------------------


class Budget:
    """Hard request/byte/disk budget, replayed from prior receipts on resume."""

    def __init__(self, max_requests: int = MAX_REQUESTS, max_bytes: int = MAX_BYTES,
                 free_floor_bytes: int = MIN_FREE_BYTES, ledger_dir=None,
                 ledger_path=None):
        self.max_requests = int(max_requests)
        self.max_bytes = int(max_bytes)
        self.free_floor_bytes = int(free_floor_bytes)
        if ledger_path is None:
            ledger_path = LEDGER if ledger_dir is None else Path(ledger_dir) / "receipts" / "run.jsonl"
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.requests = 0
        self.bytes = 0
        if self.ledger_path is not None:
            for rec in read_receipts(self.ledger_path):
                if rec.get("event") == "request_end":
                    self.requests += 1
                    self.bytes += int(rec.get("bytes") or 0)

    def charge(self, nbytes: int, name: str) -> None:
        if self.requests + 1 > self.max_requests:
            raise BudgetExceeded(f"request cap {self.max_requests} reached at {name}")
        if self.bytes + max(int(nbytes), 0) > self.max_bytes:
            raise BudgetExceeded(
                f"byte cap {self.max_bytes} would be exceeded at {name} "
                f"({self.bytes} + {nbytes})")
        self.requests += 1
        self.bytes += max(int(nbytes), 0)

    def check_disk(self, path) -> None:
        if self.free_floor_bytes <= 0:
            return
        free = free_bytes(path)
        if free < self.free_floor_bytes:
            raise BudgetExceeded(
                f"free disk {free} B below floor {self.free_floor_bytes} B at {path}")

    def status(self) -> dict:
        return {"requests": self.requests, "max_requests": self.max_requests,
                "bytes": self.bytes, "max_bytes": self.max_bytes,
                "free_floor_bytes": self.free_floor_bytes,
                "throttle_s": THROTTLE_S, "retries": NO_RETRIES}


def append_receipt(path, rec) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_receipts(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"event": "unparsed", "raw": line})
    return rows


def verify_objects(plan: dict, receipts_dir, raw_dir) -> dict:
    """Re-hash every planned object against its receipt.  Fail-closed."""
    receipts_dir = Path(receipts_dir)
    raw_dir = Path(raw_dir)
    rows = []
    n_ok = n_missing = n_mismatch = 0
    total = 0
    for o in plan["objects"]:
        p = raw_dir / o["file"]
        rp = receipts_dir / f"{o['id']}.json"
        if not p.exists() or not rp.exists():
            n_missing += 1
            rows.append({"id": o["id"], "status": "missing",
                         "file_exists": p.exists(), "receipt_exists": rp.exists()})
            continue
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            n_mismatch += 1
            rows.append({"id": o["id"], "status": "bad_receipt", "error": str(exc)})
            continue
        if not rec.get("ok"):
            n_mismatch += 1
            rows.append({"id": o["id"], "status": "receipt_not_ok",
                         "error": rec.get("error")})
            continue
        size = p.stat().st_size
        digest = sha256_file(p)
        total += size
        if size != int(rec.get("bytes") or -1) or digest != rec.get("sha256"):
            n_mismatch += 1
            rows.append({"id": o["id"], "status": "mismatch",
                         "size": size, "receipt_bytes": rec.get("bytes"),
                         "sha256": digest, "receipt_sha256": rec.get("sha256")})
        else:
            n_ok += 1
            rows.append({"id": o["id"], "status": "ok", "bytes": size})
    return {"ok": n_missing == 0 and n_mismatch == 0,
            "n_objects": len(plan["objects"]), "n_ok": n_ok,
            "n_missing": n_missing, "n_mismatch": n_mismatch,
            "bytes_verified": total, "objects": rows}


# --------------------------------------------------------------------------
# window resolution and plan
# --------------------------------------------------------------------------


def epoch_for_day(epochs, day: str):
    t = f"{day}T00:00:00"
    for e in epochs or []:
        s = e.get("start") or "1900-01-01T00:00:00"
        en = e.get("end") or "2999-01-01T00:00:00"
        if s <= t < en:
            return e
    return None


def epoch_stability(rows) -> dict:
    groups: dict[str, set] = {}
    for r in rows:
        key = (r.get("loc") or "").strip(), (r.get("cha") or "").strip(), float(r.get("fs") or 0)
        groups.setdefault(r["sta"], set()).add(key)
    changes = []
    for sta, keys in groups.items():
        if len(keys) > 1:
            changes.append({"sta": sta, "distinct": sorted([list(k) for k in keys])})
    return {"stable": not changes, "changes": changes,
            "per_station": {s: sorted([list(k) for k in v]) for s, v in groups.items()}}


def resolve_window(day_sizes: dict, today: date, n_ref: int = REF_DAYS,
                   n_cur: int = CUR_DAYS, backlog: int = BACKLOG_DAYS,
                   min_bytes: int = MIN_DAY_BYTES) -> dict:
    """Latest contiguous block of ``n_ref+n_cur`` complete days ending <= today-backlog."""
    need = n_ref + n_cur
    cutoff = today - timedelta(days=backlog)
    complete = set()
    for d, sizes in day_sizes.items():
        try:
            dd = date.fromisoformat(d)
        except ValueError:
            continue
        if dd > cutoff:
            continue
        if all(int(sizes.get(s) or 0) >= min_bytes for s in STATIONS):
            complete.add(d)
    for end in sorted(complete, reverse=True):
        ed = date.fromisoformat(end)
        days = [(ed - timedelta(days=need - 1 - i)).isoformat() for i in range(need)]
        if all(d in complete for d in days):
            return {
                "end_day": end,
                "days": days,
                "reference": days[:n_ref],
                "current": days[n_ref:],
                "sizes": {d: day_sizes[d] for d in days},
                "min_day_bytes": min_bytes,
                "backlog_days": backlog,
            }
    raise WindowUnavailable(
        f"no contiguous {need}-day block of complete days at or before "
        f"{cutoff.isoformat()} (complete days: {len(complete)})")


def build_plan(window: dict) -> dict:
    objects = []
    for day in window["days"]:
        d = date.fromisoformat(day)
        y = d.year
        j = f"{d.timetuple().tm_yday:03d}"
        for sta in STATIONS:
            key = (f"waveforms/miniseed/{y}/{y}.{j}/{sta}.NZ/"
                   f"{y}.{j}.{sta}.10-HHZ.NZ.D")
            objects.append({
                "id": f"{sta}.{y}.{j}",
                "station": sta,
                "day": day,
                "loc": "10",
                "cha": "HHZ",
                "file": f"{sta}.{y}.{j}.10-HHZ.NZ.D",
                "url": f"{S3}/{key}",
                "expected_bytes": int(window["sizes"][day].get(sta) or 0),
                "role": "reference" if day in window["reference"] else "current",
            })
    return {
        "stage": "plan",
        "window": {k: v for k, v in window.items() if k != "sizes"},
        "objects": objects,
        "n_objects": len(objects),
        "caps": {"max_requests": MAX_REQUESTS, "max_bytes": MAX_BYTES,
                 "min_free_bytes": MIN_FREE_BYTES, "throttle_s": THROTTLE_S,
                 "retries": NO_RETRIES, "chunk_bytes": CHUNK,
                 "request_unit": "one official station-day MiniSEED object"},
    }


def plan_sha(plan: dict) -> str:
    return canonical_sha({k: v for k, v in plan.items() if k != "sha256"})


# --------------------------------------------------------------------------
# protocol
# --------------------------------------------------------------------------


PROTOCOL = {
    "study": "hikurangi7_ambient_noise_v2",
    "supersedes": "hikurangi7_ambient_noise_v1 (preserved unchanged)",
    "target": "Hikurangi M5+ first/mainshock, 7-day horizon (declared, never accessed)",
    "measurement": "inter-station ambient-noise cross-correlation dv/v, ZZ HHZ, 2-12.5 s",
    "outcome_access": False,
    "window_rule": (
        "latest contiguous 28-day block ending on the newest day D <= today-3 for "
        "which all 6 stations have a day object >= 5,000,000 B; "
        "reference = D-27..D-7 (21 days), current = D-6..D (7 days)"),
    "bands_hz": list(BAND),
    "coda_s": list(CODA),
    "max_lag_s": MAX_LAG_S,
    "sampling_hz_target": FS_TARGET,
    "stations": list(STATIONS),
    "pairs": [{"id": p[0], "a": p[1], "b": p[2], "km": p[3], "role": p[4]} for p in PAIRS],
    "criteria": {
        "cadence_days": 1,
        "reference_days": REF_DAYS,
        "current_days": CUR_DAYS,
        "min_pairs": 3,
        "min_duty": MIN_DUTY,
        "min_hour_duty": MIN_HOUR_DUTY,
        "min_snr": MIN_SNR,
        "min_symmetry": MIN_SYMMETRY,
        "target_precision_dvv": TARGET_PRECISION,
        "source": "Yates et al. 2022 EPSL report 0.015-0.06 % Hikurangi SSE dv/v",
    },
    "budget": {
        "max_requests": MAX_REQUESTS,
        "max_bytes": MAX_BYTES,
        "min_free_disk_bytes": MIN_FREE_BYTES,
        "throttle_s": THROTTLE_S,
        "chunk_bytes": CHUNK,
        "retries": NO_RETRIES,
        "request_unit": "one official station-day MiniSEED object (no range splitting)",
        "policy": ("sequential, one request at a time, 0.75 s between requests; a failed "
                   "object is recorded and skipped in the same pass (no retry loop); a "
                   "later resume pass makes one fresh attempt for objects without a "
                   "verified receipt"),
    },
    "estimators": ["stretching", "MWCS", "Pearson correlation of coda CC"],
    "precision_rule": (
        "daily dv/v series; lag-1 autocorrelation -> effective sample size; "
        "moving-block bootstrap 95% CI; gate uses the dependence-adjusted SE"),
    "reference_rule": ("trailing and strictly disjoint: 21 reference days immediately "
                       "precede the 7 current days; per-day values use leave-one-out reference"),
    "process_checks": ["actual duty", "SNR", "causality symmetry", "Pearson correlation",
                       "stretching vs MWCS", "precision under dependence",
                       "trailing disjoint reference", "CC compression invariance",
                       "distant control pair", "8-hour time-window stability",
                       "channel-epoch stability"],
    "gate_rule": (
        "PASS only if 168/168 day objects verify, min duty >= 0.95, 3 pairs measured, "
        "median SNR >= 3, median symmetry >= 0.3, dependence-adjusted 7-day SE <= 1e-3, "
        "stretching and MWCS agree within tolerance, CC-compression check passes and the "
        "channel epoch is stable. Otherwise report the exact blocker. Never report a "
        "dv/v number as a precursor."),
}


def protocol_hash() -> str:
    return canonical_sha(PROTOCOL)


def stage_protocol() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "protocol_v2.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("sha256") != protocol_hash():
            raise SystemExit("protocol_v2.json exists with a different declaration; refusing")
        print(f"protocol already frozen: {existing['sha256'][:16]}")
        return existing
    rec = {"declared_at": utcnow(), "sha256": protocol_hash(), "protocol": PROTOCOL}
    _write_json(path, rec)
    print(f"protocol frozen: {rec['sha256'][:16]}")
    return rec


# --------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------


def http_get(url: str, *, timeout: int = HTTP_TIMEOUT):
    assert_outcome_blind(url)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), headers, body, None
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        return int(exc.code), {}, body, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - recorded, never retried
        return 0, {}, b"", f"{type(exc).__name__}: {exc}"


def http_get_to_file(url: str, dest: Path, *, expected: int | None = None,
                     timeout: int = HTTP_TIMEOUT) -> dict:
    """Stream one URL to ``dest``; hash while writing; a single attempt only."""
    assert_outcome_blind(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    n = 0
    status = 0
    headers: dict = {}
    err = None
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            headers = {k.lower(): v for k, v in resp.headers.items()}
            with open(dest, "wb") as fh:
                while True:
                    blk = resp.read(CHUNK)
                    if not blk:
                        break
                    fh.write(blk)
                    h.update(blk)
                    n += len(blk)
                fh.flush()
                os.fsync(fh.fileno())
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        err = f"HTTP {exc.code}"
        try:
            exc.read()
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    clen = headers.get("content-length")
    try:
        clen_i = int(clen) if clen is not None else None
    except ValueError:
        clen_i = None
    if err is None:
        if status != 200:
            err = f"HTTP {status}"
        elif clen_i is not None and n != clen_i:
            err = f"short body: {n} != content-length {clen_i}"
        elif expected is not None and n != expected:
            err = f"size {n} != listed {expected}"
    return {"status": status, "bytes": n, "sha256": h.hexdigest(),
            "content_length": clen_i, "headers": headers, "error": err,
            "elapsed_s": round(time.time() - t0, 3), "ok": err is None and n > 0}


def _parse_listing(xml: str) -> dict[str, int]:
    out = {}
    for m in re.finditer(r"<Contents>(.*?)</Contents>", xml, flags=re.S):
        body = m.group(1)
        mk = re.search(r"<Key>(.*?)</Key>", body)
        ms = re.search(r"<Size>(\d+)</Size>", body)
        if not mk or not ms:
            continue
        mm = re.search(r"/\d{4}\.\d{3}\.([A-Z0-9]{3,5})\.10-HHZ\.NZ\.D$", mk.group(1))
        if mm:
            out[mm.group(1)] = int(ms.group(1))
    return out


def http_head(url: str, *, timeout: int = HTTP_TIMEOUT):
    """HEAD one object: existence and size only, no body transfer."""
    assert_outcome_blind(url)
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), headers, headers.get("content-length"), None
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}, None, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - recorded, never retried
        return 0, {}, None, f"{type(exc).__name__}: {exc}"


def _parse_station_text(text: str) -> list[dict]:
    rows = []
    header: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            header = [h.strip() for h in line.lstrip("#").split("|")]
            continue
        parts = [p.strip() for p in line.split("|")]
        if header and len(parts) >= len(header):
            rows.append(dict(zip(header, parts)))
    return rows


# --------------------------------------------------------------------------
# plan stage (network: 32 x 6 day-object HEAD probes + 6 station-metadata queries)
# --------------------------------------------------------------------------


def stage_plan(force: bool = False) -> dict:
    stage_protocol()
    RESULTS.mkdir(parents=True, exist_ok=True)
    existing = _read_json(RESULTS / "plan.json")
    if existing and not force:
        if existing.get("protocol_sha256") != protocol_hash():
            raise SystemExit("plan.json was built against a different protocol; refusing")
        print(f"plan already fixed: {existing['sha256'][:16]} "
              f"({existing['n_objects']} objects, end {existing['window']['end_day']})")
        return existing

    today = datetime.now(timezone.utc).date()
    budget = Budget(ledger_dir=OUT)
    day_sizes: dict[str, dict[str, int]] = {}
    probe_log = []
    # 32 candidate days (28 needed + 4 margin), 6 official day objects each, HEAD only.
    for k in range(BACKLOG_DAYS, BACKLOG_DAYS + TOTAL_DAYS + 4):
        d = today - timedelta(days=k)
        y, j = d.year, f"{d.timetuple().tm_yday:03d}"
        sizes: dict[str, int] = {}
        for sta in STATIONS:
            key = (f"waveforms/miniseed/{y}/{y}.{j}/{sta}.NZ/"
                   f"{y}.{j}.{sta}.10-HHZ.NZ.D")
            url = f"{S3}/{key}"
            budget.check_disk(RAW)
            rid = f"head.{sta}.{y}.{j}"
            append_receipt(LEDGER, {"event": "request_start", "id": rid,
                                    "url": url, "ts": utcnow()})
            status, headers, clen, err = http_head(url)
            append_receipt(LEDGER, {"event": "request_end", "id": rid, "url": url,
                                    "status": status, "bytes": 0,
                                    "content_length": clen,
                                    "etag": headers.get("etag"),
                                    "error": err, "ts": utcnow()})
            budget.charge(0, rid)
            try:
                sizes[sta] = int(clen) if clen is not None else 0
            except (TypeError, ValueError):
                sizes[sta] = 0
            time.sleep(THROTTLE_S)
        day_sizes[d.isoformat()] = sizes
        probe_log.append({"day": d.isoformat(), "sizes": sizes,
                          "complete": all(v >= MIN_DAY_BYTES for v in sizes.values())})

    window = resolve_window(day_sizes, today)
    plan = build_plan(window)

    epochs_by_sta: dict[str, list[dict]] = {}
    d0, d1 = window["days"][0], window["days"][-1]
    start = f"{d0}T00:00:00"
    end = (date.fromisoformat(d1) + timedelta(days=1)).isoformat() + "T00:00:00"
    epoch_rows = []
    for sta in STATIONS:
        q = urllib.parse.urlencode({"network": "NZ", "station": sta, "level": "channel",
                                    "format": "text", "channel": "HHZ",
                                    "starttime": start, "endtime": end})
        url = f"{FDSN}/station/1/query?{q}"
        append_receipt(LEDGER, {"event": "request_start", "id": f"meta.{sta}",
                                "url": url, "ts": utcnow()})
        status, headers, body, err = http_get(url)
        append_receipt(LEDGER, {"event": "request_end", "id": f"meta.{sta}",
                                "url": url, "status": status, "bytes": len(body),
                                "sha256": _sha_bytes(body), "error": err,
                                "ts": utcnow()})
        budget.charge(len(body), f"meta.{sta}")
        if body:
            (RAW / f"station.{sta}.{d0}_{d1}.txt").write_bytes(body)
        rows = _parse_station_text(body.decode("utf-8", "replace")) if status == 200 else []
        eps = []
        for r in rows:
            try:
                fs = float(r.get("SampleRate") or 0)
            except ValueError:
                fs = 0.0
            if fs < 2.5:
                continue
            eps.append({"start": r.get("StartTime", ""), "end": r.get("EndTime", ""),
                        "cha": r.get("Channel", "HHZ"), "loc": r.get("Location", "10"),
                        "fs": fs})
        epochs_by_sta[sta] = sorted(eps, key=lambda e: e["start"])
        time.sleep(THROTTLE_S)

    for o in plan["objects"]:
        ep = epoch_for_day(epochs_by_sta.get(o["station"], []), o["day"])
        if ep is None:
            raise WindowUnavailable(
                f"no channel epoch covers {o['station']} on {o['day']}")
        o["epoch"] = {"loc": ep["loc"], "cha": ep["cha"], "fs": ep["fs"],
                      "start": ep["start"], "end": ep["end"]}
        epoch_rows.append({"sta": o["station"], "day": o["day"], "loc": ep["loc"],
                           "cha": ep["cha"], "fs": ep["fs"]})

    plan["protocol_sha256"] = protocol_hash()
    plan["created_at"] = utcnow()
    plan["sha256"] = plan_sha(plan)
    plan["probe"] = probe_log
    plan["epoch_stability"] = epoch_stability(epoch_rows)
    plan["budget"] = budget.status()
    _write_json(RESULTS / "plan.json", plan)
    _write_json(RESULTS / "epochs.json", {"window": [d0, d1],
                                          "epochs_by_station": epochs_by_sta,
                                          "rows": epoch_rows,
                                          "stability": plan["epoch_stability"]})
    print(f"plan: {plan['n_objects']} objects, window {d0}..{d1} "
          f"(ref {window['reference'][0]}..{window['reference'][-1]}, "
          f"cur {window['current'][0]}..{window['current'][-1]})")
    print(f"plan sha {plan['sha256'][:16]}; expected "
          f"{sum(o['expected_bytes'] for o in plan['objects'])/1e6:.0f} MB; "
          f"epoch stable={plan['epoch_stability']['stable']}")
    return plan


# --------------------------------------------------------------------------
# acquire stage
# --------------------------------------------------------------------------


def _object_cached(o: dict) -> bool:
    p = RAW / o["file"]
    rp = OBJECTS / f"{o['id']}.json"
    if not p.exists() or not rp.exists():
        return False
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return bool(rec.get("ok")) and p.stat().st_size == int(rec.get("bytes") or -1)


def _acquire_objects(plan: dict, objects: list[dict], *, label: str) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    OBJECTS.mkdir(parents=True, exist_ok=True)
    budget = Budget(ledger_dir=OUT)
    done = skipped = failed = 0
    bytes_run = 0
    started = utcnow()
    status_path = RESULTS / f"acquire_{label}_status.json"
    for idx, o in enumerate(objects, 1):
        if _object_cached(o):
            skipped += 1
            continue
        budget.check_disk(RAW)
        part = RAW / (o["file"] + ".part")
        url = o["url"]
        attempt_id = f"{o['id']}.a1"
        rec_start = {"event": "request_start", "id": attempt_id, "object": o["id"],
                     "url": url, "ts": utcnow(), "attempt": 1}
        append_receipt(LEDGER, rec_start)
        out = http_get_to_file(url, part, expected=int(o["expected_bytes"] or 0) or None)
        err = out["error"]
        if not out["ok"]:
            failed_path = RAW / (o["file"] + ".failed")
            if part.exists():
                os.replace(part, failed_path)
            failed += 1
        else:
            os.replace(part, RAW / o["file"])
            done += 1
        append_receipt(LEDGER, {
            "event": "request_end", "id": attempt_id, "object": o["id"], "url": url,
            "status": out["status"], "bytes": out["bytes"], "sha256": out["sha256"],
            "content_length": out["content_length"], "error": err,
            "elapsed_s": out["elapsed_s"], "ts": utcnow(), "attempt": 1,
        })
        budget.charge(out["bytes"], o["id"])
        bytes_run += out["bytes"]
        obj_rec = {
            "id": o["id"], "station": o["station"], "day": o["day"], "url": url,
            "status": out["status"], "bytes": out["bytes"], "sha256": out["sha256"],
            "content_length": out["content_length"], "headers": out["headers"],
            "error": err, "ok": bool(out["ok"]),
            "requested_at": rec_start["ts"], "completed_at": utcnow(),
            "path": str((RAW / o["file"]).relative_to(ROOT)) if out["ok"]
                    else str((RAW / (o["file"] + ".failed")).relative_to(ROOT)),
            "attempts": 1,
        }
        rp = OBJECTS / f"{o['id']}.json"
        tmp = rp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj_rec, indent=2), encoding="utf-8")
        os.replace(tmp, rp)
        if idx % 5 == 0 or idx == len(objects):
            _write_json(status_path, {
                "stage": "acquire", "label": label, "started_at": started,
                "updated_at": utcnow(), "n_total": len(objects), "n_done": done,
                "n_skipped": skipped, "n_failed": failed, "bytes_this_run": bytes_run,
                "budget": budget.status(), "last_id": o["id"],
            })
        time.sleep(THROTTLE_S)
    out = {"stage": "acquire", "label": label, "n_total": len(objects),
           "n_done": done, "n_skipped": skipped, "n_failed": failed,
           "bytes_this_run": bytes_run, "started_at": started, "finished_at": utcnow(),
           "budget": budget.status()}
    _write_json(RESULTS / f"acquire_{label}.json", out)
    print(f"acquire[{label}]: {done} fetched, {skipped} cached, {failed} failed, "
          f"{bytes_run/1e6:.1f} MB this run; "
          f"{budget.requests}/{budget.max_requests} requests, "
          f"{budget.bytes/1e6:.0f}/{budget.max_bytes/1e6:.0f} MB")
    return out


def stage_acquire() -> dict:
    plan = _read_json(RESULTS / "plan.json")
    if not plan:
        raise SystemExit("no plan.json; run the plan stage first")
    if plan.get("protocol_sha256") != protocol_hash():
        raise SystemExit("plan.json does not match the frozen protocol")
    return _acquire_objects(plan, plan["objects"], label="full")


def stage_smoke() -> dict:
    """Four real day objects (T1, first two reference days) through the pipeline."""
    plan = _read_json(RESULTS / "plan.json")
    if not plan:
        raise SystemExit("no plan.json; run the plan stage first")
    days = plan["window"]["days"][:2]
    wanted = {s for s in ("PUZ", "URZ")}
    objs = [o for o in plan["objects"]
            if o["day"] in days and o["station"] in wanted]
    acquired = _acquire_objects(plan, objs, label="smoke")
    subset = {"objects": objs}
    ver = verify_objects(subset, OBJECTS, RAW)
    if not ver["ok"]:
        _write_json(RESULTS / "smoke.json", {"stage": "smoke", "acquired": acquired,
                                             "verify": ver, "measure": None})
        raise SystemExit("smoke data failed verification")
    pid, a, b, km, role = PAIRS[0]
    by_day = {}
    for day in days:
        da = _measure_one_day(plan, pid, a, b, day)
        if da is None:
            raise SystemExit(f"smoke: could not measure {pid} on {day}")
        by_day[day] = da
    d0, d1 = days
    c0, c1 = by_day[d0]["cc"], by_day[d1]["cc"]
    dvv, err, used = stretch_dvv(c1, c0, by_day[d0]["fs"], CODA, EPS_MAX)
    mw = mwcs_dvv(c1, c0, by_day[d0]["fs"], CODA)
    out = {
        "stage": "smoke", "protocol_sha256": plan.get("protocol_sha256"),
        "days": days, "pair": pid, "stations": [a, b], "km": km,
        "acquired": acquired, "verify": {k: v for k, v in ver.items() if k != "objects"},
        "per_day": {d: {k: v for k, v in r.items() if k not in ("cc", "hours", "hour_index")}
                    for d, r in by_day.items()},
        "one_vs_two": {"dvv_stretch": dvv, "err": err, "windows": used,
                       "dvv_mwcs": mw["dvv"], "mwcs_windows": mw["n_windows"],
                       "corr": correlation_coefficient(c1, c0, CODA)},
        "note": "plumbing only: two days cannot establish precision or a precursor",
        "finished_at": utcnow(),
    }
    _write_json(RESULTS / "smoke.json", out)
    print(f"smoke: duty {[round(min(by_day[d]['duty_a'], by_day[d]['duty_b']),3) for d in days]} "
          f"snr {[round(by_day[d]['snr'],2) for d in days]} "
          f"sym {[round(by_day[d]['symmetry'],2) for d in days]} "
          f"dv/v {dvv:+.4f} (mwcs {mw['dvv']:+.4f})")
    return out


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------


def _day_segments(path: Path, day_start: datetime):
    import warnings

    import obspy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = obspy.read(str(path), format="MSEED")
    segs = []
    fs_seen = []
    for tr in st:
        fs = float(tr.stats.sampling_rate)
        fs_seen.append(fs)
        off = (tr.stats.starttime.datetime.replace(tzinfo=timezone.utc)
               - day_start).total_seconds()
        segs.append((off, np.asarray(tr.data, dtype=np.float32), fs))
    return segs, fs_seen


def _extract_hour(segs, h0: float, dur: float, fs: float):
    n = int(round(dur * fs))
    buf = np.zeros(n, dtype=np.float32)
    mask = np.zeros(n, dtype=bool)
    for off, data, sfs in segs:
        if abs(sfs - fs) > 1e-6:
            continue
        a = max(float(off), float(h0))
        b = min(float(off) + len(data) / sfs, float(h0 + dur))
        if b <= a:
            continue
        i0 = int(round((a - off) * sfs))
        j0 = int(round((a - h0) * fs))
        k = int(round((b - a) * fs))
        if i0 < 0 or j0 < 0 or k <= 0:
            continue
        k = min(k, len(data) - i0, n - j0)
        if k <= 0:
            continue
        buf[j0:j0 + k] = data[i0:i0 + k]
        mask[j0:j0 + k] = True
    return buf, float(mask.mean())


def _measure_one_day(plan: dict, pid: str, a: str, b: str, day: str,
                     fs_target: float = FS_TARGET) -> dict | None:
    """Hourly CC stack for one pair-day, cached by raw-file hash."""
    objs = {o["station"]: o for o in plan["objects"] if o["day"] == day}
    if a not in objs or b not in objs:
        return None
    oa, ob = objs[a], objs[b]
    ra = OBJECTS / f"{oa['id']}.json"
    rb = OBJECTS / f"{ob['id']}.json"
    if not ra.exists() or not rb.exists():
        return None
    sa = json.loads(ra.read_text(encoding="utf-8")).get("sha256", "0")[:12]
    sb = json.loads(rb.read_text(encoding="utf-8")).get("sha256", "0")[:12]
    tag = f"{pid}_{day}_{sa}_{sb}_fs{int(fs_target)}"
    cache = CC_CACHE / f"{tag}.npz"
    if cache.exists():
        try:
            z = np.load(cache, allow_pickle=False)
            return {"day": day, "pair": pid, "fs": float(z["fs"]),
                    "cc": z["cc"].astype(float), "hours": z["hours"].astype(float),
                    "hour_index": z["hour_index"].astype(int),
                    "snr": float(z["snr"]), "symmetry": float(z["symmetry"]),
                    "peak": float(z["peak"]), "n_hours": int(z["n_hours"]),
                    "duty_a": float(z["duty_a"]), "duty_b": float(z["duty_b"]),
                    "hour_duty_min": float(z["hour_duty_min"]), "cached": True}
        except Exception:  # noqa: BLE001 - corrupt cache is recomputed
            pass
    pa, pb = RAW / oa["file"], RAW / ob["file"]
    if not pa.exists() or not pb.exists():
        return None
    day_start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    segs_a, fs_a = _day_segments(pa, day_start)
    segs_b, fs_b = _day_segments(pb, day_start)
    fs_raw = FS_RAW
    cov_a = coverage([(o, d) for o, d, _ in segs_a], 86400.0, fs_raw)
    cov_b = coverage([(o, d) for o, d, _ in segs_b], 86400.0, fs_raw)
    ccs, hours_idx, snrs, hduty = [], [], [], []
    for h in range(24):
        h0 = h * 3600.0
        xa, da = _extract_hour(segs_a, h0, 3600.0, fs_raw)
        xb, db = _extract_hour(segs_b, h0, 3600.0, fs_raw)
        hduty.append(min(da, db))
        if da < MIN_HOUR_DUTY or db < MIN_HOUR_DUTY:
            continue
        ya, fa = decimate_to(xa, fs_raw, fs_target)
        yb, fb = decimate_to(xb, fs_raw, fs_target)
        if abs(fa - fb) > 1e-9:
            continue
        pra = preprocess(ya, fa, BAND)
        prb = preprocess(yb, fb, BAND)
        cc, lags = cross_correlate(pra, prb, fa, MAX_LAG_S)
        ccs.append(cc)
        hours_idx.append(h)
        snrs.append(cc_snr(cc, lags))
    if not ccs:
        return None
    w = min(len(c) for c in ccs)
    hours = np.stack([c[:w] for c in ccs]).astype(np.float32)
    daily = hours.mean(axis=0).astype(np.float32)
    lags = cc_lags(w, fa, MAX_LAG_S)
    out = {"day": day, "pair": pid, "fs": float(fa), "cc": daily.astype(float),
           "hours": hours.astype(float), "hour_index": np.asarray(hours_idx),
           "snr": cc_snr(daily, lags), "symmetry": cc_symmetry(daily, lags),
           "peak": float(np.max(np.abs(daily))), "n_hours": len(ccs),
           "duty_a": cov_a["duty"], "duty_b": cov_b["duty"],
           "hour_duty_min": float(min(hduty)) if hduty else 0.0, "cached": False}
    CC_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, fs=np.float64(out["fs"]), cc=daily.astype(np.float32),
                        hours=hours, hour_index=np.asarray(hours_idx, dtype=np.int16),
                        snr=np.float64(out["snr"]), symmetry=np.float64(out["symmetry"]),
                        peak=np.float64(out["peak"]), n_hours=np.int32(out["n_hours"]),
                        duty_a=np.float64(out["duty_a"]), duty_b=np.float64(out["duty_b"]),
                        hour_duty_min=np.float64(out["hour_duty_min"]))
    return out


def _subwindow_stack(rows, lo_h: int, hi_h: int):
    parts = []
    for r in rows:
        idx = np.asarray(r["hour_index"])
        sel = (idx >= lo_h) & (idx < hi_h)
        if sel.any():
            parts.append(r["hours"][sel].mean(axis=0))
    return stack(parts) if parts else np.zeros(0)


def stage_measure() -> dict:
    plan = _read_json(RESULTS / "plan.json")
    if not plan:
        raise SystemExit("no plan.json; run the plan stage first")
    days = plan["window"]["days"]
    ref_days = plan["window"]["reference"]
    cur_days = plan["window"]["current"]
    coverage_rows = []
    pair_results = []
    for pid, a, b, km, role in PAIRS:
        per_day = {}
        for day in days:
            r = _measure_one_day(plan, pid, a, b, day)
            if r is None:
                coverage_rows.append({"pair": pid, "day": day, "status": "no_cc"})
                continue
            per_day[day] = r
            coverage_rows.append({
                "pair": pid, "day": day, "a": a, "b": b,
                "duty_a": r["duty_a"], "duty_b": r["duty_b"],
                "hour_duty_min": r["hour_duty_min"], "n_hours": r["n_hours"],
                "snr": r["snr"], "symmetry": r["symmetry"],
            })
        have_ref = [d for d in ref_days if d in per_day]
        have_cur = [d for d in cur_days if d in per_day]
        if len(have_ref) < 10 or len(have_cur) < 3:
            pair_results.append({"pair": pid, "a": a, "b": b, "km": km, "role": role,
                                 "status": "insufficient_days",
                                 "n_reference": len(have_ref), "n_current": len(have_cur)})
            continue
        fs = per_day[have_ref[0]]["fs"]
        ref_stack = stack([per_day[d]["cc"] for d in have_ref])
        cur_stack = stack([per_day[d]["cc"] for d in have_cur])
        dvv, err, used = stretch_dvv(cur_stack, ref_stack, fs, CODA, EPS_MAX)
        mw = mwcs_dvv(cur_stack, ref_stack, fs, CODA)
        corr = correlation_coefficient(cur_stack, ref_stack, CODA)
        daily = []
        for d in days:
            if d not in per_day:
                continue
            if d in have_cur:
                base = ref_stack
            else:
                others = [per_day[x]["cc"] for x in have_ref if x != d]
                base = stack(others) if others else np.zeros(0)
            if base.size == 0:
                continue
            v, e, _ = stretch_dvv(per_day[d]["cc"], base, fs, CODA, EPS_MAX)
            daily.append({"day": d,
                          "role": "current" if d in have_cur else "reference",
                          "dvv": float(v), "err": float(e)})
        cur_vals = [x["dvv"] for x in daily if x["day"] in have_cur]
        all_vals = [x["dvv"] for x in daily]
        prec_cur = precision_under_dependence(cur_vals)
        prec_all = precision_under_dependence(all_vals)
        block = 1
        if prec_cur.get("lag1") and prec_cur["lag1"] > 0:
            block = max(2, min(len(cur_vals), int(round(1.0 / (1.0 - prec_cur["lag1"])))))
        boot = (block_bootstrap_ci(cur_vals, block=block, n_boot=2000, seed=7)
                if len(cur_vals) >= 3 else None)
        sub = {}
        for lo_h, hi_h, label in ((0, 8, "00-08"), (8, 16, "08-16"), (16, 24, "16-24")):
            rs = _subwindow_stack([per_day[d] for d in have_ref], lo_h, hi_h)
            cs = _subwindow_stack([per_day[d] for d in have_cur], lo_h, hi_h)
            if rs.size and cs.size:
                v, _, _ = stretch_dvv(cs, rs, fs, CODA, EPS_MAX)
                sub[label] = float(v)
        cc10r = ref_stack[::2]
        cc10c = cur_stack[::2]
        dvv10, _, _ = stretch_dvv(cc10c, cc10r, fs / 2.0, CODA, EPS_MAX)
        pair_results.append({
            "pair": pid, "a": a, "b": b, "km": km, "role": role,
            "status": "measured",
            "n_reference": len(have_ref), "n_current": len(have_cur),
            "fs": fs, "n_lags": int(len(ref_stack)),
            "duty_per_day_min": float(min(min(per_day[d]["duty_a"], per_day[d]["duty_b"])
                                          for d in days if d in per_day)),
            "snr_median": float(np.median([per_day[d]["snr"] for d in days if d in per_day])),
            "symmetry_median": float(np.median([per_day[d]["symmetry"] for d in days if d in per_day])),
            "peak_median": float(np.median([per_day[d]["peak"] for d in days if d in per_day])),
            "n_hours_median": float(np.median([per_day[d]["n_hours"] for d in days if d in per_day])),
            "dvv_stretch": float(dvv), "dvv_stretch_err": float(err),
            "dvv_stretch_windows": int(used),
            "dvv_mwcs": float(mw["dvv"]), "dvv_mwcs_err": float(mw["err"]),
            "mwcs_windows": int(mw["n_windows"]), "mwcs_coherence": float(mw["coherence"]),
            "correlation": float(corr),
            "estimator_delta": float(abs(dvv - mw["dvv"])),
            "estimator_tolerance": float(max(3.0 * (err + mw["err"]), 5e-4)),
            "precision_current": prec_cur, "precision_all": prec_all,
            "bootstrap_current": boot,
            "subwindow_dvv": sub,
            "subwindow_spread": float(max(sub.values()) - min(sub.values())) if len(sub) >= 2 else None,
            "compression": {"dvv_20hz": float(dvv), "dvv_10hz": float(dvv10),
                            "delta": float(abs(dvv - dvv10)),
                            "tolerance": 5e-4,
                            "ok": bool(abs(dvv - dvv10) <= 5e-4)},
            "daily_series": daily,
            "per_day_snr": {d: per_day[d]["snr"] for d in per_day},
        })
    epoch = _read_json(RESULTS / "epochs.json", {})
    out = {
        "stage": "measure",
        "protocol_sha256": protocol_hash(),
        "window": plan["window"],
        "design": {"band_hz": list(BAND), "coda_s": list(CODA),
                   "max_lag_s": MAX_LAG_S, "fs_target": FS_TARGET,
                   "min_hour_duty": MIN_HOUR_DUTY, "min_duty": MIN_DUTY},
        "coverage": coverage_rows,
        "pairs": pair_results,
        "epoch_stability": epoch.get("stability"),
        "finished_at": utcnow(),
    }
    _write_json(RESULTS / "measurement.json", out)
    for p in pair_results:
        if p.get("status") == "measured":
            print(f"measure {p['pair']} {p['a']}-{p['b']}: "
                  f"duty {p['duty_per_day_min']:.3f} "
                  f"snr {p['snr_median']:.2f} sym {p['symmetry_median']:+.2f} "
                  f"stretch {p['dvv_stretch']:+.4f} mwcs {p['dvv_mwcs']:+.4f} "
                  f"corr {p['correlation']:.3f} se {p['precision_current']['se_adjusted']:.4f}")
        else:
            print(f"measure {p['pair']}: {p['status']}")
    return out


# --------------------------------------------------------------------------
# report + manifest
# --------------------------------------------------------------------------


def stage_report() -> dict:
    meas = _read_json(RESULTS / "measurement.json", {})
    plan = _read_json(RESULTS / "plan.json", {})
    if not meas or not plan:
        raise SystemExit("measure/plan missing")
    pairs = meas.get("pairs", [])
    measured = [p for p in pairs if p.get("status") == "measured"]
    cov = [c for c in meas.get("coverage", []) if c.get("status") != "no_cc"]
    duty_min = min([min(c["duty_a"], c["duty_b"]) for c in cov], default=None)
    n_objects = int(plan.get("n_objects") or 0)
    ver = _read_json(RESULTS / "verify.json", {})
    acquired_ok = bool(ver.get("ok")) and ver.get("n_ok") == n_objects

    snr_ok = bool(measured) and all(p["snr_median"] >= MIN_SNR for p in measured)
    sym_ok = bool(measured) and all(p["symmetry_median"] >= MIN_SYMMETRY for p in measured)
    duty_ok = duty_min is not None and duty_min >= MIN_DUTY
    pairs_ok = len(measured) >= 3
    se_adj = [p["precision_current"]["se_adjusted"] for p in measured
              if p["precision_current"].get("se_adjusted") is not None]
    precision_best = min(se_adj) if se_adj else None
    precision_ok = precision_best is not None and precision_best <= TARGET_PRECISION
    est_ok = bool(measured) and all(
        p["estimator_delta"] <= p["estimator_tolerance"] for p in measured)
    comp_ok = bool(measured) and all(p["compression"]["ok"] for p in measured)
    ep = meas.get("epoch_stability") or {}
    epoch_ok = bool(ep.get("stable"))
    ref = plan["window"]["reference"]
    cur = plan["window"]["current"]
    ref_ok = (len(ref) == REF_DAYS and len(cur) == CUR_DAYS
              and date.fromisoformat(ref[-1]) + timedelta(days=1) == date.fromisoformat(cur[0])
              and not set(ref) & set(cur))
    cadence_ok = len(plan["window"]["days"]) == TOTAL_DAYS and all(
        (date.fromisoformat(plan["window"]["days"][i + 1])
         - date.fromisoformat(plan["window"]["days"][i])).days == 1
        for i in range(len(plan["window"]["days"]) - 1))

    criteria = {
        "acquired_and_verified": acquired_ok,
        "duty": duty_ok, "pairs": pairs_ok, "snr": snr_ok, "symmetry": sym_ok,
        "precision": precision_ok, "estimators_agree": est_ok,
        "compression": comp_ok, "epoch": epoch_ok,
        "reference_trailing_disjoint": ref_ok, "cadence": cadence_ok,
    }
    if not acquired_ok:
        status = "BLOCKED-ACQUISITION: not every planned day object is verified"
    elif all(criteria.values()):
        status = "PASS"
    else:
        failed = [k for k, v in criteria.items() if not v]
        status = "FAIL-CRITERIA: " + ", ".join(failed)

    control = next((p for p in measured if p["pair"] == "C1"), None)
    t_pairs = [p for p in measured if p["pair"] != "C1"]
    ctrl_corr = {}
    for tp in t_pairs:
        a = {x["day"]: x["dvv"] for x in tp["daily_series"]}
        b = {x["day"]: x["dvv"] for x in control["daily_series"]} if control else {}
        common = sorted(set(a) & set(b))
        if len(common) >= 5:
            ctrl_corr[tp["pair"]] = float(np.corrcoef(
                [a[d] for d in common], [b[d] for d in common])[0, 1])

    v1 = _read_json(ROOT / "data/eval/research/hikurangi7_ambient_noise_v1/results/gate.json", {})
    acq = _read_json(RESULTS / "acquire_full.json", {}) or {}

    def _leverage_rad(dvv, t_mid=0.5 * (CODA[0] + CODA[1])):
        """Phase change across the band produced by ``dvv`` at the coda midpoint."""
        return float(2.0 * math.pi * (BAND[1] - BAND[0]) * abs(dvv) * t_mid)

    per_pair_rows = []
    for p in measured:
        se = p["precision_current"].get("se_adjusted")
        ncur = p.get("n_current") or p["precision_current"].get("n") or 0
        nall = p["precision_all"].get("n") or 0
        per_pair_rows.append({
            "pair": p["pair"], "a": p["a"], "b": p["b"], "km": p["km"], "role": p["role"],
            "snr_median": p["snr_median"], "symmetry_median": p["symmetry_median"],
            "duty_min": p["duty_per_day_min"], "n_hours_median": p["n_hours_median"],
            "dvv_stretch": p["dvv_stretch"], "dvv_stretch_err": p["dvv_stretch_err"],
            "dvv_mwcs": p["dvv_mwcs"], "correlation": p["correlation"],
            "estimator_delta": p["estimator_delta"],
            "estimator_tolerance": p["estimator_tolerance"],
            "mwcs_phase_leverage_rad": _leverage_rad(p["dvv_stretch"]),
            "se_adjusted_current": se,
            "lag1": p["precision_current"].get("lag1"),
            "n_eff": p["precision_current"].get("n_eff"),
            "bootstrap_current": p["bootstrap_current"],
            "subwindow_dvv": p["subwindow_dvv"],
            "subwindow_spread": p["subwindow_spread"],
            "compression": p["compression"],
            "compression_delta_over_se": (p["compression"]["delta"] / se) if se else None,
            "days_needed_target_from_current": ((se / TARGET_PRECISION) ** 2 * ncur) if se else None,
            "days_needed_target_from_all": ((p["precision_all"]["se_adjusted"] / TARGET_PRECISION) ** 2 * nall)
                                           if p["precision_all"].get("se_adjusted") else None,
        })

    agreement_constraining = bool(measured) and all(
        p["estimator_tolerance"] <= 2.0 * TARGET_PRECISION for p in measured)

    out = {
        "stage": "report",
        "status": status,
        "protocol_sha256": protocol_hash(),
        "plan_sha256": plan.get("sha256"),
        "window": plan.get("window"),
        "budget": {k: acq.get(k) for k in ("n_done", "n_skipped", "n_failed",
                                           "bytes_this_run", "budget")},
        "verified": {k: v for k, v in ver.items() if k != "objects"},
        "n_planned_objects": n_objects,
        "duty_min": duty_min,
        "criteria": criteria,
        "per_pair": per_pair_rows,
        "control": {"measured": control is not None,
                    "dvv_stretch": control["dvv_stretch"] if control else None,
                    "snr_median": control["snr_median"] if control else None,
                    "corr_with_target_pairs": ctrl_corr},
        "target_precision": TARGET_PRECISION,
        "best_se_adjusted": precision_best,
        "estimator_agreement": {
            "all_within_tolerance": est_ok,
            "constraining": agreement_constraining,
            "rule": ("a cross-check is constraining only when its acceptance band is <= 2x "
                     "the target precision; otherwise it can neither confirm nor refute a "
                     "0.1 % result"),
            "mwcs_note": ("MWCS is reported but is not evidential at 0.08-0.5 Hz: a 0.1 % "
                          "change at the 54 s coda midpoint shifts phase by only ~0.14 rad "
                          "across the whole band, and a 32 s window holds <3 cycles at "
                          "0.08 Hz. The low-cycle phase-slope estimate is unstable; a wide "
                          "stretching error can let it 'pass' without corroborating anything."),
        },
        "v1_gate": {
            "path": "data/eval/research/hikurangi7_ambient_noise_v1/results/gate.json",
            "status": v1.get("status"),
            "duty_ok": v1.get("duty_ok"), "snr_ok": v1.get("snr_ok"),
            "symmetry_ok": v1.get("symmetry_ok"), "precision_ok": v1.get("precision_ok"),
            "cadence_ok": v1.get("cadence_ok"),
            "budget_gate": v1.get("budget_gate"),
        },
        "statement": ("Research measurement only. No outcome, forecast, card, ledger or "
                      "schedule was read or written. A dv/v number is not a precursor."),
        "finished_at": utcnow(),
    }
    _write_json(RESULTS / "gate.json", out)
    print("GATE:", status)
    print("  criteria:", criteria)
    if precision_best is not None:
        print(f"  best dependence-adjusted SE {precision_best:.4e} vs target {TARGET_PRECISION:.0e}")
    return out


def stage_verify() -> dict:
    plan = _read_json(RESULTS / "plan.json")
    if not plan:
        raise SystemExit("no plan.json")
    ver = verify_objects(plan, OBJECTS, RAW)
    ver["verified_at"] = utcnow()
    _write_json(RESULTS / "verify.json", ver)
    print(f"verify: {ver['n_ok']}/{ver['n_objects']} ok, {ver['n_missing']} missing, "
          f"{ver['n_mismatch']} mismatch, {ver['bytes_verified']/1e6:.1f} MB re-hashed")
    return ver


def stage_manifest() -> dict:
    files = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".part"):
            files.append({"path": str(path.relative_to(ROOT)),
                          "bytes": path.stat().st_size,
                          "sha256": sha256_file(path)})
    receipts = sorted(LEDGER.parent.glob("*.jsonl"))
    total_bytes = 0
    n_req = 0
    for r in receipts:
        for rec in read_receipts(r):
            if rec.get("event") == "request_end":
                n_req += 1
                total_bytes += int(rec.get("bytes") or 0)
    out = {"generated_at": utcnow(), "protocol_sha256": protocol_hash(),
           "n_files": len(files), "files": files,
           "n_requests_logged": n_req, "request_bytes_total": total_bytes}
    _write_json(OUT / "manifest.json", out)
    print(f"manifest: {len(files)} files, {n_req} requests, {total_bytes/1e6:.1f} MB")
    return out


def stage_status() -> dict:
    plan = _read_json(RESULTS / "plan.json", {})
    ver = _read_json(RESULTS / "verify.json", {})
    gate = _read_json(RESULTS / "gate.json", {})
    acq = _read_json(RESULTS / "acquire_full.json", {})
    receipts = read_receipts(LEDGER)
    ends = [r for r in receipts if r.get("event") == "request_end"]
    errs = [r for r in ends if r.get("error")]
    out = {
        "plan": bool(plan), "n_objects": plan.get("n_objects"),
        "window": plan.get("window"),
        "requests_logged": len(ends), "request_errors": len(errs),
        "bytes_logged": sum(int(r.get("bytes") or 0) for r in ends),
        "objects_on_disk": len(list(RAW.glob("*.D"))) if RAW.exists() else 0,
        "failed_objects_on_disk": len(list(RAW.glob("*.failed"))) if RAW.exists() else 0,
        "verified": ver.get("n_ok"), "verify_ok": ver.get("ok"),
        "gate_status": gate.get("status"),
        "acquire": {k: acq.get(k) for k in ("n_done", "n_skipped", "n_failed",
                                            "bytes_this_run", "finished_at")},
        "free_bytes": free_bytes(ROOT) if ROOT.exists() else None,
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "status"
    args = sys.argv[2:]
    if stage == "protocol":
        stage_protocol()
    elif stage == "plan":
        stage_plan(force="--force" in args)
    elif stage == "smoke":
        stage_smoke()
    elif stage == "acquire":
        stage_acquire()
    elif stage == "verify":
        stage_verify()
    elif stage == "measure":
        stage_measure()
    elif stage == "report":
        stage_report()
    elif stage == "manifest":
        stage_manifest()
    elif stage == "status":
        stage_status()
    else:
        raise SystemExit(f"unknown stage {stage!r}")
