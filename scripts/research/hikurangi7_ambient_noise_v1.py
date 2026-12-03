"""Hikurangi-7: inter-station ambient-noise dv/v feasibility gate (v1).

Question: can a *continuously sampled* ambient-noise measurement be built for the
Hikurangi M5+ / 7-day research box from the original public GeoNet archives, and
can it be exercised outcome-blind at the bandwidth/window the hypothesis needs?

What this script does
---------------------
1. ``metadata``  one FDSN station request -> which stations carry a vertical
   channel that covers 2-12 s, and which station pairs are 50-250 km apart with
   overlapping epochs.
2. ``clock``     bracket the *current* archive lag on the FDSN archive service
   and on the AWS Open Data bucket (day-file objects).
3. ``gather``    fetch a small, fixed-hour, multi-day window of continuous data
   for two target pairs and one distant control pair, under a hard
   request/byte budget.  Measured sample completeness per station-day.
4. ``measure``   preprocess, cross-correlate, stack, and measure (a) Green's
   function SNR and causality symmetry and (b) the *repeatability* of the dv/v
   estimator between disjoint day stacks.  No event, label, ledger or score is
   ever read.
5. ``report``    write the gate decision + doc.
6. ``manifest``  sha256 every artifact.

Outcome blind by construction: the only URLs this script may issue are
``fdsnws/station``, ``fdsnws/dataselect`` and the GeoNet S3 bucket.  Any URL that
looks like a catalogue/label/score endpoint raises ``OutcomeAccess``.
"""

from __future__ import annotations

import hashlib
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
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_ambient_noise_v1"
RAW = OUT / "raw"
RECEIPTS = OUT / "receipts"
LOGS = OUT / "logs"
RESULTS = OUT / "results"

FDSN = "https://service.geonet.org.nz/fdsnws"
S3 = "https://geonet-open-data.s3.ap-southeast-2.amazonaws.com"

BOX = dict(minlatitude=-42.4, maxlatitude=-37.0, minlongitude=174.6, maxlongitude=179.9)
BAND = (0.08, 0.5)          # 2-12.5 s period: microseism / shallow coda band
TARGET_HOUR_UTC = 12        # fixed hour: same noise regime every day
WINDOW_HOURS = 4
UA = {"User-Agent": "eqpred-hikurangi7-ambient-noise-feasibility/1 (read-only)"}

MAX_REQUESTS = 120
MAX_BYTES = 50 * 1024 * 1024
THROTTLE_S = 0.6
TIMEOUT = 90

FORBIDDEN_URL_TOKENS = ("/event/", "comcat", "label", "ledger", "prediction",
                        "score", "forecast", "fdsnws/event")


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------


class OutcomeAccess(RuntimeError):
    """Raised if a URL could expose a target outcome."""


class BudgetExceeded(RuntimeError):
    """Raised when the declared request/byte budget would be exceeded."""


def assert_outcome_blind(url: str) -> None:
    low = url.lower()
    for tok in FORBIDDEN_URL_TOKENS:
        if tok in low:
            raise OutcomeAccess(f"refusing outcome-bearing URL token {tok!r}: {url}")


class Budget:
    """Hard request/byte budget with a persisted ledger."""

    def __init__(self, ledger_dir: Path, *, max_requests: int = MAX_REQUESTS,
                 max_bytes: int = MAX_BYTES):
        self.dir = Path(ledger_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_requests = max_requests
        self.max_bytes = max_bytes
        self.requests = 0
        self.bytes = 0
        self.rows: list[dict] = []

    def charge(self, nbytes: int, name: str) -> None:
        if self.requests + 1 > self.max_requests:
            raise BudgetExceeded(f"request cap {self.max_requests} reached at {name}")
        if self.bytes + max(nbytes, 0) > self.max_bytes:
            raise BudgetExceeded(
                f"byte cap {self.max_bytes} would be exceeded at {name} "
                f"({self.bytes} + {nbytes})")
        self.requests += 1
        self.bytes += max(nbytes, 0)
        self.rows.append({"name": name, "bytes": int(nbytes),
                          "cum_requests": self.requests, "cum_bytes": self.bytes})

    def remaining_bytes(self) -> int:
        return max(0, self.max_bytes - self.bytes)

    def status(self) -> dict:
        return {"requests": self.requests, "max_requests": self.max_requests,
                "bytes": self.bytes, "max_bytes": self.max_bytes,
                "throttle_s": THROTTLE_S}


# --------------------------------------------------------------------------
# numeric core
# --------------------------------------------------------------------------


def _as_float(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def coverage(traces, requested_seconds: float, fs: float) -> dict:
    """True sample completeness of a requested window.

    ``traces`` is a list of ``(start_offset_s, samples)``.  Returns duty cycle,
    number of interior gaps and the largest gap, from the actual sample counts --
    not from nominal metadata.
    """
    if requested_seconds <= 0 or fs <= 0:
        return {"duty": 0.0, "n_gaps": 0, "largest_gap_s": requested_seconds,
                "covered_s": 0.0, "n_traces": 0, "expected_samples": 0, "actual_samples": 0}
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
    expected = int(round(requested_seconds * fs))
    return {
        "duty": float(covered / requested_seconds),
        "n_gaps": int(len(gaps)),
        "largest_gap_s": float(max(gaps)) if gaps else 0.0,
        "covered_s": float(covered),
        "n_traces": int(len(spans)),
        "expected_samples": expected,
        "actual_samples": int(actual),
    }


def _butter_band(x: np.ndarray, fs: float, band: tuple[float, float], order: int = 4) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    nyq = fs / 2.0
    lo = max(band[0] / nyq, 1e-4)
    hi = min(band[1] / nyq, 0.99)
    if not (0 < lo < hi < 1):
        return _as_float(x)
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfiltfilt(sos, _as_float(x))


def preprocess(x, fs: float, band: tuple[float, float] = BAND) -> np.ndarray:
    """Detrend -> bandpass -> 3xRMS clip -> spectral whitening -> unit RMS.

    The clipping/whitening pair is the standard ambient-noise recipe: it removes
    earthquake/transient domination without discarding phase.
    """
    y = _as_float(x)
    if y.size < 16:
        return y
    y = y - np.mean(y)
    y = _butter_band(y, fs, band)
    rms = float(np.sqrt(np.mean(y**2)))
    if rms <= 0 or not np.isfinite(rms):
        return np.zeros_like(y)
    y = np.clip(y, -3.0 * rms, 3.0 * rms)
    # spectral whitening with a smoothed amplitude spectrum
    n = len(y)
    spec = np.fft.rfft(y)
    amp = np.abs(spec)
    if amp.size > 8:
        k = max(3, amp.size // 40)
        kernel = np.ones(k) / k
        smooth = np.convolve(amp, kernel, mode="same")
        smooth[smooth <= 1e-12] = 1e-12
        spec = spec / smooth
    y = np.fft.irfft(spec, n=n)
    rms = float(np.sqrt(np.mean(y**2)))
    if rms > 0:
        y = y / rms
    return y


def cross_correlate(a, b, fs: float, max_lag_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised cross-correlation of ``a`` against ``b``.

    Convention: a feature arriving in ``b`` ``lag`` seconds *after* ``a`` peaks at
    ``+lag``.  Returns ``(cc, lags)`` on a symmetric lag grid.
    """
    from scipy.signal import fftconvolve

    aa = _as_float(a) - np.mean(_as_float(a))
    bb = _as_float(b) - np.mean(_as_float(b))
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 0:
        n = int(max_lag_s * fs) * 2 + 1
        return np.zeros(n), cc_lags(n, fs, max_lag_s)
    full = fftconvolve(bb, aa[::-1], mode="full")
    lags_full = (np.arange(full.size) - (aa.size - 1)) / float(fs)
    keep = np.abs(lags_full) <= max_lag_s + 1e-9
    cc = full[keep] / denom
    lags = lags_full[keep]
    return cc, lags


def cc_lags(n: int, fs: float, max_lag_s: float | None = None) -> np.ndarray:
    """Symmetric lag axis for an ``n``-sample correlation function."""
    return (np.arange(int(n)) - (int(n) - 1) / 2.0) / float(fs)


def stack(ccs) -> np.ndarray:
    """Linear stack of equal-length correlation functions."""
    good = [c for c in ccs if c is not None and len(c) > 0]
    if not good:
        return np.zeros(0)
    w = min(len(c) for c in good)
    return np.mean(np.stack([np.asarray(c[:w], dtype=float) for c in good]), axis=0)


def cc_snr(cc, lags, signal: tuple[float, float], noise: tuple[float, float]) -> float:
    cc = _as_float(cc)
    lags = _as_float(lags)
    sig = np.abs(cc[(lags >= signal[0]) & (lags <= signal[1])])
    noi = np.abs(cc[(lags >= noise[0]) & (lags <= noise[1])])
    if sig.size == 0 or noi.size == 0:
        return 0.0
    base = float(np.sqrt(np.mean(noi**2)))
    if base <= 0:
        return 0.0
    return float(np.max(sig) / base)


def cc_symmetry(cc, lags) -> float:
    """Pearson r between the causal and acausal halves (Green's-function check)."""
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
    if den <= 0:
        return 0.0
    return float(np.dot(p, n) / den)


def _best_stretch(cur, ref, lags_arr, lo, hi, grid) -> tuple[float, float] | None:
    """Best stretch for one lag window, with parabolic refinement."""
    mask = (lags_arr >= lo) & (lags_arr < hi)
    if int(mask.sum()) < 12:
        return None
    sel = lags_arr[mask]
    r = ref[mask]
    r = r - r.mean()
    rn = float(np.linalg.norm(r))
    if rn <= 0:
        return None
    vals = np.empty(grid.size, dtype=float)
    for i, eps in enumerate(grid):
        s = np.interp(sel * (1.0 + float(eps)), lags_arr, cur, left=0.0, right=0.0)
        s = s - s.mean()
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


def stretch_dvv(current, reference, fs: float, coda: tuple[float, float],
                eps_max: float = 0.01, n_eps: int = 401,
                lags: np.ndarray | None = None,
                win_s: float | None = None) -> tuple[float, float, int]:
    """Stretching estimate of dv/v over the coda lag window.

    The whole window is stretched about zero lag (a homogeneous velocity change
    scales every travel time by ``1 + dv/v``, so both the causal and acausal
    branches move outward together).  Returns ``(dvv, err, n_used)``; ``dvv < 0``
    means the current stack is slower.  ``err`` is the spread between the two
    halves of the coda window, floored at the grid step -- a sub-window spread,
    not an independent-sample error.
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


def repeatability(stacks, fs: float, coda: tuple[float, float],
                  eps_max: float = 0.02) -> dict:
    """Apparent dv/v between every pair of disjoint stacks."""
    vals = []
    pairs = []
    for i in range(len(stacks)):
        for j in range(i + 1, len(stacks)):
            d, err, nw = stretch_dvv(stacks[i], stacks[j], fs, coda, eps_max=eps_max)
            if nw:
                vals.append(abs(d))
                pairs.append({"i": i, "j": j, "dvv": d, "err": err, "n_windows": nw})
    if not vals:
        return {"n_pairs": 0, "median_abs_dvv": None, "max_abs_dvv": None, "pairs": []}
    return {
        "n_pairs": len(vals),
        "median_abs_dvv": float(np.median(vals)),
        "max_abs_dvv": float(np.max(vals)),
        "pairs": pairs,
    }


# --------------------------------------------------------------------------
# station geometry
# --------------------------------------------------------------------------


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _epochs_overlap(a: dict, b: dict) -> bool:
    a0 = a.get("start") or "1900-01-01T00:00:00"
    a1 = a.get("end") or "2999-01-01T00:00:00"
    b0 = b.get("start") or "1900-01-01T00:00:00"
    b1 = b.get("end") or "2999-01-01T00:00:00"
    return max(a0, b0) < min(a1, b1)


def select_pairs(stations, min_km: float = 50.0, max_km: float = 250.0) -> list[dict]:
    out = []
    st = [s for s in stations if s.get("lat") is not None]
    for i in range(len(st)):
        for j in range(i + 1, len(st)):
            a, b = st[i], st[j]
            if not _epochs_overlap(a, b):
                continue
            d = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
            if min_km <= d <= max_km:
                out.append({"a": a["sta"], "b": b["sta"], "km": round(d, 1),
                            "a_lat": a["lat"], "a_lon": a["lon"],
                            "b_lat": b["lat"], "b_lon": b["lon"]})
    return sorted(out, key=lambda p: p["km"])


# --------------------------------------------------------------------------
# fetch with receipts, cache and budget
# --------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Fetcher:
    def __init__(self, budget: Budget):
        self.budget = budget
        self.n_network = 0
        self.n_cache = 0
        RAW.mkdir(parents=True, exist_ok=True)
        RECEIPTS.mkdir(parents=True, exist_ok=True)

    def get(self, url: str, name: str, *, allow_204: bool = True,
            max_bytes: int | None = None) -> dict:
        assert_outcome_blind(url)
        key = _sha(url.encode())[:20]
        body_path = RAW / f"{name}.{key}.bin"
        rec_path = RECEIPTS / f"{name}.{key}.json"
        if rec_path.exists() and body_path.exists():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            rec["cached"] = True
            self.n_cache += 1
            rec["body_path"] = str(body_path.relative_to(ROOT))
            return rec
        time.sleep(THROTTLE_S)
        started = utcnow()
        body = b""
        status = 0
        err = None
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                status = int(resp.status)
                body = resp.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            body = exc.read() if exc.fp is not None else b""
            if status == 204 and allow_204:
                body = b""
            elif status >= 400:
                err = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            err = f"{type(exc).__name__}: {exc}"
        if max_bytes is not None and len(body) > max_bytes:
            body = body[:max_bytes]
            err = (err + "; truncated") if err else "truncated at local cap"
        self.budget.charge(len(body), name)
        self.n_network += 1
        body_path.write_bytes(body)
        rec = {
            "name": name,
            "url": url,
            "status": status,
            "bytes": len(body),
            "sha256": _sha(body),
            "requested_at": started,
            "completed_at": utcnow(),
            "error": err,
            "cached": False,
            "body_path": str(body_path.relative_to(ROOT)),
        }
        rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return rec

    def head(self, url: str, name: str) -> dict:
        """HEAD one object: proves existence and size without transferring a body."""
        assert_outcome_blind(url)
        key = _sha(url.encode())[:20]
        rec_path = RECEIPTS / f"{name}.{key}.head.json"
        if rec_path.exists():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            rec["cached"] = True
            self.n_cache += 1
            return rec
        time.sleep(THROTTLE_S)
        started = utcnow()
        status, clen, err = 0, None, None
        try:
            req = urllib.request.Request(url, headers=UA, method="HEAD")
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                status = int(resp.status)
                try:
                    clen = int(resp.headers.get("Content-Length", "0"))
                except (TypeError, ValueError):
                    clen = None
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            err = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        self.budget.charge(0, name)
        self.n_network += 1
        rec = {"name": name, "url": url, "method": "HEAD", "status": status,
               "bytes": 0, "content_length": clen, "sha256": None,
               "requested_at": started, "completed_at": utcnow(),
               "error": err, "cached": False}
        rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return rec


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")


def parse_station_text(text: str) -> list[dict]:
    """Parse FDSN station ``format=text`` rows into one dict per channel epoch."""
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
        if not header or len(parts) < len(header):
            continue
        rows.append(dict(zip(header, parts)))
    return rows


def stage_metadata(plan: dict) -> dict:
    budget = Budget(OUT)
    f = Fetcher(budget)
    q = urllib.parse.urlencode({
        "level": "channel",
        "format": "text",
        "channel": "HHZ,BHZ",
        **{k: v for k, v in BOX.items()},
        "starttime": "2020-01-01T00:00:00",
    })
    url = f"{FDSN}/station/1/query?{q}"
    rec = f.get(url, "stations_hz")

    # the control region needs its own query (outside the box)
    q2 = urllib.parse.urlencode({
        "level": "channel", "format": "text", "channel": "HHZ,BHZ",
        "minlatitude": -47.5, "maxlatitude": -43.0,
        "minlongitude": 166.0, "maxlongitude": 174.6,
        "starttime": "2020-01-01T00:00:00",
    })
    rec2 = f.get(f"{FDSN}/station/1/query?{q2}", "stations_hz_control")

    text = (RAW / Path(rec["body_path"]).name).read_text(encoding="utf-8", errors="replace")
    text2 = (RAW / Path(rec2["body_path"]).name).read_text(encoding="utf-8", errors="replace")
    rows = parse_station_text(text) + parse_station_text(text2)

    # one entry per (station, channel, epoch) with the cheapest channel that
    # still covers 2 Hz
    st_rows = []
    seen = set()
    for r in rows:
        try:
            fs = float(r.get("SampleRate", "0") or 0)
        except ValueError:
            fs = 0.0
        if fs < 2.5:
            continue
        key = (r.get("Station"), r.get("Channel"), r.get("StartTime"))
        if key in seen:
            continue
        seen.add(key)
        st_rows.append({
            "net": r.get("Network"), "sta": r.get("Station"),
            "loc": r.get("Location"), "cha": r.get("Channel"),
            "lat": float(r["Latitude"]), "lon": float(r["Longitude"]),
            "fs": fs, "start": r.get("StartTime", ""), "end": r.get("EndTime", ""),
        })

    # merge to one entry per station, keeping EVERY instrument epoch: a station
    # whose first epoch ended years ago is still live under a later epoch, and
    # the gather stage must pick the epoch that actually covers the probe day.
    per_sta: dict[str, dict] = {}
    for r in st_rows:
        cur = per_sta.get(r["sta"])
        if cur is None:
            cur = {k: r[k] for k in ("net", "sta", "loc", "cha", "lat", "lon")}
            cur["fs"] = r["fs"]
            cur["epochs"] = []
            per_sta[r["sta"]] = cur
        if r["fs"] < cur["fs"]:
            cur["fs"] = r["fs"]
            cur["cha"] = r["cha"]
            cur["loc"] = r["loc"]
        cur["epochs"].append({"start": r["start"], "end": r["end"],
                              "cha": r["cha"], "loc": r["loc"], "fs": r["fs"]})
    for s in per_sta.values():
        s["epochs"].sort(key=lambda e: e["start"])
        s["start"] = min(e["start"] for e in s["epochs"])
        s["end"] = "" if any(not e["end"] for e in s["epochs"]) else max(e["end"] for e in s["epochs"])
    stations = list(per_sta.values())

    target = [s for s in stations if BOX["minlatitude"] <= s["lat"] <= BOX["maxlatitude"]
              and BOX["minlongitude"] <= s["lon"] <= BOX["maxlongitude"]]
    control = [s for s in stations if s["lat"] < -43.0]

    pairs_target = select_pairs(target, 60.0, 250.0)
    pairs_control = select_pairs(control, 60.0, 250.0)

    summary = {
        "stage": "metadata",
        "requests": budget.requests,
        "bytes": budget.bytes,
        "stations_total": len(stations),
        "stations_in_box": len(target),
        "stations_control": len(control),
        "channels": sorted({f"{s['cha']}@{s['fs']:g}Hz" for s in stations}),
        "pairs_in_box": len(pairs_target),
        "pairs_control": len(pairs_control),
        "top_pairs_in_box": pairs_target[:20],
        "top_pairs_control": pairs_control[:10],
        "stations": stations,
        "usage": f.get.__name__,
    }
    _write_json(RESULTS / "station_pairs.json", summary)
    print(f"metadata: {len(stations)} stations, {len(target)} in box, "
          f"{len(pairs_target)} in-box pairs, {len(pairs_control)} control pairs")
    for p in pairs_target[:10]:
        print(f"  {p['a']}-{p['b']} {p['km']:.0f} km")
    for p in pairs_control[:5]:
        print(f"  ctrl {p['a']}-{p['b']} {p['km']:.0f} km")
    return summary



# --------------------------------------------------------------------------
# frozen design (declared before any gather request)
# --------------------------------------------------------------------------

#: (label, station_a, station_b, km, role)
PAIRS = (
    ("T1", "PUZ", "URZ", 102.3, "northern Hikurangi forearc"),
    ("T2", "PXZ", "BFZ", 89.1, "southern Hikurangi / Wairarapa coast"),
    ("C1", "OXZ", "CVZ", 143.7, "distant control, South Island"),
)

DAYS = ("2026-09-08", "2026-09-09", "2026-09-10",
        "2026-09-11", "2026-09-12", "2026-09-13")
CONTROL_DAYS = DAYS[:4]
HOUR_UTC = 12
WINDOW_S = 2 * 3600
MAX_LAG_S = 120.0
CODA = (18.0, 90.0)

#: what a *usable* 7-day dv/v measurement needs, declared before the probe
REQUIRED = {
    "cadence_days": 1,
    "reference_days": 21,
    "current_days": 7,
    "min_pairs": 3,
    "min_duty": 0.95,
    "target_precision_dvv": 1.0e-3,   # 0.1 %: 2x the largest published Hikurangi SSE signal
    "source": "Yates et al. 2022 EPSL report 0.015-0.06 % Hikurangi SSE dv/v",
}

PROTOCOL = {
    "study": "hikurangi7_ambient_noise_v1",
    "target": "Hikurangi M5+ first/mainshock, 7-day horizon (declared, never accessed)",
    "measurement": "inter-station ambient-noise cross-correlation dv/v, ZZ, 2-12.5 s",
    "outcome_access": False,
    "bands_hz": list(BAND),
    "pairs": [{"id": p[0], "a": p[1], "b": p[2], "km": p[3], "role": p[4]} for p in PAIRS],
    "days": list(DAYS),
    "control_days": list(CONTROL_DAYS),
    "window_s": WINDOW_S,
    "hour_utc": HOUR_UTC,
    "max_lag_s": MAX_LAG_S,
    "coda_s": list(CODA),
    "budget": {"max_requests": MAX_REQUESTS, "max_bytes": MAX_BYTES, "throttle_s": THROTTLE_S},
    "required_design": REQUIRED,
    "gate_rule": (
        "PASS only if every required element (1-day cadence, >=21-day reference, "
        "3 pairs, duty>=0.95, precision<=0.1%) is reachable inside the declared "
        "budget AND the exercised subset shows a usable Green's function. "
        "Otherwise report the blocker; never report a dv/v number as a precursor."
    ),
}


def protocol_hash() -> str:
    blob = json.dumps(PROTOCOL, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def stage_protocol() -> dict:
    path = RESULTS / "protocol.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("sha256") != protocol_hash():
            raise SystemExit("protocol.json exists with a different declaration; refusing")
        print(f"protocol already frozen: {existing['sha256'][:16]}")
        return existing
    rec = {"declared_at": utcnow(), "sha256": protocol_hash(), "protocol": PROTOCOL}
    _write_json(path, rec)
    print(f"protocol frozen: {rec['sha256'][:16]}")
    return rec


# --------------------------------------------------------------------------
# clock stage
# --------------------------------------------------------------------------


def stage_clock(plan: dict) -> dict:
    budget = Budget(OUT)
    f = Fetcher(budget)
    now = datetime.now(timezone.utc).replace(microsecond=0)

    rows = []
    for age_d in (0.5, 1.0, 2.0, 3.0, 7.0, 14.0):
        start = now - timedelta(days=age_d)
        end = start + timedelta(seconds=60)
        q = urllib.parse.urlencode({
            "network": "NZ", "station": "PUZ", "location": "10", "channel": "HHZ",
            "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"), "nodata": "404",
        })
        rec = f.get(f"{FDSN}/dataselect/1/query?{q}", f"clock_age{age_d:g}d")
        rows.append({"age_days": age_d, "status": rec["status"], "bytes": rec["bytes"],
                     "sha256": rec["sha256"][:16], "error": rec["error"]})

    # AWS Open Data: object layout is <year>/<year>.<jday>/<STA>.NZ/<file>.D.
    # One listing with a delimiter gives every day-prefix present, so the AWS
    # archive edge is bracketed by a single request rather than a HEAD storm.
    import re

    year = now.year
    list_url = (f"{S3}/?list-type=2&delimiter=/&prefix=waveforms/miniseed/{year}/"
                f"&max-keys=400")
    listing = f.get(list_url, "s3_days", allow_204=False)
    day_prefixes = []
    if listing["bytes"]:
        xml = (RAW / Path(listing["body_path"]).name).read_text(encoding="utf-8", errors="replace")
        day_prefixes = sorted(set(re.findall(rf"{year}\.(\d{{3}})/", xml)))
    latest = day_prefixes[-1] if day_prefixes else None

    aws_rows = []
    edge = []
    if latest:
        edge = [f"{(int(latest) - k):03d}" for k in range(0, 4)]
    for age_d, jday in (("latest", latest), *(("edge", e) for e in edge[1:]), (30.0, None)):
        if age_d in ("latest", "edge"):
            if jday is None:
                aws_rows.append({"age_days": age_d, "key": None, "status": None,
                                 "content_length": None, "error": "no day prefixes listed"})
                continue
            label = f"{age_d}_{jday}"
        else:
            d = (now - timedelta(days=float(age_d))).date()
            jday = f"{d.timetuple().tm_yday:03d}"
            label = f"age{age_d:g}d_{jday}"
        key = f"waveforms/miniseed/{year}/{year}.{jday}/PUZ.NZ/{year}.{jday}.PUZ.10-HHZ.NZ.D"
        rec = f.head(f"{S3}/{key}", f"s3_head_{label}")
        aws_rows.append({"age_days": age_d, "julian_day": jday, "key": key,
                         "status": rec["status"],
                         "content_length": rec.get("content_length"),
                         "error": rec["error"]})

    out = {
        "stage": "clock",
        "checked_at": utcnow(),
        "fdsn": rows,
        "s3_listing": {"status": listing["status"], "n_day_prefixes": len(day_prefixes),
                       "latest_day": latest, "first_day": day_prefixes[0] if day_prefixes else None},
        "s3": aws_rows,
        "budget": budget.status(),
    }
    _write_json(RESULTS / "clock.json", out)
    print("clock: fdsn", [(r["age_days"], r["status"], r["bytes"]) for r in rows])
    print("clock: s3  ", [(r["age_days"], r["status"], r["content_length"]) for r in aws_rows])
    return out


# --------------------------------------------------------------------------
# gather stage
# --------------------------------------------------------------------------


def _station_epoch(plan: dict, sta: str, day: str) -> dict | None:
    """Return the exact channel epoch that covers ``day``.

    Start-inclusive, end-exclusive, checked per epoch -- not against the
    station's whole lifetime.  A station can have a 2011-2022 epoch and a
    2022-open epoch, and the two can differ in location code or instrument.
    """
    epoch_start = f"{day}T00:00:00"
    for s in plan["stations"]:
        if s["sta"] != sta:
            continue
        for e in s.get("epochs", []):
            start = e.get("start") or "1900-01-01T00:00:00"
            end = e.get("end") or "2999-01-01T00:00:00"
            if start <= epoch_start < end:
                return {"net": s["net"], "sta": sta, "loc": e["loc"],
                        "cha": e["cha"], "fs": e["fs"]}
    return None


def stage_gather(plan: dict) -> dict:
    budget = Budget(OUT)
    f = Fetcher(budget)
    windows = []
    requests_before = budget.requests
    bytes_before = budget.bytes

    for pid, a, b, km, role in PAIRS:
        days = CONTROL_DAYS if pid == "C1" else DAYS
        for day in days:
            start = datetime.strptime(f"{day}T{HOUR_UTC:02d}:00:00",
                                      "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
            end = start + timedelta(seconds=WINDOW_S)
            for sta in (a, b):
                ep = _station_epoch(plan, sta, day)
                if ep is None:
                    windows.append({"pair": pid, "sta": sta, "day": day,
                                    "status": "no_epoch", "bytes": 0})
                    continue
                q = urllib.parse.urlencode({
                    "network": ep["net"], "station": sta, "location": ep["loc"] or "--",
                    "channel": ep["cha"],
                    "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
                    "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
                    "nodata": "404",
                })
                name = f"wf_{pid}_{sta}_{day.replace('-', '')}"
                rec = f.get(f"{FDSN}/dataselect/1/query?{q}", name)
                windows.append({"pair": pid, "sta": sta, "day": day, "hour_utc": HOUR_UTC,
                                "status": rec["status"], "bytes": rec["bytes"],
                                "sha256": rec["sha256"], "error": rec["error"],
                                "body_path": rec["body_path"],
                                "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
                                "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
                                "cha": ep["cha"], "fs_nominal": ep["fs"]})

    out = {"stage": "gather", "windows": windows,
           "requests_this_stage": budget.requests - requests_before,
           "bytes_this_stage": budget.bytes - bytes_before,
           "budget": budget.status()}
    _write_json(RESULTS / "windows.json", out)
    ok = sum(1 for w in windows if w["status"] == 200)
    print(f"gather: {ok}/{len(windows)} windows HTTP 200, "
          f"{out['bytes_this_stage']/1e6:.2f} MB this stage")
    return out


# --------------------------------------------------------------------------
# measure stage
# --------------------------------------------------------------------------


def load_window(path: Path, requested_start: datetime):
    """Decode one MiniSEED body into contiguous (offset_s, samples, fs) segments."""
    import warnings

    import obspy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = obspy.read(str(path), format="MSEED")
    segs = []
    for tr in st:
        off = (tr.stats.starttime.datetime.replace(tzinfo=timezone.utc)
               - requested_start).total_seconds()
        segs.append((off, np.asarray(tr.data, dtype=float), float(tr.stats.sampling_rate)))
    return segs


def stage_measure(plan: dict) -> dict:
    wins = json.loads((RESULTS / "windows.json").read_text(encoding="utf-8"))["windows"]
    by_key = {(w["pair"], w["sta"], w["day"]): w for w in wins if w.get("status") == 200}

    coverage_rows = []
    segments: dict[tuple[str, str, str], list] = {}
    for (pid, sta, day), w in by_key.items():
        start = datetime.strptime(w["starttime"], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        segs = load_window(ROOT / w["body_path"], start)
        segments[(pid, sta, day)] = segs
        cov = coverage([(o, d) for o, d, _ in segs], requested_seconds=float(WINDOW_S),
                       fs=segs[0][2] if segs else 0.0)
        coverage_rows.append({"pair": pid, "sta": sta, "day": day, **cov,
                              "bytes": w["bytes"], "n_segments": len(segs)})

    pair_days: dict[str, list[dict]] = {}
    for pid, a, b, km, role in PAIRS:
        days = CONTROL_DAYS if pid == "C1" else DAYS
        for day in days:
            sa = segments.get((pid, a, day))
            sb = segments.get((pid, b, day))
            if not sa or not sb:
                continue
            ccs = []
            for (oa, da, fa), (ob, db, fb) in zip(sa, sb):
                if fa != fb:
                    continue
                # FDSN returns the partial record that contains the requested
                # start, so the two channels rarely begin at the same offset.
                # Align on absolute time instead of assuming equal offsets.
                o_start = max(oa, ob)
                o_end = min(oa + len(da) / fa, ob + len(db) / fb)
                if o_end - o_start < 600.0:
                    continue
                ia0 = int(round((o_start - oa) * fa))
                ib0 = int(round((o_start - ob) * fb))
                n = int(round((o_end - o_start) * fa))
                seg_a = da[ia0:ia0 + n]
                seg_b = db[ib0:ib0 + n]
                n = min(len(seg_a), len(seg_b))
                if n < int(600 * fa):
                    continue
                pa = preprocess(seg_a[:n], fa)
                pb = preprocess(seg_b[:n], fb)
                cc, lags = cross_correlate(pa, pb, fa, MAX_LAG_S)
                ccs.append(cc)
            if not ccs:
                continue
            daily = stack(ccs)
            lags = cc_lags(len(daily), fa, MAX_LAG_S)
            pair_days.setdefault(pid, []).append({
                "day": day,
                "cc": daily,
                "fs": fa,
                "lags": lags,
                "snr": cc_snr(daily, lags, signal=(10.0, 90.0), noise=(95.0, 120.0)),
                "symmetry": cc_symmetry(daily, lags),
                "n_segments": len(ccs),
                "peak": float(np.max(np.abs(daily))),
            })

    results = []
    for pid, a, b, km, role in PAIRS:
        rows = pair_days.get(pid, [])
        if len(rows) < 4:
            results.append({"pair": pid, "a": a, "b": b, "km": km, "role": role,
                            "status": "insufficient_days", "n_days": len(rows)})
            continue
        rows = sorted(rows, key=lambda r: r["day"])
        half = len(rows) // 2
        ref = stack([r["cc"] for r in rows[:half]])
        cur = stack([r["cc"] for r in rows[half:]])
        dvv, err, used = stretch_dvv(cur, ref, rows[0]["fs"], CODA, eps_max=0.03)
        rep = repeatability([r["cc"] for r in rows], rows[0]["fs"], CODA, eps_max=0.03)
        ev = [r["cc"] for i, r in enumerate(rows) if i % 2 == 0]
        od = [r["cc"] for i, r in enumerate(rows) if i % 2 == 1]
        dvv_i, err_i, _ = stretch_dvv(stack(od), stack(ev), rows[0]["fs"], CODA, eps_max=0.03)
        results.append({
            "pair": pid, "a": a, "b": b, "km": km, "role": role,
            "status": "measured",
            "n_days": len(rows),
            "snr_median": float(np.median([r["snr"] for r in rows])),
            "symmetry_median": float(np.median([r["symmetry"] for r in rows])),
            "peak_median": float(np.median([r["peak"] for r in rows])),
            "segments_median": float(np.median([r["n_segments"] for r in rows])),
            "dvv_first_vs_second_half": dvv,
            "dvv_err": err,
            "dvv_windows_used": used,
            "dvv_even_vs_odd_days": dvv_i,
            "dvv_even_vs_odd_err": err_i,
            "repeatability": {k: v for k, v in rep.items() if k != "pairs"},
            "hours_per_daily_cc": float(WINDOW_S / 3600.0),
            "stack_hours_per_side": float(len(rows) // 2 * WINDOW_S / 3600.0),
        })

    out = {"stage": "measure", "coverage": coverage_rows, "pairs": results,
           "design": {"band_hz": list(BAND), "window_s": WINDOW_S, "coda_s": list(CODA),
                      "max_lag_s": MAX_LAG_S}}
    _write_json(RESULTS / "measurement.json", out)
    for r in results:
        if r["status"] == "measured":
            print(f"measure {r['pair']} {r['a']}-{r['b']} ({r['km']:.0f} km): "
                  f"snr {r['snr_median']:.1f} sym {r['symmetry_median']:+.2f} "
                  f"rep |dv/v| {r['repeatability']['median_abs_dvv']:.3e} "
                  f"halves dv/v {r['dvv_first_vs_second_half']:+.3e}+-{r['dvv_err']:.1e}")
        else:
            print(f"measure {r['pair']}: {r['status']}")
    return out


# --------------------------------------------------------------------------
# report + manifest
# --------------------------------------------------------------------------


def gate_arithmetic(measurement: dict) -> dict:
    """How much data the declared 7-day design needs vs the declared budget."""
    per_hour_mb = 0.86 / 2.0  # measured: 2 h ~ 0.86 MB at 100 Hz HHZ
    stations = len({p[1] for p in PAIRS} | {p[2] for p in PAIRS})
    hours_needed = REQUIRED["reference_days"] * 24 + REQUIRED["current_days"] * 24
    bytes_needed = stations * hours_needed * per_hour_mb * 1e6
    requests_needed = stations * (REQUIRED["reference_days"] + REQUIRED["current_days"]) * 12
    return {
        "per_hour_mb": per_hour_mb,
        "stations": stations,
        "hours_per_station": hours_needed,
        "bytes_needed_mb": bytes_needed / 1e6,
        "requests_needed": requests_needed,
        "budget_bytes_mb": MAX_BYTES / 1e6,
        "budget_requests": MAX_REQUESTS,
        "byte_ratio": bytes_needed / MAX_BYTES,
        "request_ratio": requests_needed / MAX_REQUESTS,
    }


def stage_report(plan: dict) -> dict:
    clock = _read_json(RESULTS / "clock.json", {})
    meas = _read_json(RESULTS / "measurement.json", {})
    wins = _read_json(RESULTS / "windows.json", {})
    gate = gate_arithmetic(meas)

    cov = meas.get("coverage", [])
    duty = [c["duty"] for c in cov]
    worst = min(cov, key=lambda c: c["duty"]) if cov else None
    pairs = meas.get("pairs", [])
    measured = [p for p in pairs if p.get("status") == "measured"]

    per_pair = []
    for p in measured:
        sig2 = p["repeatability"]["median_abs_dvv"]
        sig6 = abs(p["dvv_first_vs_second_half"])
        h2 = p["hours_per_daily_cc"]
        scale = (sig2 / sig6) if sig6 else None
        h_req = (h2 * (sig2 / REQUIRED["target_precision_dvv"]) ** 2) if sig2 else None
        per_pair.append({
            "pair": p["pair"], "a": p["a"], "b": p["b"], "km": p["km"], "role": p["role"],
            "snr": p["snr_median"], "symmetry": p["symmetry_median"],
            "sigma_dvv_2h": sig2,
            "sigma_dvv_stacked": sig6,
            "scaling_2h_over_stacked": scale,
            "hours_for_target_per_station": h_req,
        })

    med_rep = float(np.median([x["sigma_dvv_2h"] for x in per_pair])) if per_pair else None
    h_req_med = (float(np.median([x["hours_for_target_per_station"] for x in per_pair
                                  if x["hours_for_target_per_station"]]))
                 if per_pair else None)
    h_declared = REQUIRED["reference_days"] * 24

    snr_ok = all(p["snr_median"] >= 3.0 for p in measured) if measured else False
    sym_ok = all(p["symmetry_median"] >= 0.3 for p in measured) if measured else False
    duty_ok = bool(duty) and min(duty) >= REQUIRED["min_duty"]
    budget_ok = (gate["bytes_needed_mb"] <= MAX_BYTES / 1e6
                 and gate["requests_needed"] <= MAX_REQUESTS)
    precision_ok = bool(h_req_med) and h_req_med <= h_declared
    # a continuous 7-day measurement also needs a complete day, not one 2-h slice
    cadence_ok = WINDOW_S >= 24 * 3600

    if not measured:
        status = "blocked: no measurement could be formed"
    elif not budget_ok:
        status = "BLOCKED-BY-BUDGET: mechanism exercised, required window not reachable"
    elif duty_ok and snr_ok and sym_ok and precision_ok and cadence_ok:
        status = "PASS"
    else:
        status = "FAIL: exercised subset cannot reach the declared precision/cadence"

    out = {
        "stage": "report",
        "status": status,
        "budget_gate": gate,
        "duty_min": min(duty) if duty else None,
        "worst_window": worst,
        "duty_ok": duty_ok,
        "snr_ok": snr_ok,
        "symmetry_ok": sym_ok,
        "precision_ok": precision_ok,
        "cadence_ok": cadence_ok,
        "median_sigma_dvv_2h": med_rep,
        "hours_needed_for_target_per_station": h_req_med,
        "hours_declared_reference": h_declared,
        "target_precision": REQUIRED["target_precision_dvv"],
        "per_pair": per_pair,
        "pairs": pairs,
        "clock": clock,
        "windows_status_counts": {
            str(s): sum(1 for w in wins.get("windows", []) if w.get("status") == s)
            for s in {w.get("status") for w in wins.get("windows", [])}
        },
    }
    _write_json(RESULTS / "gate.json", out)
    print("GATE:", status)
    print(f"  bytes needed {gate['bytes_needed_mb']:.0f} MB vs budget {gate['budget_bytes_mb']:.0f} MB "
          f"({gate['byte_ratio']:.1f}x); requests {gate['requests_needed']} vs {MAX_REQUESTS} "
          f"({gate['request_ratio']:.1f}x)")
    print(f"  sigma(2h) median {med_rep:.3e}; hours for 1e-3 per station {h_req_med}")
    return out


def stage_manifest() -> dict:
    files = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append({
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    # true acquisition total: one receipt per distinct URL actually fetched
    receipts = sorted(RECEIPTS.glob("*.json"))
    total_bytes = 0
    for r in receipts:
        total_bytes += int(json.loads(r.read_text(encoding="utf-8")).get("bytes") or 0)
    out = {"generated_at": utcnow(), "protocol_sha256": protocol_hash(),
           "n_files": len(files), "files": files,
           "n_receipts": len(receipts), "receipt_bytes_total": total_bytes}
    _write_json(OUT / "manifest.json", out)
    print(f"manifest: {len(files)} files")
    return out


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "protocol"
    if stage == "protocol":
        stage_protocol()
    elif stage == "metadata":
        stage_protocol()
        stage_metadata({})
    elif stage == "clock":
        stage_clock({})
    elif stage == "gather":
        platform = json.loads((RESULTS / "station_pairs.json").read_text(encoding="utf-8"))
        stage_gather(platform)
    elif stage == "measure":
        stage_measure({})
    elif stage == "report":
        stage_report({})
    elif stage == "manifest":
        stage_manifest()
    else:
        raise SystemExit(f"unknown stage {stage!r}")