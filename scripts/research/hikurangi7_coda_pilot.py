"""Hikurangi-7 coda pilot: a blinded *measurement* feasibility study.

This module deliberately contains **no forecast model, no label join and no
outcome access**.  It measures coda decay Qc on a bounded sample of
M3.0-<4.5 GeoNet events, then reports whether the estimator can be run at all:
acceptance yield, cross-window repeatability, station/path heterogeneity,
failure reasons and per-measurement precision.

Frozen-intake context: ``docs/hikurangi7-intake-v1.md`` (Qc-D, rank 1).
Protocol: ``data/eval/research/hikurangi7_coda_pilot_v1/protocol.json``.

Stages
------
``synth``   synthetic truth/noise recovery (no network)
``catalog`` event + station metadata only (2 requests)
``fetch``   bounded waveform download under a hard byte/request budget
``measure`` Qc per event-station-band-window from the cached raw bytes
``report``  aggregate the measurement tables into ``results.json``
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
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_coda_pilot_v1"
RAW = OUT / "raw"
RECEIPTS = OUT / "receipts"
RESULTS = OUT / "results"
LOGS = OUT / "logs"

EVENT_URL = "https://service.geonet.org.nz/fdsnws/event/1/query"
STATION_URL = "https://service.geonet.org.nz/fdsnws/station/1/query"
DATASELECT_URL = "https://service.geonet.org.nz/fdsnws/dataselect/1/query"
UA = {"User-Agent": "earthquake-lab hikurangi7 coda pilot (read-only, blinded)"}

# ---------------------------------------------------------------- protocol ---
# Every number that shapes the sample or the fit lives here and is echoed into
# protocol.json so a reader can tell a declared choice from a tuned one.
PROTOCOL = {
    "purpose": "blinded coda-attenuation measurement feasibility pilot; not a forecast fit",
    "outcome_access": False,
    "blinding": {
        "magnitude_band": [3.0, 4.5],
        "queries_above_band": False,
        "reads_prediction_ledger": False,
        "joins_any_label": False,
        "notes": "no M5+ or M>=4.5 catalogue query is issued and no forecast/label "
                 "artifact is opened, so neither the sampler nor the analyst can see "
                 "an outcome in the sample window.",
    },
    "box": {"lat": [-42.4, -37.0], "lon": [174.6, 179.9], "depth_km": [5.0, 40.0]},
    # Historic window, chosen to sit far behind the archive edge so the pilot
    # does not double as a latency test.
    "window": {"start": "2026-09-01T00:00:00Z", "end": "2026-10-13T00:00:00Z"},
    "event_spacing_h": 12.0,
    "max_events": 30,
    "stations_per_event": 3,
    "station_distance_km": [25.0, 95.0],
    "target_distance_km": 60.0,
    "velocities_kms": {"vp": 5.8, "vs": 3.36},
    "bands_hz": {"low": [4.0, 8.0], "high": [8.0, 16.0], "broad": [4.0, 20.0]},
    "primary_band": "broad",
    "coda": {
        # windows in units of the S-P lapse time, measured from the S arrival
        "early": [1.4, 2.4],
        "late": [2.2, 3.2],
        "primary": [1.4, 3.2],
        "bin_s": 0.5,
        "min_bins": 10,
    },
    "noise": {"window_before_p_s": 8.0, "gap_before_p_s": 1.0},
    "qc": {
        "snr_min": 3.0,
        "r2_min": 0.80,
        "qc_range": [10.0, 1000.0],
        "min_clip_run_samples": 5,
        "max_gap_fraction": 1e-3,
        "min_band_amp": 1e-9,
    },
    "budget": {"max_bytes": 50 * 1024 * 1024, "max_requests": 120, "throttle_s": 0.4},
}

BANDS = {k: tuple(v) for k, v in PROTOCOL["bands_hz"].items()}


# ------------------------------------------------------------------ budget ---
class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Hard cap on HTTP requests and downloaded bytes."""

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
        """Resume the counters so the cap is global across stages."""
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


def travel_times(distance_km: float, depth_km: float = 0.0) -> tuple[float, float]:
    """Constant-velocity P and S travel times (s) for a hypocentral distance."""
    d = math.hypot(float(distance_km), float(depth_km))
    vp = PROTOCOL["velocities_kms"]["vp"]
    vs = PROTOCOL["velocities_kms"]["vs"]
    return d / vp, d / vs


def coda_window_seconds(tp: float, ts: float) -> dict:
    """Coda windows in seconds after origin, scaled by the S-P lapse."""
    tsp = max(ts - tp, 1.0)
    c = PROTOCOL["coda"]
    return {name: (ts + c[name][0] * tsp, ts + c[name][1] * tsp)
            for name in ("early", "late", "primary")}


def record_end_seconds(window_end_s: float, margin_s: float = 5.0) -> float:
    return window_end_s + margin_s


# ------------------------------------------------------------- envelopes ----
def band_envelope(data, fs: float, fmin: float, fmax: float, bin_s: float = 0.5,
                  trim_s: float = 2.0):
    """Zero-phase band-pass + Hilbert envelope, RMS per time bin.

    Returns ``(t_centres_s, amplitude)`` with ``t`` relative to the first sample.
    """
    from scipy.signal import butter, hilbert, sosfiltfilt

    x = np.asarray(data, dtype=float)
    nyq = fs / 2.0
    hi = min(fmax, 0.95 * nyq)
    if hi <= fmin:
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
    # drop filter warm-up / wrap-around at both ends
    keep = (t >= trim_s) & (t <= t[-1] - trim_s)
    return t[keep], amp[keep]


def fit_qc(t_since_origin, amp, freq_hz: float, t0: float, t1: float,
           min_bins: int = 10, n_fixed: float = 1.0) -> dict:
    """Fit the single-scattering coda decay ``A = A0 t^-n exp(-pi f t / Q)``.

    The geometric exponent ``n`` is **fixed** at 1 (Rautian-Sato single
    scattering).  Leaving it free alongside the decay term is ill-conditioned on
    a 1.5x-wide coda window: ``ln t`` and ``t`` are collinear there and the
    decay coefficient can flip sign while still fitting well.  A bounded
    profile grid over ``n`` is reported as a diagnostic instead.

    Returns Qc at the band-centre frequency, the fitted decay, the profile
    exponent, and the propagated standard error of Qc.
    """
    t = np.asarray(t_since_origin, dtype=float)
    a = np.asarray(amp, dtype=float)
    sel = (t >= t0) & (t <= t1) & (a > 0) & np.isfinite(a)
    if sel.sum() < min_bins:
        return {"ok": False, "reason": "too_few_bins", "n_bins": int(sel.sum())}
    tt, aa = t[sel], a[sel]
    ly = np.log(aa)

    def _fit(n_exp: float):
        # y = ln A + n ln t = a + c t  ->  condition number stays small
        y = ly + n_exp * np.log(tt)
        X = np.column_stack([np.ones_like(tt), tt])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = coef[0] - n_exp * np.log(tt) + coef[1] * tt
        resid = ly - pred
        return coef, float(np.sum(resid ** 2)), pred, resid

    coef, sse, pred, resid = _fit(n_fixed)
    c = float(coef[1])  # s^-1, negative for a decaying envelope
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

    # diagnostic only: bounded profile over the geometric exponent
    grid = np.arange(0.0, 1.55, 0.05)
    prof = [_fit(float(n)) for n in grid]
    j = int(np.argmin([p[1] for p in prof]))
    n_prof = float(grid[j])
    c_prof = float(prof[j][0][1])
    qc_prof = math.pi * float(freq_hz) / (-c_prof) if c_prof < 0 else float("nan")

    return {"ok": True, "Qc": qc, "Qc_se": qc_se, "n_exp": float(n_fixed),
            "n_profile": n_prof, "Qc_profile": qc_prof,
            "r2": r2, "decay_per_s": decay, "n_bins": int(sel.sum()),
            "t_start": float(tt[0]), "t_end": float(tt[-1]),
            "log_resid_sd": math.sqrt(max(s2, 0.0))}


def X_tX(tt) -> np.ndarray:
    return np.column_stack([np.ones_like(tt), tt]).T @ np.column_stack([np.ones_like(tt), tt])


def band_centre(fmin: float, fmax: float) -> float:
    return math.sqrt(fmin * fmax)


# --------------------------------------------------------------- QC gates ---
def trace_health(data, fs: float, npts_expected: int) -> dict:
    """Gap and clipping diagnostics on a raw trace."""
    x = np.asarray(data, dtype=float)
    out = {"npts": int(len(x)), "expected_npts": int(npts_expected)}
    out["gap_fraction"] = max(0.0, 1.0 - len(x) / max(npts_expected, 1))
    if len(x) == 0:
        out["clip_fraction"] = 1.0
        out["max_abs"] = 0.0
        return out
    mx = float(np.max(np.abs(x)))
    out["max_abs"] = mx
    # A clipped trace holds its extreme value for many consecutive samples;
    # continuous coda does not.  Count the longest run at |max|.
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


def evaluate_pair(qc_fit: dict, health: dict, snr: float, min_band_amp: float) -> dict:
    """Declared QC ladder.  Returns {'accepted': bool, 'reasons': [...]}."""
    q = PROTOCOL["qc"]
    reasons = []
    if health.get("gap_fraction", 0.0) > q["max_gap_fraction"]:
        reasons.append("gap")
    if health.get("clip_run", 0) >= q["min_clip_run_samples"]:
        reasons.append("clipped")
    if health.get("max_abs", 0.0) <= min_band_amp:
        reasons.append("flat_trace")
    if snr < q["snr_min"]:
        reasons.append("low_snr")
    if not qc_fit.get("ok"):
        reasons.append(qc_fit.get("reason", "fit_failed"))
    else:
        if not (qc_fit.get("r2", 0.0) >= q["r2_min"]):
            reasons.append("bad_fit_r2")
        if not (q["qc_range"][0] <= qc_fit.get("Qc", 0.0) <= q["qc_range"][1]):
            reasons.append("qc_out_of_range")
    return {"accepted": not reasons, "reasons": reasons}


# -------------------------------------------------------------- synthetic ---
def synthetic_coda(qc: float, freq_hz: float, n_exp: float, duration_s: float,
                   fs: float, t_start_s: float = 5.0, noise_rel: float = 0.05,
                   decay_floor: float = 1e-12, seed: int = 0,
                   transient: bool = False):
    """Deterministic synthetic coda envelope with known Qc.

    ``A(t) = t^-n exp(-pi f t / Qc)`` for ``t >= t_start_s``, zero before it,
    multiplied by log-normal noise of relative width ``noise_rel``.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    amp = np.zeros(n)
    m = t >= t_start_s
    tt = t[m]
    shape = (tt ** (-n_exp)) * np.exp(-math.pi * freq_hz * tt / qc)
    shape = shape / shape.max()
    amp[m] = shape
    if transient:
        # a spike unrelated to coda decay, to check the fit is not fooled
        k = int(0.5 * n)
        amp[k:k + 3] += 5.0
    if noise_rel > 0:
        amp = amp * np.exp(rng.normal(0.0, noise_rel, size=n))
    amp = np.clip(amp, decay_floor, None)
    return t, amp


# ---------------------------------------------------------- sample design ---
def select_events(rows, spacing_h: float, limit: int) -> list:
    """Deterministic greedy time-spacing selection inside the declared band."""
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


def pick_stations(stations, ev_lat, ev_lon, ev_depth, k: int, dmin: float, dmax: float,
                  target: float) -> list:
    """Distance-ranked station pick, matched to a common hypocentral distance."""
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


# ---------------------------------------------------------------- fetching ---
class Fetcher:
    def __init__(self, budget: Budget, throttle_s: float = 0.4, timeout_s: float = 90.0):
        self.budget = budget
        self.throttle_s = throttle_s
        self.timeout_s = timeout_s
        self.receipts: list[dict] = []
        RAW.mkdir(parents=True, exist_ok=True)
        RECEIPTS.mkdir(parents=True, exist_ok=True)

    def get(self, name: str, url: str, suffix: str, purpose: str,
            extra: dict | None = None, reuse: bool = True,
            min_end: datetime | None = None) -> dict:
        dest = RAW / f"{name}.{suffix}"
        rec_path = RECEIPTS / f"{name}.json"
        # A 204 ("no data") is a deterministic answer for a fixed window and is
        # cached too, otherwise every re-run re-spends the request budget.
        if reuse and rec_path.exists():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            size_ok = (int(rec.get("bytes") or 0) == 0) or (
                dest.exists() and dest.stat().st_size == rec.get("bytes"))
            if rec.get("status") in (200, 204) and size_ok:
                cached_end = url_end_time(rec.get("url", ""))
                if min_end is None or cached_end is None or cached_end >= min_end:
                    self.budget.skipped_cached += 1
                    self.receipts.append(rec)
                    return rec
                if not name.endswith("_v2"):
                    # the cached trace was cut short by an earlier window bug;
                    # keep it and fetch a longer version under a new name
                    name = name + "_v2"
                    dest = RAW / f"{name}.{suffix}"
                    rec_path = RECEIPTS / f"{name}.json"
                    if dest.exists() and rec_path.exists():
                        rec = json.loads(rec_path.read_text(encoding="utf-8"))
                        if rec.get("status") == 200:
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
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed silently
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


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def url_end_time(url: str) -> datetime | None:
    """Read the ``endtime`` query parameter of a dataselect URL."""
    try:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "endtime" not in q:
            return None
        return parse_time(q["endtime"][0])
    except (ValueError, KeyError):
        return None


def parse_time(s: str) -> datetime:
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        # FDSN text times are UTC; without this a naive value would be read as
        # the local (NZ) zone and shift every window by 12-13 hours.
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_event_text(text: str) -> list[dict]:
    """Parse an FDSN event text response into rows (pipe or whitespace)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    cols = [c.strip() for c in lines[0].lstrip("#").split("|")] if lines and lines[0].startswith("#") else []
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


def parse_station_text(text: str) -> list[dict]:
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


# ------------------------------------------------------------------ stages ---
def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _event_params() -> dict:
    b, w = PROTOCOL["box"], PROTOCOL["window"]
    lo, hi = PROTOCOL["blinding"]["magnitude_band"]
    return {
        "format": "text", "starttime": w["start"], "endtime": w["end"],
        "minlatitude": b["lat"][0], "maxlatitude": b["lat"][1],
        "minlongitude": b["lon"][0], "maxlongitude": b["lon"][1],
        "mindepth": b["depth_km"][0], "maxdepth": b["depth_km"][1],
        "minmagnitude": lo, "maxmagnitude": hi - 0.01,
        "orderby": "time-asc", "nodata": "204",
    }


def stage_catalog() -> dict:
    budget = Budget.from_state()
    f = Fetcher(budget)
    name = "events_m3_4p5"
    rec = f.get(name, EVENT_URL + "?" + urllib.parse.urlencode(_event_params()),
                "txt", "bounded M3.0-<4.5 event catalogue (no higher magnitudes requested)")
    text = (RAW / f"{name}.txt").read_text(encoding="utf-8", errors="replace") if rec.get("status") == 200 else ""
    rows = parse_event_text(text)
    sel = select_events(rows, PROTOCOL["event_spacing_h"], PROTOCOL["max_events"])

    w = PROTOCOL["window"]
    sp = {"format": "text", "level": "channel", "channel": "HH?",
          "starttime": w["start"], "endtime": w["end"],
          "minlatitude": PROTOCOL["box"]["lat"][0], "maxlatitude": PROTOCOL["box"]["lat"][1],
          "minlongitude": PROTOCOL["box"]["lon"][0], "maxlongitude": PROTOCOL["box"]["lon"][1]}
    srec = f.get("stations_hh", STATION_URL + "?" + urllib.parse.urlencode(sp),
                 "txt", "HH? channel metadata for the same box/window")
    stext = (RAW / "stations_hh.txt").read_text(encoding="utf-8", errors="replace") if srec.get("status") == 200 else ""
    srows = [r for r in parse_station_text(stext) if r.get("network") == "NZ"]
    budget.save()

    out = {
        "generated_at": _utcnow(),
        "event_query": EVENT_URL + "?" + urllib.parse.urlencode(_event_params()),
        "event_status": rec.get("status"), "event_bytes": rec.get("bytes"),
        "n_catalog_events": len(rows), "n_selected": len(sel),
        "selected": sel,
        "station_status": srec.get("status"), "station_bytes": srec.get("bytes"),
        "n_channel_rows": len(srows),
        "budget": budget.as_dict(),
        "catalogue_snapshot": {
            "note": "magnitudes/depths are the values returned by the service at fetched_at; "
                    "no claim is made about what was published within hours of each event",
            "fetched_at": rec.get("completed_at"),
        },
    }
    _write_json(RESULTS / "catalog.json", out)
    if srows:
        import pandas as pd
        stdf = pd.DataFrame(srows).drop_duplicates(subset=["station"]).sort_values("station")
        stdf.to_csv(RESULTS / "stations.csv", index=False)
    return out


def stage_fetch() -> dict:
    import pandas as pd

    budget = Budget.from_state()
    f = Fetcher(budget, throttle_s=PROTOCOL["budget"]["throttle_s"])
    cat = json.loads((RESULTS / "catalog.json").read_text(encoding="utf-8"))
    st = pd.read_csv(RESULTS / "stations.csv")
    # one row per station (first HHZ/HHN/HHE), representative coordinates
    st = st.drop_duplicates(subset=["station"]).reset_index(drop=True)

    attempts, done = [], 0
    for ev in cat["selected"]:
        ev_time = parse_time(ev["time"]) if isinstance(ev["time"], str) else ev["time"]
        picks = pick_stations(st, ev["lat"], ev["lon"], ev["depth_km"],
                              PROTOCOL["stations_per_event"],
                              PROTOCOL["station_distance_km"][0],
                              PROTOCOL["station_distance_km"][1],
                              PROTOCOL["target_distance_km"])
        if not picks:
            attempts.append({"event_id": ev["event_id"], "station": None, "reason": "no_station_in_range"})
            continue
        t0 = ev_time - timedelta(seconds=5)
        for p in picks:
            if budget.remaining_requests() <= 0:
                attempts.append({"event_id": ev["event_id"], "station": p["station"],
                                 "reason": "request_budget_exhausted"})
                continue
            # Window length is per station: a pair at 90 km needs a later coda
            # than a pair at 35 km.  Using the first pick's distance for the
            # whole event truncates the far traces.
            tp, ts = travel_times(p["hyp_km"], 0.0)
            w = coda_window_seconds(tp, ts)
            t1 = ev_time + timedelta(seconds=record_end_seconds(w["primary"][1], 5.0))
            name = f"wf_{ev['event_id']}_{p['station']}"
            params = {"format": "miniseed", "network": "NZ", "station": p["station"],
                      "location": "*", "channel": "HH?",
                      "starttime": t0.strftime("%Y-%m-%dT%H:%M:%S"),
                      "endtime": t1.strftime("%Y-%m-%dT%H:%M:%S")}
            rec = f.get(name, DATASELECT_URL + "?" + urllib.parse.urlencode(params), "mseed",
                        "coda window for one event-station pair",
                        extra={"event_id": ev["event_id"], "station": p["station"],
                               "hyp_km": p["hyp_km"], "epi_km": p["epi_km"]},
                        min_end=t1)
            attempts.append({"event_id": ev["event_id"], "station": p["station"],
                             "hyp_km": p["hyp_km"], "epi_km": p["epi_km"],
                             "name": name, "status": rec.get("status"),
                             "bytes": rec.get("bytes"), "sha256": rec.get("sha256")})
            done += 1
    budget.save()
    out = {"generated_at": _utcnow(), "n_attempts": len(attempts),
           "n_http_attempts": done, "budget": budget.as_dict(), "attempts": attempts}
    _write_json(RESULTS / "fetch.json", out)
    return out


def _pick_trace(stream, component: str):
    cands = [tr for tr in stream if tr.stats.channel.endswith(component)]
    if not cands:
        return None
    return max(cands, key=lambda tr: tr.stats.npts)


def stage_measure() -> dict:
    import obspy
    import pandas as pd

    cat = {e["event_id"]: e for e in json.loads(
        (RESULTS / "catalog.json").read_text(encoding="utf-8"))["selected"]}
    # One measurement per (event, station): keep the receipt whose window
    # reaches latest, so a superseded short download cannot win.
    chosen: dict[tuple, tuple] = {}
    for rec_path in sorted(RECEIPTS.glob("wf_*.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        key = (rec.get("event_id"), rec.get("station"))
        end = url_end_time(rec.get("url", "")) or datetime.min.replace(tzinfo=timezone.utc)
        prev = chosen.get(key)
        if prev is None or (rec.get("status") == 200 and end > prev[0]):
            chosen[key] = (end, rec)

    rows, failures = [], []
    for _, rec in sorted(chosen.values(), key=lambda x: (x[1].get("event_id") or "", x[1].get("station") or "")):
        ev = cat.get(rec.get("event_id"))
        base = {"event_id": rec.get("event_id"), "station": rec.get("station"),
                "hyp_km": rec.get("hyp_km"), "epi_km": rec.get("epi_km"),
                "mag": ev["mag"] if ev else None, "depth_km": ev["depth_km"] if ev else None,
                "time": ev["time"] if ev else None}
        if rec.get("status") != 200 or not rec.get("saved_as"):
            failures.append({**base, "stage": "http", "reason": f"status_{rec.get('status')}"})
            continue
        try:
            stream = obspy.read(str(OUT / rec["saved_as"]))
        except Exception as exc:  # noqa: BLE001
            failures.append({**base, "stage": "read", "reason": f"{type(exc).__name__}"})
            continue
        if len(stream) == 0:
            failures.append({**base, "stage": "read", "reason": "empty_stream"})
            continue
        origin = parse_time(ev["time"]) if isinstance(ev["time"], str) else ev["time"]
        origin_u = obspy.UTCDateTime(origin.isoformat())
        hyp = float(rec.get("hyp_km") or 0.0)
        tp, ts = travel_times(hyp, 0.0)
        wins = coda_window_seconds(tp, ts)
        noise_lo, noise_hi = tp - PROTOCOL["noise"]["window_before_p_s"], tp - PROTOCOL["noise"]["gap_before_p_s"]
        for comp in ("Z", "N", "E"):
            tr = _pick_trace(stream, comp)
            if tr is None:
                failures.append({**base, "component": comp, "stage": "select", "reason": "component_missing"})
                continue
            data = tr.data.astype(float)
            fs = float(tr.stats.sampling_rate)
            t_rel = tr.times() + (tr.stats.starttime - origin_u)
            npts_exp = int(round((tr.stats.endtime - tr.stats.starttime) * fs)) + 1
            health = trace_health(data, fs, npts_exp)
            health["npts_expected"] = npts_exp
            for band, (fmin, fmax) in BANDS.items():
                tb, amp = band_envelope(data, fs, fmin, fmax, PROTOCOL["coda"]["bin_s"])
                if len(amp) == 0:
                    failures.append({**base, "component": comp, "band": band,
                                     "stage": "envelope", "reason": "empty_envelope"})
                    continue
                tt = t_rel[0] + tb
                in_noise = (tt >= noise_lo) & (tt <= noise_hi) & (amp > 0)
                noise_amp = float(np.median(amp[in_noise])) if in_noise.any() else float("nan")
                f_c = band_centre(fmin, fmax)
                for wname, (a, b) in wins.items():
                    fit = fit_qc(tt, amp, f_c, a, b, PROTOCOL["coda"]["min_bins"])
                    in_win = (tt >= a) & (tt <= b) & (amp > 0)
                    coda_amp = float(np.median(amp[in_win])) if in_win.any() else 0.0
                    snr = snr_estimate(noise_amp, coda_amp) if noise_amp == noise_amp else float("nan")
                    verdict = evaluate_pair(fit, health, snr, PROTOCOL["qc"]["min_band_amp"])
                    row = {**base, "component": comp, "band": band, "window": wname,
                           "f_centre_hz": f_c, "t_start_s": fit.get("t_start"),
                           "t_end_s": fit.get("t_end"), "n_bins": fit.get("n_bins"),
                           "Qc": fit.get("Qc"), "Qc_se": fit.get("Qc_se"),
                           "n_exp": fit.get("n_exp"), "r2": fit.get("r2"),
                           "n_profile": fit.get("n_profile"),
                           "Qc_profile": fit.get("Qc_profile"),
                           "log_resid_sd": fit.get("log_resid_sd"),
                           "snr": snr if snr == snr else None,
                           "noise_amp": noise_amp, "coda_amp": coda_amp,
                           "gap_fraction": health.get("gap_fraction"),
                           "clip_run": health.get("clip_run"),
                           "accepted": verdict["accepted"],
                           "reasons": ";".join(verdict["reasons"])}
                    rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "pairs.csv", index=False)
    pd.DataFrame(failures).to_csv(RESULTS / "failures.csv", index=False)
    out = {"generated_at": _utcnow(), "n_measurement_rows": len(rows),
           "n_failures": len(failures)}
    _write_json(RESULTS / "measure.json", out)
    return out


def _robust_stats(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    med = float(np.median(v))
    q1, q3 = (float(x) for x in np.percentile(v, [25, 75]))
    mad = float(np.median(np.abs(v - med)))
    return {"n": int(v.size), "median": med, "iqr": q3 - q1,
            "rel_iqr": (q3 - q1) / med if med else None,
            "mad": mad, "rel_mad": 1.4826 * mad / med if med else None,
            "min": float(v.min()), "max": float(v.max())}


def stage_report() -> dict:
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr

    pairs = pd.read_csv(RESULTS / "pairs.csv")
    fails = pd.read_csv(RESULTS / "failures.csv") if (RESULTS / "failures.csv").exists() else pd.DataFrame()
    fetch = json.loads((RESULTS / "fetch.json").read_text(encoding="utf-8"))
    cat = json.loads((RESULTS / "catalog.json").read_text(encoding="utf-8"))
    synth = json.loads((RESULTS / "synthetic.json").read_text(encoding="utf-8")) \
        if (RESULTS / "synthetic.json").exists() else None

    band = PROTOCOL["primary_band"]
    prim = pairs[(pairs.component == "Z") & (pairs.band == band)
                 & (pairs.window == "primary")].copy()
    prim["rel_se"] = prim.Qc_se / prim.Qc
    healthy = ((prim.snr >= PROTOCOL["qc"]["snr_min"])
               & (prim.gap_fraction <= PROTOCOL["qc"]["max_gap_fraction"])
               & (prim.clip_run < PROTOCOL["qc"]["min_clip_run_samples"])
               & prim.Qc.between(*PROTOCOL["qc"]["qc_range"]))

    def arm_stats(mask, label: str, gate: str) -> dict:
        acc = prim[mask].copy()
        keys = set(zip(acc.event_id, acc.station))
        # matched-path station control: same event, two stations within 10 km
        deltas = []
        for _, g in acc.groupby("event_id"):
            g = g.reset_index(drop=True)
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    if abs(g.hyp_km[i] - g.hyp_km[j]) <= 10.0:
                        deltas.append(float(math.log(g.Qc[i] / g.Qc[j])))
        matched = {"n_pairs": len(deltas)}
        if deltas:
            d = np.asarray(deltas)
            matched.update({"median_log_ratio": float(np.median(d)),
                            "iqr_log_ratio": float(np.percentile(d, 75) - np.percentile(d, 25)),
                            "sd_log_ratio": float(np.std(d, ddof=1)) if d.size > 1 else None})

        per_station = (acc.groupby("station").agg(n=("Qc", "size"), median_Qc=("Qc", "median"))
                       .reset_index().sort_values("n", ascending=False))
        spread = {}
        multi = per_station[per_station.n >= 2]
        if len(multi) >= 2:
            v = multi.median_Qc.to_numpy()
            spread = {"n_stations": int(len(multi)),
                      "rel_iqr_across_stations": float(
                          (np.percentile(v, 75) - np.percentile(v, 25)) / np.median(v))}

        rel = acc.rel_se.dropna()
        return {
            "label": label, "gate": gate, "n_measurements": int(len(acc)),
            "n_events": int(acc.event_id.nunique()),
            "n_stations": int(acc.station.nunique()),
            "yield_of_http_ok": float(len(acc) / max(len(prim), 1)),
            "Qc": _robust_stats(acc.Qc),
            "median_rel_se": float(rel.median()) if len(rel) else None,
            "pooled_rel_se_n30": float(rel.median() / math.sqrt(30)) if len(rel) else None,
            "matched_path_station_control": matched,
            "station_spread": spread,
            "per_station": per_station.to_dict(orient="records"),
        }

    predeclared = healthy & (prim.r2 >= PROTOCOL["qc"]["r2_min"])
    precision_first = healthy & (prim.rel_se <= 0.25)

    reason_counts = {}
    for r in prim.reasons.fillna(""):
        for part in str(r).split(";"):
            if part:
                reason_counts[part] = reason_counts.get(part, 0) + 1

    # --- cross-window repeatability (a property of the measurement, not the gate)
    def _meas(df, gate: float = 0.25):
        d = df.copy()
        d["rel_se"] = d.Qc_se / d.Qc
        ok = (d.Qc.notna() & (d.snr >= PROTOCOL["qc"]["snr_min"])
              & (d.rel_se <= gate) & d.Qc.between(*PROTOCOL["qc"]["qc_range"]))
        return d[ok]

    # Each half-window is only ~1 x S-P long, so the split test is reported at
    # two declared precision gates rather than one tuned cut.
    repeat = {"note": "half-windows are short; two gates are reported so the "
                      "choice of cut is visible", "by_gate": {}}
    for gate in (0.4, 0.6):
        e = _meas(pairs[(pairs.component == "Z") & (pairs.band == band) & (pairs.window == "early")], gate)
        l = _meas(pairs[(pairs.component == "Z") & (pairs.band == band) & (pairs.window == "late")], gate)
        m = e.merge(l, on=["event_id", "station"], suffixes=("_early", "_late"))
        blk = {"n_pairs": int(len(m)), "rel_se_gate": gate}
        if len(m) >= 3:
            qe, ql = m.Qc_early.to_numpy(), m.Qc_late.to_numpy()
            rel = np.abs(qe - ql) / ((qe + ql) / 2)
            dlog = np.log(qe / ql)
            blk.update({
                "pearson": float(pearsonr(qe, ql)[0]),
                "spearman": float(spearmanr(qe, ql)[0]),
                "median_rel_diff": float(np.median(rel)),
                "iqr_rel_diff": float(np.percentile(rel, 75) - np.percentile(rel, 25)),
                "sd_log_ratio": float(np.std(dlog, ddof=1)),
                "median_Qc_early": float(np.median(qe)),
                "median_Qc_late": float(np.median(ql)),
            })
        repeat["by_gate"][str(gate)] = blk

    # component repeatability on the same gate
    comp_rep = {}
    for c in ("N", "E"):
        z = _meas(pairs[(pairs.component == "Z") & (pairs.band == band) & (pairs.window == "primary")])
        o = _meas(pairs[(pairs.component == c) & (pairs.band == band) & (pairs.window == "primary")])
        mm = z.merge(o, on=["event_id", "station"], suffixes=("_z", "_o"))
        key = f"Z_vs_{c}"
        if len(mm) >= 3:
            comp_rep[key] = {"n": int(len(mm)),
                             "spearman": float(spearmanr(mm.Qc_z, mm.Qc_o)[0]),
                             "median_rel_diff": float(np.median(
                                 np.abs(mm.Qc_z - mm.Qc_o) / ((mm.Qc_z + mm.Qc_o) / 2)))}
        else:
            comp_rep[key] = {"n": int(len(mm))}

    attempts = max(int(fetch["n_attempts"]), 1)
    gate_sens = {
        "r2_threshold_yield": {str(t): float((healthy & (prim.r2 >= t)).mean())
                               for t in (0.4, 0.5, 0.6, 0.7, 0.8)},
        "rel_se_threshold_yield": {str(t): float((healthy & (prim.rel_se <= t)).mean())
                                   for t in (0.15, 0.20, 0.25, 0.30)},
        "by_band_qc": {b: {"n": int(((pairs.component == "Z") & (pairs.band == b)
                                     & (pairs.window == "primary")).sum()),
                           "median_r2": float(pairs[(pairs.component == "Z") & (pairs.band == b)
                                                   & (pairs.window == "primary")].r2.median()),
                           "median_Qc": float(pairs[(pairs.component == "Z") & (pairs.band == b)
                                                   & (pairs.window == "primary")].Qc.median())}
                       for b in BANDS},
        "note": ("r2>=0.80 was declared before any waveform was read; the "
                 "rel_se thresholds are reported post hoc because real coda "
                 "fluctuations cap r2 well below 0.8 even when the decay is clean."),
    }

    payload = {
        "generated_at": _utcnow(),
        "scope": PROTOCOL["purpose"],
        "blinding": PROTOCOL["blinding"],
        "budget": fetch.get("budget"),
        "catalogue_snapshot": cat.get("catalogue_snapshot"),
        "yield": {
            "attempted_pairs": int(fetch["n_attempts"]),
            "http_ok_pairs": int(len(prim)),
            "events_selected": int(cat["n_selected"]),
            "events_with_accepted": int(prim[predeclared].event_id.nunique()),
            "primary_accepted": int(predeclared.sum()),
            "yield_predeclared": float(predeclared.sum() / attempts),
            "yield_of_http_ok": float(predeclared.mean()) if len(prim) else None,
            "by_band": {b: float((pairs[(pairs.component == "Z") & (pairs.band == b)
                                        & (pairs.window == "primary")].accepted == True).mean())  # noqa: E712
                        for b in BANDS},
            "by_component": {c: float((pairs[(pairs.component == c) & (pairs.band == band)
                                             & (pairs.window == "primary")].accepted == True).mean())  # noqa: E712
                             for c in ("Z", "N", "E")},
            "failure_reasons": reason_counts,
            "non_http_failures": int(len(fails)),
            "gate_sensitivity": gate_sens,
        },
        "arms": {
            "predeclared": arm_stats(predeclared, "predeclared", "r2>=0.80, snr>=3, healthy"),
            "precision_first_posthoc": arm_stats(precision_first, "precision_first_posthoc",
                                                 "Qc_se/Qc<=0.25, snr>=3, healthy (post hoc)"),
        },
        "repeatability": {"cross_window": repeat, "components": comp_rep},
        "synthetic_validation": synth,
        "caveats": [
            "No outcome, label or forecast quantity is computed here; this is a measurement-feasibility pilot.",
            "Qc is fitted on raw counts against a nominal band-centre frequency, not a deconvolved ground-motion spectrum.",
            "Out-of-band (M>=4.5) events are never queried, so coda contamination from larger local events is unscreened in this pilot.",
            "Fetched magnitudes are a snapshot at fetch time; historical bulletin latency is not proven.",
            "One 6-week slice cannot separate seasonal/site effects from path heterogeneity, and n=22 events is far too few for station clustering.",
            "The geometric exponent is not identifiable on a 1.5x coda window (the profile grid saturates at 0 or 1.5); n=1 is imposed, and a true n!=1 biases Qc (synthetic check: ~+26% for n=0.4).",
        ],
    }
    _write_json(RESULTS / "results.json", payload)
    return payload


def stage_synth() -> dict:
    """Estimator validation against known truth and against noise only."""
    grid = []
    for qc_true in (40.0, 60.0, 80.0, 120.0, 200.0, 400.0):
        for noise in (0.0, 0.05, 0.10, 0.20):
            got = []
            for seed in range(10):
                t, amp = synthetic_coda(qc_true, 8.94, 1.0, 40.0, 100.0, 8.0,
                                        noise_rel=noise, seed=seed)
                res = fit_qc(t, amp, 8.94, 12.0, 26.0, PROTOCOL["coda"]["min_bins"])
                if res.get("ok"):
                    got.append(res["Qc"])
            grid.append({"qc_true": qc_true, "noise_rel": noise, "n": len(got),
                         "median_recovered": float(np.median(got)) if got else None,
                         "rel_bias": float((np.median(got) - qc_true) / qc_true) if got else None,
                         "rel_sd": float(np.std(got, ddof=1) / np.median(got)) if len(got) > 1 else None})

    n_trials, n_accept = 200, 0
    for seed in range(n_trials):
        x = np.random.default_rng(seed).normal(size=4000)
        tb, amp = band_envelope(x, 100.0, *BANDS[PROTOCOL["primary_band"]])
        fit = fit_qc(tb, amp, band_centre(*BANDS[PROTOCOL["primary_band"]]), 12.0, 26.0,
                     PROTOCOL["coda"]["min_bins"])
        noise_amp = float(np.median(amp[tb < 10])) if np.any(tb < 10) else float("nan")
        coda_amp = float(np.median(amp[(tb >= 12) & (tb <= 26)]))
        health = {"gap_fraction": 0.0, "clip_run": 0, "max_abs": 1.0}
        if evaluate_pair(fit, health, snr_estimate(noise_amp, coda_amp),
                         PROTOCOL["qc"]["min_band_amp"])["accepted"]:
            n_accept += 1

    out = {"generated_at": _utcnow(), "grid": grid,
           "noise_only": {"trials": n_trials, "accepted": n_accept,
                          "false_positive_rate": n_accept / n_trials},
           "note": "Synthetic recovery is a plumbing/precision check, not evidence for a physical precursor."}
    _write_json(RESULTS / "synthetic.json", out)
    return out


def stage_protocol() -> dict:
    """Freeze the declared sample/QC design with code provenance."""
    cord = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    test = ROOT / "tests" / "test_hikurangi7_coda_pilot.py"
    treh = hashlib.sha256(test.read_bytes()).hexdigest() if test.exists() else None
    budget = json.loads((OUT / "budget.json").read_text(encoding="utf-8")) \
        if (OUT / "budget.json").exists() else None
    out = {
        "generated_at": _utcnow(),
        "declared": PROTOCOL,
        "provenance": {
            "script": "scripts/research/hikurangi7_coda_pilot.py",
            "script_sha256": cord,
            "tests": "tests/test_hikurangi7_coda_pilot.py",
            "tests_sha256": treh,
            "checkout_head": _git_head(),
            "budget_spent": budget,
        },
        "declaration_order": [
            "sample bounds, distance matching, bands, QC ladder and budget were written into PROTOCOL before any waveform request",
            "the estimator exponent was fixed at n=1 only after the free-exponent fit was shown to flip sign on real coda; the change is recorded in docs/hikurangi7-coda-pilot-v1.md",
            "no outcome, label or forecast artifact was opened at any stage",
        ],
    }
    _write_json(RESULTS / "protocol.json", out)
    return out


def _git_head() -> str | None:
    try:
        import subprocess
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def stage_manifest() -> dict:
    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        files.append({"path": str(p.relative_to(OUT)).replace("\\", "/"),
                      "bytes": p.stat().st_size,
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    budget = json.loads((OUT / "budget.json").read_text(encoding="utf-8")) \
        if (OUT / "budget.json").exists() else None
    for extra in (ROOT / "scripts" / "research" / "hikurangi7_coda_pilot.py",
                  ROOT / "tests" / "test_hikurangi7_coda_pilot.py",
                  ROOT / "docs" / "hikurangi7-coda-pilot-v1.md"):
        if extra.exists():
            files.append({"path": str(extra.relative_to(ROOT)).replace("\\", "/"),
                          "bytes": extra.stat().st_size,
                          "sha256": hashlib.sha256(extra.read_bytes()).hexdigest()})
    out = {"generated_at": _utcnow(), "budget": budget, "n_files": len(files), "files": files}
    _write_json(OUT / "manifest.json", out)
    return out


def main(argv: list[str]) -> int:
    stage = argv[1] if len(argv) > 1 else "all"
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if stage in ("protocol", "all"):
        pr = stage_protocol()
        print(f"protocol: declared, script_sha256={pr['provenance']['script_sha256'][:16]}")
    if stage in ("synth", "all"):
        print(json.dumps(stage_synth(), indent=2)[:2000])
    if stage in ("catalog", "all"):
        out = stage_catalog()
        print(f"catalog: {out['n_catalog_events']} events -> {out['n_selected']} selected; "
              f"stations rows={out['n_channel_rows']}; budget={out['budget']}")
    if stage in ("fetch", "all"):
        out = stage_fetch()
        print(f"fetch: {out['n_attempts']} attempts; budget={out['budget']}")
    if stage in ("measure", "all"):
        print(f"measure: {stage_measure()}")
    if stage in ("report", "all"):
        rep = stage_report()
        print(json.dumps({k: rep[k] for k in ("yield", "arms")}, indent=2)[:4000])
    if stage in ("manifest", "all"):
        print(f"manifest: {stage_manifest()['n_files']} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
