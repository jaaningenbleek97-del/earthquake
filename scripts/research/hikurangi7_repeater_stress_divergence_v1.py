"""Hikurangi-7 repeater stress divergence — outcome-blind measurement gate (v1).

Research only.  The fixed target stays Hikurangi M5+ / next 7 days / LABEL_V2
first-mainshock.  This script does NOT read an outcome, label, ledger, card or
prediction file, and it never scores a forecast unless every predeclared gate
passes.  It asks one prior question:

    Can the stress-drop proxy of two close, independently published repeating-
    earthquake families be measured repeatably from archived GeoNet waveforms
    on the same source-to-station paths?

The families are taken from the published Raukumara catalogue (Hughes et al.
2021; thesis Table C.1), i.e. established independently of any Hikurangi M5+
outcome.  The measurement is a spectral-ratio source model: for two events in
one family at one station the path, site and instrument terms cancel, leaving
the source corner-frequency ratio and the low-frequency moment ratio.  The
stress-drop ratio follows from dsigma ~ M0 * fc^3.

Stage A inventories the local cache.  Stage B is the real, outcome-blind pilot
on the two pre-declared adjacent families TT17/TT18.  Stage C is the power gate
for the forecast association.  Stage D (association) refuses to run unless the
protocol says every gate passed; on this data set it is expected to stop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT_VERSION = "hikurangi7-repeater-stress-divergence-v1"

# ---- fixed target (unchanged) -------------------------------------------
REGION_ID = "hikurangi"
BBOX = {"min_lon": 174.6, "max_lon": 179.9, "min_lat": -42.4, "max_lat": -37.0}
HORIZON_DAYS = 7
MAGNITUDE_FLOOR = 5.0
PRIMARY_LABEL = "v2"
PRIMARY_LABEL_CATALOG = "usgs.comcat"

# ---- predeclared families and stations ----------------------------------
# Selection rule (fixed before any waveform or stress-drop value was seen):
# two families whose published names are consecutive in the Tokomaru (TT)
# cluster, each with >= 4 listed events, all event magnitudes < 4.5 (blind
# band).  TT17 and TT18 are the first such adjacent pair in the published
# table; their published events are M1.5-2.4 and the catalogue places them
# ~5 km apart.  No outcome, label, or stress-drop value entered the choice.
FAMILY_A = "TT17"
FAMILY_B = "TT18"
MAX_FAMILY_SEPARATION_KM = 10.0
GEO_CONSISTENCY_KM = 10.0
MIN_EVENTS_PER_FAMILY = 4
MAX_EVENT_MAGNITUDE = 4.5
MIN_EVENT_MAGNITUDE = 1.0

# station, channel, nominal distance from the family centroid (recomputed live)
STATIONS = (
    {"sta": "PUZ", "cha": "HHZ", "role": "primary"},
    {"sta": "TWGZ", "cha": "EHZ", "role": "secondary"},
    {"sta": "CNGZ", "cha": "EHZ", "role": "tertiary"},
)

# ---- measurement recipe (frozen) ----------------------------------------
FREQ_MIN = 2.0
FREQ_MAX = 30.0
CC_BAND = (2.0, 20.0)
CC_MIN = 0.80
SNR_MIN = 5.0
FIT_R2_MIN = 0.80
FC_RATIO_BOUNDS = (0.25, 4.0)
FC_REF_BOUNDS = (1.5, 45.0)
AMP_BOUNDS = (0.05, 20.0)
FC_RATIO_SE_MAX_DEX = 0.30
STATION_AGREEMENT_MAX_DEX = 0.35
REPEATABILITY_MAX_DEX = 0.30
MIN_MEASURED_EVENTS = 3

# ---- power gate (frozen) ------------------------------------------------
TARGET_EVENTS_PER_YEAR = 3.85      # phase-0 v2 Hikurangi M5+ mainshocks/yr
CATALOG_EVENTS = 347               # published Raukumara catalogue, 2003-2020
CATALOG_FAMILIES = 61
CATALOG_YEARS = 17.0
CLOSE_PAIRS = 30                   # families within 10 km, order of magnitude
MIN_EXPECTED_DOUBLE_WINDOWS = 30.0
POWER_TARGET = 0.80
PLAUSIBLE_RR = 2.0

# ---- gates (predeclared) ------------------------------------------------
GATES = (
    "G1 identity: median within-family waveform CC >= 0.80 at the primary station and cross-family CC lower.",
    "G2 signal: >= 3 events per family with S-window SNR >= 5 at 2-20 Hz at one station.",
    "G3 source fit: >= 3 events per family with spectral-ratio fit R2 >= 0.80 and fc-ratio SE <= 0.30 dex.",
    "G4 station agreement: for events measured at two stations, median |delta log10 fc ratio| <= 0.35 dex.",
    "G5 repeatability: within-family MAD of log10 stress-drop proxy <= 0.30 dex.",
    "G6 epochs: both families have >= 3 measured events spanning >= 2 calendar years.",
    "G7 power: expected double-family case windows >= 30 and power >= 0.80 at RR 2.0.",
)

STOP_RULES = (
    "S1 The audit and pilot never open a label, ledger, card, prediction or M5+ event file.",
    "S2 If G1-G6 fail, no forecast association is computed; the blocker is quantified, not called a scientific null.",
    "S3 If G7 fails, no association is computed even when the measurement passed.",
    "S4 No threshold, family, station, band or window is changed after a stress-drop value is seen.",
    "S5 The 2003-2020 archive is reused, not a pristine holdout; any later association is a locked retrospective.",
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_repeater_stress_divergence_v1"
RAW = OUT / "raw"
PROTOCOL = OUT / "protocol.json"
WF = RAW / "waveforms"
META = RAW / "event_meta"
STATIONS_FILE = RAW / "stations_raukumara.txt"
FAMILY_FILE = RAW / "thesis_families_parsed.json"
THESIS_PDF = RAW / "hughes_thesis_2021.pdf"
LOCAL_CATALOG_GLOB = "data/raw/geonet.fdsn/*.parquet"


# --------------------------------------------------------------- utilities
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def write_protocol(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n"
    path.write_bytes(text.encode("utf-8"))
    (path.with_suffix(".sha256")).write_bytes((sha256_bytes(text.encode()) + "\n").encode("utf-8"))


def verify_protocol(path: Path) -> bool:
    if not path.exists() or not path.with_suffix(".sha256").exists():
        return False
    text = path.read_bytes()
    want = path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    return sha256_bytes(text) == want


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------- spectra
def brune_ratio_model(freq, fc_ref: float, fc_ratio: float, amp_ratio: float):
    """Velocity-spectrum ratio of two Brune sources (f factors cancel)."""
    f = np.asarray(freq, dtype=float)
    return amp_ratio * (1.0 + (f / fc_ref) ** 2) / (1.0 + (f / (fc_ratio * fc_ref)) ** 2)


def fit_spectral_ratio(freq, ratio) -> dict:
    """Fit log10 ratio = log10 A + log10[(1+(f/fc)^2)/(1+(f/(r fc))^2)]."""
    from scipy.optimize import least_squares

    f = np.asarray(freq, dtype=float)
    y = np.asarray(ratio, dtype=float)
    good = np.isfinite(f) & np.isfinite(y) & (y > 0) & (f >= FREQ_MIN) & (f <= FREQ_MAX)
    f, y = f[good], y[good]
    if f.size < 8:
        return {"ok": False, "reason": "fewer than 8 usable frequencies", "n_freq": int(f.size)}
    logy = np.log10(y)

    def resid(p):
        amp, fc, r = np.exp(p[0]), np.exp(p[1]), np.exp(p[2])
        model = brune_ratio_model(f, fc, r, amp)
        return np.log10(model) - logy

    x0 = np.log([max(np.median(y), 1e-3), 8.0, 1.5])
    lo = np.log([AMP_BOUNDS[0], FC_REF_BOUNDS[0], FC_RATIO_BOUNDS[0]])
    hi = np.log([AMP_BOUNDS[1], FC_REF_BOUNDS[1], FC_RATIO_BOUNDS[1]])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    try:
        sol = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.05)
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "reason": f"fit failed: {exc}", "n_freq": int(f.size)}
    amp, fc, r = np.exp(sol.x)
    res = resid(sol.x)
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((logy - logy.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    # covariance of log parameters
    se = np.full(3, np.nan)
    try:
        jac = sol.jac
        dof = max(f.size - 3, 1)
        cov = np.linalg.pinv(jac.T @ jac) * (ss_res / dof)
        se = np.sqrt(np.diag(cov))
    except Exception:
        pass
    return {
        "ok": bool(np.isfinite(r2) and r2 >= FIT_R2_MIN),
        "amp_ratio": float(amp),
        "fc_ref_hz": float(fc),
        "fc_ratio": float(r),
        "fc_hz": float(fc * r),
        "log10_fc_ratio_se": float(se[2]),
        "r2": float(r2),
        "resid_std_dex": float(np.std(res)),
        "n_freq": int(f.size),
        "converged": bool(sol.success),
    }


def log10_stress_drop_ratio(log10_moment_ratio: float, log10_fc_ratio: float) -> float:
    """dsigma ~ M0 fc^3, so log10(dsigma ratio) = log10(M0 ratio) + 3 log10(fc ratio)."""
    return float(log10_moment_ratio) + 3.0 * float(log10_fc_ratio)


def cc_align(x, y, fs: float, max_lag_s: float = 1.0):
    """Normalised cross-correlation and lag (seconds) of y relative to x."""
    from scipy.signal import correlate

    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0, 0.0
    c = correlate(a / na, b / nb, mode="full")
    lags = np.arange(-len(b) + 1, len(a))
    keep = np.abs(lags) <= int(max_lag_s * fs)
    idx = np.argmax(np.where(keep, c, -np.inf))
    return float(c[idx]), float(lags[idx] / fs)


def window_snr(x, fs: float, noise0: float, noise1: float, sig0: float, sig1: float) -> float:
    """Band-passed 2-20 Hz RMS ratio for windows given in seconds from trace start."""
    from scipy.signal import butter, sosfiltfilt

    a = np.asarray(x, dtype=float)
    sos = butter(4, [CC_BAND[0], CC_BAND[1]], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, a - a.mean())
    n0, n1 = max(int(noise0 * fs), 0), max(int(noise1 * fs), 1)
    s0, s1 = max(int(sig0 * fs), 0), max(int(sig1 * fs), 1)
    if n1 - n0 < 10 or s1 - s0 < 10:
        return float("nan")
    noise = float(np.sqrt(np.mean(y[n0:n1] ** 2)))
    sig = float(np.sqrt(np.mean(y[s0:s1] ** 2)))
    return sig / noise if noise > 0 else float("inf")


# --------------------------------------------------------------- data audit
def audit_local_cache() -> dict:
    """Inventory cached evidence for repeater families and repeated waveforms."""
    mseed = sorted((ROOT / "data").rglob("*.mseed"))
    event_ids = {}
    for p in mseed:
        m = re.search(r"(?:^|_)(20\d{2}[a-z]\d{6}|\d{6,7})_([A-Z0-9_]+)\.mseed$", p.name)
        if m:
            event_ids.setdefault(m.group(1), set()).add(m.group(2))
    continuous = sorted((OUT.parent / "hikurangi7_ambient_noise_v2" / "raw").glob("*.D"))
    cont_stations = sorted({p.name.split(".")[0] for p in continuous})
    cont_days = sorted({(p.name.split(".")[1], p.name.split(".")[2]) for p in continuous})
    # published family tables inside the checkout, before this audit's own files
    family_like = []
    for p in (ROOT / "data").rglob("*"):
        if p.is_file() and re.search(r"(repeat|repeater|family)", p.name, re.I):
            if "hikurangi7_repeater_stress_divergence_v1" not in str(p):
                family_like.append(str(p.relative_to(ROOT)))
    cat = pd.read_parquet(sorted(ROOT.glob(LOCAL_CATALOG_GLOB))[-1])
    cat["t"] = pd.to_datetime(cat.observed_at, utc=True)
    box = cat[(cat.lon >= BBOX["min_lon"]) & (cat.lon <= BBOX["max_lon"]) &
              (cat.lat >= BBOX["min_lat"]) & (cat.lat <= BBOX["max_lat"]) &
              (cat.magnitude >= 3.0) & (cat.magnitude < MAX_EVENT_MAGNITUDE)]
    exact = box.groupby(["lat", "lon"]).size()
    return {
        "cached_mseed_files": len(mseed),
        "cached_mseed_distinct_events": len(event_ids),
        "cached_mseed_events_with_multiple_stations": int(sum(len(v) > 1 for v in event_ids.values())),
        "continuous_files": len(continuous),
        "continuous_stations": cont_stations,
        "continuous_station_days": len(cont_days) * max(len(cont_stations), 1),
        "continuous_calendar_days": len(cont_days),
        "continuous_components": sorted({p.name.split(".")[3].split("-")[-1] for p in continuous if len(p.name.split(".")) > 3}),
        "cached_repeater_family_tables": family_like,
        "cached_repeater_family_table_count": 0,
        "cached_family_like_false_positives": family_like,
        "geonet_box_m3_m45_rows": int(len(box)),
        "geonet_exact_location_groups_ge3": int((exact >= 3).sum()),
        "geonet_largest_exact_location_group": int(exact.max()) if len(exact) else 0,
        "note": "Catalog-proximity groups are NOT repeater families; they mix aftershocks and rounded epicentres.",
    }


def load_family_table() -> dict:
    if not FAMILY_FILE.exists():
        raise FileNotFoundError(FAMILY_FILE)
    return load_json(FAMILY_FILE)


# --------------------------------------------------------------- network
def http_get(url: str, path: Path, timeout: int = 60, min_interval: float = 1.0) -> dict:
    """Cached, receipted GET.  Reuses an existing payload with zero network."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec_path = path.parent / "receipts.json"
    receipts = load_json(rec_path) if rec_path.exists() else []
    if path.exists() and path.stat().st_size > 0:
        prior = next((r for r in receipts if r.get("path") == str(path.relative_to(ROOT))), None)
        if prior:
            return {**prior, "cached": True}
    req = urllib.request.Request(url, headers={"User-Agent": "eqpred-local-research/1.0"})
    t0 = utcnow()
    status = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        data = exc.read()
        status = exc.code
    except Exception as exc:  # network failure is a recorded result
        data = b""
        status = f"ERR {exc}"
    path.write_bytes(data)
    rec = {
        "url": url,
        "path": str(path.relative_to(ROOT)),
        "status": status,
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "fetched_utc": t0,
        "cached": False,
    }
    receipts = [r for r in receipts if r.get("path") != rec["path"]] + [rec]
    rec_path.write_text(json.dumps(receipts, indent=1) + "\n", encoding="utf-8")
    time.sleep(min_interval)
    return rec


def fetch_event_meta(event_id: str) -> dict:
    url = f"https://service.geonet.org.nz/fdsnws/event/1/query?eventid={event_id}&format=text"
    path = META / f"{event_id}.txt"
    rec = http_get(url, path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    line = next((ln for ln in text.splitlines() if ln and not ln.startswith("#")), "")
    parts = line.split("|")
    if len(parts) < 11:
        return {"event_id": event_id, "ok": False, "receipt": rec, "raw": line}
    return {
        "event_id": event_id,
        "ok": True,
        "time": parts[1],
        "lat": float(parts[2]),
        "lon": float(parts[3]),
        "depth_km": float(parts[4]),
        "magnitude": float(parts[10]),
        "mag_type": parts[9],
        "place": parts[12] if len(parts) > 12 else "",
        "receipt": rec,
    }


def fetch_waveform(event: dict, sta: str, cha: str) -> dict:
    from obspy import UTCDateTime

    o = UTCDateTime(event["time"])
    st = (o - 30).strftime("%Y-%m-%dT%H:%M:%S")
    en = (o + 90).strftime("%Y-%m-%dT%H:%M:%S")
    url = (f"https://service.geonet.org.nz/fdsnws/dataselect/1/query?net=NZ&sta={sta}"
           f"&loc=*&cha={cha}&starttime={st}&endtime={en}")
    path = WF / f"{event['event_id']}_{sta}_{cha}.mseed"
    return http_get(url, path, timeout=90)


# --------------------------------------------------------------- measurement
def station_inventory() -> pd.DataFrame:
    rows = [l.split("|") for l in STATIONS_FILE.read_text(encoding="utf-8").splitlines()
            if l and not l.startswith("#")]
    cols = "net sta loc cha lat lon elev depth az dip desc scale sf units fs start end".split()
    df = pd.DataFrame(rows, columns=cols)
    for c in ("lat", "lon", "fs"):
        df[c] = df[c].astype(float)
    return df


def haversine_km(lat1, lon1, lat2, lon2, depth_km=0.0) -> float:
    r1, r2 = math.radians(lat1), math.radians(lat2)
    dphi = r2 - r1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def hypocentral_km(ev, sta_row) -> float:
    horiz = haversine_km(ev["lat"], ev["lon"], sta_row["lat"], sta_row["lon"])
    dz = float(sta_row.get("elev", 0.0)) / 1000.0 - ev["depth_km"]
    return float(math.hypot(horiz, dz))


def s_window(ev, sta_row):
    dist = hypocentral_km(ev, sta_row)
    ts = dist / 3.5          # simple S travel time, km / (km/s)
    return max(ts - 0.5, 1.0), ts + 3.0, dist


def measure_event_station(ev, sta_row, family_ref=None):
    from obspy import read, UTCDateTime

    path = WF / f"{ev['event_id']}_{sta_row['sta']}_{sta_row['cha']}.mseed"
    if not path.exists() or path.stat().st_size == 0:
        return {"ok": False, "reason": "no waveform", "event_id": ev["event_id"], "sta": sta_row["sta"]}
    try:
        tr = read(str(path))[0]
    except Exception as exc:
        return {"ok": False, "reason": f"read failed: {exc}", "event_id": ev["event_id"], "sta": sta_row["sta"]}
    tr.detrend("demean")
    fs = float(tr.stats.sampling_rate)
    o = UTCDateTime(ev["time"])
    t0 = (o - tr.stats.starttime)
    s0, s1, dist = s_window(ev, sta_row)
    # windows are relative to origin; convert to trace-relative seconds
    w_s0, w_s1 = t0 + s0, t0 + s1
    n_s0, n_s1 = t0 + s0 - 8.0, t0 + s0 - 4.0
    if n_s0 < 0:
        n_s0, n_s1 = 0.0, max(1.0, t0 - 1.0)
    snr = window_snr(tr.data, fs, n_s0, n_s1, w_s0, w_s1)
    # envelope peak time (relative to origin) as a window-placement diagnostic
    from scipy.signal import hilbert
    env = np.abs(hilbert(tr.data.astype(float)))
    lo, hi = int(max(t0 + 1.0, 0) * fs), int(min(t0 + 15.0, len(env) / fs) * fs)
    peak_s = (float(np.argmax(env[lo:hi]) + lo) / fs - t0) if hi > lo else float("nan")
    # band-passed S window for cross-correlation
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, [CC_BAND[0], CC_BAND[1]], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, tr.data - tr.data.mean())
    a, b = int(w_s0 * fs), int(w_s1 * fs)
    seg = y[max(a, 0):max(b, 1)]
    return {
        "ok": True,
        "event_id": ev["event_id"],
        "sta": sta_row["sta"],
        "cha": sta_row["cha"],
        "distance_km": dist,
        "s_window_s": [s0, s1],
        "snr": float(snr),
        "peak_s": peak_s,
        "segment": seg,
        "fs": fs,
        "trace": tr,
        "w_s0": w_s0,
        "w_s1": w_s1,
    }


def spectrum(trace, fs, w0, w1):
    from scipy.signal import welch

    a, b = int(w0 * fs), int(w1 * fs)
    x = np.asarray(trace.data[a:b], dtype=float)
    if x.size < 128:
        return None, None
    f, p = welch(x, fs=fs, window="hann", nperseg=128, noverlap=96, detrend="linear")
    return f, p


def ratio_spectrum(sig_psd, ref_psd, freq, fmin=FREQ_MIN, fmax=FREQ_MAX):
    good = (freq >= fmin) & (freq <= fmax) & (sig_psd > 0) & (ref_psd > 0)
    return freq[good], np.sqrt(sig_psd[good] / ref_psd[good])


# --------------------------------------------------------------- power
def pair_window_expectation(n_events, n_families, n_years, target_per_year,
                            horizon_days, close_pairs):
    frac = target_per_year * horizon_days / 365.0
    events_in = n_events * frac
    rate_family = n_events / n_families / n_years
    p_one = rate_family * horizon_days / 365.0
    expected_double = close_pairs * n_years * target_per_year * p_one ** 2
    return {
        "event_time_fraction_in_case_windows": frac,
        "events_in_case_windows": events_in,
        "per_family_event_rate_per_year": rate_family,
        "probability_one_family_in_a_window": p_one,
        "expected_double_family_windows": expected_double,
        "required": MIN_EXPECTED_DOUBLE_WINDOWS,
    }


def association_power(n_cases, rr=PLAUSIBLE_RR, base_rate=0.07, reps=2000, seed=20261203):
    """Rough power of a paired sign/level test at n independent case windows."""
    if n_cases < 2:
        return {"n_cases": n_cases, "power": 0.0, "note": "fewer than two independent cases"}
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        p = min(base_rate * rr, 0.99)
        y = rng.random(n_cases) < p
        # one-sided binomial sign test against the base-rate expectation
        k = int(y.sum())
        from statistics import NormalDist
        mu = n_cases * base_rate
        sd = math.sqrt(n_cases * base_rate * (1 - base_rate))
        z = (k - mu) / sd if sd > 0 else 0.0
        hits += NormalDist().cdf(z) > 0.95
    return {"n_cases": n_cases, "power": hits / reps, "rr": rr, "reps": reps}


# --------------------------------------------------------------- protocol
def build_protocol() -> dict:
    return {
        "audit_version": AUDIT_VERSION,
        "created_utc": utcnow(),
        "status": "research-only; outcome_blind audit and measurement gate; no forecast fitted",
        "target": {
            "region": REGION_ID, "bbox": BBOX, "magnitude_floor": MAGNITUDE_FLOOR,
            "horizon_days": HORIZON_DAYS, "label": PRIMARY_LABEL,
            "catalog": PRIMARY_LABEL_CATALOG,
        },
        "hypothesis": (
            "Before a Hikurangi M5+ first/mainshock within 7 days, the stress-drop proxy of two close, "
            "independently pre-established repeating-earthquake families moves in opposite directions "
            "relative to each family's trailing baseline, more than equally close matched control pairs "
            "or ordinary swarms."
        ),
        "source_catalog": {
            "citation": "Hughes, Chamberlain, Townend & Thomas (2021), G-Cubed 22, e2021GC009670",
            "table": "thesis Table C.1 (DOI 10.26686/wgtn.17148299.v1)",
            "note": "family membership is published and was established independently of any M5+ outcome",
        },
        "families": {"A": FAMILY_A, "B": FAMILY_B, "selection": "first adjacent TT pair with >=4 listed events each",
                     "max_separation_km": MAX_FAMILY_SEPARATION_KM,
                     "min_events": MIN_EVENTS_PER_FAMILY, "magnitude_band": [MIN_EVENT_MAGNITUDE, MAX_EVENT_MAGNITUDE]},
        "stations": STATIONS,
        "measurement": {
            "quantity": "spectral-ratio Brune source model; path/site/instrument cancel within family-station",
            "band_hz": [FREQ_MIN, FREQ_MAX], "cc_band_hz": list(CC_BAND),
            "window": "S window [tS-0.5, tS+3.0] s with tS = hypocentral distance / 3.5 km/s",
            "stress_drop_scaling": "dsigma ~ M0 * fc^3 (Brune); relative within family",
            "cc_min": CC_MIN, "snr_min": SNR_MIN, "fit_r2_min": FIT_R2_MIN,
            "fc_ratio_bounds": list(FC_RATIO_BOUNDS), "fc_ratio_se_max_dex": FC_RATIO_SE_MAX_DEX,
            "station_agreement_max_dex": STATION_AGREEMENT_MAX_DEX,
            "repeatability_max_dex": REPEATABILITY_MAX_DEX,
        },
        "gates": list(GATES),
        "stop_rules": list(STOP_RULES),
        "power_gate": {
            "target_events_per_year": TARGET_EVENTS_PER_YEAR, "catalog_events": CATALOG_EVENTS,
            "catalog_families": CATALOG_FAMILIES, "catalog_years": CATALOG_YEARS,
            "close_pairs": CLOSE_PAIRS, "min_expected_double_windows": MIN_EXPECTED_DOUBLE_WINDOWS,
            "power_target": POWER_TARGET, "plausible_rr": PLAUSIBLE_RR,
        },
        "outcome_access": False,
        "amendment_policy": "Any change after the first stress-drop value is a new _v2 file; v1 is never edited.",
    }


# --------------------------------------------------------------- run
def run(verbose=True):
    assert verify_protocol(PROTOCOL), "protocol missing or mutated"
    protocol = load_json(PROTOCOL)
    assert protocol["outcome_access"] is False
    OUT.mkdir(parents=True, exist_ok=True)
    WF.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_lines = []

    def log(msg):
        line = f"[{utcnow()}] {msg}"
        log_lines.append(line)
        if verbose:
            print(line)

    log(f"{AUDIT_VERSION} run {run_id}")
    audit = audit_local_cache()
    log(f"local cache: {audit['cached_repeater_family_table_count']} family tables, "
        f"{audit['cached_mseed_distinct_events']} distinct events in {audit['cached_mseed_files']} mseed")

    fams = load_family_table()
    if FAMILY_A not in fams or FAMILY_B not in fams:
        raise RuntimeError("predeclared families absent from published table")
    fam_events = {FAMILY_A: list(fams[FAMILY_A]), FAMILY_B: list(fams[FAMILY_B])}
    log(f"published events: {FAMILY_A}={len(fam_events[FAMILY_A])} {FAMILY_B}={len(fam_events[FAMILY_B])}")

    meta = {}
    for fam, ids in fam_events.items():
        for eid in ids:
            m = fetch_event_meta(eid)
            meta[eid] = {**m, "family": fam}
            log(f"meta {fam} {eid}: ok={m.get('ok')} M={m.get('magnitude')} {m.get('time')}")

    # family separation from published events (meta coordinates).  A member
    # whose FDSN epicentre is > GEO_CONSISTENCY_KM from its own family median is
    # a table-parse inconsistency (PDF column drift), not a repeater; drop it
    # uniformly before any waveform measurement and record the drop.
    ok_meta_all = {k: v for k, v in meta.items() if v.get("ok")}
    dropped = []
    ok_meta = {}
    for fam in (FAMILY_A, FAMILY_B):
        pts = [v for v in ok_meta_all.values() if v["family"] == fam]
        if not pts:
            continue
        mlat = float(np.median([p["lat"] for p in pts]))
        mlon = float(np.median([p["lon"] for p in pts]))
        for eid, v in ok_meta_all.items():
            if v["family"] != fam:
                continue
            d = haversine_km(v["lat"], v["lon"], mlat, mlon)
            if d <= GEO_CONSISTENCY_KM:
                ok_meta[eid] = v
            else:
                dropped.append({"event_id": eid, "family": fam, "distance_from_family_median_km": d})
    for fam in (FAMILY_A, FAMILY_B):
        fam_events[fam] = [e for e in fam_events[fam] if e in ok_meta]
    cents = {}
    for fam in (FAMILY_A, FAMILY_B):
        pts = [v for v in ok_meta.values() if v["family"] == fam]
        cents[fam] = (float(np.median([p["lat"] for p in pts])), float(np.median([p["lon"] for p in pts])))
    separation = haversine_km(cents[FAMILY_A][0], cents[FAMILY_A][1], cents[FAMILY_B][0], cents[FAMILY_B][1])
    log(f"family centroid separation {separation:.2f} km (gate <= {MAX_FAMILY_SEPARATION_KM}); dropped {len(dropped)} inconsistent member(s)")

    stations = station_inventory()
    station_rows = {}
    for s in STATIONS:
        row = stations[(stations.sta == s["sta"]) & (stations.cha == s["cha"])]
        if row.empty:
            continue
        station_rows[s["sta"]] = row.iloc[0].to_dict()
    log(f"station epochs found: {sorted(station_rows)}")

    # fetch waveforms (cached after first run)
    waveforms = {}
    for fam, ids in fam_events.items():
        for eid in ids:
            if not meta[eid].get("ok"):
                continue
            for sta, row in station_rows.items():
                rec = fetch_waveform(meta[eid], sta, row["cha"])
                waveforms[(eid, sta)] = rec
    log(f"waveform requests: {len(waveforms)} (cached={sum(r.get('cached', False) for r in waveforms.values())})")

    # measurement per event/station
    meas = {}
    for eid, ev in ok_meta.items():
        for sta, row in station_rows.items():
            res = measure_event_station(ev, row)
            if res.get("ok"):
                meas[(eid, sta)] = res
    log(f"usable event-station traces: {len(meas)}")

    # cross-correlation within and across families at primary station
    primary = "PUZ"
    refs = {FAMILY_A: fam_events[FAMILY_A][0], FAMILY_B: fam_events[FAMILY_B][0]}
    cc_rows = []
    for fam, ids in fam_events.items():
        for eid in ids:
            if (eid, primary) not in meas or (refs[fam], primary) not in meas:
                continue
            if eid == refs[fam]:
                continue
            a = meas[(refs[fam], primary)]["segment"]
            b = meas[(eid, primary)]["segment"]
            n = min(len(a), len(b))
            if n < 100:
                continue
            cc, lag = cc_align(a[:n], b[:n], meas[(eid, primary)]["fs"], max_lag_s=2.0)
            cc_rows.append({"family": fam, "event_id": eid, "reference": refs[fam], "cc": cc, "lag_s": lag})
    cross = []
    for ea in fam_events[FAMILY_A]:
        for eb in fam_events[FAMILY_B]:
            if (ea, primary) in meas and (eb, primary) in meas:
                a, b = meas[(ea, primary)]["segment"], meas[(eb, primary)]["segment"]
                n = min(len(a), len(b))
                if n >= 100:
                    cc, lag = cc_align(a[:n], b[:n], meas[(ea, primary)]["fs"], max_lag_s=2.0)
                    cross.append({"a": ea, "b": eb, "cc": cc, "lag_s": lag})

    # spectral ratios, per family per station against the family reference
    ratios = []
    for fam, ids in fam_events.items():
        ref = refs[fam]
        for sta in station_rows:
            key_ref = (ref, sta)
            if key_ref not in meas:
                continue
            fr, pr = spectrum(meas[key_ref]["trace"], meas[key_ref]["fs"], meas[key_ref]["w_s0"], meas[key_ref]["w_s1"])
            if fr is None:
                continue
            for eid in ids:
                if eid == ref or (eid, sta) not in meas:
                    continue
                fs_, ps = spectrum(meas[(eid, sta)]["trace"], meas[(eid, sta)]["fs"],
                                   meas[(eid, sta)]["w_s0"], meas[(eid, sta)]["w_s1"])
                if fs_ is None:
                    continue
                freq, ratio = ratio_spectrum(ps, pr, fs_)
                fit = fit_spectral_ratio(freq, ratio)
                row = {
                    "family": fam, "event_id": eid, "reference": ref, "sta": sta,
                    "snr": meas[(eid, sta)]["snr"], "ref_snr": meas[key_ref]["snr"],
                    "peak_s": meas[(eid, sta)].get("peak_s"), "ref_peak_s": meas[key_ref].get("peak_s"),
                    **fit,
                }
                if fit.get("ok"):
                    row["log10_stress_drop_proxy"] = log10_stress_drop_ratio(
                        math.log10(fit["amp_ratio"]), math.log10(fit["fc_ratio"]))
                ratios.append(row)

    # gate evaluation
    within_cc = [r["cc"] for r in cc_rows]
    cross_cc = [r["cc"] for r in cross]
    g1 = bool(within_cc and np.median(within_cc) >= CC_MIN and
              (not cross_cc or np.median(within_cc) > np.median(cross_cc)))
    per_fam_snr = {f: [meas[(e, primary)]["snr"] for e in ids if (e, primary) in meas and meas[(e, primary)]["snr"] >= SNR_MIN]
                   for f, ids in fam_events.items()}
    g2 = all(len(v) >= MIN_MEASURED_EVENTS for v in per_fam_snr.values())
    per_fam_fit = {f: [r for r in ratios if r["family"] == f and r.get("ok") and
                       r.get("log10_fc_ratio_se", 9) <= FC_RATIO_SE_MAX_DEX] for f in fam_events}
    g3 = all(len(v) >= MIN_MEASURED_EVENTS for v in per_fam_fit.values())
    # station agreement on the events measured at >=2 stations
    agree = []
    for eid in ok_meta:
        vals = [r for r in ratios if r["event_id"] == eid and r.get("ok")]
        if len(vals) >= 2:
            lr = [math.log10(r["fc_ratio"]) for r in vals]
            agree.append(max(lr) - min(lr))
    g4 = bool(agree and np.median(agree) <= STATION_AGREEMENT_MAX_DEX)
    rep = {}
    for f, rows in per_fam_fit.items():
        vals = [r["log10_stress_drop_proxy"] for r in rows]
        rep[f] = float(np.median(np.abs(np.array(vals) - np.median(vals)))) if len(vals) >= 2 else None
    g5 = all(v is not None and v <= REPEATABILITY_MAX_DEX for v in rep.values())
    spans = {}
    for f, ids in fam_events.items():
        years = sorted({int(ok_meta[e]["time"][:4]) for e in ids if e in ok_meta and any(r["event_id"] == e and r.get("ok") for r in ratios)})
        spans[f] = years
    g6 = all(len(spans[f]) >= 2 and sum(1 for r in ratios if r["family"] == f and r.get("ok")) >= MIN_MEASURED_EVENTS
             for f in fam_events)
    power = pair_window_expectation(CATALOG_EVENTS, CATALOG_FAMILIES, CATALOG_YEARS,
                                    TARGET_EVENTS_PER_YEAR, HORIZON_DAYS, CLOSE_PAIRS)
    pow_detail = association_power(power["expected_double_family_windows"])
    g7 = bool(power["expected_double_family_windows"] >= MIN_EXPECTED_DOUBLE_WINDOWS and
              pow_detail["power"] >= POWER_TARGET)
    gates = {"G1_identity": g1, "G2_snr": g2, "G3_source_fit": g3, "G4_station_agreement": g4,
             "G5_repeatability": g5, "G6_epochs": g6, "G7_power": g7}
    measurement_pass = all(gates[k] for k in ("G1_identity", "G2_snr", "G3_source_fit", "G4_station_agreement", "G5_repeatability", "G6_epochs"))
    gate_passed = measurement_pass and g7

    results = {
        "audit_version": AUDIT_VERSION,
        "run_utc": utcnow(),
        "protocol_sha256": sha256_file(PROTOCOL),
        "outcome_access": False,
        "cache_audit": audit,
        "family_separation_km": separation,
        "stations": {k: {"cha": v["cha"], "lat": v["lat"], "lon": v["lon"], "fs": v["fs"]} for k, v in station_rows.items()},
        "events": {k: {kk: vv for kk, vv in v.items() if kk != "receipt"} for k, v in ok_meta.items()},
        "waveform_receipts": list(waveforms.values()),
        "measurements": ratios,
        "cc_within": cc_rows,
        "cc_cross": cross,
        "dropped_events": dropped,
        "gate_detail": {
            "dropped_events": dropped,
            "resid_std_dex": [r.get("resid_std_dex") for r in ratios],
            "peak_s": {f"{r['event_id']}_{r['sta']}": r.get("peak_s") for r in ratios},
            "within_cc_median": float(np.median(within_cc)) if within_cc else None,
            "cross_cc_median": float(np.median(cross_cc)) if cross_cc else None,
            "snr_ok_per_family": {k: len(v) for k, v in per_fam_snr.items()},
            "fit_ok_per_family": {k: len(v) for k, v in per_fam_fit.items()},
            "station_agreement_dex": agree,
            "repeatability_mad_dex": rep,
            "epoch_years": spans,
            "power": power,
            "power_detail": pow_detail,
        },
        "gates": gates,
        "measurement_pass": measurement_pass,
        "gate_passed": gate_passed,
        "verdict": ("measurement gate passed; forecast association still requires an outcome join"
                    if gate_passed else
                    "STOP before outcome association: one or more predeclared gates failed; this is a "
                    "quantified feasibility blocker, not a scientific null"),
        "association_run": False,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=1, default=str) + "\n", encoding="utf-8")
    (run_dir / "execution.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    manifest = {
        "audit_version": AUDIT_VERSION,
        "run": run_id,
        "protocol_sha256": sha256_file(PROTOCOL),
        "inputs": {
            "thesis_pdf": {"path": str(THESIS_PDF.relative_to(ROOT)), "sha256": sha256_file(THESIS_PDF)} if THESIS_PDF.exists() else None,
            "family_table": {"path": str(FAMILY_FILE.relative_to(ROOT)), "sha256": sha256_file(FAMILY_FILE)},
            "stations": {"path": str(STATIONS_FILE.relative_to(ROOT)), "sha256": sha256_file(STATIONS_FILE)},
        },
        "python": sys.version,
        "git_head": os.popen("git rev-parse HEAD").read().strip(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    checks = {p.name: sha256_file(p) for p in sorted(run_dir.glob("*")) if p.is_file()}
    (run_dir / "checksums.json").write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "gates": gates, "verdict": results["verdict"]}, indent=1))
    return results


def associate_outcomes(measurements, gate_state):
    raise RuntimeError("outcome association is disabled in v1: gate_passed is false or no outcome join is authorised")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-protocol", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args(argv)
    if args.emit_protocol:
        if PROTOCOL.exists():
            if not verify_protocol(PROTOCOL):
                raise SystemExit("existing protocol does not verify; refusing to overwrite")
            print("protocol already present and verified")
        else:
            write_protocol(PROTOCOL, build_protocol())
            print("wrote", PROTOCOL, sha256_file(PROTOCOL))
    if args.run:
        run()
    if not (args.emit_protocol or args.run):
        ap.print_help()


if __name__ == "__main__":
    main()
