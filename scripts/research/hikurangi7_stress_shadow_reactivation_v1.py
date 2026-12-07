"""Hikurangi-7 stress-shadow reactivation — feasibility gate (v1).

Research only.  Fixed target: Hikurangi bbox, M5.0+, next 7 days, LABEL_V2
first/mainshock.  Predictor side: a canonical signed static Coulomb stress
change on fixed receiver patches, and a *demonstrated suppression then early
reopening* measurement.  The hypothesis is explicitly NOT an unsigned
moment-distance feature and NOT a signed-CFS level.

This script implements the pre-registered feasibility gate.  It writes and
hashes its protocol before reading any outcome association.  If any gate fails
(mechanism tensor, availability, sign precision, suppression, comparison or
sample), it stops before the M5+ outcome join and reports the quantified
blocking stage.  No card, recipe, model, issued ledger, schedule or branch is
touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT_VERSION = "hikurangi7-stress-shadow-reactivation-v1"

# ---- fixed target (unchanged) -------------------------------------------
REGION_ID = "hikurangi"
BBOX = {"min_lon": 174.6, "max_lon": 179.9, "min_lat": -42.4, "max_lat": -37.0}
HORIZON_DAYS = 7
CADENCE_DAYS = 7
MAGNITUDE_FLOOR = 5.0
PRIMARY_LABEL = "v2"
PRIMARY_LABEL_CATALOG = "usgs.comcat"
REPORT_LAG_HOURS = 24.0

# ---- fixed receiver cells (match eqpred.faults.SEGMENTS Hikurangi bands) --
CELL_EDGES = np.array([-42.4, -40.6, -38.8, -37.0])
CELL_NAMES = ("hikurangi_south", "hikurangi_central", "hikurangi_north")
CELL_TRAIN_START = "1990-01-01"
CELL_TRAIN_END = "2010-01-01"
SMALL_CATALOG = "geonet.fdsn"
SMALL_FLOOR = 3.4              # GeoNet GNS magnitude, >= Mc + 0.2
SMALL_DEPTH_MAX = 70.0
SMALL_EDGE_DAYS = 2.0          # GeoNet archive answers at >= 2.0 days old

# ---- frozen static-CFS method -------------------------------------------
SOURCE_CATALOGS = ("gcmt.cmt", "geonet.cmt")
SOURCE_FLOOR = 5.0
SOURCE_START = "1990-01-01"
FAR_FIELD_MIN_KM = 10.0
FAR_FIELD_MAX_KM = 100.0
MIN_RADIUS_FACTOR = 3.0
STRESS_DROP_PA = 3.0e6
MU_PA = 30.0e9
NU = 0.25
MU_PRIME = 0.4
MU_PRIME_RANGE = (0.2, 0.6)
NU_RANGE = (0.20, 0.30)
CFS_STEP_M = 50.0
LOOKBACK_DAYS = 365.0
SUPPRESSION_CFS_BAR = -0.10
SUPPRESSION_MIN_DAYS = 14.0
SUPPRESSION_RATE_RATIO = 0.5
SUPPRESSION_MIN_EXPECTED = 3.0
SUPPRESSION_ALPHA = 0.05
REOPEN_RATE_RATIO = 2.0
REOPEN_WINDOW_DAYS = 7.0
REOPEN_MAX_AGE_DAYS = 21.0
REOPEN_MIN_OBSERVED = 3.0
AFTERSHOCK_TAINT_DAYS = 30.0
AFTERSHOCK_TAINT_KM = 100.0
LOCATION_SIGMA_KM = 8.0
DECLUSTER_SPACE_KM = 15.0
DECLUSTER_TIME_DAYS = 3.0
SOURCE_DECLUSTER_SPACE_KM = 100.0
SOURCE_DECLUSTER_TIME_DAYS = 30.0

# ---- gates (predeclared) ------------------------------------------------
G1_TENSOR_SHARE = 0.90
G2_OBSERVED_VINTAGE_SHARE = 0.90
G2_MAX_LAG_DAYS = 7.0
G3_MIN_EVALUABLE_PAIRS = 100
G3_SIGN_STABLE_SHARE = 0.90
G4_MIN_EPISODES = 30
G4_MIN_PRE_EVENTS = 3
G4_MIN_POST_EVENTS = 3
G5_MIN_COMPARABLE_SHARE = 0.90
G6_MIN_ELIGIBLE_WINDOWS = 30
POWER_AT_RR2 = 0.381          # phase-0 measured, reused as context, not refit

STOP_RULES = (
    "S1 If G1 fails, no signed static CFS is computed on any real source-receiver pair; no association statistic is computed.",
    "S2 If G2 fails, no as-available mechanism-labelled source is admitted to a 7-day issue clock.",
    "S3 If G3 fails, the sign is not demonstrably stable to plausible receiver/location/plane/elastic choices; no suppression is called.",
    "S4 If G4 fails, fewer than 30 independent demonstrably suppressed episodes exist; no reopening test is run.",
    "S5 If G5 fails, the rotated-mechanism placebo or count/clustering null cannot be evaluated; the test is not interpreted.",
    "S6 If G6 fails, fewer than 30 eligible pre-mainshock windows exist; no forecast diagnostic is run.",
    "S7 No parameter is changed after any outcome-association number is seen.",
    "S8 Any later change is labelled post hoc and re-tested on a sample the first pass never touched.",
)

READING_RULES = (
    "R1 Target is unchanged: Hikurangi bbox, M5.0+, 7-day LABEL_V2 first/mainshock windows, weekly cadence.",
    "R2 The predictor is a measurement of signed static CFS and demonstrated suppression/reopening, not a fitted probability model.",
    "R3 The static method is a full-space point-source double-couple; it is not Okada finite-fault and not a free-surface solution.",
    "R4 Suppression requires BOTH a negative CFS (<= -0.10 bar) and an observed small-quake rate <= 0.5x the trailing baseline with >= 3 expected events.",
    "R5 Reopening requires the patch to remain in negative CFS while its 7-day rate is >= 2x the suppressed rate, with >= 3 observed events.",
    "R6 The comparator is the same selection on non-pre-mainshock episodes, a single angle-preserving +90-degree rotated mechanism with the same source location/distance, and a count/clustering-controlled null.",
    "R7 A mechanism-labelled shadow is a candidate, not a proven stress shadow, until suppression is observed.",
    "R8 The 1990-2026 era is reused, not a pristine holdout; only 2027+ would be untouched.",
    "R9 No forecast win may be claimed on the source event's own aftershocks; aftershock-tainted windows are excluded.",
    "R10 A blocked measurement is inconclusive, not a scientific negative.",
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_stress_shadow_reactivation_v1"
PROTOCOL = OUT / "protocol.json"


# --------------------------------------------------------------- utilities
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def declaration_hash(decl: dict) -> str:
    blob = json.dumps(decl, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(blob)


def iso(ts) -> str:
    t = pd.Timestamp(ts)
    return (t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")).isoformat()


def _git(args: list[str]) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=False).stdout.strip() or None
    except Exception:
        return None


def _latest(folder: Path) -> Path:
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet in {folder}")
    return files[-1]


def _pull_state(folder: Path) -> dict:
    path = folder / "pull_state.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _parse_dates(frame: pd.DataFrame, cols=("observed_at", "available_at")) -> pd.DataFrame:
    out = frame.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True, format="ISO8601", errors="coerce")
    return out


def in_box(frame: pd.DataFrame) -> pd.Series:
    lon = pd.to_numeric(frame["lon"], errors="coerce")
    lat = pd.to_numeric(frame["lat"], errors="coerce")
    return ((lon >= BBOX["min_lon"]) & (lon <= BBOX["max_lon"])
            & (lat >= BBOX["min_lat"]) & (lat <= BBOX["max_lat"]))


def haversine_km(lat1, lon1, lat2, lon2):
    lat1 = np.asarray(lat1, float); lon1 = np.asarray(lon1, float)
    lat2 = np.asarray(lat2, float); lon2 = np.asarray(lon2, float)
    a = (np.sin(np.radians(lat2 - lat1) / 2.0) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2))
         * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2)
    return 2.0 * 6371.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def cell_index(lat, edges: np.ndarray = CELL_EDGES):
    lat = np.asarray(lat, float)
    return np.clip(np.searchsorted(edges, lat, side="right") - 1, 0, len(edges) - 2)


def lonlat_depth_to_enu_km(lon, lat, depth_km):
    """Local east/north/up km relative to the box SW corner; z = -depth."""
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    depth = np.asarray(depth_km, float)
    x = np.radians(lon - BBOX["min_lon"]) * 6371.0 * np.cos(np.radians((lat + BBOX["min_lat"]) / 2.0))
    y = np.radians(lat - BBOX["min_lat"]) * 6371.0
    return np.stack([x, y, -depth], axis=-1)


# ---------------------------------------------------------- moment tensor
def scalar_moment(mw: float) -> float:
    """Hanks & Kanamori scalar moment in N m (constant 9.1)."""
    return 10.0 ** (1.5 * float(mw) + 9.1)


def unit_vectors(strike: float, dip: float, rake: float):
    """Fault normal and slip vector in local ENU (z up), Aki & Richards.

    The sign of either vector is immaterial to the symmetric moment tensor.
    """
    s, d, r = np.radians([float(strike), float(dip), float(rake)])
    n = np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])
    slip = np.array([
        np.cos(r) * np.cos(s) + np.cos(d) * np.sin(r) * np.sin(s),
        np.cos(r) * np.sin(s) - np.cos(d) * np.sin(r) * np.cos(s),
        -np.sin(r) * np.sin(d),
    ])
    return n / np.linalg.norm(n), slip / np.linalg.norm(slip)


def moment_tensor_from_vectors(normal, slip, mw: float) -> np.ndarray:
    n = np.asarray(normal, float); n = n / np.linalg.norm(n)
    s = np.asarray(slip, float); s = s / np.linalg.norm(s)
    m0 = scalar_moment(mw)
    return m0 * (np.outer(n, s) + np.outer(s, n))


def moment_tensor(strike: float, dip: float, rake: float, mw: float) -> np.ndarray:
    n, s = unit_vectors(strike, dip, rake)
    return moment_tensor_from_vectors(n, s, mw)


def rotate_moment_vertical(mt: np.ndarray, degrees: float) -> np.ndarray:
    a = math.radians(float(degrees))
    rot = np.array([[math.cos(a), -math.sin(a), 0.0],
                    [math.sin(a), math.cos(a), 0.0],
                    [0.0, 0.0, 1.0]])
    return rot @ mt @ rot.T


# ------------------------------------------------------------- static CFS
def _displacement(mt: np.ndarray, src_m: np.ndarray, rec_m: np.ndarray,
                  mu: float = MU_PA, nu: float = NU) -> np.ndarray:
    """Full-space static displacement from a point moment tensor (metres)."""
    x = np.asarray(rec_m, float) - np.asarray(src_m, float)
    r = float(np.linalg.norm(x))
    if r <= 0:
        return np.zeros(3)
    c = 1.0 / (16.0 * math.pi * mu * (1.0 - nu))
    eye = np.eye(3)
    dg = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                dg[i, j, k] = c * (
                    -(3.0 - 4.0 * nu) * eye[i, j] * x[k] / r ** 3
                    + (eye[i, k] * x[j] + eye[j, k] * x[i]) / r ** 3
                    - 3.0 * x[i] * x[j] * x[k] / r ** 5
                )
    return -np.einsum("jk,ijk->i", mt, dg)


def strain_tensor(mt: np.ndarray, src_m, rec_m, mu: float = MU_PA, nu: float = NU,
                  step_m: float = CFS_STEP_M) -> np.ndarray:
    rec = np.asarray(rec_m, float)
    grad = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3); e[k] = step_m
        grad[:, k] = (_displacement(mt, src_m, rec + e, mu, nu)
                      - _displacement(mt, src_m, rec - e, mu, nu)) / (2.0 * step_m)
    return 0.5 * (grad + grad.T)


def stress_tensor(eps: np.ndarray, mu: float = MU_PA, nu: float = NU) -> np.ndarray:
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def static_cfs(mt: np.ndarray, src_m, rec_m, receiver_plane: tuple[float, float, float],
               mu: float = MU_PA, nu: float = NU, mu_prime: float = MU_PRIME,
               step_m: float = CFS_STEP_M) -> dict:
    """Signed Coulomb failure stress on a receiver plane, in bar.

    Positive CFS promotes failure: shear resolved in the receiver slip
    direction plus mu' times normal stress (tension positive).  The source is a
    point double-couple in a homogeneous full space; no free surface.
    """
    eps = strain_tensor(mt, src_m, rec_m, mu=mu, nu=nu, step_m=step_m)
    sig = stress_tensor(eps, mu=mu, nu=nu)
    n, slip = unit_vectors(*receiver_plane)
    sigma_n = float(n @ sig @ n)
    traction = sig @ n - sigma_n * n
    tau = float(slip @ traction)
    cfs = tau + mu_prime * sigma_n
    return {"tau_pa": tau, "sigma_n_pa": sigma_n, "cfs_pa": cfs,
            "tau_bar": tau / 1e5, "sigma_n_bar": sigma_n / 1e5, "cfs_bar": cfs / 1e5}


def source_radius_km(mw: float, stress_drop_pa: float = STRESS_DROP_PA) -> float:
    m0 = scalar_moment(mw)
    return (3.0 * m0 / (4.0 * math.pi * stress_drop_pa)) ** (1.0 / 3.0) / 1000.0


# ------------------------------------------------------------- statistics
def poisson_cdf(k: int, lam: float) -> float:
    """P(X <= k) for Poisson(lam), log-space to avoid underflow."""
    if lam <= 0:
        return 1.0 if k >= 0 else 0.0
    k = int(k)
    if k < 0:
        return 0.0
    total = 0.0
    for j in range(0, k + 1):
        total += math.exp(-lam + j * math.log(lam) - math.lgamma(j + 1))
    return min(1.0, total)


def is_suppressed(cfs_bar: float, observed: int, baseline_rate_per_day: float,
                  days: float = SUPPRESSION_MIN_DAYS,
                  min_expected: float = SUPPRESSION_MIN_EXPECTED,
                  ratio: float = SUPPRESSION_RATE_RATIO,
                  alpha: float = SUPPRESSION_ALPHA) -> bool:
    """Both a negative CFS and an observed low rate are required."""
    expected = float(baseline_rate_per_day) * float(days)
    if cfs_bar > SUPPRESSION_CFS_BAR:
        return False
    if expected < min_expected:
        return False
    if observed > ratio * expected:
        return False
    return poisson_cdf(int(observed), expected) <= alpha


def is_reopened(cfs_bar: float, observed: int, suppressed_rate_per_day: float,
                days: float = REOPEN_WINDOW_DAYS,
                min_observed: float = REOPEN_MIN_OBSERVED,
                ratio: float = REOPEN_RATE_RATIO,
                alpha: float = SUPPRESSION_ALPHA) -> bool:
    """Reopening means the patch is still in shadow but its rate has rebounded."""
    expected = float(suppressed_rate_per_day) * float(days)
    if cfs_bar > 0.0:
        return False
    if observed < min_observed:
        return False
    if expected <= 0:
        return False
    if observed < ratio * expected:
        return False
    return (1.0 - poisson_cdf(int(observed) - 1, expected)) <= alpha


# --------------------------------------------------------------- decluster
def causal_declutter_mask(t_ns, lat, lon, mag, space_km: float, time_days: float) -> np.ndarray:
    """Drop an event only if an earlier, at-least-as-large event is nearby.

    No future information: parents are strictly earlier events.  The returned
    mask is in the input order.
    """
    t = pd.to_datetime(pd.Series(t_ns), utc=True).to_numpy(dtype="datetime64[ns]")
    lat = np.asarray(lat, float); lon = np.asarray(lon, float); mag = np.asarray(mag, float)
    order = np.argsort(t, kind="stable")
    keep_sorted = np.ones(len(order), bool)
    window = np.timedelta64(int(round(time_days * 86400)), "s").astype("timedelta64[ns]")
    for pos, i in enumerate(order):
        lo = int(np.searchsorted(t[order], t[i] - window, side="left"))
        if lo >= pos:
            continue
        prev = order[lo:pos]
        d = haversine_km(lat[i], lon[i], lat[prev], lon[prev])
        if ((d <= space_km) & (mag[prev] >= mag[i])).any():
            keep_sorted[pos] = False
    keep = np.ones(len(order), bool)
    keep[order] = keep_sorted
    return keep


def independent_mask(frame: pd.DataFrame, space_km: float, time_days: float) -> np.ndarray:
    return causal_declutter_mask(frame["observed_at"], frame["lat"], frame["lon"],
                                 frame.get("magnitude", frame.get("mw")),
                                 space_km=space_km, time_days=time_days)


# ------------------------------------------------------------- audit helpers
def mechanism_completeness(frame: pd.DataFrame) -> dict:
    n = len(frame)
    strike = pd.to_numeric(frame["strike"], errors="coerce") if "strike" in frame.columns else pd.Series([], dtype=float)
    dip = pd.to_numeric(frame["dip"], errors="coerce") if "dip" in frame.columns else pd.Series([], dtype=float)
    rake = pd.to_numeric(frame["rake"], errors="coerce") if "rake" in frame.columns else pd.Series([], dtype=float)
    has_rake = int(rake.notna().sum()) if len(rake) else 0
    if len(strike) and len(dip):
        has_sd = int((strike.notna() & dip.notna()).sum())
    else:
        has_sd = 0
    full = int((strike.notna() & dip.notna() & rake.notna()).sum()) if (len(strike) and len(dip) and len(rake)) else 0
    return {
        "n": n,
        "has_rake": has_rake,
        "has_strike_dip": has_sd,
        "full_tensor": full,
        "full_tensor_share": float(full / n) if n else 0.0,
        "tensor_columns_present": [c for c in ("strike", "dip", "rake") if c in frame.columns],
    }


def availability_lag_days(frame: pd.DataFrame) -> dict:
    if frame is None or frame.empty or "observed_at" not in frame.columns or "available_at" not in frame.columns:
        return {"n": 0, "median": None, "p90": None, "max": None, "min": None,
                "share_le_7d": 0.0, "share_le_14d": 0.0, "share_le_30d": 0.0,
                "share_exact_7d": 0.0}
    obs = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
    av = pd.to_datetime(frame["available_at"], utc=True, errors="coerce")
    lag = (av - obs).dt.total_seconds() / 86400.0
    lag = lag[np.isfinite(lag)]
    if lag.empty:
        return {"n": 0, "median": None, "p90": None, "max": None, "min": None,
                "share_le_7d": 0.0, "share_le_14d": 0.0, "share_le_30d": 0.0,
                "share_exact_7d": 0.0}
    return {
        "n": int(len(lag)),
        "median": float(lag.median()),
        "p90": float(lag.quantile(0.9)),
        "max": float(lag.max()),
        "min": float(lag.min()),
        "share_le_7d": float((lag <= 7.0).mean()),
        "share_le_14d": float((lag <= 14.0).mean()),
        "share_le_30d": float((lag <= 30.0).mean()),
        "share_exact_7d": float((np.abs(lag - 7.0) < 1e-6).mean()),
    }


# ---------------------------------------------------------------- gates
def gate_result(passed: bool, value, threshold, reason: str) -> dict:
    return {"passed": bool(passed), "value": value, "threshold": threshold, "reason": reason}


def evaluate_gates(audit: dict) -> dict:
    mech = audit.get("mechanism", {})
    avail = audit.get("availability", {})
    sign = audit.get("sign", {})
    supp = audit.get("suppression", {})
    comp = audit.get("comparison", {})
    samp = audit.get("sample", {})

    g1 = gate_result(
        float(mech.get("full_tensor_share", 0.0)) >= G1_TENSOR_SHARE,
        float(mech.get("full_tensor_share", 0.0)), G1_TENSOR_SHARE,
        "share of candidate source events with full strike/dip/rake tensor",
    )
    g2_share = float(avail.get("observed_vintage_share", 0.0))
    g2_lag = avail.get("median_lag_days")
    g2 = gate_result(
        g2_share >= G2_OBSERVED_VINTAGE_SHARE and g2_lag is not None and float(g2_lag) <= G2_MAX_LAG_DAYS,
        {"observed_vintage_share": g2_share, "median_lag_days": g2_lag},
        {"min_observed_vintage_share": G2_OBSERVED_VINTAGE_SHARE, "max_lag_days": G2_MAX_LAG_DAYS},
        "share of candidate source mechanisms with an observed (not modelled) availability vintage and a <=7 d median lag",
    )
    stable = sign.get("stable_share")
    pairs = int(sign.get("evaluable_pairs", 0))
    g3 = gate_result(
        pairs >= G3_MIN_EVALUABLE_PAIRS and stable is not None and float(stable) >= G3_SIGN_STABLE_SHARE,
        {"evaluable_pairs": pairs, "stable_share": stable},
        {"min_pairs": G3_MIN_EVALUABLE_PAIRS, "min_stable_share": G3_SIGN_STABLE_SHARE},
        "sign stability to plausible receiver/location/plane/elastic perturbations",
    )
    g4 = gate_result(
        int(supp.get("observed_episodes", 0)) >= G4_MIN_EPISODES,
        int(supp.get("observed_episodes", 0)), G4_MIN_EPISODES,
        "independent demonstrably suppressed episodes with pre/post counts",
    )
    g5 = gate_result(
        float(comp.get("evaluable_share", 0.0)) >= G5_MIN_COMPARABLE_SHARE,
        float(comp.get("evaluable_share", 0.0)), G5_MIN_COMPARABLE_SHARE,
        "share of cases with a computable rotated-mechanism placebo and count/clustering null",
    )
    g6 = gate_result(
        int(samp.get("eligible_windows", 0)) >= G6_MIN_ELIGIBLE_WINDOWS,
        int(samp.get("eligible_windows", 0)), G6_MIN_ELIGIBLE_WINDOWS,
        "eligible pre-mainshock windows with suppression + early reopening",
    )
    gates = {
        "G1_mechanism": g1,
        "G2_availability": g2,
        "G3_sign_precision": g3,
        "G4_suppression": g4,
        "G5_comparison": g5,
        "G6_sample": g6,
    }
    first_failed = next((k for k, v in gates.items() if not v["passed"]), None)
    all_pass = first_failed is None
    return {
        "gates": gates,
        "all_pass": all_pass,
        "association_allowed": all_pass,
        "first_failed": first_failed,
    }


def association_allowed(gates: dict) -> bool:
    if "all_pass" in gates:
        return bool(gates["all_pass"])
    if not gates:
        return False
    return all(bool(v.get("passed", False)) for v in gates.values())


# ---------------------------------------------------------------- protocol
def build_protocol() -> dict:
    comcat = _latest(ROOT / "data" / "raw" / "usgs.comcat")
    geonet = _latest(ROOT / "data" / "raw" / "geonet.fdsn")
    gcmt = _latest(ROOT / "data" / "raw" / "gcmt.cmt")
    gcmtc = _latest(ROOT / "data" / "raw" / "geonet.cmt")
    state = _pull_state(ROOT / "data" / "raw" / "usgs.comcat")
    decl = {
        "audit_version": AUDIT_VERSION,
        "status": "research-only feasibility gate; no forecast model, card, recipe, ledger or schedule",
        "question": ("Before an independent Hikurangi M5+ first/mainshock within 7 days, do previously "
                     "demonstrably suppressed receiver patches resume small-quake activity unusually early, "
                     "relative to baseline recovery and a rotated-mechanism placebo?"),
        "hypothesis": ("H1: a patch with observed suppression under negative static CFS reopens (7-day rate "
                       ">= 2x its suppressed rate) within 21 days, more often before a v2 M5+ first/mainshock "
                       "than in count/clustering-matched non-pre-mainshock episodes."),
        "explicit_non_hypotheses": [
            "not an unsigned moment-distance feature",
            "not a signed-CFS level without observed suppression",
            "not a claim that a mechanism-labelled shadow is already a real stress shadow",
        ],
        "polarity": "positive (suppression then early reopening before the target)",
        "fixed_target": {
            "region": REGION_ID, "bbox": BBOX, "magnitude_floor": MAGNITUDE_FLOOR,
            "horizon_days": HORIZON_DAYS, "cadence_days": CADENCE_DAYS,
            "label": PRIMARY_LABEL, "label_catalog": PRIMARY_LABEL_CATALOG,
            "closure_rule": "window_end + 24 h <= ComCat query frontier",
        },
        "geometry": {
            "cells": list(CELL_NAMES),
            "cell_edges_lat": [float(x) for x in CELL_EDGES],
            "cell_definition": "three fixed along-strike latitude bands matching eqpred.faults.SEGMENTS Hikurangi patches",
            "independent_of_outcomes": True,
            "physically_established_interface": False,
            "proxy_statement": ("Map-view latitude bands; no Slab2/interface grid exists in the checkout. "
                                "This is a fixed proxy partition, not a mapped megathrust segmentation."),
            "cell_training": {"catalog": SMALL_CATALOG, "start": CELL_TRAIN_START,
                              "end": CELL_TRAIN_END, "magnitude_floor": SMALL_FLOOR,
                              "rule": "centroid = median epicentre of training events in the band"},
        },
        "static_method": {
            "source": "point double-couple in a homogeneous full space",
            "not": "Okada finite-fault; no free-surface correction",
            "moment": "M0 = 10^(1.5 Mw + 9.1) N m",
            "mu_pa": MU_PA, "nu": NU, "mu_prime": MU_PRIME,
            "mu_prime_range": list(MU_PRIME_RANGE), "nu_range": list(NU_RANGE),
            "far_field_min_km": FAR_FIELD_MIN_KM, "far_field_max_km": FAR_FIELD_MAX_KM,
            "min_radius_factor": MIN_RADIUS_FACTOR,
            "stress_drop_pa": STRESS_DROP_PA,
            "lookback_days": LOOKBACK_DAYS,
            "sign_convention": "positive CFS promotes failure; shear in receiver slip direction + mu' * normal stress (tension positive)",
            "cfs_step_m": CFS_STEP_M,
            "source_floor": SOURCE_FLOOR, "source_start": SOURCE_START,
        },
        "suppression_definition": {
            "cfs_threshold_bar": SUPPRESSION_CFS_BAR,
            "min_days": SUPPRESSION_MIN_DAYS,
            "rate_ratio": SUPPRESSION_RATE_RATIO,
            "min_expected": SUPPRESSION_MIN_EXPECTED,
            "alpha": SUPPRESSION_ALPHA,
            "requires": "negative CFS AND observed count <= ratio * baseline with Poisson p <= alpha",
            "baseline": "trailing 2-year same-cell rate, excluding 30 d / 100 km aftershock-tainted windows",
        },
        "reopening_definition": {
            "window_days": REOPEN_WINDOW_DAYS,
            "rate_ratio": REOPEN_RATE_RATIO,
            "max_age_days": REOPEN_MAX_AGE_DAYS,
            "min_observed": REOPEN_MIN_OBSERVED,
            "requires": "still negative CFS AND 7-day count >= ratio * suppressed rate with Poisson p <= alpha",
        },
        "comparators": {
            "primary": "same selection on non-pre-mainshock episodes, matched on cell, episode age, small-event count and time since last M5+",
            "placebo_rotation": "single angle-preserving +90-degree rotation of the source mechanism about vertical; same source location and distance",
            "null": "count- and clustering-controlled null preserving per-cell weekly counts and aftershock declustering",
            "location_jitter_km": LOCATION_SIGMA_KM,
        },
        "inference": {
            "statistic": "AUC (Mann-Whitney) of the reopening statistic, cases > controls",
            "proper_score": "Brier skill versus the constant baseline on the locked retrospective",
            "alpha": 0.05, "sided": 1,
            "bootstrap": {"unit": "calendar year", "reps": 2000, "seed": 20261203},
            "two_sided_reported": True,
        },
        "gates": {
            "G1_mechanism": {"min_full_tensor_share": G1_TENSOR_SHARE},
            "G2_availability": {"min_observed_vintage_share": G2_OBSERVED_VINTAGE_SHARE,
                                "max_lag_days": G2_MAX_LAG_DAYS},
            "G3_sign_precision": {"min_evaluable_pairs": G3_MIN_EVALUABLE_PAIRS,
                                  "min_stable_share": G3_SIGN_STABLE_SHARE},
            "G4_suppression": {"min_observed_episodes": G4_MIN_EPISODES,
                               "min_pre_events": G4_MIN_PRE_EVENTS,
                               "min_post_events": G4_MIN_POST_EVENTS},
            "G5_comparison": {"min_comparable_share": G5_MIN_COMPARABLE_SHARE},
            "G6_sample": {"min_eligible_windows": G6_MIN_ELIGIBLE_WINDOWS},
        },
        "stop_rules": list(STOP_RULES),
        "reading_rules": list(READING_RULES),
        "era": {"start": SOURCE_START, "end_rule": "ComCat frontier",
                "pristine": False, "note": "1990-2026 is reused; only 2027+ would be untouched"},
        "strategy_sweep": False, "deployment": False,
        "inputs": {
            "usgs.comcat": {"path": str(comcat.relative_to(ROOT)), "sha256": sha256_file(comcat),
                            "bytes": comcat.stat().st_size},
            "geonet.fdsn": {"path": str(geonet.relative_to(ROOT)), "sha256": sha256_file(geonet),
                            "bytes": geonet.stat().st_size},
            "gcmt.cmt": {"path": str(gcmt.relative_to(ROOT)), "sha256": sha256_file(gcmt),
                         "bytes": gcmt.stat().st_size},
            "geonet.cmt": {"path": str(gcmtc.relative_to(ROOT)), "sha256": sha256_file(gcmtc),
                           "bytes": gcmtc.stat().st_size},
            "comcat_pull_state": state,
        },
        "code": {"script": "scripts/research/hikurangi7_stress_shadow_reactivation_v1.py",
                 "tests": "tests/test_hikurangi7_stress_shadow_reactivation_v1.py"},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["branch", "--show-current"]),
    }
    decl["declaration_sha256"] = declaration_hash({k: v for k, v in decl.items() if k != "declaration_sha256"})
    return decl


def write_protocol(out_dir: Path, protocol: dict) -> str:
    path = out_dir / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("declaration_sha256") != protocol["declaration_sha256"]:
            raise SystemExit("refusing to overwrite a different protocol declaration")
        return old["declaration_sha256"]
    path.write_text(json.dumps(protocol, indent=2, sort_keys=True), encoding="utf-8")
    return protocol["declaration_sha256"]


def load_protocol() -> dict:
    if not PROTOCOL.exists():
        raise SystemExit("protocol missing; run --emit-protocol first")
    decl = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    body = {k: v for k, v in decl.items() if k != "declaration_sha256"}
    if declaration_hash(body) != decl["declaration_sha256"]:
        raise SystemExit("protocol hash mismatch; refusing to run")
    for name, meta in decl["inputs"].items():
        if name == "comcat_pull_state":
            continue
        if sha256_file(ROOT / meta["path"]) != meta["sha256"]:
            raise SystemExit(f"input changed since protocol freeze: {name}")
    return decl


# ------------------------------------------------------------------ run
def _frame_summary(frame: pd.DataFrame, value_col: str, name: str) -> dict:
    out = {"name": name, "rows": int(len(frame)), "columns": list(frame.columns)}
    if frame.empty:
        return out
    t = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
    out["observed_min"] = iso(t.min()) if t.notna().any() else None
    out["observed_max"] = iso(t.max()) if t.notna().any() else None
    if value_col in frame.columns:
        vals = pd.to_numeric(frame[value_col], errors="coerce").dropna()
        out["value_col"] = value_col
        out["value_min"] = float(vals.min()) if len(vals) else None
        out["value_max"] = float(vals.max()) if len(vals) else None
        out["value_median"] = float(vals.median()) if len(vals) else None
    return out


def _dedupe_cmt(gcmt: pd.DataFrame, geonet: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Union of GCMT and GeoNet CMT, dropping a GeoNet row within 200 km / 2 d of GCMT."""
    cols = ["observed_at", "lat", "lon", "mw", "rake", "depth_km"]
    g = gcmt.copy()
    e = geonet.copy()
    for frame in (g, e):
        if "depth_km" not in frame.columns:
            frame["depth_km"] = np.nan
    dup = np.zeros(len(e), bool)
    for i, (_, row) in enumerate(e.iterrows()):
        if len(g) == 0:
            break
        d = haversine_km(row["lat"], row["lon"], g["lat"].values, g["lon"].values)
        dt = np.abs((g["observed_at"] - row["observed_at"]).dt.total_seconds().values) / 86400.0
        if ((d <= 200.0) & (dt <= 2.0)).any():
            dup[i] = True
    union = pd.concat([g[cols], e.loc[~dup, cols]], ignore_index=True)
    union = union.sort_values("observed_at").reset_index(drop=True)
    return union, int(dup.sum())


def _cell_training_centroids(small_train: pd.DataFrame) -> list[dict]:
    idx = cell_index(small_train["lat"].values)
    out = []
    for k, name in enumerate(CELL_NAMES):
        sub = small_train[idx == k]
        if sub.empty:
            lo, hi = CELL_EDGES[k], CELL_EDGES[k + 1]
            out.append({"cell": name, "lat": float((lo + hi) / 2.0),
                        "lon": float((BBOX["min_lon"] + BBOX["max_lon"]) / 2.0), "n_train": 0})
        else:
            out.append({"cell": name, "lat": float(sub["lat"].median()),
                        "lon": float(sub["lon"].median()), "n_train": int(len(sub))})
    return out


def _cell_window_counts(times: np.ndarray, cell_mask: np.ndarray, starts: pd.DatetimeIndex,
                        window_days: float) -> np.ndarray:
    t = pd.to_datetime(pd.Series(times), utc=True).dt.tz_convert(None).to_numpy(dtype="datetime64[ns]")
    out = np.zeros(len(starts), int)
    for i, start in enumerate(starts):
        s = np.datetime64(pd.Timestamp(start).tz_convert(None))
        e = s + np.timedelta64(int(round(window_days * 86400)), "s")
        out[i] = int(((t >= s) & (t < e) & cell_mask).sum())
    return out


def _method_calibration() -> tuple[list[dict], dict]:
    rows = []
    for mw in (5.5, 6.0, 6.5, 7.0):
        mt = moment_tensor(45.0, 12.0, 90.0, mw)
        radius = source_radius_km(mw)
        min_r = max(FAR_FIELD_MIN_KM, MIN_RADIUS_FACTOR * radius)
        for r_km in (10.0, 20.0, 30.0, 50.0, 100.0):
            if r_km < min_r:
                continue
            src = np.array([0.0, 0.0, 15000.0])
            rec = np.array([r_km * 1000.0, 0.0, 15000.0])
            c = static_cfs(mt, src, rec, (45.0, 12.0, 90.0))
            rows.append({"mw": mw, "distance_km": r_km, "source_radius_km": round(radius, 3),
                         "min_far_field_km": round(min_r, 3),
                         "tau_bar": round(c["tau_bar"], 6), "sigma_n_bar": round(c["sigma_n_bar"], 6),
                         "cfs_bar": round(c["cfs_bar"], 6)})
    reach = {}
    for mw in (5.5, 6.0, 6.5, 7.0):
        mt = moment_tensor(45.0, 12.0, 90.0, mw)
        radius = source_radius_km(mw)
        min_r = max(FAR_FIELD_MIN_KM, MIN_RADIUS_FACTOR * radius)
        last = None
        for r_km in np.arange(min_r, FAR_FIELD_MAX_KM + 0.1, 1.0):
            c = static_cfs(mt, np.array([0.0, 0.0, 15000.0]),
                           np.array([r_km * 1000.0, 0.0, 15000.0]), (45.0, 12.0, 90.0))
            if abs(c["cfs_bar"]) >= 0.10:
                last = float(r_km)
            else:
                break
        reach[str(mw)] = last
    mt = moment_tensor(45.0, 12.0, 90.0, 7.0)
    cube = []
    for r_km in (20.0, 40.0, 80.0):
        c = static_cfs(mt, np.array([0.0, 0.0, 15000.0]),
                       np.array([r_km * 1000.0, 0.0, 15000.0]), (45.0, 12.0, 90.0))
        cube.append(c["cfs_bar"] * (r_km * 1000.0) ** 3)
    return rows, {"distance_for_0p1_bar_km": reach,
                  "inverse_cube_ratio": float(max(cube) / min(cube)) if min(cube) else None}


def _sign_stability() -> dict:
    """Synthetic calibration of the sign gate; NOT a real source-receiver result."""
    sources = (("thrust", 45.0, 12.0, 90.0, 6.5),
               ("strike_slip", 0.0, 90.0, 0.0, 6.5),
               ("normal", 45.0, 45.0, -90.0, 6.5))
    src = np.array([0.0, 0.0, 15000.0])
    rec = np.array([20000.0, 0.0, 15000.0])
    receiver = (45.0, 12.0, 90.0)
    rows = []
    for name, strike, dip, rake, mw in sources:
        mt = moment_tensor(strike, dip, rake, mw)
        base = static_cfs(mt, src, rec, receiver)["cfs_bar"]
        perturbed = []
        for ds in (-20.0, 20.0):
            perturbed.append((receiver[0] + ds, receiver[1], receiver[2], MU_PRIME, NU, (0.0, 0.0, 0.0)))
        for dd in (-10.0, 10.0):
            perturbed.append((receiver[0], receiver[1] + dd, receiver[2], MU_PRIME, NU, (0.0, 0.0, 0.0)))
        for dr in (-20.0, 20.0):
            perturbed.append((receiver[0], receiver[1], receiver[2] + dr, MU_PRIME, NU, (0.0, 0.0, 0.0)))
        for mup in MU_PRIME_RANGE:
            perturbed.append((receiver[0], receiver[1], receiver[2], mup, NU, (0.0, 0.0, 0.0)))
        for nu in NU_RANGE:
            perturbed.append((receiver[0], receiver[1], receiver[2], MU_PRIME, nu, (0.0, 0.0, 0.0)))
        for dx in (-LOCATION_SIGMA_KM, LOCATION_SIGMA_KM):
            perturbed.append((receiver[0], receiver[1], receiver[2], MU_PRIME, NU, (dx * 1000.0, 0.0, 0.0)))
        for dy in (-LOCATION_SIGMA_KM, LOCATION_SIGMA_KM):
            perturbed.append((receiver[0], receiver[1], receiver[2], MU_PRIME, NU, (0.0, dy * 1000.0, 0.0)))
        for dz in (-5000.0, 5000.0):
            perturbed.append((receiver[0], receiver[1], receiver[2], MU_PRIME, NU, (0.0, 0.0, dz)))
        stable = 0
        total = 0
        for p_strike, p_dip, p_rake, mup, nu, off in perturbed:
            plane = (p_strike, p_dip, p_rake)
            val = static_cfs(mt, src + np.asarray(off), rec, plane, mu_prime=mup, nu=nu)["cfs_bar"]
            if abs(base) < 1e-9:
                continue
            total += 1
            stable += int(np.sign(val) == np.sign(base))
        opp = static_cfs(mt, src, rec, (receiver[0], receiver[1], receiver[2] + 180.0))["cfs_bar"]
        rows.append({"source": name, "base_cfs_bar": round(base, 6),
                     "perturbations": total, "sign_stable": stable,
                     "stable_share": round(stable / total, 4) if total else None,
                     "opposite_receiver_rake_sign_same": bool(np.sign(opp) == np.sign(base))})
    vals = [r["stable_share"] for r in rows if r["stable_share"] is not None]
    return {"rows": rows,
            "synthetic_stable_share": float(np.mean(vals)) if vals else None,
            "real_evaluable_pairs": 0,
            "real_stable_share": None,
            "note": "Synthetic calibration only. With zero full focal tensors there are zero real evaluable pairs."}


def _rotated_placebo() -> dict:
    mt = moment_tensor(45.0, 12.0, 90.0, 6.5)
    src = np.array([0.0, 0.0, 15000.0])
    rec = np.array([20000.0, 0.0, 15000.0])
    plane = (45.0, 12.0, 90.0)
    base = static_cfs(mt, src, rec, plane)["cfs_bar"]
    rows = []
    for angle in (45.0, 90.0, 180.0, 270.0):
        val = static_cfs(rotate_moment_vertical(mt, angle), src, rec, plane)["cfs_bar"]
        rows.append({"rotation_deg": angle, "cfs_bar": round(val, 6),
                     "same_sign": bool(np.sign(val) == np.sign(base)),
                     "abs_ratio": round(abs(val) / abs(base), 6) if base else None})
    return {"base_cfs_bar": round(base, 6), "rows": rows,
            "sign_agreement_share": float(np.mean([r["same_sign"] for r in rows]))}


def _cell_audit(small: pd.DataFrame, small_clean: pd.DataFrame, comcat_box: pd.DataFrame,
                sources: pd.DataFrame, centroids: list[dict]) -> tuple[list[dict], dict]:
    starts = pd.date_range("1990-01-01", "2026-10-01", freq="7D", tz="UTC")
    out = []
    for k, c in enumerate(centroids):
        mask = cell_index(small["lat"].values) == k
        mask_clean = cell_index(small_clean["lat"].values) == k
        n_all = int(mask.sum())
        n_clean = int(mask_clean.sum())
        counts21 = _cell_window_counts(small_clean.loc[mask_clean, "observed_at"].values,
                                       np.ones(n_clean, bool), starts, 21.0) if n_clean else np.zeros(len(starts), int)
        taint = np.zeros(n_clean, bool)
        if n_clean and len(comcat_box):
            st = pd.to_datetime(small_clean.loc[mask_clean, "observed_at"], utc=True).dt.tz_convert(None).to_numpy(dtype="datetime64[ns]")
            slat = small_clean.loc[mask_clean, "lat"].values
            slon = small_clean.loc[mask_clean, "lon"].values
            mt = pd.to_datetime(comcat_box["observed_at"], utc=True).dt.tz_convert(None).to_numpy(dtype="datetime64[ns]")
            mlat = comcat_box["lat"].values; mlon = comcat_box["lon"].values
            for i in range(n_clean):
                d = haversine_km(slat[i], slon[i], mlat, mlon)
                dt = (st[i] - mt) / np.timedelta64(1, "D")
                taint[i] = bool(((d <= AFTERSHOCK_TAINT_KM) & (dt >= 0) & (dt <= AFTERSHOCK_TAINT_DAYS)).any())
        if len(sources):
            d_cent = haversine_km(c["lat"], c["lon"], sources["lat"].values, sources["lon"].values)
            in_band = cell_index(sources["lat"].values) == k
            near = sources[(in_band | (d_cent <= AFTERSHOCK_TAINT_KM))].copy()
        else:
            near = sources.copy()
        out.append({
            "cell": c["cell"], "lat": c["lat"], "lon": c["lon"], "n_train": c["n_train"],
            "small_all_1990plus": n_all, "small_clean_1990plus": n_clean,
            "small_clean_2020plus": int((pd.to_datetime(small_clean.loc[mask_clean, "observed_at"], utc=True) >= "2020-01-01").sum()) if n_clean else 0,
            "rate_per_day_clean": float(n_clean / max(1.0, (pd.Timestamp("2026-10-01", tz="UTC") - pd.Timestamp("1990-01-01", tz="UTC")).total_seconds() / 86400.0)),
            "weeks_21d": int(len(counts21)), "median_21d": float(np.median(counts21)),
            "p10_21d": float(np.percentile(counts21, 10)),
            "share_21d_ge5": float((counts21 >= 5).mean()),
            "share_21d_ge10": float((counts21 >= 10).mean()),
            "aftershock_tainted_share": float(taint.mean()) if n_clean else 0.0,
            "near_sources_1990plus": int(len(near)),
            "near_source_episodes": int(independent_mask(near, SOURCE_DECLUSTER_SPACE_KM,
                                                         SOURCE_DECLUSTER_TIME_DAYS).sum()) if len(near) else 0,
        })
    return out, {"weeks": int(len(starts)),
                 "cells_with_any_21d_ge5": int(sum(1 for row in out if row["share_21d_ge5"] > 0))}


def _suppression_upper_bound(small_clean: pd.DataFrame, sources: pd.DataFrame,
                             comcat_box: pd.DataFrame, centroids: list[dict]) -> dict:
    """Generous upper bound: every nearby M6+ source is allowed to suppress the cell.

    This is not a signed-CFS result.  It asks whether the sample could ever reach
    the 30-episode gate if tensors existed and every M6+ source produced a shadow.
    """
    t = pd.to_datetime(small_clean["observed_at"], utc=True).dt.tz_convert(None).to_numpy(dtype="datetime64[ns]")
    cells = cell_index(small_clean["lat"].values)
    rows = []
    for k, c in enumerate(centroids):
        m = cells == k
        if not m.any():
            rows.append({"cell": c["cell"], "near_sources": 0, "candidate_episodes": 0,
                         "both_pre_post_ge3": 0, "aftershock_tainted": 0})
            continue
        st = t[m]
        d_cent = haversine_km(c["lat"], c["lon"], sources["lat"].values, sources["lon"].values)
        near = sources[(cell_index(sources["lat"].values) == k) | (d_cent <= AFTERSHOCK_TAINT_KM)].copy()
        near = near[near["mw"] >= 6.0].reset_index(drop=True)
        cand = 0; both = 0; tainted = 0; both_untainted = 0
        for _, row in near.iterrows():
            t0 = np.datetime64(pd.Timestamp(row["observed_at"]).tz_convert(None))
            pre = int(((st >= t0 - np.timedelta64(14, "D")) & (st < t0)).sum())
            post = int(((st >= t0) & (st < t0 + np.timedelta64(14, "D"))).sum())
            cand += 1
            ok = bool(pre >= G4_MIN_PRE_EVENTS and post >= G4_MIN_POST_EVENTS)
            both += int(ok)
            is_tainted = False
            if len(comcat_box):
                d = haversine_km(row["lat"], row["lon"], comcat_box["lat"].values, comcat_box["lon"].values)
                mt = pd.to_datetime(comcat_box["observed_at"], utc=True).dt.tz_convert(None).to_numpy(dtype="datetime64[ns]")
                dt = (mt - t0) / np.timedelta64(1, "D")
                is_tainted = bool(((d <= AFTERSHOCK_TAINT_KM) & (dt > 0) & (dt <= AFTERSHOCK_TAINT_DAYS)).any())
            tainted += int(is_tainted)
            both_untainted += int(ok and not is_tainted)
        rows.append({"cell": c["cell"], "near_sources": int(len(near)),
                     "candidate_episodes": cand, "both_pre_post_ge3": both,
                     "both_pre_post_ge3_untainted": both_untainted,
                     "aftershock_tainted": tainted})
    return {"per_cell": rows,
            "candidate_episodes": int(sum(r["candidate_episodes"] for r in rows)),
            "both_pre_post_ge3": int(sum(r["both_pre_post_ge3"] for r in rows)),
            "both_pre_post_ge3_untainted": int(sum(r["both_pre_post_ge3_untainted"] for r in rows)),
            "aftershock_tainted": int(sum(r["aftershock_tainted"] for r in rows)),
            "observed_signed_episodes": 0,
            "evaluable_signed_episodes": 0,
            "note": "Upper bound assumes every M6+ source suppresses its cell; no sign is computed."}


def run(out_dir: Path, protocol: dict) -> dict:
    log = []
    def say(msg: str) -> None:
        log.append(msg)
        print(msg)

    comcat = _parse_dates(_read_parquet(ROOT / protocol["inputs"]["usgs.comcat"]["path"]))
    geonet = _parse_dates(_read_parquet(ROOT / protocol["inputs"]["geonet.fdsn"]["path"]))
    gcmt = _parse_dates(_read_parquet(ROOT / protocol["inputs"]["gcmt.cmt"]["path"]))
    geonet_cmt = _parse_dates(_read_parquet(ROOT / protocol["inputs"]["geonet.cmt"]["path"]))
    for frame in (comcat, geonet):
        frame["magnitude"] = pd.to_numeric(frame["magnitude"], errors="coerce")
    for frame in (gcmt, geonet_cmt):
        frame["mw"] = pd.to_numeric(frame["mw"], errors="coerce")
        frame["rake"] = pd.to_numeric(frame["rake"], errors="coerce")

    comcat_box = comcat[in_box(comcat)].copy()
    geonet_box = geonet[in_box(geonet)].copy()
    gcmt_box = gcmt[in_box(gcmt)].copy()
    geonet_cmt_box = geonet_cmt[in_box(geonet_cmt)].copy()
    say(f"loaded rows: comcat={len(comcat)} geonet={len(geonet)} gcmt={len(gcmt)} geonet_cmt={len(geonet_cmt)}")
    say(f"in-box rows: comcat={len(comcat_box)} geonet={len(geonet_box)} gcmt={len(gcmt_box)} geonet_cmt={len(geonet_cmt_box)}")

    gcmt_mech = mechanism_completeness(gcmt_box)
    geonet_mech = mechanism_completeness(geonet_cmt_box)
    all_cmt = pd.concat([gcmt_box, geonet_cmt_box], ignore_index=True, sort=False)
    all_mech = mechanism_completeness(all_cmt)
    gcmt_lag = availability_lag_days(gcmt_box)
    geonet_lag = availability_lag_days(geonet_cmt_box)
    vintage_cols = [c for c in ("version", "vintage", "catalog_version", "first_available_at",
                                "product_version") if c in all_cmt.columns]
    observed_vintage_share = 0.0
    if vintage_cols:
        for col in vintage_cols:
            observed_vintage_share = max(observed_vintage_share,
                                         float(pd.to_numeric(all_cmt[col], errors="coerce").notna().mean()))
    modeled_share = 0.0
    if len(gcmt_box):
        av = pd.to_datetime(gcmt_box["available_at"], utc=True, errors="coerce")
        modeled_share = max(modeled_share, float(((av.dt.day == 1) & (av.dt.hour == 0)).mean()))
    if len(geonet_cmt_box):
        modeled_share = max(modeled_share, geonet_lag.get("share_exact_7d", 0.0))

    mechanism = {
        "gcmt": gcmt_mech, "geonet_cmt": geonet_mech, "all_cmt": all_mech,
        "full_tensor_share": all_mech["full_tensor_share"],
        "tensor_columns_present": all_mech["tensor_columns_present"],
        "observed_vintage_columns": vintage_cols,
        "ingest_schema_note": ("src/eqpred/ingest/cmt.py parses the 12 NDK moment components to compute Mw "
                               "but persists only rake; src/eqpred/ingest/geonet_mt.py persists only rake1. "
                               "Full tensors exist in the upstream products but are not stored locally."),
    }
    availability = {
        "gcmt": gcmt_lag, "geonet_cmt": geonet_lag,
        "observed_vintage_share": observed_vintage_share,
        "modeled_clock_share": modeled_share,
        "max_lag_days": G2_MAX_LAG_DAYS,
        "note": ("GCMT available_at is month-start and GeoNet CMT is origin+7 d; both are modelled "
                 "availability clocks, not archived first-report vintages."),
    }
    say(f"mechanism full tensor share: {mechanism['full_tensor_share']:.3f}; "
        f"GCMT lag median {gcmt_lag['median']} d; GeoNet CMT lag median {geonet_lag['median']} d")

    g_src = gcmt_box[(gcmt_box["mw"] >= SOURCE_FLOOR) & (gcmt_box["observed_at"] >= SOURCE_START)].copy()
    e_src = geonet_cmt_box[(geonet_cmt_box["mw"] >= SOURCE_FLOOR) & (geonet_cmt_box["observed_at"] >= SOURCE_START)].copy()
    sources, matched = _dedupe_cmt(g_src, e_src)
    sources = sources.sort_values("observed_at").reset_index(drop=True)
    src_episodes = independent_mask(sources, SOURCE_DECLUSTER_SPACE_KM, SOURCE_DECLUSTER_TIME_DAYS) if len(sources) else np.array([], bool)
    thrust = (sources["rake"] >= 45.0) & (sources["rake"] <= 135.0)
    m6 = sources["mw"] >= 6.0
    m65 = sources["mw"] >= 6.5
    sources_summary = {
        "gcmt_m5": int(len(g_src)), "geonet_cmt_m5": int(len(e_src)),
        "matched_geonet_to_gcmt": matched, "union": int(len(sources)),
        "gcmt_only": int(len(g_src) - matched), "geonet_only": int(len(e_src) - matched),
        "independent_episodes": int(src_episodes.sum()) if len(src_episodes) else 0,
        "thrust_rake_45_135": int(thrust.sum()), "m6_plus": int(m6.sum()),
        "m6_plus_independent": int(independent_mask(sources[m6].reset_index(drop=True), SOURCE_DECLUSTER_SPACE_KM, SOURCE_DECLUSTER_TIME_DAYS).sum()) if m6.any() else 0,
        "m65_plus": int(m65.sum()),
        "m6_plus_thrust": int((m6 & thrust).sum()),
        "per_year": float(len(sources) / 36.0),
    }
    say(f"sources: union={sources_summary['union']} independent={sources_summary['independent_episodes']} "
        f"thrust={sources_summary['thrust_rake_45_135']} M6+={sources_summary['m6_plus']}")

    small = geonet_box[(geonet_box["magnitude"] >= SMALL_FLOOR) & (geonet_box["depth_km"] <= SMALL_DEPTH_MAX)
                       & (geonet_box["observed_at"] >= CELL_TRAIN_START)].copy()
    small_train = small[(small["observed_at"] >= CELL_TRAIN_START) & (small["observed_at"] < CELL_TRAIN_END)]
    centroids = _cell_training_centroids(small_train)
    keep_small = causal_declutter_mask(small["observed_at"], small["lat"], small["lon"],
                                       small["magnitude"], DECLUSTER_SPACE_KM, DECLUSTER_TIME_DAYS)
    small_clean = small[keep_small].copy()
    comcat_m5 = comcat_box[comcat_box["magnitude"] >= MAGNITUDE_FLOOR].copy()
    cells, cell_meta = _cell_audit(small, small_clean, comcat_m5, sources, centroids)
    say(f"cells: {[(r['cell'], r['small_clean_1990plus'], round(r['share_21d_ge5'], 3)) for r in cells]}")

    calib_rows, calib = _method_calibration()
    sign = _sign_stability()
    placebo = _rotated_placebo()
    supp_ub = _suppression_upper_bound(small_clean, sources, comcat_m5, centroids)

    audit = {
        "mechanism": {"full_tensor_share": mechanism["full_tensor_share"]},
        "availability": {"observed_vintage_share": observed_vintage_share,
                         "median_lag_days": max(v for v in (gcmt_lag["median"], geonet_lag["median"])
                                                if v is not None) if (gcmt_lag["median"] is not None or geonet_lag["median"] is not None) else None},
        "sign": {"evaluable_pairs": 0, "stable_share": None},
        "suppression": {"observed_episodes": 0},
        "comparison": {"evaluable_share": 0.0},
        "sample": {"eligible_windows": 0},
    }
    gate_eval = evaluate_gates(audit)
    verdict = {
        "status": "NO-GO" if not gate_eval["all_pass"] else "GO",
        "classification": ("inconclusive / measurement-blocked, not a scientific negative"
                           if not gate_eval["all_pass"] else "feasible; locked retrospective may run"),
        "first_failed_gate": gate_eval["first_failed"],
        "stop_stage": ("mechanism tensor availability" if gate_eval["first_failed"] == "G1_mechanism"
                       else "see first_failed_gate"),
        "association_attempted": False,
        "forecast_diagnostic_run": False,
        "independent_blockers": [
            f"G1: {mechanism['full_tensor_share']:.1%} of CMT records carry strike/dip (need {G1_TENSOR_SHARE:.0%})",
            f"G2: {observed_vintage_share:.1%} of records carry an observed availability vintage (need {G2_OBSERVED_VINTAGE_SHARE:.0%}); "
            f"GCMT median lag {gcmt_lag['median']} d, GeoNet CMT {geonet_lag['median']} d",
            f"G4 upper bound: {supp_ub['both_pre_post_ge3']} cell-source episodes with >=3 pre and post small events from M6+ sources, "
            f"of which {supp_ub['both_pre_post_ge3_untainted']} are not aftershock-tainted; "
            f"{supp_ub['observed_signed_episodes']} signed/observed episodes",
            f"target power at RR 2.0 is {POWER_AT_RR2:.3f} (phase 0), below 0.80",
        ],
    }
    say(f"gates: {[(k, v['passed']) for k, v in gate_eval['gates'].items()]}")
    say(f"verdict: {verdict['status']} at {verdict['first_failed_gate']}; association_attempted=False")

    results = {
        "audit_version": AUDIT_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["branch", "--show-current"]),
        "protocol_sha256": protocol["declaration_sha256"],
        "target": protocol["fixed_target"],
        "inputs": protocol["inputs"],
        "inventory": {
            "usgs.comcat": _frame_summary(comcat_box, "magnitude", "usgs.comcat"),
            "geonet.fdsn": _frame_summary(geonet_box, "magnitude", "geonet.fdsn"),
            "gcmt.cmt": _frame_summary(gcmt_box, "mw", "gcmt.cmt"),
            "geonet.cmt": _frame_summary(geonet_cmt_box, "mw", "geonet.cmt"),
        },
        "mechanism": mechanism,
        "availability": availability,
        "sources": sources_summary,
        "cells": cells,
        "cell_meta": cell_meta,
        "method_calibration": calib_rows,
        "method_summary": calib,
        "sign_stability": sign,
        "rotated_placebo": placebo,
        "suppression_upper_bound": supp_ub,
        "gates": gate_eval,
        "verdict": verdict,
        "association": None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "execution.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame(calib_rows).to_csv(out_dir / "method_calibration.csv", index=False)
    pd.DataFrame(sign["rows"]).to_csv(out_dir / "sign_stability.csv", index=False)
    pd.DataFrame(placebo["rows"]).assign(base_cfs_bar=placebo["base_cfs_bar"]).to_csv(
        out_dir / "rotated_placebo.csv", index=False)
    pd.DataFrame(supp_ub["per_cell"]).to_csv(out_dir / "suppression_upper_bound.csv", index=False)
    pd.DataFrame(cells).to_csv(out_dir / "cells.csv", index=False)
    pd.DataFrame([{"gate": k, **v} for k, v in gate_eval["gates"].items()]).to_csv(
        out_dir / "gates.csv", index=False)
    rows = []
    for name, meta in (("gcmt.cmt", mechanism["gcmt"]), ("geonet.cmt", mechanism["geonet_cmt"]),
                       ("all_cmt", mechanism["all_cmt"])):
        rows.append({"frame": name, **meta})
    pd.DataFrame(rows).to_csv(out_dir / "mechanism_completeness.csv", index=False)
    rows = []
    for name, meta in (("gcmt.cmt", gcmt_lag), ("geonet.cmt", geonet_lag)):
        rows.append({"frame": name, **meta})
    pd.DataFrame(rows).to_csv(out_dir / "availability.csv", index=False)
    _write_summary_md(out_dir, results)
    manifest = {
        "audit_version": AUDIT_VERSION,
        "protocol_sha256": protocol["declaration_sha256"],
        "inputs": protocol["inputs"],
        "code": protocol["code"],
        "code_sha256": {protocol["code"]["script"]: sha256_file(ROOT / protocol["code"]["script"]),
                        protocol["code"]["tests"]: sha256_file(ROOT / protocol["code"]["tests"])},
        "python": sys.version,
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["branch", "--show-current"]),
        "network_bytes_downloaded": 0,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _write_checksums(out_dir)
    _append_index(out_dir, results)
    return results


def _write_summary_md(out_dir: Path, r: dict) -> None:
    g = r["gates"]["gates"]
    lines = [
        "# Hikurangi-7 stress-shadow reactivation feasibility (v1)",
        "",
        f"**Verdict: {r['verdict']['status']} — {r['verdict']['classification']}.**",
        "",
        f"- First failed gate: `{r['verdict']['first_failed_gate']}` ({r['verdict']['stop_stage']})",
        f"- Association attempted: **{r['verdict']['association_attempted']}**",
        f"- Forecast diagnostic run: **{r['verdict']['forecast_diagnostic_run']}**",
        f"- Protocol SHA-256: `{r.get('protocol_sha256', '')}`",
        "",
        "## Why it stopped",
        "",
        *[f"- {x}" for x in r["verdict"]["independent_blockers"]],
        "",
        "## Mechanism inventory",
        "",
        "| frame | rows | rake | strike+dip | full tensor | full share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, key in (("gcmt.cmt", "gcmt"), ("geonet.cmt", "geonet_cmt"), ("all CMT", "all_cmt")):
        m = r["mechanism"][key]
        lines.append(f"| {name} | {m['n']} | {m['has_rake']} | {m['has_strike_dip']} | "
                     f"{m['full_tensor']} | {m['full_tensor_share']:.1%} |")
    lines += [
        "",
        "## Availability clocks (days)",
        "",
        "| frame | n | median | p90 | max | share <=7 d | exact 7 d |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in (("GCMT", "gcmt"), ("GeoNet CMT", "geonet_cmt")):
        a = r["availability"][key]
        lines.append(f"| {name} | {a['n']} | {a['median']} | {a['p90']} | {a['max']} | "
                     f"{a['share_le_7d']:.1%} | {a['share_exact_7d']:.1%} |")
    lines += [
        "",
        "## Candidate sources (M5.0+, in box, 1990+)",
        "",
        f"- GCMT {r['sources']['gcmt_m5']}, GeoNet CMT {r['sources']['geonet_cmt_m5']}, "
        f"matched {r['sources']['matched_geonet_to_gcmt']}, union {r['sources']['union']}",
        f"- Independent episodes: {r['sources']['independent_episodes']}",
        f"- Thrust rake 45-135 deg: {r['sources']['thrust_rake_45_135']}; "
        f"M6+: {r['sources']['m6_plus']} ({r['sources']['m6_plus_independent']} independent); "
        f"M6+ thrust: {r['sources']['m6_plus_thrust']}",
        "",
        "## Fixed cells",
        "",
        "| cell | lat | lon | small 1990+ | clean 1990+ | median 21 d | >=5 share | tainted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in r["cells"]:
        lines.append(f"| {c['cell']} | {c['lat']:.2f} | {c['lon']:.2f} | {c['small_all_1990plus']} | "
                     f"{c['small_clean_1990plus']} | {c['median_21d']:.1f} | {c['share_21d_ge5']:.1%} | "
                     f"{c['aftershock_tainted_share']:.1%} |")
    lines += [
        "",
        "## Gates",
        "",
        "| gate | passed | value | threshold |",
        "|---|---|---|---|",
    ]
    for k, v in g.items():
        lines.append(f"| {k} | {v['passed']} | {v['value']} | {v['threshold']} |")
    lines += [
        "",
        "## Method calibration (M6.5 thrust, receiver on the same plane)",
        "",
        "| distance km | tau bar | sigma_n bar | CFS bar |",
        "|---|---:|---:|---:|",
    ]
    for row in r["method_calibration"]:
        if row["mw"] == 6.5:
            lines.append(f"| {row['distance_km']} | {row['tau_bar']} | {row['sigma_n_bar']} | {row['cfs_bar']} |")
    lines += [
        "",
        f"- Inverse-cube ratio (20/40/80 km): {r['method_summary']['inverse_cube_ratio']}",
        f"- Distance at which |CFS| drops below 0.10 bar: {r['method_summary']['distance_for_0p1_bar_km']}",
        f"- Synthetic sign-stability share: {r['sign_stability']['synthetic_stable_share']}; "
        f"real evaluable pairs: {r['sign_stability']['real_evaluable_pairs']}",
        f"- Rotated +90 deg placebo sign agreement: {r['rotated_placebo']['sign_agreement_share']:.1%}",
        "",
        "## Suppression upper bound (not a signed result)",
        "",
        f"- Candidate M6+ cell-source episodes: {r['suppression_upper_bound']['candidate_episodes']}",
        f"- Episodes with >=3 pre and >=3 post small events: {r['suppression_upper_bound']['both_pre_post_ge3']}",
        f"- Of those, not aftershock-tainted: {r['suppression_upper_bound']['both_pre_post_ge3_untainted']}",
        f"- Aftershock-tainted episodes: {r['suppression_upper_bound']['aftershock_tainted']}",
        f"- Signed/observed suppression episodes: {r['suppression_upper_bound']['observed_signed_episodes']}",
        "",
        "No outcome association, AUC, Brier score or hit count was computed.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_checksums(out_dir: Path) -> None:
    rows = {}
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != "checksums.json":
            rows[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    (out_dir / "checksums.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")


def _append_index(out_dir: Path, results: dict) -> None:
    index = OUT / "index.jsonl"
    entry = {
        "run": out_dir.name,
        "utc": results["generated_utc"],
        "git_head": results.get("git_head"),
        "verdict": results["verdict"]["status"],
        "first_failed_gate": results["verdict"]["first_failed_gate"],
        "association_attempted": False,
    }
    with open(index, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


# ---------------------------------------------------------------- verify
def verify_run(out_dir: Path) -> int:
    ok = True
    protocol = load_protocol()
    print(f"protocol hash OK: {protocol['declaration_sha256']}")
    results_path = out_dir / "results.json"
    if not results_path.exists():
        print("MISSING results.json")
        return 1
    r = json.loads(results_path.read_text(encoding="utf-8"))
    checks = [
        ("association not attempted", r["verdict"]["association_attempted"] is False),
        ("forecast diagnostic not run", r["verdict"]["forecast_diagnostic_run"] is False),
        ("gates not all passed", r["gates"]["all_pass"] is False),
        ("mechanism full tensor share is zero", float(r["mechanism"]["full_tensor_share"]) == 0.0),
        ("no association payload", r.get("association") is None),
        ("protocol hash recorded", r.get("protocol_sha256") == protocol["declaration_sha256"]),
        ("first failed gate recorded",
         r["verdict"]["first_failed_gate"] == r["gates"]["first_failed"]),
    ]
    for label, cond in checks:
        print(f"{'PASS' if cond else 'FAIL'}: {label}")
        ok &= bool(cond)
    cpath = out_dir / "checksums.json"
    if cpath.exists():
        stored = json.loads(cpath.read_text(encoding="utf-8"))
        for name, meta in stored.items():
            path = out_dir / name
            same = path.exists() and sha256_file(path) == meta["sha256"]
            print(f"{'PASS' if same else 'FAIL'}: checksum {name}")
            ok &= bool(same)
    else:
        print("FAIL: checksums.json missing")
        ok = False
    print("VERIFY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ------------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-protocol", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.emit_protocol:
        OUT.mkdir(parents=True, exist_ok=True)
        decl = build_protocol()
        digest = write_protocol(OUT, decl)
        print(f"protocol written: {PROTOCOL} sha256={digest}")
        return 0
    if args.run:
        protocol = load_protocol()
        git = _git(["rev-parse", "--short", "HEAD"]) or "nogit"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = OUT / "runs" / f"{stamp}-{git}"
        if run_dir.exists():
            raise SystemExit(f"run directory already exists: {run_dir}")
        run(run_dir, protocol)
        print(f"run written: {run_dir}")
        return 0
    if args.verify:
        runs = sorted((OUT / "runs").glob("*")) if (OUT / "runs").exists() else []
        if not runs:
            raise SystemExit("no run directories")
        return verify_run(runs[-1])
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
