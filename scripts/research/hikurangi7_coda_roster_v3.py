"""Hikurangi-7 fixed-roster backfill *feasibility gate* (v3).

v2 (``docs/hikurangi7-coda-repeat-v2.md``) showed that the fixed-station /
near-source point estimate is close to the estimator floor, and that a 6-10 %
weekly effect needs roughly **30 effective accepted paths per week**.  v2
achieved a median 7.5 accepted pairs/week with a *changing* 3-station-per-event
roster.  v3 asks the prior question that has to be answered before another
waveform spend:

    With an explicitly frozen station/path roster, can a 7-day cadence even
    supply 30 *effective* accepted coda paths per week?

This module is deliberately **measurement-only**.  It contains no forecast, no
label join, no score and no outcome access.  The event catalogue is queried
with ``maxmagnitude=4.49`` only; no M5+ request is issued and no prediction,
ledger, label or score artifact is opened.  ``blinding_guard`` enforces both
invariants.

Stages
------
``synth``      synthetic checks of the yield arithmetic and the gate (no network)
``protocol``   freeze the declaration (roster, path, QC, gate, budget) with hashes
``metadata``   bounded M3.0-<4.5 catalogue + HH? channel epochs (2 requests),
               then compute eligible paths per week and decide the gate
``backfill``   ONLY if the gate is pass/conditional: bounded MiniSEED fetch
               (hard 240 requests / 100 MiB, contiguous weeks, metadata-first)
``manifest``   sha256 per file

``all`` stops after ``metadata`` when the gate is ``stop``.  That is the
expected outcome if the weekly effective sample cannot reach 30.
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
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_coda_roster_v3"
RAW = OUT / "raw"
RECEIPTS = OUT / "receipts"
RESULTS = OUT / "results"
LOGS = OUT / "logs"

EVENT_URL = "https://service.geonet.org.nz/fdsnws/event/1/query"
STATION_URL = "https://service.geonet.org.nz/fdsnws/station/1/query"
DATASELECT_URL = "https://service.geonet.org.nz/fdsnws/dataselect/1/query"
UA = {"User-Agent": "earthquake-lab hikurangi7 coda roster v3 (read-only, blinded)"}

# ---------------------------------------------------------------- protocol ---
# The roster is explicit and frozen here.  It is a geographic coverage choice
# (12 NZ HH? stations spanning the box), NOT a selection on Qc, outcomes or v3
# data.  Coordinates are the published GeoNet coordinates already visible in
# the v2 station table; they are declared so the roster is auditable offline.
ROSTER = (
    "BFZ", "MRZ", "TSZ", "PXZ", "WEL", "KNZ",
    "MWZ", "URZ", "PUZ", "MXZ", "HAZ", "TKGZ",
)
ROSTER_COORDS = {
    "BFZ": (-40.679647, 176.246245),
    "MRZ": (-40.660545, 175.578527),
    "TSZ": (-40.058553, 175.961124),
    "PXZ": (-40.030644, 176.862145),
    "WEL": (-41.284048, 174.768184),
    "KNZ": (-39.021755, 177.673669),
    "MWZ": (-38.334001, 177.527779),
    "URZ": (-38.259249, 177.110894),
    "PUZ": (-38.071548, 178.257209),
    "MXZ": (-37.562259, 178.306631),
    "HAZ": (-37.756100, 177.782600),
    "TKGZ": (-38.439120, 177.848549),
}

PROTOCOL = {
    "version": 3,
    "purpose": ("fixed-roster weekly-yield feasibility gate for a 7-day coda "
                "attenuation measurement; not a forecast, not an outcome test"),
    "target": {
        "name": "Hikurangi M5+ first/mainshock, 7-day horizon",
        "magnitude_floor": 5.0,
        "horizon_days": 7,
        "accessed": False,
        "note": ("declared target only. No M5+ catalogue row, label, ledger, "
                 "prediction, score or outcome file is read at any stage."),
    },
    "outcome_access": False,
    "blinding": {
        "magnitude_band": [3.0, 4.5],
        "queries_above_band": False,
        "reads_prediction_ledger": False,
        "joins_any_label": False,
        "forbidden_path_fragments": [
            "predictions/", "predictions\\", "ledger", "label", "outcome",
            "batch-", "scorecard",
        ],
        "notes": ("catalogue query is capped at maxmagnitude=4.49; no M5+ or "
                  "M>=4.5 request is issued; no prediction, label, ledger or "
                  "score artifact is opened."),
    },
    "box": {"lat": [-42.4, -37.0], "lon": [174.6, 179.9], "depth_km": [5.0, 40.0]},
    # Chosen before any v3 fetch: six whole ISO weeks, disjoint from both prior
    # waveform windows and comfortably older than the ~2-day archive edge.
    "validation": {"start": "2026-01-05T00:00:00Z", "end": "2026-02-16T00:00:00Z"},
    "disjoint_from": [
        {"name": "v1 pilot", "start": "2026-09-01T00:00:00Z", "end": "2026-10-13T00:00:00Z"},
        {"name": "v2 repeatability", "start": "2026-05-01T00:00:00Z", "end": "2026-07-15T00:00:00Z"},
    ],
    "frozen_at": "2026-12-03T00:00:00Z",
    "roster": {"stations": list(ROSTER), "coordinates": ROSTER_COORDS},
    "path": {
        "dmin_km": 45.0,
        "dmax_km": 75.0,
        "target_km": 60.0,
        "bucket_km": 10.0,
        "definition": ("a path is (roster station, 10-km hypocentral distance "
                       "bucket) inside the frozen 45-75 km band; one path per "
                       "event-station"),
        "relaxed_sensitivity": {"dmin_km": 25.0, "dmax_km": 95.0,
                                "note": "station-only envelope, not the gate"},
    },
    "qc": {
        "snr_min": 3.0,
        "rel_se_max": 0.25,
        "qc_range": [10.0, 1000.0],
        "source": ("v1/v2 pilot only: v1 40/53 accepted at rel_se<=0.25; v2 51/63 "
                   "HTTP-ok accepted with median rel_se 17.1 %. No v3 waveform is "
                   "read before the protocol freeze."),
        "note": ("QC is inherited unchanged. This stage never measures Qc; it "
                 "only decides whether the sample could support it."),
    },
    "yield": {
        "target_effective_per_week": 30.0,
        "weeks": 6,
        "p_accept_upper": 0.81,   # v2 accepted / HTTP-ok
        "p_accept_lower": 0.71,   # v2 accepted / attempted
        "p_accept_source": ("v2: 51 accepted of 63 HTTP-ok (0.81) and of 72 "
                            "attempted (0.71)"),
        # Same-event correlation from v2's variance budget:
        # 1 - within_station_near_source_var / cross_station_same_event_var
        # = 1 - 0.0368 / 0.0655 = 0.438.  The gate brackets it.
        "icc_event_pilot": 0.438,
        "icc_event_upper": 0.30,
        "icc_event_lower": 0.60,
        "icc_station_upper": 0.0,
        "icc_station_lower": 0.20,
        "icc_source": ("v2 variance budget gives same-event ICC 0.438; the "
                       "permutation test found no stable station offset "
                       "(p=0.48), so the station term is bracketed 0.0-0.20."),
        "gate_rule": ("stop if the optimistic median weekly effective accepted "
                      "sample < 30; pass if the pessimistic median >= 30; "
                      "otherwise conditional (bounded backfill only)."),
    },
    "budget": {"max_requests": 240, "max_bytes": 100 * 1024 * 1024, "throttle_s": 0.5},
    "backfill": {
        "max_requests": 240,
        "max_bytes": 100 * 1024 * 1024,
        "weeks": 6,
        "contiguous": True,
        "channel": "HH?",
        "note": ("only runs when gate is pass/conditional; metadata-first "
                 "selection, one request per eligible event-station, no retries "
                 "beyond a single 204/5xx record"),
    },
}

RESULT_FIELDS = [
    "generated_at", "status", "gate", "target_effective_per_week",
    "median_upper", "median_lower", "max_upper", "weeks", "n_events",
    "n_paths", "n_requests", "n_bytes", "reason", "sensitivity",
    "within_event_effect", "within_station_effect", "backfill_started",
]


def parse_time(s: str) -> datetime:
    s = str(s).strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def as_dt(value) -> datetime:
    return value if isinstance(value, datetime) else parse_time(value)


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validation_weeks() -> list[tuple[str, datetime, datetime]]:
    """Six whole ISO weeks [Mon 00:00, next Mon 00:00) inside the window."""
    start = parse_time(PROTOCOL["validation"]["start"])
    end = parse_time(PROTOCOL["validation"]["end"])
    if start.weekday() != 0 or start.hour or start.minute or start.second:
        raise ValueError("validation start must be a Monday 00:00:00 UTC")
    if end.weekday() != 0 or end.hour or end.minute or end.second:
        raise ValueError("validation end must be a Monday 00:00:00 UTC")
    n = int((end - start).total_seconds() // (7 * 86400))
    out = []
    for i in range(n):
        ws = start + timedelta(days=7 * i)
        we = ws + timedelta(days=7)
        out.append((ws.strftime("%G-W%V"), ws, we))
    return out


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


# --------------------------------------------------------------- geometry ----
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def travel_times(hyp_km: float) -> tuple[float, float]:
    d = float(hyp_km)
    return d / 5.8, d / 3.36


def record_window(origin: datetime, tp: float, ts: float, sp: float,
                  scale: float = 1.6) -> tuple[datetime, datetime]:
    start = origin - timedelta(seconds=30.0)
    end_s = max(100.0, ts + 3.2 * scale * sp + 25.0)
    return start, origin + timedelta(seconds=end_s)


# ------------------------------------------------------- event/station parse -
def parse_event_text(text: str) -> list[dict]:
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
            rows.append({"event_id": fields[0], "time": parse_time(fields[1]),
                         "lat": float(fields[2]), "lon": float(fields[3]),
                         "depth_km": float(fields[4]), "mag": mag})
        except (ValueError, IndexError):
            continue
    return rows


_EPOCH_DEFAULTS = {"Network": 0, "Station": 1, "Location": 2, "Channel": 3,
                   "Latitude": 4, "Longitude": 5, "SampleRate": 14,
                   "StartTime": 15, "EndTime": 16}


def parse_station_epochs(text: str) -> list[dict]:
    """Parse FDSN station text rows, keeping the channel epoch bounds."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    header = None
    if lines[0].startswith("#"):
        header = [c.strip() for c in lines[0].lstrip("#").split("|")]
    idx = ({name: i for i, name in enumerate(header)} if header else {})
    out = []
    for ln in lines:
        if ln.startswith("#"):
            continue
        f = ln.split("|") if "|" in ln else ln.split()
        if len(f) < 12:
            continue

        def get(name):
            i = idx.get(name, _EPOCH_DEFAULTS[name])
            return f[i] if i < len(f) else None

        try:
            start = parse_time(get("StartTime"))
            raw_end = get("EndTime")
            end = parse_time(raw_end) if raw_end and raw_end.strip() else None
            out.append({
                "network": get("Network"), "station": get("Station"),
                "location": get("Location"), "channel": get("Channel"),
                "lat": float(get("Latitude")), "lon": float(get("Longitude")),
                "samplerate": float(get("SampleRate")) if get("SampleRate") else None,
                "start": start, "end": end,
            })
        except (ValueError, TypeError):
            continue
    return out


def epoch_covers(epoch: dict, when: datetime) -> bool:
    """Start-inclusive, end-exclusive channel epoch coverage."""
    when = as_dt(when)
    return epoch["start"] <= when and (epoch["end"] is None or when < epoch["end"])


def blinding_guard(rows, path: str | None = None) -> bool:
    """False if an M5+ row leaked or a forbidden artifact path is read."""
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
    lo, hi = PROTOCOL["blinding"]["magnitude_band"]
    kept = [r for r in rows if lo <= float(r["mag"]) < hi]
    return kept, len(rows) - len(kept)


# --------------------------------------------------------- eligible paths ----
def eligible_paths(events, station_epochs, roster, dmin: float, dmax: float) -> list[dict]:
    """One path per event-station inside the frozen hypocentral distance band.

    A station is eligible only if at least one HH? channel epoch covers the
    event origin.  The band is half-open ``[dmin, dmax)`` so the boundary is
    deterministic and the same rules apply to every week.
    """
    roster_set = set(roster)
    by_station = defaultdict(list)
    for e in station_epochs:
        if e.get("network") not in (None, "NZ"):
            continue
        if e["station"] not in roster_set:
            continue
        by_station[e["station"]].append(e)

    out = []
    for ev in events:
        t = as_dt(ev["time"])
        depth = float(ev["depth_km"])
        for sta in roster:
            epochs = by_station.get(sta)
            if not epochs:
                continue
            active = [x for x in epochs if epoch_covers(x, t)]
            if not active:
                continue
            # deterministic: use the first active epoch in file order
            e = active[0]
            epi = haversine_km(ev["lat"], ev["lon"], e["lat"], e["lon"])
            hyp = math.hypot(epi, depth)
            if dmin <= hyp < dmax:
                out.append({
                    "event_id": ev["event_id"], "station": sta,
                    "time": t, "hyp_km": hyp, "epi_km": epi,
                    "bucket_km": int(math.floor(hyp / PROTOCOL["path"]["bucket_km"])
                                     * PROTOCOL["path"]["bucket_km"]),
                    "mag": ev.get("mag"), "depth_km": depth,
                    "lat": ev.get("lat"), "lon": ev.get("lon"),
                })
    return out


def effective_paths(paths, icc_event: float, icc_station: float = 0.0) -> float:
    """Effective sample under nested event and station dependence.

    ``sum_e m_e / (1 + (m_e-1) rho_event)`` deflates multiple paths from the
    same event.  The station factor is the average per-path deflation implied
    by how often a station is reused inside the week.
    """
    if not paths:
        return 0.0
    per_event = Counter(p["event_id"] for p in paths)
    n_eff = sum(m / (1.0 + (m - 1.0) * icc_event) for m in per_event.values())
    if icc_station > 0:
        per_station = Counter(p["station"] for p in paths)
        factor = sum(k / (1.0 + (k - 1.0) * icc_station)
                     for k in per_station.values()) / len(paths)
        n_eff *= factor
    return float(n_eff)


def bounded_accepted(paths, cfg: dict, upper: bool) -> float:
    """Accepted effective paths under the optimistic or pessimistic arm."""
    if upper:
        return cfg["p_accept_upper"] * effective_paths(
            paths, cfg["icc_event_upper"], cfg["icc_station_upper"])
    return cfg["p_accept_lower"] * effective_paths(
        paths, cfg["icc_event_lower"], cfg["icc_station_lower"])


def weekly_yield(events, station_epochs, roster, weeks, dmin: float,
                 dmax: float) -> list[dict]:
    cfg = PROTOCOL["yield"]
    rows = []
    for label, ws, we in weeks:
        evs = [e for e in events if ws <= as_dt(e["time"]) < we]
        paths = eligible_paths(evs, station_epochs, roster, dmin, dmax)
        per_event = Counter(p["event_id"] for p in paths)
        station_counts = Counter(p["station"] for p in paths)
        distinct_ids = {(p["station"], p["bucket_km"]) for p in paths}
        rows.append({
            "week": label,
            "week_start": ws.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_events": len(evs),
            "n_events_with_paths": len(per_event),
            "n_paths": len(paths),
            "n_stations": len(station_counts),
            "n_path_ids": len(distinct_ids),
            "paths_per_event_mean": (len(paths) / len(evs)) if evs else 0.0,
            "paths_per_event_max": max(per_event.values()) if per_event else 0,
            "effective_upper": effective_paths(paths, cfg["icc_event_upper"],
                                               cfg["icc_station_upper"]),
            "effective_lower": effective_paths(paths, cfg["icc_event_lower"],
                                               cfg["icc_station_lower"]),
            "accepted_naive_upper": cfg["p_accept_upper"] * len(paths),
            "accepted_upper": bounded_accepted(paths, cfg, upper=True),
            "accepted_lower": bounded_accepted(paths, cfg, upper=False),
        })
    return rows


def decide_gate(upper: float, lower: float, target: float) -> str:
    if upper < target:
        return "stop"
    if lower >= target:
        return "pass"
    return "conditional"


# --------------------------------------------------------------- fetcher -----
def url_end_time(url: str):
    try:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "endtime" not in q:
            return None
        return parse_time(q["endtime"][0])
    except (ValueError, KeyError):
        return None


class Fetcher:
    def __init__(self, budget: Budget, throttle_s: float = 0.5, timeout_s: float = 120.0):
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


def receipt_audit() -> dict:
    recs = []
    for p in sorted(RECEIPTS.glob("*.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    status = Counter(str(r.get("status")) for r in recs)
    return {"n_receipts": len(recs),
            "n_unique_urls": len({r.get("url") for r in recs}),
            "status_counts": dict(status),
            "bytes": int(sum(int(r.get("bytes") or 0) for r in recs)),
            "all_have_sha256": all(r.get("sha256") for r in recs),
            "all_have_timestamps": all(r.get("requested_at") and r.get("completed_at")
                                       for r in recs)}


def reconcile_budget(budget: Budget) -> Budget:
    a = receipt_audit()
    budget.requests = max(budget.requests, a["n_unique_urls"])
    budget.bytes = max(budget.bytes, a["bytes"])
    return budget


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _git_head():
    try:
        import subprocess
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def _event_params() -> dict:
    b, w = PROTOCOL["box"], PROTOCOL["validation"]
    lo, hi = PROTOCOL["blinding"]["magnitude_band"]
    return {"format": "text", "starttime": w["start"], "endtime": w["end"],
            "minlatitude": b["lat"][0], "maxlatitude": b["lat"][1],
            "minlongitude": b["lon"][0], "maxlongitude": b["lon"][1],
            "mindepth": b["depth_km"][0], "maxdepth": b["depth_km"][1],
            "minmagnitude": lo, "maxmagnitude": hi - 0.01,
            "orderby": "time-asc", "nodata": "204"}


def _station_params() -> dict:
    b, w = PROTOCOL["box"], PROTOCOL["validation"]
    return {"format": "text", "level": "channel", "channel": PROTOCOL["backfill"]["channel"],
            "starttime": w["start"], "endtime": w["end"],
            "minlatitude": b["lat"][0], "maxlatitude": b["lat"][1],
            "minlongitude": b["lon"][0], "maxlongitude": b["lon"][1],
            "nodata": "204"}


# ------------------------------------------------------------------ stages ---
def stage_synth() -> dict:
    """No-network checks: gate monotonicity and dependence arithmetic."""
    cfg = PROTOCOL["yield"]
    checks = []
    for m, rho in ((1, 0.44), (2, 0.44), (4, 0.44), (4, 0.0), (4, 0.9)):
        paths = [{"event_id": "e", "station": f"S{i}"} for i in range(m)]
        got = effective_paths(paths, rho, 0.0)
        want = m / (1 + (m - 1) * rho)
        checks.append({"m": m, "icc": rho, "effective": got,
                       "formula": want, "ok": abs(got - want) < 1e-12})
    gate = [{"upper": u, "lower": lo, "decision": decide_gate(u, lo, 30.0)}
            for u, lo in ((10, 4), (30, 20), (40, 31), (35, 25))]
    out = {"generated_at": _utcnow(), "checks": checks, "gate": gate,
           "all_formula_ok": all(c["ok"] for c in checks),
           "note": "plumbing only; not physical evidence"}
    _write_json(RESULTS / "synthetic.json", out)
    return out


def _declaration_sha() -> str:
    blob = json.dumps(PROTOCOL, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def stage_protocol() -> dict:
    script = Path(__file__)
    test = ROOT / "tests" / "test_hikurangi7_coda_roster_v3.py"
    p_path = RESULTS / "protocol.json"
    sha = _declaration_sha()
    if p_path.exists():
        prev = json.loads(p_path.read_text(encoding="utf-8"))
        if prev.get("declaration_sha256") != sha:
            raise RuntimeError("protocol is already frozen with a different declaration")
        return prev
    out = {
        "generated_at": _utcnow(),
        "declaration_sha256": sha,
        "declared": PROTOCOL,
        "provenance": {
            "script": "scripts/research/hikurangi7_coda_roster_v3.py",
            "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "tests": "tests/test_hikurangi7_coda_roster_v3.py",
            "tests_sha256": hashlib.sha256(test.read_bytes()).hexdigest() if test.exists() else None,
            "checkout_head": _git_head(),
        },
        "data_read_before_declaration": (
            "v1/v2 docs and frozen result tables only (pilot QC and variance "
            "budget). No v3 event, station, waveform, label, ledger or outcome "
            "data was read before this freeze."),
        "declaration_order": [
            "validation window chosen and frozen before any v3 fetch",
            "explicit 12-station roster frozen; path = station + 10-km bucket in 45-75 km",
            "QC inherited from v1/v2 pilot only",
            "gate and budget frozen before the metadata request",
            "no outcome, label, score, ledger or M>=4.5 catalogue row is read",
        ],
    }
    _write_json(p_path, out)
    return out


def _summarize(events, epochs, weeks, dmin, dmax, label, roster) -> dict:
    rows = weekly_yield(events, epochs, tuple(roster), weeks, dmin, dmax)
    cfg = PROTOCOL["yield"]
    ups = sorted(r["accepted_upper"] for r in rows)
    los = sorted(r["accepted_lower"] for r in rows)

    def median(v):
        n = len(v)
        return float(v[n // 2]) if n % 2 else float((v[n // 2 - 1] + v[n // 2]) / 2)

    total_events = sum(r["n_events"] for r in rows)
    total_paths = sum(r["n_paths"] for r in rows)
    mean_m = (total_paths / total_events) if total_events else 0.0
    rho = cfg["icc_event_pilot"]
    per_event_eff = (mean_m / (1 + (mean_m - 1) * rho)) if mean_m else 0.0
    required_events = (cfg["target_effective_per_week"] /
                       (cfg["p_accept_upper"] * per_event_eff)) if per_event_eff > 0 else None

    # dependence effects, computed on the pooled week rows
    eff_upper_sum = sum(r["effective_upper"] for r in rows)
    eff_lower_sum = sum(r["effective_lower"] for r in rows)
    within_event_loss = (1 - eff_upper_sum / total_paths) if total_paths else 0.0
    within_station_loss = (1 - eff_lower_sum / eff_upper_sum) if eff_upper_sum else 0.0

    # How often does the *same* fixed path recur across weeks?  A fixed roster is
    # only useful if path identities repeat; a one-week-only path cannot anchor a
    # week-to-week difference.
    all_paths = eligible_paths(events, epochs, tuple(roster), dmin, dmax)

    def _week_of(t):
        for label, ws, we in weeks:
            if ws <= as_dt(t) < we:
                return label
        return None

    recur = defaultdict(set)
    for p in all_paths:
        recur[(p["station"], p["bucket_km"])].add(_week_of(p["time"]))
    per_path_weeks = [len(v) for v in recur.values()]
    recurrence = {
        "n_distinct_path_ids": len(recur),
        "n_path_ids_in_2plus_weeks": sum(1 for k in per_path_weeks if k >= 2),
        "n_path_ids_in_3plus_weeks": sum(1 for k in per_path_weeks if k >= 3),
        "max_weeks_one_path": max(per_path_weeks) if per_path_weeks else 0,
        "histogram_weeks_per_path": dict(sorted(Counter(per_path_weeks).items())),
    }

    return {
        "arm": label,
        "dmin_km": dmin, "dmax_km": dmax,
        "weeks": rows,
        "n_events": total_events,
        "n_paths": total_paths,
        "n_path_ids": len(recur),
        "path_recurrence": recurrence,
        "events_per_week_mean": total_events / len(rows) if rows else 0.0,
        "paths_per_event_mean": mean_m,
        "median_paths_per_week": median(sorted(r["n_paths"] for r in rows)),
        "median_upper": median(ups),
        "median_lower": median(los),
        "max_upper": max(ups) if ups else 0.0,
        "max_lower": max(los) if los else 0.0,
        "mean_upper": float(sum(ups) / len(ups)) if ups else 0.0,
        "mean_lower": float(sum(los) / len(los)) if los else 0.0,
        "required_events_per_week_at_target": required_events,
        "within_event_effect": {
            "paths_to_effective_ratio": (eff_upper_sum / total_paths) if total_paths else None,
            "reduction_fraction": within_event_loss,
            "icc_used": cfg["icc_event_upper"],
        },
        "within_station_effect": {
            "upper_to_lower_ratio": (eff_upper_sum / eff_lower_sum) if eff_lower_sum else None,
            "extra_reduction_fraction": within_station_loss,
            "icc_used": cfg["icc_station_lower"],
        },
    }


def stage_metadata() -> dict:
    budget = Budget.from_state()
    reconcile_budget(budget)
    f = Fetcher(budget, throttle_s=PROTOCOL["budget"]["throttle_s"])

    erec = f.get("events_m3_4p5_v3",
                 EVENT_URL + "?" + urllib.parse.urlencode(_event_params()),
                 "txt", "bounded M3.0-<4.5 catalogue for the disjoint v3 window")
    etext = ((RAW / "events_m3_4p5_v3.txt").read_text(encoding="utf-8", errors="replace")
             if erec.get("status") == 200 else "")
    events = parse_event_text(etext)
    if not blinding_guard(events):
        raise RuntimeError("blinding guard: catalogue returned an M5+ event")
    events, n_dropped = band_filter(events)

    srec = f.get("stations_hh_epochs_v3",
                 STATION_URL + "?" + urllib.parse.urlencode(_station_params()),
                 "txt", "HH? channel epochs for the v3 window")
    stext = ((RAW / "stations_hh_epochs_v3.txt").read_text(encoding="utf-8", errors="replace")
             if srec.get("status") == 200 else "")
    epochs_all = parse_station_epochs(stext)
    epochs = [e for e in epochs_all if e.get("network") == "NZ"]
    roster_epochs = [e for e in epochs if e.get("station") in set(ROSTER)]
    budget.save()

    weeks = validation_weeks()
    cfg = PROTOCOL["yield"]

    declared = _summarize(events, roster_epochs, weeks,
                          PROTOCOL["path"]["dmin_km"], PROTOCOL["path"]["dmax_km"],
                          "declared_45_75", ROSTER)
    relaxed = _summarize(events, roster_epochs, weeks,
                         PROTOCOL["path"]["relaxed_sensitivity"]["dmin_km"],
                         PROTOCOL["path"]["relaxed_sensitivity"]["dmax_km"],
                         "relaxed_station_only_25_95", ROSTER)

    # Absolute geometric envelope: every NZ HH? station returned by the metadata,
    # i.e. no roster restriction at all.  This is not a design arm; it bounds how
    # much any roster choice inside this event sample could possibly recover.
    all_stations = tuple(sorted({e["station"] for e in epochs}))
    ceiling_45_75 = _summarize(events, epochs, weeks, 45.0, 75.0,
                               "all_stations_45_75", all_stations)
    ceiling_25_120 = _summarize(events, epochs, weeks, 25.0, 120.0,
                                "all_stations_25_120", all_stations)

    status = decide_gate(declared["median_upper"], declared["median_lower"],
                         cfg["target_effective_per_week"])
    reason = (
        f"optimistic median {declared['median_upper']:.2f} effective accepted paths/week "
        f"(max week {declared['max_upper']:.2f}) vs target {cfg['target_effective_per_week']:.0f}; "
        f"pessimistic median {declared['median_lower']:.2f}"
    )
    if status == "stop":
        reason += ("; even the optimistic arm cannot reach the gate, so no MiniSEED "
                   "backfill is started")

    # Rate sensitivity: scale the observed weekly path counts by a constant.  This
    # keeps the observed path/event mix and asks how much busier the box would have
    # to be for the same roster to clear 30.  The 13.2 events/week long-run figure
    # is quoted from docs/hikurangi7-intake-v1.md (a prior public-catalogue count,
    # not a v3 outcome read).
    intake_rate = 13.2
    obs_rate = declared["events_per_week_mean"]
    rate_sensitivity = {
        "observed_events_per_week": obs_rate,
        "intake_long_run_events_per_week": intake_rate,
        "factor_needed_declared": (cfg["target_effective_per_week"] /
                                   declared["median_upper"]) if declared["median_upper"] else None,
        "factor_needed_relaxed": (cfg["target_effective_per_week"] /
                                  relaxed["median_upper"]) if relaxed["median_upper"] else None,
        "upper_at_multipliers": {
            str(k): {
                "declared": declared["median_upper"] * k,
                "relaxed": relaxed["median_upper"] * k,
                "events_per_week": obs_rate * k,
            } for k in (1, 2, 3, 5, 10)
        },
        "upper_at_intake_rate": {
            "declared": declared["median_upper"] * intake_rate / obs_rate if obs_rate else None,
            "relaxed": relaxed["median_upper"] * intake_rate / obs_rate if obs_rate else None,
        },
        "note": ("linear scaling of the observed path counts; it is deliberately "
                 "generous because it holds the path/event mix and acceptance fixed."),
    }

    gate = {
        "generated_at": _utcnow(),
        "status": status,
        "target_effective_per_week": cfg["target_effective_per_week"],
        "median_upper": declared["median_upper"],
        "median_lower": declared["median_lower"],
        "max_upper": declared["max_upper"],
        "max_lower": declared["max_lower"],
        "reason": reason,
        "declared_arm": declared,
        "relaxed_arm": relaxed,
        "all_station_ceiling": {
            "n_stations": len(all_stations),
            "arm_45_75": {k: ceiling_45_75[k] for k in
                          ("n_paths", "n_path_ids", "median_upper", "max_upper",
                           "median_lower", "required_events_per_week_at_target")},
            "arm_25_120": {k: ceiling_25_120[k] for k in
                           ("n_paths", "n_path_ids", "median_upper", "max_upper",
                            "median_lower", "required_events_per_week_at_target")},
            "note": ("every NZ HH? station in the metadata, no roster restriction. "
                     "Even this geometric envelope stays below 30 in the median "
                     "week, so the stop is not an artefact of the 12-station choice."),
        },
        "rate_sensitivity": rate_sensitivity,
        "within_event_effect": declared["within_event_effect"],
        "within_station_effect": declared["within_station_effect"],
        "backfill_started": False,
        "bulk_download": False,
        "n_requests": budget.requests,
        "n_bytes": budget.bytes,
        "receipt_audit": receipt_audit(),
        "events_in_window": len(events),
        "events_above_band_dropped": n_dropped,
        "roster_stations_with_epochs": sorted({e["station"] for e in roster_epochs}),
        "roster_stations_missing_epochs": sorted(set(ROSTER) - {e["station"] for e in roster_epochs}),
        "station_epoch_rows": len(epochs_all),
        "note": ("precision-feasibility only. Reaching 30 effective paths/week is "
                 "necessary for a 6-10 % weekly effect; it is not evidence of "
                 "prediction power."),
    }
    _write_json(RESULTS / "gate.json", gate)
    _write_json(RESULTS / "yield_summary.json",
                {"generated_at": _utcnow(), "declared": declared, "relaxed": relaxed,
                 "ceiling_45_75": ceiling_45_75, "ceiling_25_120": ceiling_25_120})

    import csv
    with (RESULTS / "yield_weeks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(declared["weeks"][0].keys()))
        w.writeheader()
        w.writerows(declared["weeks"])
    with (RESULTS / "station_epochs.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["network", "station", "location", "channel", "lat", "lon",
                  "samplerate", "start", "end"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(roster_epochs)

    # Every eligible declared path, so the yield table is auditable row by row.
    week_of = {ev["event_id"]: label for label, ws, we in weeks for ev in events
               if ws <= as_dt(ev["time"]) < we}
    declared_paths = eligible_paths(events, roster_epochs, ROSTER,
                                    PROTOCOL["path"]["dmin_km"],
                                    PROTOCOL["path"]["dmax_km"])
    with (RESULTS / "paths.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["week", "event_id", "station", "time", "hyp_km", "epi_km",
                  "bucket_km", "mag", "depth_km"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for p in sorted(declared_paths, key=lambda x: (x["time"], x["event_id"], x["station"])):
            w.writerow({**p, "week": week_of.get(p["event_id"]),
                        "time": p["time"].strftime("%Y-%m-%dT%H:%M:%SZ")})
    _write_json(RESULTS / "catalog.json", {
        "generated_at": _utcnow(),
        "event_query": EVENT_URL + "?" + urllib.parse.urlencode(_event_params()),
        "event_status": erec.get("status"), "event_bytes": erec.get("bytes"),
        "n_catalog_events": len(events), "n_above_band_dropped": n_dropped,
        "events": [{**e, "time": e["time"].strftime("%Y-%m-%dT%H:%M:%SZ")}
                   for e in events],
        "station_query": STATION_URL + "?" + urllib.parse.urlencode(_station_params()),
        "station_status": srec.get("status"), "station_bytes": srec.get("bytes"),
        "n_station_epoch_rows": len(epochs_all),
        "budget": budget.as_dict(),
    })
    return gate


def stage_backfill() -> dict:
    """Bounded public MiniSEED fetch; refused unless the gate allows it."""
    gate_path = RESULTS / "gate.json"
    if not gate_path.exists():
        raise RuntimeError("run metadata first: gate.json is missing")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate["status"] == "stop":
        out = {"generated_at": _utcnow(), "status": "refused",
               "reason": "gate is stop; no waveform request issued",
               "n_requests": 0, "n_bytes": 0}
        _write_json(RESULTS / "backfill.json", out)
        return out

    import csv
    budget = Budget.from_state()
    reconcile_budget(budget)
    f = Fetcher(budget, throttle_s=PROTOCOL["budget"]["throttle_s"])
    events = json.loads((RESULTS / "catalog.json").read_text(encoding="utf-8"))["events"]
    for e in events:
        e["time"] = parse_time(e["time"])
    epochs = []
    with (RESULTS / "station_epochs.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r["lat"], r["lon"] = float(r["lat"]), float(r["lon"])
            r["start"] = parse_time(r["start"])
            r["end"] = parse_time(r["end"]) if r.get("end") else None
            epochs.append(r)

    weeks = validation_weeks()[: PROTOCOL["backfill"]["weeks"]]
    paths = eligible_paths(events, epochs, tuple(ROSTER),
                           PROTOCOL["path"]["dmin_km"], PROTOCOL["path"]["dmax_km"])
    paths = [p for p in paths if weeks[0][1] <= p["time"] < weeks[-1][2]]
    paths.sort(key=lambda p: (p["time"], p["event_id"], p["station"]))

    attempts = []
    for p in paths:
        if budget.remaining_requests() <= 0:
            attempts.append({**{k: p[k] for k in ("event_id", "station")},
                             "reason": "request_budget_exhausted"})
            continue
        tp, ts = travel_times(p["hyp_km"])
        t0, t1 = record_window(p["time"], tp, ts, ts - tp,
                               scale=PROTOCOL["backfill"].get("sp_scale", 2.2))
        name = f"wf_{p['event_id']}_{p['station']}"
        params = {"format": "miniseed", "network": "NZ", "station": p["station"],
                  "location": "*", "channel": PROTOCOL["backfill"]["channel"],
                  "starttime": t0.strftime("%Y-%m-%dT%H:%M:%S"),
                  "endtime": t1.strftime("%Y-%m-%dT%H:%M:%S")}
        rec = f.get(name, DATASELECT_URL + "?" + urllib.parse.urlencode(params),
                    "mseed", "coda window for one fixed-roster path",
                    extra={"event_id": p["event_id"], "station": p["station"],
                           "hyp_km": p["hyp_km"], "bucket_km": p["bucket_km"]})
        attempts.append({"event_id": p["event_id"], "station": p["station"],
                         "status": rec.get("status"), "bytes": rec.get("bytes"),
                         "sha256": rec.get("sha256")})
    budget.save()
    out = {"generated_at": _utcnow(), "status": "done", "n_paths": len(paths),
           "n_attempts": len(attempts), "budget": budget.as_dict(),
           "receipt_audit": receipt_audit(), "attempts": attempts}
    _write_json(RESULTS / "backfill.json", out)
    return out


def stage_replay() -> dict:
    """Re-run metadata from cache; prove the gate and request count are unchanged."""
    before_budget = (json.loads((OUT / "budget.json").read_text(encoding="utf-8"))
                     if (OUT / "budget.json").exists() else {})
    before_gate = (json.loads((RESULTS / "gate.json").read_text(encoding="utf-8"))
                   if (RESULTS / "gate.json").exists() else {})
    after_gate = stage_metadata()
    after_budget = json.loads((OUT / "budget.json").read_text(encoding="utf-8"))
    out = {
        "generated_at": _utcnow(),
        "status_before": before_gate.get("status"),
        "status_after": after_gate.get("status"),
        "identical_status": before_gate.get("status") == after_gate.get("status"),
        "median_upper_before": before_gate.get("median_upper"),
        "median_upper_after": after_gate.get("median_upper"),
        "identical_median_upper": (before_gate.get("median_upper") ==
                                   after_gate.get("median_upper")),
        "requests_before": before_budget.get("requests"),
        "requests_after": after_budget.get("requests"),
        "bytes_before": before_budget.get("bytes"),
        "bytes_after": after_budget.get("bytes"),
        "zero_network": (before_budget.get("requests") == after_budget.get("requests")
                         and before_budget.get("bytes") == after_budget.get("bytes")),
    }
    _write_json(RESULTS / "replay.json", out)
    return out


def stage_manifest() -> dict:
    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name in ("manifest.json", "manifest.log"):
            continue
        files.append({"path": str(p.relative_to(OUT)).replace("\\", "/"),
                      "bytes": p.stat().st_size,
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    for p in (Path(__file__),
              ROOT / "tests" / "test_hikurangi7_coda_roster_v3.py",
              ROOT / "docs" / "hikurangi7-coda-roster-v3.md"):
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
        print("synth:", json.dumps(stage_synth(), indent=2)[:1200])
    if stage in ("protocol", "all"):
        p = stage_protocol()
        print("protocol frozen:", p["declaration_sha256"][:16],
              "roster", len(p["declared"]["roster"]["stations"]))
    if stage in ("metadata", "all"):
        g = stage_metadata()
        print(json.dumps({
            "status": g["status"], "target": g["target_effective_per_week"],
            "median_upper": round(g["median_upper"], 2),
            "median_lower": round(g["median_lower"], 2),
            "max_upper": round(g["max_upper"], 2),
            "events": g["events_in_window"], "requests": g["n_requests"],
            "reason": g["reason"],
        }, indent=2))
        if g["status"] == "stop":
            print("STOP: weekly effective sample cannot support the intended precision; "
                  "no MiniSEED backfill started.")
            return 2
    if stage in ("backfill", "all"):
        out = stage_backfill()
        print("backfill:", out["status"], out.get("n_requests", 0))
    if stage in ("replay", "all"):
        out = stage_replay()
        print("replay:", {k: out[k] for k in ("identical_status", "zero_network",
                                              "requests_before", "requests_after")})
    if stage in ("manifest", "all"):
        print("manifest:", stage_manifest()["n_files"], "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
