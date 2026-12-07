"""Hikurangi-7 intake: bounded read-only data-reality probe (no scoring).

Highest-rank new hypothesis under test for *feasibility only*:
    SWS-D — a rolling shear-wave-splitting delay-time monitor of the Hikurangi
    forearc, built per event-station from public GeoNet 3-component waveforms,
    used as a 7-day first/mainshock precursor candidate.

This script downloads NO waveforms in bulk and scores NOTHING. It asks only:
  * does the public event service return the catalogue sample we need,
  * how many 3-C seismic stations cover the box,
  * does dataselect return a single 60-s window, and
  * how far behind "now" the archive clock actually is.

Every HTTP response body is written under the intake directory together with a
receipt (url, status, bytes, sha256, UTC fetch time).  Nothing outside
data/eval/research/hikurangi7_intake/ is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_intake"
RECEIPTS = OUT / "receipts"
RAW = OUT / "raw_metadata"

BOX = dict(minlatitude=-42.4, maxlatitude=-37.0, minlongitude=174.6, maxlongitude=179.9)
UA = {"User-Agent": "earthquake-lab hikurangi7 intake probe (read-only)"}
MAX_BYTES = 2_500_000
TIMEOUT = 45


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch(name: str, url: str, *, accept_204: bool = False) -> dict:
    """GET one URL, persist body + receipt. Never raises on HTTP status."""
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    started = utcnow()
    receipt = {"name": name, "url": url, "requested_at": started}
    body = b""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
            clen = resp.headers.get("Content-Length")
            body = resp.read(MAX_BYTES + 1)
        truncated = len(body) > MAX_BYTES
        body = body[:MAX_BYTES]
        receipt.update(status=status, content_type=ctype, content_length=clen, truncated=truncated)
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = exc.read(4096) if exc.fp else b""
        receipt.update(status=status, error=f"HTTPError {exc.code}", content_type=exc.headers.get("Content-Type", ""))
        if status == 204 and accept_204:
            receipt.pop("error", None)
    except Exception as exc:  # connection reset / timeout
        receipt.update(status=None, error=f"{type(exc).__name__}: {exc}")
    receipt["bytes"] = len(body)
    receipt["sha256"] = hashlib.sha256(body).hexdigest()
    receipt["completed_at"] = utcnow()
    suffix = ""
    if not name.endswith((".txt", ".miniseed")):
        suffix = ".miniseed" if "miniseed" in name else ".txt"
    if body:
        (RAW / f"{name}{suffix}").write_bytes(body)
    receipt["saved_as"] = f"raw_metadata/{name}{suffix}" if body else None
    with (RECEIPTS / f"{name}.json").open("w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    return receipt | {"_body": body}


def q(base: str, **params) -> str:
    return base + "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})


def local_catalog_facts() -> dict:
    files = sorted((ROOT / "data" / "raw" / "geonet.fdsn").glob("*.parquet"))
    if not files:
        return {"error": "no local geonet.fdsn snapshot"}
    src = files[-1]
    df = pd.read_parquet(src)
    df["t"] = pd.to_datetime(df["observed_at"], utc=True)
    df = df[df["t"] >= "2016-01-01T00:00:00Z"]
    m = (
        df["lat"].between(BOX["minlatitude"], BOX["maxlatitude"])
        & df["lon"].between(BOX["minlongitude"], BOX["maxlongitude"])
    )
    b = df[m].copy()
    span_weeks = (b["t"].max() - b["t"].min()).total_seconds() / (7 * 86400)
    out = {
        "snapshot": src.name,
        "snapshot_bytes": src.stat().st_size,
        "rows_box_2016plus": int(len(b)),
        "first": b["t"].min().isoformat(),
        "last": b["t"].max().isoformat(),
        "span_weeks": round(span_weeks, 1),
        "per_week": {},
        "magnitude_min": float(b["magnitude"].min()) if len(b) else None,
        "depth_km_median": float(b["depth_km"].median()) if len(b) else None,
        "depth_km_le70_fraction": float((b["depth_km"] <= 70).mean()) if len(b) else None,
    }
    for floor in (3.0, 3.5, 4.0, 4.5, 5.0):
        n = int((b["magnitude"] >= floor).sum())
        out["per_week"][f"M{floor}"] = {"n": n, "per_week": round(n / span_weeks, 2)}
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    summary: dict = {
        "probe": "hikurangi7 intake data-reality gate (read-only, metadata only)",
        "generated_at": utcnow(),
        "box": BOX,
        "hypothesis_gated": "Qc-D coda-attenuation monitor (rank 1) and SWS-D shear-wave-splitting monitor (rank 2) share this waveform/archive gate",
        "downloads": "one 60-s three-channel MiniSEED window + text metadata; no raster/catalog bulk",
        "local": local_catalog_facts(),
        "network": {},
    }

    ev = "https://service.geonet.org.nz/fdsnws/event/1/query"
    st = "https://service.geonet.org.nz/fdsnws/station/1/query"
    ds = "https://service.geonet.org.nz/fdsnws/dataselect/1/query"

    # 1. service versions (tiny)
    for nm, url in [
        ("event_version", "https://service.geonet.org.nz/fdsnws/event/1/version"),
        ("station_version", "https://service.geonet.org.nz/fdsnws/station/1/version"),
        ("dataselect_version", "https://service.geonet.org.nz/fdsnws/dataselect/1/version"),
    ]:
        r = fetch(nm + ".txt", url)
        summary["network"][nm] = {k: r.get(k) for k in ("status", "bytes", "sha256", "error")}

    # 2. recent 90-day event sample (small)
    end = now - timedelta(days=1)
    start90 = end - timedelta(days=90)
    r = fetch(
        "events_last90_text.txt",
        q(ev, format="text", starttime=start90.strftime("%Y-%m-%dT%H:%M:%S"),
          endtime=end.strftime("%Y-%m-%dT%H:%M:%S"), minmagnitude=3.0, **BOX),
    )
    lines = [ln for ln in r["_body"].decode("utf-8", "replace").splitlines() if ln and not ln.startswith("#")]
    summary["network"]["events_last90"] = {
        "status": r.get("status"), "bytes": r.get("bytes"), "sha256": r.get("sha256"),
        "lines": len(lines), "per_week": round(len(lines) / (90 / 7), 2), "error": r.get("error"),
    }

    # 3. recent 7-day event sample (the exact horizon)
    start7 = end - timedelta(days=7)
    r = fetch(
        "events_last7_text.txt",
        q(ev, format="text", starttime=start7.strftime("%Y-%m-%dT%H:%M:%S"),
          endtime=end.strftime("%Y-%m-%dT%H:%M:%S"), minmagnitude=3.0, **BOX),
    )
    lines7 = [ln for ln in r["_body"].decode("utf-8", "replace").splitlines() if ln and not ln.startswith("#")]
    summary["network"]["events_last7"] = {
        "status": r.get("status"), "bytes": r.get("bytes"), "sha256": r.get("sha256"),
        "lines": len(lines7), "window": [start7.isoformat(), end.isoformat()], "error": r.get("error"),
    }

    # 4. station metadata, 3-component high-rate channels only
    r = fetch(
        "stations_box_hh_bh_text.txt",
        q(st, format="text", level="channel", channel="HH?,BH?",
          starttime="2016-01-01T00:00:00", endtime=end.strftime("%Y-%m-%dT%H:%M:%S"), **BOX),
    )
    st_lines = [ln for ln in r["_body"].decode("utf-8", "replace").splitlines() if ln and not ln.startswith("#")]
    stations: dict[str, dict] = {}
    for ln in st_lines:
        parts = ln.split("|")
        if len(parts) < 6:
            continue
        net, sta, loc, cha, lat, lon = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        rec = stations.setdefault(f"{net}.{sta}", {"channels": set(), "lat": float(lat), "lon": float(lon),
                                                    "start": parts[10] if len(parts) > 10 else "",
                                                    "end": parts[11] if len(parts) > 11 else ""})
        rec["channels"].add(cha)
    comp3 = {k: v for k, v in stations.items() if {"HHZ", "HHN", "HHE"} <= v["channels"] or {"BHZ", "BHN", "BHE"} <= v["channels"]}
    summary["network"]["stations"] = {
        "status": r.get("status"), "bytes": r.get("bytes"), "sha256": r.get("sha256"),
        "station_rows": len(st_lines), "stations_total": len(stations), "stations_3c": len(comp3),
        "names_3c": sorted(comp3)[:80], "error": r.get("error"),
    }

    # 5. one 60-s three-channel MiniSEED window for the largest recent event
    picked = None
    if lines7:
        rows = []
        for ln in lines7:
            p = ln.split("|")
            if len(p) >= 11:
                try:
                    rows.append({"time": p[1], "lat": float(p[2]), "lon": float(p[3]), "depth": float(p[4]),
                                 "mag": float(p[10])})
                except ValueError:
                    continue
        rows.sort(key=lambda x: -x["mag"])
        if rows:
            picked = rows[0]
    if picked and comp3:
        # nearest 3-C station to the picked event (great-circle, cheap)
        import math
        def dist(a, b, c, d):
            R = 6371.0
            p1, p2 = math.radians(a), math.radians(c)
            dp, dl = p2 - p1, math.radians(d - b)
            h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
            return 2 * R * math.asin(math.sqrt(h))
        sta = min(comp3, key=lambda k: dist(picked["lat"], picked["lon"], comp3[k]["lat"], comp3[k]["lon"]))
        rec = comp3[sta]
        net, code = sta.split(".")
        chan = "HHZ,HHN,HHE" if {"HHZ", "HHN", "HHE"} <= rec["channels"] else "BHZ,BHN,BHE"
        t0 = datetime.fromisoformat(picked["time"].replace("Z", "+00:00")) - timedelta(seconds=20)
        url = q(ds, format="miniseed", network=net, station=code, location="*", channel=chan,
                starttime=t0.strftime("%Y-%m-%dT%H:%M:%S"),
                endtime=(t0 + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%S"))
        r = fetch("one_event_60s.miniseed", url)
        summary["network"]["dataselect_event"] = {
            "status": r.get("status"), "bytes": r.get("bytes"), "sha256": r.get("sha256"),
            "station": sta, "channels": chan, "window_start": t0.isoformat(),
            "event_mag": picked["mag"], "event_time": picked["time"],
            "distance_km": round(dist(picked["lat"], picked["lon"], rec["lat"], rec["lon"]), 1),
            "error": r.get("error"),
        }
        # 6. clock test: same station, now-2d (expected absent from archive) vs now-14d (expected present)
        for label, days in (("archive_lag_2d", 2), ("archive_lag_10d", 10)):
            t0 = (now - timedelta(days=days)).replace(microsecond=0)
            url = q(ds, format="miniseed", network=net, station=code, location="*", channel=chan.split(",")[0],
                    starttime=t0.strftime("%Y-%m-%dT%H:%M:%S"),
                    endtime=(t0 + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%S"))
            r = fetch(f"{label}.miniseed", url, accept_204=True)
            summary["network"][label] = {
                "status": r.get("status"), "bytes": r.get("bytes"), "sha256": r.get("sha256"),
                "request_start": t0.isoformat(), "error": r.get("error"),
            }

    # 7. external provider metadata (SWS compilation used by the lab)
    for nm, url in [
        ("montpellier_sws_db_head", "https://splitting.gm.univ-montp2.fr/DB/public/splittingDB.txt"),
        ("montpellier_sws_refs_head", "https://splitting.gm.univ-montp2.fr/DB/public/splittingDB_ref.txt"),
    ]:
        # Range request keeps this to a few hundred bytes even if the file is large.
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-1023"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                body = resp.read(1024)
                receipt = {"name": nm, "url": url, "requested_at": utcnow(), "status": resp.status,
                           "content_type": resp.headers.get("Content-Type"),
                           "content_length": resp.headers.get("Content-Length"),
                           "last_modified": resp.headers.get("Last-Modified"),
                           "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                           "completed_at": utcnow()}
        except Exception as exc:
            receipt = {"name": nm, "url": url, "requested_at": utcnow(), "status": None,
                       "error": f"{type(exc).__name__}: {exc}", "bytes": 0, "sha256": None,
                       "completed_at": utcnow()}
        (RECEIPTS / f"{nm}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        summary["network"][nm.replace("_head", "")] = {
            k: receipt.get(k) for k in ("status", "content_length", "last_modified", "bytes", "sha256", "error")
        }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
