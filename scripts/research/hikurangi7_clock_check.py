"""Hikurangi-7 intake: archive-clock matrix (read-only, tiny windows).

The lab's prior waveform work assumed a 7-day GeoNet archive lag.  The single
clock probe in hikurangi7_intake_probe.py returned data 2 days old, so this
script measures the lag properly: 5 forearc stations x 5 ages x 30 s of HHZ.
It writes only receipts + 30-s MiniSEED snippets under the intake directory and
scores nothing.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_intake"
RECEIPTS = OUT / "receipts"
RAW = OUT / "raw_metadata"
DS = "https://service.geonet.org.nz/fdsnws/dataselect/1/query"
NRT = "https://service-nrt.geonet.org.nz/fdsnws/dataselect/1/query"
UA = {"User-Agent": "earthquake-lab hikurangi7 clock check (read-only)"}
STATIONS = ["PKGZ", "HAZ", "KNZ", "PUZ", "BFZ"]
AGES = [0.5, 1.0, 2.0, 4.0, 8.0]


def get(name: str, url: str) -> dict:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    rec = {"name": name, "url": url, "requested_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    body = b""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as resp:
            rec["status"] = resp.status
            rec["content_length"] = resp.headers.get("Content-Length")
            body = resp.read(200_000)
    except urllib.error.HTTPError as exc:
        rec["status"] = exc.code
        body = exc.read(2048) if exc.fp else b""
    except Exception as exc:
        rec["status"] = None
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["bytes"] = len(body)
    rec["sha256"] = hashlib.sha256(body).hexdigest()
    rec["completed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if body:
        (RAW / f"{name}.miniseed").write_bytes(body)
        rec["saved_as"] = f"raw_metadata/{name}.miniseed"
    (RECEIPTS / f"{name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    out = {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "stations": STATIONS, "ages_days": AGES, "window_s": 30, "rows": []}
    for svc_name, base in (("archive", DS), ("nrt", NRT)):
        for sta in STATIONS:
            for age in AGES:
                t0 = now - timedelta(days=age)
                url = base + "?" + urllib.parse.urlencode({
                    "format": "miniseed", "network": "NZ", "station": sta, "location": "*",
                    "channel": "HHZ", "starttime": t0.strftime("%Y-%m-%dT%H:%M:%S"),
                    "endtime": (t0 + timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%S")})
                name = f"clock_{svc_name}_{sta}_{str(age).replace('.', 'p')}d"
                rec = get(name, url)
                out["rows"].append({"service": svc_name, "station": sta, "age_days": age,
                                    "status": rec.get("status"), "bytes": rec.get("bytes"),
                                    "sha256": rec.get("sha256"), "start": t0.isoformat()})
                print(f"{svc_name:7s} {sta:5s} age={age:4.1f}d status={rec.get('status')} bytes={rec.get('bytes')}")
    (OUT / "probe_clock.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
