"""Stage A — build a real InSAR LOS time-series from LiCSAR GeoTIFF rasters.

The live ingest (src/eqpred/ingest/insar.py) returns empty because it only accepts a
lightweight LiCSBAS `ts.txt`, but these frames ship only GeoTIFFs. This fetches the
geocoded unwrapped phase (`.geo.unw.tif`, radians) + coherence (`.geo.cc.tif`, uint8
0-255) from the `LiCSAR_products.public/` path, computes a coherence-masked frame-average
LOS increment per consecutive epoch pair, and integrates to a cumulative LOS series.

Diagnostic only (idea #6, Stage A). Does not modify the live ingest or anything frozen.
Output: data/eval/research/insar_los_{slug}.csv
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eqpred.ingest.http import fetch_bytes  # noqa: E402

BASE_LIST = "https://data.ceda.ac.uk/neodc/comet/data/licsar_products"  # full archive, Open Access
BASE_FILE = "https://data.ceda.ac.uk/neodc/comet/data/licsar_products"  # files served directly
WAVELENGTH_MM = 55.46           # Sentinel-1 C-band
PHASE_TO_MM = WAVELENGTH_MM / (4.0 * np.pi)   # radians -> LOS mm (2-way)
CC_MIN = 0.25                   # coherence threshold (0..1), LiCSAR uses 0.2-0.3
MIN_PIXELS = 200                # require this many good pixels for a frame-average
RAW_DIR = Path("data/eval/research/insar_raw")   # raw GeoTIFFs cached locally

FRAMES = (
    ("175", "175D_12845_111312", "hikurangi"),
    ("52", "052A_13183_181613", "alpine"),
    ("08", "008A_12731_060000", "bop"),
    ("81", "081A_12881_141414", "hawkes"),
)

UA = {"User-Agent": "earthquake-lab research"}


def _list(url: str) -> list[str]:
    """Apache autoindex listing — double-quoted hrefs."""
    text = fetch_bytes(url, timeout=90).decode("utf-8", errors="replace")
    return re.findall(r'href="([^"]+)"', text)


def list_epochs(track: str, frame: str) -> list[str]:
    # Derive the epoch list from the interferogram pair names on the frame page:
    # CEDA's epochs/ subdir is incomplete, but every processed epoch appears in
    # at least one pair, so this reconstructs the full epoch set.
    hrefs = _list(f"{BASE_LIST}/{track}/{frame}/")
    dates: set[str] = set()
    for h in hrefs:
        name = h.rstrip("/").split("/")[-1]
        m = re.fullmatch(r"(\d{8})_(\d{8})", name)
        if m:
            dates.add(m.group(1))
            dates.add(m.group(2))
    return sorted(dates)


_MANIFEST_LOCK = threading.Lock()


def _log_download(url: str, local: Path, data: bytes) -> None:
    """Append one line to the download manifest — a full audit trail of every fetch."""
    import hashlib
    from datetime import datetime, timezone
    rec = {"url": url, "local": str(local), "bytes": len(data),
           "sha256": hashlib.sha256(data).hexdigest(),
           "downloaded_at": datetime.now(timezone.utc).isoformat()}
    with _MANIFEST_LOCK:
        with (RAW_DIR / "_manifest.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


def fetch_tif_cached(track: str, frame: str, d1: str, d2: str, kind: str) -> np.ndarray:
    """Fetch a LiCSAR GeoTIFF, caching the raw file in data/eval/research/insar_raw/.

    Every download is kept on disk so re-runs never hit the network twice and the raw
    imagery is preserved for future ideas. Each fetch is appended to _manifest.jsonl
    (url, local path, bytes, sha256, timestamp) for a full audit trail.
    """
    local = RAW_DIR / track / frame / f"{d1}_{d2}.geo.{kind}.tif"
    if local.exists() and local.stat().st_size > 0:
        try:
            return tifffile.imread(local)
        except Exception:  # noqa: BLE001 — corrupt/partial cache, re-download
            pass
    url = f"{BASE_FILE}/{track}/{frame}/{d1}_{d2}/{d1}_{d2}.geo.{kind}.tif"
    data = fetch_bytes(url, timeout=180)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(local)
    _log_download(url, local, data)
    return tifffile.imread(io.BytesIO(data))


def fetch_tif(track: str, frame: str, d1: str, d2: str, kind: str) -> np.ndarray:
    return fetch_tif_cached(track, frame, d1, d2, kind)


def frame_average_los(unw: np.ndarray, cc: np.ndarray) -> float | None:
    """Coherence-masked mean unwrapped phase, converted to LOS mm."""
    ok = np.isfinite(unw) & (cc >= int(CC_MIN * 255))
    if int(ok.sum()) < MIN_PIXELS:
        return None
    return float(np.nanmean(unw[ok])) * PHASE_TO_MM


def build_series(track: str, frame: str, slug: str, max_epochs: int | None) -> pd.DataFrame:
    epochs = list_epochs(track, frame)
    if max_epochs:
        epochs = epochs[-max_epochs:]
    rows: list[dict] = []
    cum = 0.0
    for d1, d2 in zip(epochs, epochs[1:]):
        try:
            unw = fetch_tif(track, frame, d1, d2, "unw")
            cc = fetch_tif(track, frame, d1, d2, "cc")
        except Exception as exc:  # noqa: BLE001 — a dead pair must not kill the run
            print(f"  {d1}_{d2}: fetch failed ({type(exc).__name__})", flush=True)
            continue
        inc = frame_average_los(unw, cc)
        if inc is None:
            print(f"  {d1}_{d2}: <{MIN_PIXELS} good pixels, skip", flush=True)
            continue
        cum += inc
        rows.append({"epoch": pd.Timestamp(d2, tz="UTC"), "inc_mm": inc, "los_mm": cum})
        print(f"  {d1}_{d2}: inc={inc:+.2f} mm  cum={cum:+.2f} mm", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="hikurangi", help="hikurangi|alpine|bop|hawkes")
    ap.add_argument("--max-epochs", type=int, default=None, help="use the most recent N epochs (default: all)")
    args = ap.parse_args()

    track, frame, slug = next((t, f, s) for t, f, s in FRAMES if s == args.slug)
    print(f"=== LiCSAR {slug}  track {track} frame {frame} ===")
    df = build_series(track, frame, slug, args.max_epochs)
    if df.empty:
        print("NO DATA produced — check a single pair manually")
        return
    out = Path(f"data/eval/research/insar_los_{slug}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n{len(df)} epochs -> {out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
