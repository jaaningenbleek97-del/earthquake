"""Small-baseline inversion of the full LiCSAR interferogram network (idea #6, final test).

The consecutive-pair chain drifts (random-walk) and is atmosphere-dominated. This instead
downloads *all* interferogram pairs of a frame and solves the least-squares system
  phi_ij = d_j - d_i + noise
for the frame-average LOS displacement d_i at each epoch. The redundant network averages
out per-interferogram atmosphere, giving the cleanest frame-average deformation series.

Resumable: per-pair increments are cached to CSV, so an interrupted download resumes.

Output: data/eval/research/insar_incs_{slug}.csv (raw increments) and
        data/eval/research/insar_los_inverted_{slug}.csv (inverted series).
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eqpred.ingest.http import fetch_bytes  # noqa: E402
from insar_stage_a import BASE_FILE, FRAMES, _list, PHASE_TO_MM, MIN_PIXELS  # noqa: E402

CACHE = Path("data/eval/research")
OUT = CACHE
WORKERS = 6  # concurrent downloads (CEDA throttles per-connection, not aggregate)


def list_pairs(track: str, frame: str) -> list[str]:
    hrefs = _list(f"{BASE_FILE}/{track}/{frame}/")
    pairs = sorted({h.rstrip("/").split("/")[-1] for h in hrefs
                    if re.fullmatch(r"\d{8}_\d{8}", h.rstrip("/").split("/")[-1])})
    return pairs


def frame_average_increment(unw: np.ndarray) -> float | None:
    """Masked (finite, non-zero) mean of the unwrapped phase, radians -> LOS mm."""
    ok = np.isfinite(unw) & (unw != 0)
    if int(ok.sum()) < MIN_PIXELS:
        return None
    return float(np.mean(unw[ok])) * PHASE_TO_MM


def fetch_increment(track: str, frame: str, pair: str) -> float | None:
    url = f"{BASE_FILE}/{track}/{frame}/{pair}/{pair}.geo.unw.tif"
    data = fetch_bytes(url, timeout=180)
    unw = tifffile.imread(io.BytesIO(data))
    return frame_average_increment(unw)


def derive_epochs(pairs: list[str]) -> list[str]:
    dates: set[str] = set()
    for p in pairs:
        d1, d2 = p.split("_")
        dates.add(d1)
        dates.add(d2)
    return sorted(dates)


def connected_components(epochs: list[str], pairs: list[str]) -> list[list[str]]:
    """Split the epoch set into components linked by at least one valid pair."""
    idx = {e: i for i, e in enumerate(epochs)}
    parent = list(range(len(epochs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for p in pairs:
        d1, d2 = p.split("_")
        union(idx[d1], idx[d2])
    comps: dict[int, list[str]] = {}
    for i, e in enumerate(epochs):
        comps.setdefault(find(i), []).append(e)
    return sorted((sorted(v) for v in comps.values()), key=len, reverse=True)


def invert_component(epochs: list[str], incs: dict[str, float]) -> tuple[list[str], np.ndarray]:
    """Least-squares inversion of one connected component, reference = first epoch."""
    idx = {e: i for i, e in enumerate(epochs)}
    comp = set(epochs)
    n_e = len(epochs)
    # only pairs whose BOTH endpoints lie inside this component
    pairs = [p for p, v in incs.items()
             if np.isfinite(v) and p.split("_")[0] in comp and p.split("_")[1] in comp]
    A = np.zeros((len(pairs), n_e))
    b = np.zeros(len(pairs))
    for k, p in enumerate(pairs):
        d1, d2 = p.split("_")
        A[k, idx[d1]] = -1
        A[k, idx[d2]] = +1
        b[k] = incs[p]
    A = A[:, 1:]  # pin first epoch to 0
    d_rest, *_ = np.linalg.lstsq(A, b, rcond=None)
    d = np.concatenate([[0.0], d_rest])
    return epochs, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="hikurangi", help="hikurangi|alpine|bop|hawkes")
    ap.add_argument("--workers", type=int, default=WORKERS, help="concurrent downloads")
    args = ap.parse_args()
    nworkers = args.workers
    track, frame, slug = next((t, f, s) for t, f, s in FRAMES if s == args.slug)

    pairs = list_pairs(track, frame)
    epochs = derive_epochs(pairs)
    print(f"=== {slug}: {len(pairs)} pairs, {len(epochs)} epochs ===")

    inc_cache = CACHE / f"insar_incs_{slug}.csv"
    incs: dict[str, float] = {}
    if inc_cache.exists():
        prev = pd.read_csv(inc_cache)
        incs = {r.pair: r.inc_mm for r in prev.itertuples()}

    todo = [p for p in pairs if p not in incs or np.isnan(incs[p])]
    valid_cached = sum(1 for v in incs.values() if not np.isnan(v))
    print(f"  valid cached {valid_cached}/{len(pairs)}, to fetch {len(todo)}")

    def _one(p: str) -> tuple[str, float | None]:
        try:
            return p, fetch_increment(track, frame, p)
        except Exception as exc:  # noqa: BLE001
            print(f"    {p}: fetch failed ({type(exc).__name__})", flush=True)
            return p, None

    new_rows: list[tuple[str, float]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=nworkers) as ex:
        futs = [ex.submit(_one, p) for p in todo]
        for fut in as_completed(futs):
            p, inc = fut.result()
            done += 1
            incs[p] = inc if inc is not None else np.nan
            new_rows.append((p, incs[p]))
            if len(new_rows) >= 20:
                pd.DataFrame(new_rows, columns=["pair", "inc_mm"]).to_csv(
                    inc_cache, mode="a", header=not inc_cache.exists(), index=False)
                new_rows = []
                print(f"  [{done}/{len(todo)}] cached", flush=True)
    if new_rows:
        pd.DataFrame(new_rows, columns=["pair", "inc_mm"]).to_csv(
            inc_cache, mode="a", header=not inc_cache.exists(), index=False)

    valid = {p: v for p, v in incs.items() if np.isfinite(v)}
    print(f"  valid increments: {len(valid)}/{len(pairs)}")
    comps = connected_components(epochs, list(valid.keys()))
    print(f"  connected components: {len(comps)} (largest {len(comps[0]) if comps else 0})")

    if not comps:
        print("  NO valid data — aborting")
        return
    rows = []
    for comp in comps:
        if len(comp) < 8:
            continue
        cepochs, d = invert_component(comp, valid)
        for e, v in zip(cepochs, d):
            rows.append({"epoch": pd.Timestamp(e, tz="UTC"), "los_mm": v})
        print(f"  component n={len(comp)} solved (range {cepochs[0]}..{cepochs[-1]})")

    df = pd.DataFrame(rows).sort_values("epoch").drop_duplicates("epoch")
    out = CACHE / f"insar_los_inverted_{slug}.csv"
    df.to_csv(out, index=False)
    print(f"  wrote {out} ({len(df)} epochs)")


if __name__ == "__main__":
    main()
