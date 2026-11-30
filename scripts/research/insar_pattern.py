"""Stage C-0 — spatial-pattern proxy for InSAR (idea #6).

The scalar frame-average LOS is null (chain AND small-baseline inversion). This tests
whether the spatial *pattern* of each interferogram — the deformation spread (std) and
the strain gradient (grad) — carries mainshock skill that the scalar mean throws away.

Both features are invariant to a constant per-file reference offset (the thing that
corrupted the old LiCSAR data), because a constant shift leaves std and gradient
unchanged. So this is the cleanest test we can run on the full archive without a GPU.

Per-epoch value = mean of the feature over all interferograms *ending* at that epoch
(the full redundant network averages per-pair atmosphere). Outputs
data/eval/research/insar_los_pattern_{slug}_{feature}.csv, then insar_stage_b.py
--feature refutes it.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insar_stage_a import FRAMES, PHASE_TO_MM, MIN_PIXELS, fetch_tif_cached  # noqa: E402
from insar_invert import list_pairs  # noqa: E402

CACHE = Path("data/eval/research")
WORKERS = 6
FEATURES = ("std_mm", "grad_mm")


def spatial_features(unw: np.ndarray, rows_per_chunk: int = 128) -> dict[str, float] | None:
    """Same spatial std/gradient equations, without full-image float64 temporaries."""
    if unw.ndim != 2 or rows_per_chunk < 1:
        raise ValueError('Require a 2-D image and positive block height')
    count, mean, m2 = 0, 0., 0.
    gradient_sum, gradient_count = 0., 0
    previous = None
    for start in range(0, len(unw), rows_per_chunk):
        block = unw[start:start+rows_per_chunk].astype(np.float64)
        valid = np.isfinite(block) & (block != 0.)
        values = block[valid]
        n = len(values)
        if n:
            average = float(values.mean())
            moment = float(np.sum((values-average)**2))
            delta = average-mean
            total = count+n
            m2 += moment+delta**2*count*n/total
            mean += delta*n/total
            count = total
        block[~valid] = np.nan
        for differences in [np.abs(np.diff(block, axis=1)), np.abs(np.diff(block, axis=0))]:
            gradient_sum += float(np.nansum(differences))
            gradient_count += int(np.isfinite(differences).sum())
        if previous is not None:
            edge = np.abs(block[0]-previous)
            gradient_sum += float(np.nansum(edge))
            gradient_count += int(np.isfinite(edge).sum())
        previous = block[-1].copy()
    if count < MIN_PIXELS:
        return None
    return {'std_mm': float(np.sqrt(m2/count))*PHASE_TO_MM,
            'grad_mm': (gradient_sum/gradient_count)*PHASE_TO_MM if gradient_count else np.nan}


def fetch_pattern(track: str, frame: str, pair: str) -> dict[str, float] | None:
    d1, d2 = pair.split("_")
    unw = fetch_tif_cached(track, frame, d1, d2, "unw")
    return spatial_features(unw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="hikurangi", help="hikurangi|alpine|bop|hawkes")
    ap.add_argument("--workers", type=int, default=WORKERS, help="concurrent downloads")
    args = ap.parse_args()
    nworkers = args.workers
    track, frame, slug = next((t, f, s) for t, f, s in FRAMES if s == args.slug)

    pairs = list_pairs(track, frame)
    print(f"=== {slug}: {len(pairs)} pairs ===")

    cache = CACHE / f"insar_pat_{slug}.csv"
    pat: dict[str, dict[str, float]] = {}
    if cache.exists():
        for r in pd.read_csv(cache).itertuples():
            pat[r.pair] = {"std_mm": float(r.std_mm), "grad_mm": float(r.grad_mm)}

    todo = [p for p in pairs
            if p not in pat or any(not np.isfinite(pat[p][f]) for f in FEATURES)]
    print(f"  cached {len(pairs) - len(todo)}/{len(pairs)}, to fetch {len(todo)}")

    def _one(p: str):
        try:
            return p, fetch_pattern(track, frame, p)
        except Exception as exc:  # noqa: BLE001
            print(f"    {p}: fetch failed ({type(exc).__name__})", flush=True)
            return p, None

    new_rows: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=nworkers) as ex:
        futs = [ex.submit(_one, p) for p in todo]
        for fut in as_completed(futs):
            p, feats = fut.result()
            done += 1
            pat[p] = feats or {f: np.nan for f in FEATURES}
            new_rows.append({"pair": p, **pat[p]})
            if len(new_rows) >= 20:
                pd.DataFrame(new_rows).to_csv(
                    cache, mode="a", header=not cache.exists(), index=False)
                new_rows = []
                print(f"  [{done}/{len(todo)}] cached", flush=True)
    if new_rows:
        pd.DataFrame(new_rows).to_csv(cache, mode="a", header=not cache.exists(), index=False)

    # per-epoch series: mean of the feature over all pairs ending at that epoch
    for feat in FEATURES:
        by_end: dict[str, list[float]] = defaultdict(list)
        for p, v in pat.items():
            if np.isfinite(v[feat]):
                by_end[p.split("_")[1]].append(v[feat])
        rows = [{"epoch": pd.Timestamp(e, tz="UTC"), "los_mm": float(np.mean(vals))}
                for e, vals in sorted(by_end.items()) if vals]
        df = pd.DataFrame(rows).sort_values("epoch")
        out = CACHE / f"insar_los_pattern_{slug}_{feat}.csv"
        df.to_csv(out, index=False)
        print(f"  [{feat}] wrote {out} ({len(df)} epochs)")


if __name__ == "__main__":
    main()
