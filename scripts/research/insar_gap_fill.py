"""Fill InSAR pattern gaps without rewriting frozen caches.

Existing `insar_pat_{slug}.csv` files and `insar_los_pattern_*` series stay untouched.
Newly fetched pairs land in `insar_pat_{slug}_gappatch.csv`; a merged series is written
to `insar_los_pattern_{slug}_{feat}_gappatched.csv` for a separate refutation run.

Sequential by design (bounded memory), with an explicit free-space floor, atomic
per-file writes, retry and manifest logging via insar_stage_a.fetch_tif_cached.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insar_pattern import FEATURES, spatial_features  # noqa: E402
from insar_stage_a import FRAMES, RAW_DIR, fetch_tif_cached  # noqa: E402

CACHE = Path("data/eval/research")
DEFAULT_FLOOR_GIB = 25.0


def check_space(free_bytes: int, floor_gib: float = DEFAULT_FLOOR_GIB) -> None:
    free_gib = free_bytes/2**30
    if free_gib < floor_gib:
        raise RuntimeError(f'Only {free_gib:.1f} GiB free space; need at least {floor_gib:.0f} GiB before downloads')


def merge_patch(base: pd.DataFrame, patch: pd.DataFrame) -> pd.DataFrame:
    """Patch rows win; original rows are never mutated."""
    keep = base.set_index('pair')
    for row in patch.set_index('pair').itertuples():
        keep.loc[row.Index, list(FEATURES)] = [getattr(row,f) for f in FEATURES]
    return keep.reset_index()


def derive_series(frame: pd.DataFrame, feature: str) -> pd.DataFrame:
    by_end: dict[str, list[float]] = defaultdict(list)
    for row in frame.itertuples():
        value = getattr(row, feature)
        epoch_values = by_end[row.pair.split('_')[1]]
        if np.isfinite(value):
            epoch_values.append(float(value))
    rows = [dict(epoch=pd.Timestamp(e,tz='UTC'), los_mm=float(np.mean(v)) if v else np.nan)
            for e, v in sorted(by_end.items())]
    return pd.DataFrame(rows).sort_values('epoch') if rows else pd.DataFrame(columns=['epoch','los_mm'])


def missing_pairs(slug: str, patch: pd.DataFrame | None) -> list[str]:
    cache = CACHE/f'insar_pat_{slug}.csv'
    base = pd.read_csv(cache)
    have = set(base.loc[base[list(FEATURES)].notna().all(axis=1),'pair'])
    if patch is not None and not patch.empty:
        have |= set(patch.loc[patch[list(FEATURES)].notna().all(axis=1),'pair'])
    return [p for p in base.loc[base[list(FEATURES)].isna().any(axis=1),'pair'].tolist() if p not in have]


def fetch_one(track: str, frame: str, pair: str, *, cache_only: bool = False) -> dict | None:
    d1,d2 = pair.split('_')
    try:
        if cache_only:
            local = RAW_DIR / track / frame / f'{pair}.geo.unw.tif'
            if not local.is_file():
                return None
            unw = tifffile.imread(local)
        else:
            unw = fetch_tif_cached(track,frame,d1,d2,'unw')
        feats = spatial_features(unw)
        del unw
        if feats is None or not all(np.isfinite(feats[f]) for f in FEATURES):
            raise ValueError('Raster has insufficient usable phase pixels or gradients')
        return dict(pair=pair, **feats)
    except Exception as exc:  # noqa: BLE001 — record and continue
        print(f'    {pair}: fetch failed ({type(exc).__name__}: {exc})',flush=True)
        log = CACHE/'gap_repair_failures.jsonl'
        with log.open('a',encoding='utf-8') as fh:
            fh.write(json.dumps(dict(pair=pair,error=f'{type(exc).__name__}: {exc}',
                                     at=datetime.now(timezone.utc).isoformat()))+'\n')
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--slug',required=True,choices=[s for _t,_f,s in FRAMES])
    ap.add_argument('--limit',type=int,default=None,help='stop after N successful pairs')
    ap.add_argument('--floor-gib',type=float,default=DEFAULT_FLOOR_GIB)
    ap.add_argument('--cache-only', action='store_true', help='retry from local GeoTIFFs without network')
    args = ap.parse_args()
    import shutil
    check_space(shutil.disk_usage(CACHE).free,args.floor_gib)
    track,frame,slug = next((t,f,s) for t,f,s in FRAMES if s==args.slug)
    patch_path = CACHE/f'insar_pat_{slug}_gappatch.csv'
    patch = pd.read_csv(patch_path) if patch_path.exists() else pd.DataFrame(columns=['pair',*FEATURES])
    todo = missing_pairs(slug,patch)
    print(f'{slug}: {len(todo)} missing pairs queued (patch has {len(patch)})',flush=True)
    done = 0
    for pair in todo:
        if args.limit is not None and done >= args.limit:
            print('limit reached',flush=True)
            break
        check_space(shutil.disk_usage(CACHE).free,args.floor_gib)
        row = fetch_one(track,frame,pair,cache_only=args.cache_only)
        if row is None:
            continue
        frame_row = pd.DataFrame([row])
        patch = pd.concat([patch[~patch.pair.isin(frame_row.pair)],frame_row],ignore_index=True)
        patch.to_csv(patch_path,index=False)
        done += 1
        if done % 10 == 0:
            print(f'  {done}/{len(todo)} repaired',flush=True)
    base = pd.read_csv(CACHE/f'insar_pat_{slug}.csv')
    merged = merge_patch(base,patch) if len(patch) else base
    remaining = merged[list(FEATURES)].isna().any(axis=1).sum()
    report = dict(slug=slug,patch_rows=int(len(patch)),remaining_missing=int(remaining))
    for feature in FEATURES:
        series = derive_series(merged,feature)
        out = CACHE/f'insar_los_pattern_{slug}_{feature}_gappatched.csv'
        series.to_csv(out,index=False)
        report[feature+'_epochs'] = len(series)
        print(f'  [{feature}] wrote {out} ({len(series)} epochs)',flush=True)
    merged.to_csv(CACHE/f'insar_pat_{slug}_gappatched.csv',index=False)
    (CACHE/f'insar_gap_fill_{slug}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
