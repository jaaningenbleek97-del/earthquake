"""Tier-1 deep-ocean probe — research only, throwaway de-risk. Never writes issued p.

Reads NOAA/NCEI gridded ocean heat content (WOA/Levitus fields) for the two
deepest *readily available* layers (0-700 m and 0-2000 m), sums valid ocean
cells to a yearly global series, then does a coarse forward check of yearly
heat-uptake against yearly first-shock counts. This is a data availability +
signal sanity probe, NOT a test of Buchanan's 4-6 kdbar abyssal claim (that
layer has no gridded monthly/annual product: ~200 Deep Argo floats since 2016
plus sparse ship CTD = a Tier-2 gridding build, not a slice).

The raw .dat files live under data/eval/research/ohc_raw/ (gitignored). Nothing
here touches frozen recipes/models/cards/ledger or the schedule.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from eqpred.catalog import load_comcat, load_comcat_versions
from eqpred.eval.decluster import fresh_hits
from eqpred.eval.horizon import HORIZON_DAYS
from eqpred.paths import data_dir, feature_dir
from eqpred.regions import REGIONS
from eqpred.stamp import parse_utc

TARGETS = (("global", 7.0), ("hikurangi", 5.0), ("alpine", 5.0), ("kermadec", 6.0))
MISSING = -99.9999
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _decode_year(code2: str) -> int:
    """WOA year code: '55' -> 1955, 'A0' -> 2000, 'B0' -> 2010, 'C0' -> 2020."""
    if code2[0].isdigit():
        y2 = int(code2)
        return 1900 + y2 if y2 >= 50 else 2000 + y2
    return 2000 + LETTERS.index(code2[0]) * 10 + int(code2[1])


def parse_dat(path: Path) -> float:
    """Sum valid ocean cells in a WOA heat-content .dat (fixed-width 8-char
    fields, no separators between values)."""
    txt = path.read_text(encoding="ascii", errors="replace")
    txt = txt.replace("\n", "").replace("\r", "").replace("$", "")
    total = 0.0
    for i in range(0, len(txt), 8):
        tok = txt[i : i + 8].strip()
        if not tok:
            continue
        try:
            x = float(tok)
        except ValueError:
            continue
        if x != MISSING and np.isfinite(x):
            total += x
    return total


def build_series(raw_dir: Path, layer: str) -> pd.Series:
    per_year: dict[int, float] = {}
    pat = re.compile(rf"HC_{layer}_([A-Z0-9]{{2}})[A-Z0-9]{{2}}\.dat")
    for f in sorted(raw_dir.glob(f"HC_{layer}_*.dat")):
        m = pat.search(f.name)
        if not m:
            continue
        per_year[_decode_year(m.group(1))] = parse_dat(f)
    return pd.Series(per_year).sort_index()


def yearly_firstshocks(root: Path) -> pd.DataFrame:
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet")
    feat["issue_time"] = parse_utc(feat["issue_time"])
    days = pd.DatetimeIndex(feat["issue_time"])
    catalog = load_comcat(root)
    catalog = catalog.copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog["available_at"] = (
        parse_utc(catalog["available_at"]) if "available_at" in catalog.columns else catalog["observed_at"]
    )
    years = list(range(int(days[0].year), int(days[-1].year) + 1))
    out = pd.DataFrame(index=years)
    for region_id, mag in TARGETS:
        region = REGIONS[region_id]
        hits = fresh_hits(catalog, region, mag, days, HORIZON_DAYS).astype(float)
        s = pd.Series(hits, index=days)
        out[f"firstshock_{region_id}"] = s.groupby(s.index.year).sum()
    return out


def _coarse(driver: pd.Series, fs_df: pd.DataFrame, forward: int) -> list[dict]:
    uptake = driver.diff()
    rows = []
    for col in fs_df.columns:
        q = fs_df[col].reindex(driver.index)
        y = q.shift(forward)
        for name, dv in (("ohc_level", driver), ("ohc_uptake", uptake)):
            a = dv.to_numpy(dtype=float)
            b = y.to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 10:
                rows.append({"driver": name, "region": col, "forward_years": forward,
                             "rho": None, "p": None, "n": int(ok.sum())})
                continue
            rho, p = spearmanr(a[ok], b[ok])
            rows.append({"driver": name, "region": col, "forward_years": forward,
                         "rho": float(rho), "p": float(p), "n": int(ok.sum())})
    return rows


def main() -> None:
    root = Path.cwd()
    raw_dir = data_dir(root) / "eval" / "research" / "ohc_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    s700 = build_series(raw_dir, "0-700")
    s2000 = build_series(raw_dir, "0-2000")
    fs = yearly_firstshocks(root)

    rows = _coarse(s700, fs, 0) + _coarse(s700, fs, 1) + _coarse(s2000, fs, 0) + _coarse(s2000, fs, 1)

    summary = {
        "source": "NOAA/NCEI global ocean heat content (Levitus et al. 2012 WOA fields), yearly",
        "layers": {
            "0-700m": {"years": f"{int(s700.index.min())}-{int(s700.index.max())}", "n": int(len(s700)),
                        "note": "upper ocean"},
            "0-2000m": {"years": f"{int(s2000.index.min())}-{int(s2000.index.max())}", "n": int(len(s2000)),
                        "note": "upper ocean; starts 2005"},
        },
        "abyssal_4_6_kdbar": (
            "No gridded monthly/annual NOAA product exists for 4000-6000 dbar. "
            "Buchanan/Johnson target layer = ~200 Deep Argo floats since 2016 plus "
            "sparse ship CTD -> Tier-2 gridding build, not a slice."
        ),
        "coarse_forward_check": rows,
        "note": (
            "Yearly cadence only, tiny n. 0-700/0-2000m are UPPER ocean, not the "
            "abyssal layer. Spearman between yearly OHC (level or year-over-year "
            "uptake) and yearly first-shock counts (same year, +1 year). Correlation "
            "is not calibration; a trend in either side aliases rho."
        ),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
    }
    dest = data_dir(root) / "eval" / "research"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "deep_ocean_probe.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"0-700m years={int(s700.index.min())}-{int(s700.index.max())} n={len(s700)} "
          f"range={s700.min():.3g}..{s700.max():.3g} (10^18 J)")
    print(f"0-2000m years={int(s2000.index.min())}-{int(s2000.index.max())} n={len(s2000)} "
          f"range={s2000.min():.3g}..{s2000.max():.3g}")
    print(f"\nCoarse forward check (exploratory; tiny n):")
    for r in rows:
        rho = f"{r['rho']:+.3f}" if r["rho"] is not None else "   --"
        p = f"{r['p']:.3f}" if r["p"] is not None else "   --"
        print(f"  {r['driver']:<11} {r['region']:<24} fwd={r['forward_years']} "
              f"rho={rho} p={p} n={r['n']}")
    print(f"\nreport: {dest / 'deep_ocean_probe.json'}")


if __name__ == "__main__":
    main()
