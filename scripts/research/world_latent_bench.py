"""Wire the idea-2 world model's learned latent state into the idea-bench scoring.

The world model (idea 2) builds a causal joint latent of the wave-1 geophysical
state (SVD + multi-scale EMA). This probe exposes a few summary latent signals and
scores them with the SAME harness as the other ideas (odds <=1990, settings
1990-2008, score 2009+), so the learned representation gets a fair supervised test
against the dumb baseline.

Leak safety: the SVD basis and per-feature mean/std are fit ONLY on <= EARLY_END
(1990), then applied to the whole series. EMAs/diffs are strictly causal. This is
deliberately conservative (frozen pre-1990 basis), matching the harness's own
odds-window discipline so the pre-1990 odds never see post-1990 data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eqpred.eval.idea_bench import (  # noqa: E402
    EARLY_END,
    HORIZONS,
    LABELS,
    PLACES,
    TAPE_FOR_LABEL,
    _card,
    _masks,
    load_tape,
)


def latent_signals(days: pd.DatetimeIndex, *, n_comp: int = 24) -> dict[str, np.ndarray]:
    """Leak-safe world-model latent summary signals, aligned to `days` (length n)."""
    df = pd.read_parquet("data/features/wave1_daily.parquet")
    df["issue_time"] = pd.to_datetime(df["issue_time"], utc=True)
    feat = [c for c in df.columns if c != "issue_time"]
    X = df.set_index("issue_time").reindex(days)
    Xv = X[feat].to_numpy(dtype=float)

    early = np.asarray(days <= EARLY_END)
    # fit mean/std + SVD basis strictly on <=1990 (frozen, applied forward)
    mu = np.nanmean(Xv[early], axis=0)
    sd = np.nanstd(Xv[early], axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    Z = (Xv - mu[None, :]) / sd[None, :]
    M = np.isfinite(Z).astype(np.float32)
    Zimp = np.where(M > 0, np.clip(Z, -10.0, 10.0), 0.0).astype(np.float32)
    cat = np.hstack([Zimp, M])

    k = min(n_comp, cat.shape[1] - 1, int(early.sum()) - 2)
    svd = TruncatedSVD(n_components=k, random_state=0)
    svd.fit(cat[early])
    H = svd.transform(cat).astype(np.float32)
    hs = np.std(H[early], axis=0)
    hs = np.where(hs > 1e-6, hs, 1.0)
    H = (H / hs[None, :]).astype(np.float32)

    norm = np.sqrt((H[:, :8] ** 2).sum(axis=1))
    vel = np.zeros_like(norm)
    vel[1:] = norm[1:] - norm[:-1]

    return {
        "latent_pc1": H[:, 0],
        "latent_pc2": H[:, 1],
        "latent_pc3": H[:, 2],
        "latent_norm": norm,
        "latent_vel": vel,
    }


def main() -> None:
    root: Path | None = None
    cards: list[dict] = []
    for version in (1, 2):
        tape = load_tape(root, name=TAPE_FOR_LABEL[version])
        if tape is None:
            print(f"skip answer key {version}: tape not built", flush=True)
            continue
        meta = tape["meta"]
        days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
        catalog_end = days[-1]
        signals = latent_signals(days)
        packed = tape["npz"]
        print(f"answer key v{version}: {len(days)} days {days[0].date()} -> {days[-1].date()}", flush=True)
        for horizon in HORIZONS:
            info = meta["horizons"].get(str(horizon))
            if not info:
                continue
            masks = _masks(days, horizon, catalog_end)
            for place in PLACES:
                if place not in info["regions"]:
                    continue
                hits = np.asarray(packed[f"{horizon}_{place}_y"], dtype=float)
                usual = np.asarray(packed[f"{horizon}_{place}_c"], dtype=float)
                row, _chance = _card("world_latent", signals, hits, usual, masks)
                row.update({
                    "place": place,
                    "place_label": LABELS.get(place, place),
                    "horizon_days": horizon,
                    "magnitude_min": info["mags"][place],
                    "answer_key": f"fresh.v{version}",
                })
                cards.append(row)

    print("\n=== world_latent vs baseline (odds<=1990, settings 1990-2008, score 2009+) ===")
    adopted = [c for c in cards if c["adopted"]]
    passed = [c for c in cards if c["passed"]]
    print(f"cards={len(cards)}  adopted={len(adopted)}  passed={len(passed)}")
    print(f"{'place':10s} {'h':>2s} {'key':>9s} {'var':22s} {'adopt':>5s} {'point':>5s} {'gain':>8s} {'passed':>6s}")
    for c in sorted(cards, key=lambda r: -((r.get("later") or {}).get("information_gain") or -9)):
        later = c.get("later") or {}
        gain = later.get("information_gain")
        print(
            f"{c['place']:10s} {c['horizon_days']:>2d} {c['answer_key']:>9s} "
            f"{str(c.get('variation')):22s} {str(c['adopted']):>5s} {str(c['pointed_right']):>5s} "
            f"{str(gain):>8s} {str(c['passed']):>6s}"
        )

    out = {
        "note": "world-model latent summary signals scored via the idea-bench harness (odds<=1990, settings 1990-2008, score 2009+)",
        "n_cards": len(cards),
        "n_adopted": len(adopted),
        "n_passed": len(passed),
        "cards": cards,
    }
    Path("data/eval/research/world_latent_bench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote data/eval/research/world_latent_bench.json")


if __name__ == "__main__":
    main()
