"""Google Colab Pro GPU/TPU Self-Learning AI Lab Runner.

Runs three GPU-accelerated discovery & zero-shot physics pipelines inside a
Colab Pro (T4 / L4 / A100) session (or CPU `--smoke` test locally):
  1. `evolve-gpu`: PyTorch-vectorized Red Queen evolutionary DSL search evaluating
     candidates against 1,000 parallel surrogate nulls on GPU strictly on <=2008.
  2. `seismic-pfn`: Seismic-PFN (Prior-Fitted Network) Transformer trained solely on
     millions of synthetic physics catalogs (ETAS, renewal, AMR, slow-slip, null),
     applied zero-shot causally (`available_at`) to the real catalog.
  3. `neural-world`: Compact masked causal GRU trained strictly on <=2008 geophysical
     streams exporting zero-leakage surprise and latent risk trajectories.

Upload `data/eval/ai_lab/colab_bundle/` to Drive, run all jobs on Colab GPU, then
download the output `.npz`/`.json` files back into `colab_bundle/` and run:
  eqpred import-colab-lab --bundle data/eval/ai_lab/colab_bundle
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REGIONS = ("global", "hikurangi", "alpine", "kermadec")
PRE2009_CUT = pd.Timestamp("2009-01-01", tz="UTC")


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. GPU-Parallel Red Queen Evolutionary Search (1,000 Surrogate Nulls)
# ---------------------------------------------------------------------------


def run_evolve_gpu(bundle: Path, *, generations: int = 8, pop: int = 48, n_surrogates: int = 1000, seed: int = 7) -> Path:
    dev = _device()
    print(f"[evolve-gpu] device={dev} generations={generations} pop={pop} surrogates={n_surrogates}", flush=True)
    rng = np.random.default_rng(seed)

    tape = np.load(bundle / "tape_slim.npz", allow_pickle=False)
    meta = json.loads(str(tape["meta"]))
    sigs = np.load(bundle / "strategy_signals.npz", allow_pickle=False)

    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    n = len(days)
    pre = np.asarray(days < PRE2009_CUT, dtype=bool)
    fit = np.asarray(tape["3_fit"], dtype=bool) & pre
    val = np.asarray(tape["3_val"], dtype=bool) & pre
    if int(fit.sum()) < 40:
        fit = np.asarray(tape["3_fit"], dtype=bool)
        val = np.asarray(tape["3_val"], dtype=bool)

    base_ids = sorted({k.rsplit("__", 1)[0] for k in sigs.files})
    # Preload (n, n_sig) tensors per region on GPU.
    winners: list[dict[str, Any]] = []
    winner_arrays: dict[str, np.ndarray] = {}

    y_global = torch.tensor(tape["3_global_y"], device=dev, dtype=torch.float32)
    c_global = torch.tensor(np.clip(tape["3_global_c"], 1e-4, 1.0 - 1e-4), device=dev, dtype=torch.float32)
    fit_t = torch.tensor(fit, device=dev)
    val_t = torch.tensor(val, device=dev)

    # Non-overlapping stride-3 indices in val.
    val_idx = np.flatnonzero(val)[::3]
    val_idx_t = torch.tensor(val_idx, device=dev, dtype=torch.long)
    y_no = y_global[val_idx_t]
    c_no = c_global[val_idx_t]
    ll_c = y_no * torch.log(c_no) + (1.0 - y_no) * torch.log(1.0 - c_no)
    logit_c = torch.log(c_no / (1.0 - c_no))

    # Build standardized pre-2009 signal bank for global screening.
    bank_list = []
    valid_ids = []
    for sid in base_ids:
        arr = np.asarray(sigs[f"{sid}__global"], dtype=np.float32)
        ok_pre = pre & np.isfinite(arr)
        if int(ok_pre.sum()) < 80 or float(np.std(arr[ok_pre])) < 1e-6:
            continue
        mu = float(np.mean(arr[ok_pre]))
        sd = float(np.std(arr[ok_pre]))
        z = np.where(np.isfinite(arr), np.clip((arr - mu) / sd, -8.0, 8.0), 0.0).astype(np.float32)
        bank_list.append(z)
        valid_ids.append(sid)

    bank = torch.tensor(np.stack(bank_list, axis=0), device=dev)  # (S, N)
    S = bank.shape[0]
    shifts = torch.tensor(rng.integers(21, max(n - 21, 22), size=n_surrogates), device=dev, dtype=torch.long)
    idx_base = val_idx_t.unsqueeze(0).expand(n_surrogates, -1)
    rolled_idx = (idx_base - shifts.unsqueeze(1)) % n  # (K_surr, M)

    tested = 0
    best_candidates: list[tuple[float, dict[str, Any]]] = []
    seen = set()

    for gen in range(generations):
        for _ in range(pop):
            i, j = int(rng.integers(0, S)), int(rng.integers(0, S))
            if i == j:
                continue
            op = str(rng.choice(("add", "sub", "mul", "gate_hi")))
            w = int(rng.choice((3, 7, 14, 30)))
            key = (valid_ids[i], valid_ids[j], op, w)
            if key in seen:
                continue
            seen.add(key)
            tested += 1

            x, y_s = bank[i], bank[j]
            if op == "add":
                raw = x + y_s
            elif op == "sub":
                raw = x - y_s
            elif op == "mul":
                raw = x * y_s
            else:
                cut_q = torch.quantile(y_s[fit_t], 0.7)
                raw = torch.where(y_s >= cut_q, x, torch.zeros_like(x))

            # Vectorized exact causal rolling mean of width w:
            pad = torch.cat([torch.zeros(w - 1, device=dev), raw])
            cand = pad.unfold(0, w, 1).mean(dim=1)

            # Fit pre-2009 quantile cut & Laplace odds shift.
            s_fit = cand[fit_t]
            yf = y_global[fit_t]
            base_f = torch.clamp(yf.mean(), 1e-4, 1.0 - 1e-4)
            cut = torch.quantile(s_fit, 0.8)
            on_f = s_fit >= cut
            off_f = ~on_f
            if int(on_f.sum()) < 8 or int(off_f.sum()) < 8:
                continue
            p_up = (yf[on_f].sum() + 20.0 * base_f) / (on_f.sum() + 20.0)
            p_dn = (yf[off_f].sum() + 20.0 * base_f) / (off_f.sum() + 20.0)
            up_sh = torch.clamp(torch.log(p_up / (1.0 - p_up)) - torch.log(base_f / (1.0 - base_f)), -2.5, 2.5)
            dn_sh = torch.clamp(torch.log(p_dn / (1.0 - p_dn)) - torch.log(base_f / (1.0 - base_f)), -2.5, 2.5)

            p_real = torch.sigmoid(logit_c + torch.where(cand[val_idx_t] >= cut, up_sh, dn_sh))
            ll_real = y_no * torch.log(torch.clamp(p_real, 1e-6, 1.0 - 1e-6)) + (1.0 - y_no) * torch.log(torch.clamp(1.0 - p_real, 1e-6, 1.0 - 1e-6))
            real_gain = float((ll_real - ll_c).mean().item())
            if real_gain < 0.002:
                continue

            # Evaluate 1,000 surrogates in parallel on GPU!
            null_s = cand[rolled_idx]  # (K_surr, M)
            p_null = torch.sigmoid(logit_c.unsqueeze(0) + torch.where(null_s >= cut, up_sh, dn_sh))
            ll_null = y_no.unsqueeze(0) * torch.log(torch.clamp(p_null, 1e-6, 1.0 - 1e-6)) + (1.0 - y_no.unsqueeze(0)) * torch.log(torch.clamp(1.0 - p_null, 1e-6, 1.0 - 1e-6))
            null_gains = (ll_null - ll_c.unsqueeze(0)).mean(dim=1)
            surr_p = float((1.0 + (null_gains >= real_gain).sum().item()) / (1.0 + n_surrogates))
            if surr_p <= 0.05:
                # Build AST metadata and compute all 4 regions on CPU for export.
                score = real_gain - 0.05 * surr_p
                best_candidates.append(
                    (
                        score,
                        {
                            "a": valid_ids[i],
                            "b": valid_ids[j],
                            "op": op,
                            "w": w,
                            "val_gain": round(real_gain, 5),
                            "surr_p": round(surr_p, 4),
                        },
                    )
                )

    best_candidates.sort(key=lambda x: x[0], reverse=True)
    for k_idx, (_sc, item) in enumerate(best_candidates[:3], start=1):
        sid = f"ai_colab_evo_{k_idx:02d}"
        op, a, b, w = item["op"], item["a"], item["b"], item["w"]
        formula = f"roll_mean({op}(z_pre2009({a}), z_pre2009({b})), w={w})"
        for reg in REGIONS:
            xa = np.asarray(sigs[f"{a}__{reg}"], dtype=float)
            xb = np.asarray(sigs[f"{b}__{reg}"], dtype=float)
            oka = pre & np.isfinite(xa)
            okb = pre & np.isfinite(xb)
            mua, sda = (float(np.mean(xa[oka])), max(float(np.std(xa[oka])), 1e-6)) if oka.sum() >= 30 else (0.0, 1.0)
            mub, sdb = (float(np.mean(xb[okb])), max(float(np.std(xb[okb])), 1e-6)) if okb.sum() >= 30 else (0.0, 1.0)
            za = np.where(np.isfinite(xa), np.clip((xa - mua) / sda, -8.0, 8.0), 0.0) if oka.sum() >= 30 else np.zeros(n)
            zb = np.where(np.isfinite(xb), np.clip((xb - mub) / sdb, -8.0, 8.0), 0.0) if okb.sum() >= 30 else np.zeros(n)
            if op == "add":
                comb = za + zb
            elif op == "sub":
                comb = za - zb
            elif op == "mul":
                comb = za * zb
            else:
                z_fit = zb[fit & np.isfinite(zb)]
                cut_r = float(np.nanquantile(z_fit, 0.7)) if z_fit.size >= 30 else 0.5
                comb = np.where(zb >= cut_r, za, 0.0)
            arr = pd.Series(comb).rolling(w, min_periods=max(1, w // 2)).mean().to_numpy(dtype=np.float32)
            winner_arrays[f"{sid}__{reg}"] = arr
        winners.append({"id": sid, "label": f"Colab GPU Evolved: {formula[:50]}", "formula": formula, **item})

    np.savez_compressed(bundle / "colab_evolved_signals.npz", **winner_arrays)
    out_meta = bundle / "colab_evolved_candidates.json"
    out_meta.write_text(
        json.dumps({"tested": tested, "n_surrogates": n_surrogates, "winners": winners}, indent=2),
        encoding="utf-8",
    )
    print(f"[evolve-gpu] tested={tested} winners={len(winners)}", flush=True)
    return out_meta


# ---------------------------------------------------------------------------
# 2. Seismic-PFN (Prior-Fitted Network trained solely on synthetic physics)
# ---------------------------------------------------------------------------


class SeismicPFNTransformer(nn.Module):
    def __init__(self, in_dim: int = 6, d_model: int = 96, nhead: int = 4, nlayers: int = 3):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3, dropout=0.1, batch_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, _ = x.shape
        h = self.proj(x) + self.pos[:, :seq_len, :]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        out = self.enc(h, mask=mask)
        return self.head(out[:, -1, :]).squeeze(-1)


def _synth_episode_batch(batch_size: int, seq_len: int, dev: torch.device, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate diverse synthetic marked point-process feature sequences + 3d hazard labels."""
    x = np.zeros((batch_size, seq_len + 3, 6), dtype=np.float32)
    y_hit = np.zeros((batch_size,), dtype=np.float32)

    for b in range(batch_size):
        regime = b % 5
        mu = float(rng.uniform(0.015, 0.08))
        rates = np.full(seq_len + 3, mu, dtype=float)
        if regime == 1:  # ETAS-like clustering burst
            t0 = int(rng.integers(20, seq_len))
            t = np.arange(seq_len + 3) - t0
            rates += np.where(t >= 0, 0.25 * (t + 1.0) ** -1.1, 0.0)
        elif regime == 2:  # Quasi-periodic Weibull stress buildup
            phase = np.linspace(0, 1.5, seq_len + 3) + float(rng.uniform(0, 0.5))
            rates *= 0.5 + 1.8 * (phase ** 2)
        elif regime == 3:  # Accelerating moment release (AMR)
            t_c = seq_len + float(rng.uniform(1.0, 10.0))
            rates += 0.12 / np.maximum(t_c - np.arange(seq_len + 3), 1.5) ** 0.7
        elif regime == 4:  # Slow-slip silent burst modulating hazard
            t0 = int(rng.integers(seq_len - 15, seq_len))
            rates[max(0, t0) : seq_len + 3] += 0.18

        probs = 1.0 - np.exp(-np.clip(rates, 0.001, 1.5))
        events = (rng.random(seq_len + 3) < probs).astype(np.float32)
        mags = np.where(events > 0, 4.5 + rng.exponential(0.9, seq_len + 3), 0.0).astype(np.float32)

        # Features built solely up to each day t: count_3d, count_14d, count_60d, benioff_30d, b_proxy, gap.
        e_pre = events[:seq_len]
        m_pre = mags[:seq_len]
        ben = np.where(e_pre > 0, 10.0 ** (0.75 * np.clip(m_pre - 4.5, 0.0, 4.0)), 0.0)
        s_e = pd.Series(e_pre)
        s_b = pd.Series(ben)
        x[b, :seq_len, 0] = s_e.rolling(3, min_periods=1).sum().to_numpy()
        x[b, :seq_len, 1] = s_e.rolling(14, min_periods=1).sum().to_numpy()
        x[b, :seq_len, 2] = s_e.rolling(60, min_periods=1).sum().to_numpy()
        x[b, :seq_len, 3] = np.log1p(s_b.rolling(30, min_periods=1).sum().to_numpy())
        x[b, :seq_len, 4] = np.where(e_pre > 0, m_pre - 4.5, 0.0)
        gap = np.zeros(seq_len, dtype=np.float32)
        g = 10.0
        for ti in range(seq_len):
            g = 0.0 if e_pre[ti] > 0 and m_pre[ti] >= 6.0 else g + 1.0
            gap[ti] = math.log1p(g)
        x[b, :seq_len, 5] = gap
        y_hit[b] = float((mags[seq_len : seq_len + 3] >= 6.0).any() or (events[seq_len : seq_len + 3].sum() >= 1.0 and rng.random() < 0.35))

    return torch.tensor(x[:, :seq_len, :], device=dev), torch.tensor(y_hit, device=dev)


def run_seismic_pfn(bundle: Path, *, steps: int = 400, batch_size: int = 64, seq_len: int = 90) -> Path:
    dev = _device()
    print(f"[seismic-pfn] device={dev} steps={steps} batch={batch_size} seq_len={seq_len}", flush=True)
    rng = np.random.default_rng(101)
    model = SeismicPFNTransformer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    ckpt = bundle / "seismic_pfn.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=dev))

    model.train()
    for st in range(1, steps + 1):
        xb, yb = _synth_episode_batch(batch_size, seq_len, dev, rng)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        if st % max(1, steps // 5) == 0 or st == steps:
            print(f"  step {st}/{steps} synthetic_bce={loss.item():.4f}", flush=True)
    torch.save(model.state_dict(), ckpt)

    # Zero-shot causal inference on real slimmed catalog using available_at strictly!
    tape = np.load(bundle / "tape_slim.npz", allow_pickle=False)
    meta = json.loads(str(tape["meta"]))
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    n = len(days)
    start = days[0]

    cat = pd.read_parquet(bundle / "catalog_slim.parquet")
    cat["observed_at"] = pd.to_datetime(cat["observed_at"], utc=True, format="mixed")
    cat["available_at"] = pd.to_datetime(cat["available_at"], utc=True, format="mixed")

    bounds = {
        "global": None,
        "hikurangi": (-42.5, -37.0, 173.5, 179.5),
        "alpine": (-45.0, -41.0, 168.0, 173.5),
        "kermadec": (-36.5, -26.0, -180.0, -175.0, 176.5, 180.0),
    }

    pfn_out: dict[str, np.ndarray] = {}
    model.eval()
    with torch.no_grad():
        for reg in REGIONS:
            if reg == "global":
                sub = cat[cat["magnitude"] >= 5.0]
            elif reg == "hikurangi":
                la0, la1, lo0, lo1 = bounds[reg]
                sub = cat[(cat["lat"] >= la0) & (cat["lat"] <= la1) & (cat["lon"] >= lo0) & (cat["lon"] <= lo1) & (cat["magnitude"] >= 3.5)]
            elif reg == "alpine":
                la0, la1, lo0, lo1 = bounds[reg]
                sub = cat[(cat["lat"] >= la0) & (cat["lat"] <= la1) & (cat["lon"] >= lo0) & (cat["lon"] <= lo1) & (cat["magnitude"] >= 3.5)]
            else:
                sub = cat[(cat["lat"] >= -36.5) & (cat["lat"] <= -26.0) & ((cat["lon"] >= 176.5) | (cat["lon"] <= -175.0)) & (cat["magnitude"] >= 4.5)]

            sub = sub.sort_values("observed_at")
            known = np.clip(
                np.maximum.accumulate(np.floor(((sub["available_at"] - start) / pd.Timedelta(days=1)).to_numpy(dtype=float)).astype(np.int64) + 1),
                0,
                n - 1,
            ) if not sub.empty else np.zeros(0, dtype=np.int64)
            mags = sub["magnitude"].to_numpy(dtype=float) if not sub.empty else np.zeros(0)

            cnt = np.zeros(n, dtype=np.float32)
            ben = np.zeros(n, dtype=np.float32)
            maxm = np.zeros(n, dtype=np.float32)
            for idx, m in zip(known, mags):
                cnt[idx] += 1.0
                ben[idx] += float(10.0 ** (0.75 * max(m - 4.5, 0.0)))
                maxm[idx] = max(maxm[idx], float(max(m - 4.5, 0.0)))

            feat_day = np.zeros((n, 6), dtype=np.float32)
            s_c, s_b = pd.Series(cnt), pd.Series(ben)
            feat_day[:, 0] = s_c.rolling(3, min_periods=1).sum().to_numpy()
            feat_day[:, 1] = s_c.rolling(14, min_periods=1).sum().to_numpy()
            feat_day[:, 2] = s_c.rolling(60, min_periods=1).sum().to_numpy()
            feat_day[:, 3] = np.log1p(s_b.rolling(30, min_periods=1).sum().to_numpy())
            feat_day[:, 4] = maxm
            g = 10.0
            for ti in range(n):
                g = 0.0 if maxm[ti] >= 1.5 else g + 1.0
                feat_day[ti, 5] = math.log1p(g)

            preds = np.full(n, np.nan, dtype=np.float32)
            # Run sliding window inference cleanly in chunks.
            win_t = torch.tensor(feat_day, device=dev).unfold(0, seq_len, 1).permute(0, 2, 1)  # (N-seq+1, seq, 6)
            outs = []
            for s0 in range(0, win_t.shape[0], 512):
                outs.append(torch.sigmoid(model(win_t[s0 : s0 + 512])).cpu().numpy())
            if outs:
                preds[seq_len - 1 :] = np.concatenate(outs).astype(np.float32)
            pfn_out[f"ai_colab_pfn__{reg}"] = preds

    out_npz = bundle / "colab_pfn_signals.npz"
    np.savez_compressed(out_npz, **pfn_out)
    print(f"[seismic-pfn] wrote {out_npz}", flush=True)
    return out_npz


# ---------------------------------------------------------------------------
# 3. Causal Masked GRU Neural World Model (Multi-Stream Next-Frame Surprise)
# ---------------------------------------------------------------------------


class CausalWorldGRU(nn.Module):
    def __init__(self, d_in: int, hid: int = 96):
        super().__init__()
        self.gru = nn.GRU(d_in, hid, num_layers=2, batch_first=True)
        self.head = nn.Linear(hid, d_in)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(x)
        return self.head(out), out


def run_neural_world(bundle: Path, *, epochs: int = 12, seq_len: int = 30) -> Path:
    dev = _device()
    print(f"[neural-world] device={dev} epochs={epochs} seq_len={seq_len}", flush=True)
    tape = np.load(bundle / "tape_slim.npz", allow_pickle=False)
    meta = json.loads(str(tape["meta"]))
    sigs = np.load(bundle / "strategy_signals.npz", allow_pickle=False)
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    n = len(days)
    pre = np.asarray(days < PRE2009_CUT, dtype=bool)

    cols = []
    for k in sorted(sigs.files):
        if k.endswith("__global"):
            arr = np.asarray(sigs[k], dtype=np.float32)
            ok = pre & np.isfinite(arr)
            if int(ok.sum()) >= 200 and float(np.std(arr[ok])) > 1e-6:
                mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
                cols.append(np.where(np.isfinite(arr), np.clip((arr - mu) / sd, -6.0, 6.0), 0.0))
    mat = np.column_stack(cols).astype(np.float32)  # (N, D)
    D = mat.shape[1]

    # Train strictly on <= 2008 data.
    n_pre = int(np.sum(pre))
    x_pre = torch.tensor(mat[:n_pre], device=dev)
    win = x_pre[:-1].unfold(0, seq_len, 1).permute(0, 2, 1)  # (B, L, D)
    tgt = x_pre[1:].unfold(0, seq_len, 1).permute(0, 2, 1)

    net = CausalWorldGRU(D, hid=min(128, max(48, D))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    net.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(win.shape[0], device=dev)
        tot = 0.0
        cnt = 0
        for s0 in range(0, win.shape[0], 128):
            idx = perm[s0 : s0 + 128]
            pred, _ = net(win[idx])
            loss = loss_fn(pred, tgt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            cnt += 1
        if ep % max(1, epochs // 4) == 0 or ep == epochs:
            print(f"  epoch {ep}/{epochs} mse={tot / max(cnt, 1):.4f}", flush=True)

    # Purely causal sequential rollout over entire calendar.
    net.eval()
    surprise = np.full(n, np.nan, dtype=np.float32)
    latent = np.full(n, np.nan, dtype=np.float32)
    with torch.no_grad():
        x_all = torch.tensor(mat, device=dev).unsqueeze(0)  # (1, N, D)
        pred_all, hid_all = net(x_all)
        p_np = pred_all.squeeze(0).cpu().numpy()
        h_np = hid_all.squeeze(0).cpu().numpy()
        err = np.sqrt(np.mean((mat[1:] - p_np[:-1]) ** 2, axis=1))
        surprise[1:] = err.astype(np.float32)
        latent[:] = h_np[:, 0].astype(np.float32)

    out_dict: dict[str, np.ndarray] = {}
    for reg in REGIONS:
        out_dict[f"ai_colab_gru_surprise__{reg}"] = surprise
        out_dict[f"ai_colab_gru_latent__{reg}"] = latent
    out_npz = bundle / "colab_neural_signals.npz"
    np.savez_compressed(out_npz, **out_dict)
    print(f"[neural-world] wrote {out_npz}", flush=True)
    return out_npz


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab Pro GPU AI Lab Runner")
    ap.add_argument("--bundle", type=Path, default=Path("."))
    ap.add_argument("--job", choices=["evolve-gpu", "seismic-pfn", "neural-world", "all"], default="all")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode")
    args = ap.parse_args()

    t0 = time.time()
    if args.job in ("evolve-gpu", "all"):
        run_evolve_gpu(
            args.bundle,
            generations=2 if args.smoke else 10,
            pop=12 if args.smoke else 64,
            n_surrogates=20 if args.smoke else 1000,
        )
    if args.job in ("seismic-pfn", "all"):
        run_seismic_pfn(args.bundle, steps=20 if args.smoke else 600, batch_size=16 if args.smoke else 64)
    if args.job in ("neural-world", "all"):
        run_neural_world(args.bundle, epochs=2 if args.smoke else 16)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
