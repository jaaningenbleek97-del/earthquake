"""Idea 2 (world model) — self-supervised wave-1 next-frame predictor & surprise probe.

Trains a strictly causal next-day predictor over the selected wave-1 geophysical
state (past W=30 days -> tomorrow's normalized state across all kept columns),
without using any earthquake target labels during representation/forecast training.

Leak-safety invariants:
  - Chronological splits only (no shuffling): train <= 2008-12-31, val <= 2016-12-31,
    test > 2016-12-31.
  - Per-feature mean and standard deviation are computed strictly on train rows.
  - Missingness is handled explicitly via observation masks (M) and train-only
    mean imputation (Z = 0 in train-standardized space), never full-series stats.
  - Hyperparameters, surprise covariance (Ledoit-Wolf), and q80/q90 alert
    thresholds are fit strictly on train/val; test (2017+) is evaluated once.
  - Phase 3 (surprise -> mainshock discrimination) is a standalone probe using
    existing target definitions (global M7+, hikurangi/alpine M5+, kermadec M6+)
    and does NOT emit calibrated probabilities or touch the live ledger/cards.

Backends:
  - joint_state: fast CPU-only multivariate causal state-space + AR(W) residual model.
  - gru:         compact PyTorch 2-layer GRU (~1.8M params) for Colab T4 GPU / CPU.
  - transformer: compact PyTorch 3-layer causal Transformer (~2.1M params) for T4.

Usage:
  .venv/Scripts/python.exe scripts/research/world_model_train.py --smoke-test
  .venv/Scripts/python.exe scripts/research/world_model_train.py --backend joint_state
  # In Colab T4 GPU:
  python world_model_train.py --parquet wave1_daily.parquet --backend gru --epochs 30 --skip-surprise
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

TRAIN_END = pd.Timestamp("2008-12-31", tz="UTC")
VAL_END = pd.Timestamp("2016-12-31", tz="UTC")
DEFAULT_WINDOW = 30
PROBE_HORIZONS = (3, 7, 30)
MIN_OBS_FEATURES = 10


def _causal_ema(x: np.ndarray, halflife_days: float) -> np.ndarray:
    """Strictly causal exponential moving average over rows (axis=0)."""
    alpha = 1.0 - math.exp(-math.log(2.0) / max(float(halflife_days), 0.25))
    out = np.empty_like(x, dtype=np.float32)
    cur = np.zeros(x.shape[1], dtype=np.float32)
    one_minus = np.float32(1.0 - alpha)
    a = np.float32(alpha)
    for t in range(x.shape[0]):
        cur = a * x[t] + one_minus * cur
        out[t] = cur
    return out


def load_and_prepare(
    parquet_path: Path,
    *,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Load wave1_daily.parquet, enforce continuous daily grid, normalize on train only."""
    df = pd.read_parquet(parquet_path)
    df["issue_time"] = pd.to_datetime(df["issue_time"], utc=True)
    df = df.sort_values("issue_time").drop_duplicates("issue_time", keep="last")
    if smoke_test:
        # Preserve train/val/test boundaries while trimming runtime for fast CPU CI checks.
        df = df.loc[
            (df["issue_time"] >= pd.Timestamp("2003-01-01", tz="UTC"))
            & (df["issue_time"] <= pd.Timestamp("2020-12-31", tz="UTC"))
        ].copy()
        feat_cols = [c for c in df.columns if c != "issue_time"]
        spf_cols = [c for c in feat_cols if c.startswith("spf_")][:8]
        other_cols = [c for c in feat_cols if not c.startswith("spf_")][:56]
        keep = [*spf_cols, *other_cols]
        df = df[["issue_time", *keep]]

    X = df.set_index("issue_time").apply(pd.to_numeric, errors="coerce").asfreq("D")
    days = X.index
    cols = list(X.columns)
    Xv = X.to_numpy(dtype=np.float64)

    train_mask = np.asarray(days <= TRAIN_END)
    val_mask = np.asarray((days > TRAIN_END) & (days <= VAL_END))
    test_mask = np.asarray(days > VAL_END)

    # Strictly train-only location & scale.
    mu = np.zeros(len(cols), dtype=np.float64)
    sd = np.ones(len(cols), dtype=np.float64)
    for j in range(len(cols)):
        tr_vals = Xv[train_mask, j]
        tr_vals = tr_vals[np.isfinite(tr_vals)]
        if tr_vals.size >= 10:
            m = float(np.mean(tr_vals))
            s = float(np.std(tr_vals))
            mu[j] = m
            sd[j] = s if (np.isfinite(s) and s > 1e-8) else 1.0

    Z_raw = (Xv - mu[None, :]) / sd[None, :]
    M = np.isfinite(Z_raw).astype(np.float32)
    Z_imp = np.where(M > 0, np.clip(Z_raw, -10.0, 10.0), 0.0).astype(np.float32)
    return {
        "days": days,
        "columns": cols,
        "Z_raw": Z_raw.astype(np.float32),
        "Z_imp": Z_imp,
        "M": M,
        "mu_train": mu,
        "sd_train": sd,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
    }


def eval_next_frame_metrics(
    Z_true: np.ndarray,
    Z_pred: np.ndarray,
    M: np.ndarray,
    eval_mask: np.ndarray,
    persist_pred: np.ndarray | None = None,
    ridge_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-feature normalized RMSE on observed targets and model win counts."""
    T, D = Z_true.shape
    mask = eval_mask[:, None] & (M > 0) & np.isfinite(Z_pred)
    rmses = np.full(D, np.nan, dtype=np.float64)
    p_rmses = np.full(D, np.nan, dtype=np.float64)
    r_rmses = np.full(D, np.nan, dtype=np.float64)
    for j in range(D):
        ok = mask[:, j]
        if int(ok.sum()) < 5:
            continue
        diff = Z_pred[ok, j] - Z_true[ok, j]
        rmses[j] = float(np.sqrt(np.mean(diff * diff)))
        if persist_pred is not None:
            pok = ok & np.isfinite(persist_pred[:, j])
            if int(pok.sum()) >= 5:
                pd_ = persist_pred[pok, j] - Z_true[pok, j]
                p_rmses[j] = float(np.sqrt(np.mean(pd_ * pd_)))
        if ridge_pred is not None:
            rok = ok & np.isfinite(ridge_pred[:, j])
            if int(rok.sum()) >= 5:
                rd = ridge_pred[rok, j] - Z_true[rok, j]
                r_rmses[j] = float(np.sqrt(np.mean(rd * rd)))

    fin = np.isfinite(rmses)
    out: dict[str, Any] = {
        "n_eval_features": int(fin.sum()),
        "mean_normalized_rmse": round(float(np.nanmean(rmses)), 6) if fin.any() else None,
        "median_normalized_rmse": round(float(np.nanmedian(rmses)), 6) if fin.any() else None,
        "per_feature_rmse": rmses,
    }
    if persist_pred is not None:
        both_p = fin & np.isfinite(p_rmses)
        out["beats_persistence"] = f"{int(np.sum(rmses[both_p] < p_rmses[both_p]))}/{int(both_p.sum())}"
    if ridge_pred is not None:
        both_r = fin & np.isfinite(r_rmses)
        out["beats_ridge"] = f"{int(np.sum(rmses[both_r] < r_rmses[both_r]))}/{int(both_r.sum())}"
    return out


def compute_baselines(data: dict[str, Any], window: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute persistence and per-feature univariate AR(window) Ridge predictions in Z-space."""
    Z_imp, M = data["Z_imp"], data["M"]
    train_mask = data["train_mask"]
    T, D = Z_imp.shape

    # Persistence: predict tomorrow using yesterday's observed/imputed value (NaN if previous day missing).
    persist_strict = np.full((T, D), np.nan, dtype=np.float32)
    prev_obs = M[:-1] > 0
    persist_strict[1:] = np.where(prev_obs, Z_imp[:-1], np.nan)

    # Univariate Ridge AR(window) fit strictly on train rows where t is observed.
    ridge_pred = np.full((T, D), np.nan, dtype=np.float32)
    valid_t = np.arange(T) >= window
    tr_base = train_mask & valid_t
    # Pre-build shift indices once so per-feature lag extraction is O(W) slice indexing.
    t_idx = np.arange(window, T)
    for j in range(D):
        col_z = Z_imp[:, j]
        col_m = M[:, j]
        # Stack lags 1..window plus latest observation flag
        lags = np.stack([col_z[t_idx - lag] for lag in range(1, window + 1)], axis=1)
        feat = np.column_stack([lags, col_m[t_idx - 1]])
        tr_sub = tr_base[window:] & (col_m[window:] > 0)
        if int(tr_sub.sum()) < 200:
            ridge_pred[1:, j] = Z_imp[:-1, j]
            continue
        mdl = Ridge(alpha=10.0)
        mdl.fit(feat[tr_sub], col_z[window:][tr_sub])
        ridge_pred[window:, j] = mdl.predict(feat).astype(np.float32)

    return persist_strict, ridge_pred


def _build_joint_state_features(Z_imp: np.ndarray, M: np.ndarray, train_mask: np.ndarray, n_comp: int = 48) -> np.ndarray:
    """Strictly causal global wave-1 latent state trajectory from [Z_imp[t-1], M[t-1]]."""
    T, D = Z_imp.shape
    raw_cat = np.hstack([Z_imp, M])
    k = min(n_comp, max(4, raw_cat.shape[1] - 1), max(4, int(train_mask.sum()) - 2))
    svd = TruncatedSVD(n_components=k, random_state=0)
    svd.fit(raw_cat[train_mask])
    H = svd.transform(raw_cat).astype(np.float32)
    # Normalize each SVD factor by its train std so EMAs stay well-conditioned.
    h_sd = np.std(H[train_mask], axis=0)
    h_sd = np.where(h_sd > 1e-6, h_sd, 1.0)
    H = (H / h_sd[None, :]).astype(np.float32)

    ema1 = H
    ema3 = _causal_ema(H, 3.0)
    ema7 = _causal_ema(H, 7.0)
    ema27 = _causal_ema(H, 27.0)  # Bartels solar-rotation scale
    diff1 = np.zeros_like(H)
    diff1[1:] = H[1:] - H[:-1]
    diff7 = H - ema7

    # Shift all by 1 day so predicting day t uses state up through t-1 ONLY.
    state = np.hstack([ema1, ema3, ema7, ema27, diff1, diff7])
    shifted = np.zeros_like(state, dtype=np.float32)
    shifted[1:] = state[:-1]
    return shifted


def fit_predict_joint_state(
    data: dict[str, Any],
    ridge_pred: np.ndarray,
    *,
    window: int,
    checkpoint_dir: Path,
    n_comp: int = 48,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Predict next-day Z[t, j] combining local causal AR/EMA with global joint wave-1 state."""
    Z_imp, M = data["Z_imp"], data["M"]
    train_mask, val_mask = data["train_mask"], data["val_mask"]
    T, D = Z_imp.shape

    state = _build_joint_state_features(Z_imp, M, train_mask, n_comp=n_comp)
    valid_t = np.arange(T) >= window
    tr_idx = np.flatnonzero(train_mask & valid_t)
    va_idx = np.flatnonzero(val_mask & valid_t)

    # First stage: global multi-output residual prediction over all features observed at each train day.
    # Base prediction starts from train-fit univariate Ridge AR(W); global state learns shared cross-feature residuals.
    res_true = np.where(M > 0, Z_imp - np.where(np.isfinite(ridge_pred), ridge_pred, 0.0), 0.0)
    res_weights = np.where(M[tr_idx] > 0, 1.0, 0.0)
    # Solve shared global ridge in SVD/Gram space once, then sweep alpha strictly on validation MSE.
    alphas = (200.0, 1000.0, 5000.0, 20000.0, 80000.0)
    X_tr = state[tr_idx].astype(np.float64)
    X_va = state[va_idx].astype(np.float64)
    XtX = X_tr.T @ X_tr
    XtY = X_tr.T @ res_true[tr_idx].astype(np.float64)

    # Also build per-feature causal EMAs at half-lives 3 and 7 to capture missing-tolerant AR smoothing.
    f_ema3 = np.zeros_like(Z_imp)
    f_ema7 = np.zeros_like(Z_imp)
    f_ema3[1:] = _causal_ema(Z_imp[:-1], 3.0)
    f_ema7[1:] = _causal_ema(Z_imp[:-1], 7.0)

    best_alpha = alphas[-1]
    best_val_mse = float("inf")
    best_W = None
    eye = np.eye(XtX.shape[0], dtype=np.float64)
    m_va = M[va_idx] > 0
    r_va_true = Z_imp[va_idx] - np.where(np.isfinite(ridge_pred[va_idx]), ridge_pred[va_idx], 0.0)

    for alpha in alphas:
        W = np.linalg.solve(XtX + alpha * eye, XtY)
        r_va_hat = X_va @ W
        diff = (r_va_hat - r_va_true)[m_va]
        mse = float(np.mean(diff * diff))
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = alpha
            best_W = W

    # Second stage (per-feature local EMA refinement + val-gated blend weight w_j in {0, 0.5, 1.0}):
    # Each feature uses only [val] MSE to accept/shrink the global joint-state residual and EMA terms.
    global_res = (state @ best_W).astype(np.float32)
    base_pred = np.where(np.isfinite(ridge_pred), ridge_pred, f_ema7)
    out_pred = base_pred.copy()
    chosen_blends: list[float] = []

    t_all = np.arange(window, T)
    tr_sub = train_mask[window:]
    va_sub = val_mask[window:]
    for j in range(D):
        # Local missing-tolerant AR + EMA head
        local_feat = np.column_stack(
            [
                np.where(np.isfinite(ridge_pred[window:, j]), ridge_pred[window:, j], 0.0),
                Z_imp[t_all - 1, j],
                f_ema3[window:, j],
                f_ema7[window:, j],
                M[t_all - 1, j],
                global_res[window:, j],
            ]
        ).astype(np.float64)
        ok_tr = tr_sub & (M[window:, j] > 0)
        ok_va = va_sub & (M[window:, j] > 0)
        if int(ok_tr.sum()) < 200 or int(ok_va.sum()) < 30:
            chosen_blends.append(0.0)
            continue

        # Compare base_pred vs base_pred + blend * global_res vs refit combined Ridge on val ONLY.
        candidates: list[tuple[float, float, np.ndarray]] = []
        base_va_mse = float(np.mean((base_pred[va_idx, j][M[va_idx, j] > 0] - Z_imp[va_idx, j][M[va_idx, j] > 0]) ** 2))
        best_j_mse = base_va_mse
        best_j_pred = base_pred[window:, j]
        best_b = 0.0

        for b in (0.25, 0.5, 1.0):
            cand = base_pred[window:, j] + b * global_res[window:, j]
            mse_b = float(np.mean((cand[ok_va] - Z_imp[window:, j][ok_va]) ** 2))
            if mse_b < best_j_mse:
                best_j_mse = mse_b
                best_j_pred = cand
                best_b = b

        mdl_loc = Ridge(alpha=50.0)
        mdl_loc.fit(local_feat[ok_tr], Z_imp[window:, j][ok_tr])
        cand_loc = mdl_loc.predict(local_feat).astype(np.float32)
        mse_loc = float(np.mean((cand_loc[ok_va] - Z_imp[window:, j][ok_va]) ** 2))
        if mse_loc < best_j_mse:
            best_j_mse = mse_loc
            best_j_pred = cand_loc
            best_b = 2.0  # full local+global combined head

        out_pred[window:, j] = best_j_pred
        chosen_blends.append(best_b)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "world_model_joint_state.npz"
    np.savez_compressed(ckpt_path, W=best_W, chosen_blends=np.asarray(chosen_blends), alpha=np.asarray([best_alpha]))

    meta = {
        "backend": "joint_state",
        "n_svd_components": int(best_W.shape[0] // 6),
        "n_joint_features": int(best_W.shape[0]),
        "selected_global_alpha": float(best_alpha),
        "n_features_using_joint_state": int(sum(1 for b in chosen_blends if b > 0)),
        "checkpoint_path": str(ckpt_path),
        "n_params_approx": int(best_W.size + D * 6),
    }
    return out_pred, meta


def fit_predict_torch(
    data: dict[str, Any],
    *,
    backend: str,
    window: int,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    checkpoint_dir: Path,
    resume: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train CompactWorldGRU or CompactWorldTransformer with masked loss (Colab T4 or CPU)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    Z_imp, M = data["Z_imp"], data["M"]
    train_mask, val_mask = data["train_mask"], data["val_mask"]
    T, D = Z_imp.shape
    in_dim = 2 * D

    class WindowDataset(Dataset):
        def __init__(self, indices: np.ndarray):
            self.indices = indices

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, k: int):
            t = int(self.indices[k])
            x_seq = np.concatenate([Z_imp[t - window : t], M[t - window : t]], axis=1)
            return torch.from_numpy(x_seq), torch.from_numpy(Z_imp[t]), torch.from_numpy(M[t])

    class CompactWorldGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            self.rnn = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Linear(hidden_dim, D)

        def forward(self, x):
            last_z = x[:, -1, :D]
            h = self.in_proj(x)
            y, _ = self.rnn(h)
            return last_z + self.head(y[:, -1, :])

    class CompactWorldTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(in_dim, hidden_dim)
            self.pos = nn.Parameter(torch.randn(1, window, hidden_dim) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 2,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=3)
            self.norm = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, D)

        def forward(self, x):
            last_z = x[:, -1, :D]
            h = self.in_proj(x) + self.pos[:, : x.shape[1], :]
            causal = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
            y = self.norm(self.enc(h, mask=causal, is_causal=True))
            return last_z + self.head(y[:, -1, :])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: nn.Module = CompactWorldGRU().to(device) if backend == "gru" else CompactWorldTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"world_model_{backend}_best.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    start_epoch = 0
    best_val = float("inf")

    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val = float(ckpt.get("best_val", float("inf")))

    valid_t = np.arange(T) >= window
    tr_idx = np.flatnonzero(train_mask & valid_t)
    va_idx = np.flatnonzero(val_mask & valid_t)
    tr_loader = DataLoader(WindowDataset(tr_idx), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(WindowDataset(va_idx), batch_size=batch_size, shuffle=False)
    all_idx = np.flatnonzero(valid_t)
    all_loader = DataLoader(WindowDataset(all_idx), batch_size=128, shuffle=False)

    def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        err = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=1.0) * mask
        return err.sum() / mask.sum().clamp_min(1.0)

    def masked_mse(loader: DataLoader) -> float:
        model.eval()
        sq_sum = 0.0
        n_obs = 0.0
        with torch.no_grad():
            for xb, yb, mb in loader:
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                pb = model(xb)
                sq_sum += float((((pb - yb) ** 2) * mb).sum().item())
                n_obs += float(mb.sum().item())
        return sq_sum / max(n_obs, 1.0)

    history: list[dict[str, float]] = []
    for epoch in range(start_epoch, epochs):
        model.train()
        tr_loss = 0.0
        steps = 0
        for xb, yb, mb in tr_loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            opt.zero_grad()
            loss = masked_huber(model(xb), yb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()
        val_mse = masked_mse(va_loader)
        history.append({"epoch": epoch + 1, "train_huber": tr_loss / max(steps, 1), "val_mse": val_mse})
        if val_mse < best_val:
            best_val = val_mse
            torch.save(
                {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "best_val": best_val},
                ckpt_path,
            )

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])

    model.eval()
    preds = np.full((T, D), np.nan, dtype=np.float32)
    pos = 0
    with torch.no_grad():
        for xb, _yb, _mb in all_loader:
            pb = model(xb.to(device)).cpu().numpy()
            k = pb.shape[0]
            preds[all_idx[pos : pos + k]] = pb
            pos += k

    meta = {
        "backend": backend,
        "device": str(device),
        "n_params": int(n_params),
        "epochs_run": len(history),
        "best_val_mse": round(float(best_val), 6),
        "checkpoint_path": str(ckpt_path),
    }
    return preds, meta


def surprise_series(
    Z_true: np.ndarray,
    Z_pred: np.ndarray,
    M: np.ndarray,
    val_mask: np.ndarray,
    window: int,
) -> dict[str, np.ndarray]:
    """Compute causal daily surprise scores using only val residuals to fit precision."""
    T, D = Z_true.shape
    obs = (M > 0) & np.isfinite(Z_pred)
    E = np.where(obs, Z_true - Z_pred, 0.0)
    n_obs = obs.sum(axis=1)
    enough = (np.arange(T) >= window) & (n_obs >= min(MIN_OBS_FEATURES, D))

    mse = np.full(T, np.nan, dtype=np.float64)
    mse[enough] = np.sum(E[enough] ** 2, axis=1) / n_obs[enough]

    # Fit shrunk precision matrix strictly on val (2009-2016) residuals.
    val_fit = enough & val_mask
    mahal = np.full(T, np.nan, dtype=np.float64)
    if int(val_fit.sum()) >= 50:
        lw = LedoitWolf(assume_centered=True)
        lw.fit(E[val_fit])
        P = lw.precision_
        # Compute (e^T P e) / n_obs on all valid days >= window without ever refitting P on test.
        quad = np.einsum("ti,ij,tj->t", E[enough], P, E[enough])
        mahal[enough] = np.sqrt(np.maximum(quad / n_obs[enough], 0.0))

    return {"surprise_mse": mse, "surprise_mahal": mahal, "n_obs": n_obs.astype(int)}


def surprise_discrimination_probe(
    data: dict[str, Any],
    surprise: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Check on TEST ONLY (2017+) whether val-thresholded surprise precedes target mainshocks."""
    from eqpred.catalog import load_comcat
    from eqpred.eval.decluster import LABEL_V2, fresh_hits
    from eqpred.eval.mainshock import ISSUED_TARGETS
    from eqpred.regions import REGIONS
    from eqpred.stamp import parse_utc

    quakes = load_comcat()
    obs_times = parse_utc(quakes["observed_at"]).dropna()
    catalog_end = obs_times.max()
    days = data["days"]
    val_mask = data["val_mask"]
    test_mask = data["test_mask"]

    metrics_out: dict[str, Any] = {
        "probe_only": True,
        "calibrated_probability": False,
        "wired_to_live": False,
        "split_evaluated": "test (> 2016-12-31)",
        "thresholds_fit_on": "val (2009-01-01 to 2016-12-31)",
        "answer_key": f"LABEL_V{LABEL_V2}",
        "catalog_end": str(catalog_end),
        "comparison_method": (
            "Two-sided Fisher exact test and odds ratio/relative risk comparing hit rate on days "
            "with surprise >= val q80 or val q90 vs remaining test days, plus AUROC across all test days."
        ),
        "scores": {},
    }

    for metric_key in ("surprise_mahal", "surprise_mse"):
        s = surprise[metric_key]
        val_vals = s[val_mask & np.isfinite(s)]
        if val_vals.size < 30:
            continue
        q80 = float(np.quantile(val_vals, 0.80))
        q90 = float(np.quantile(val_vals, 0.90))
        rows: list[dict[str, Any]] = []
        for region_id, mag in ISSUED_TARGETS:
            for horizon in PROBE_HORIZONS:
                hits = fresh_hits(quakes, REGIONS[region_id], mag, days, horizon, label_version=LABEL_V2)
                closed = np.asarray((days + pd.Timedelta(days=int(horizon))) <= catalog_end)
                ev_mask = test_mask & closed & np.isfinite(s)
                if int(ev_mask.sum()) < 30:
                    continue
                y = hits[ev_mask].astype(int)
                sv = s[ev_mask]
                auroc = float(roc_auc_score(y, sv)) if (0 < y.sum() < y.size) else None
                for qlabel, thr in (("q80", q80), ("q90", q90)):
                    hi = sv >= thr
                    lo = ~hi
                    if int(hi.sum()) < 5 or int(lo.sum()) < 5:
                        continue
                    a = int((hi & (y == 1)).sum())
                    b = int((hi & (y == 0)).sum())
                    c = int((lo & (y == 1)).sum())
                    d = int((lo & (y == 0)).sum())
                    rate_hi = a / (a + b)
                    rate_lo = c / (c + d)
                    rr = (rate_hi / rate_lo) if rate_lo > 0 else None
                    # Haldane-Anscombe correction when any cell is 0
                    corr = 0.5 if min(a, b, c, d) == 0 else 0.0
                    or_val = ((a + corr) * (d + corr)) / ((b + corr) * (c + corr))
                    _, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
                    rows.append(
                        {
                            "region": region_id,
                            "magnitude_min": float(mag),
                            "horizon_days": int(horizon),
                            "threshold": qlabel,
                            "threshold_val": round(thr, 4),
                            "n_test_days": int(ev_mask.sum()),
                            "n_hits_total": int(y.sum()),
                            "n_high_days": int(hi.sum()),
                            "n_high_hits": a,
                            "hit_rate_high": round(rate_hi, 4),
                            "hit_rate_rest": round(rate_lo, 4),
                            "relative_risk": None if rr is None else round(rr, 3),
                            "odds_ratio": round(float(or_val), 3),
                            "fisher_p_value": round(float(pval), 5),
                            "auroc": None if auroc is None else round(auroc, 4),
                        }
                    )
        metrics_out["scores"][metric_key] = {
            "val_q80": round(q80, 4),
            "val_q90": round(q90, 4),
            "rows": rows,
        }
    return metrics_out


def write_diagnostic_plot(
    out_plot: Path,
    data: dict[str, Any],
    m_pers: dict[str, Any],
    m_ridge: dict[str, Any],
    m_wm: dict[str, Any],
    surprise: dict[str, np.ndarray],
    probe: dict[str, Any] | None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p_r = m_pers["per_feature_rmse"]
    r_r = m_ridge["per_feature_rmse"]
    w_r = m_wm["per_feature_rmse"]
    ok = np.isfinite(p_r) & np.isfinite(r_r) & np.isfinite(w_r)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax0, ax1 = axes
    if ok.any():
        ax0.boxplot(
            [p_r[ok], r_r[ok], w_r[ok]],
            tick_labels=["Persistence", "Ridge AR(30)", f"World Model ({m_wm.get('mean_normalized_rmse'):.3f})"],
            showfliers=False,
        )
        ax0.set_title("Test (2017+) Per-Feature Normalized RMSE")
        ax0.set_ylabel("Normalized RMSE (train std units)")
        ax0.grid(axis="y", alpha=0.3)

    days = data["days"]
    test_mask = data["test_mask"]
    s = surprise["surprise_mahal"] if np.isfinite(surprise["surprise_mahal"]).any() else surprise["surprise_mse"]
    sname = "Mahalanobis surprise" if np.isfinite(surprise["surprise_mahal"]).any() else "MSE surprise"
    te_ok = test_mask & np.isfinite(s)
    if te_ok.any():
        ax1.plot(days[te_ok], s[te_ok], lw=0.8, color="#3d9a7a", label=sname)
        val_q90 = ((probe or {}).get("scores") or {}).get("surprise_mahal", {}).get("val_q90")
        if val_q90 is not None:
            ax1.axhline(val_q90, color="#e8a04a", ls="--", lw=1.2, label=f"val 90th pct ({val_q90:.2f})")
        ax1.set_title("Test-Era Daily Wave-1 Surprise (2017+)")
        ax1.set_ylabel("Surprise magnitude")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(alpha=0.3)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_plot, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & probe Idea 2 wave-1 temporal world model")
    parser.add_argument("--parquet", type=Path, default=Path("data/features/wave1_daily.parquet"))
    parser.add_argument("--backend", choices=["joint_state", "gru", "transformer"], default="joint_state")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("data/eval/research/world_model_ckpts"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("data/eval/research/world_model_results.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("data/eval/research/world_model_diagnostics.png"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-surprise", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.smoke_test:
        if args.out_json == Path("data/eval/research/world_model_results.json"):
            args.out_json = Path("data/eval/research/world_model_smoke.json")
        if args.out_plot == Path("data/eval/research/world_model_diagnostics.png"):
            args.out_plot = Path("data/eval/research/world_model_smoke.png")

    data = load_and_prepare(args.parquet, smoke_test=args.smoke_test)
    persist_strict, ridge_pred = compute_baselines(data, window=args.window)

    if args.backend == "joint_state":
        wm_pred, model_meta = fit_predict_joint_state(
            data,
            ridge_pred,
            window=args.window,
            checkpoint_dir=args.checkpoint_dir,
            n_comp=24 if args.smoke_test else 48,
        )
    else:
        wm_pred, model_meta = fit_predict_torch(
            data,
            backend=args.backend,
            window=args.window,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            checkpoint_dir=args.checkpoint_dir,
            resume=args.resume,
        )

    test_eval = data["test_mask"] & (np.arange(len(data["days"])) >= args.window)
    # Fair apples-to-apples comparison on every test cell observed at t (using train-imputed prev day for persistence)
    persist_imp = np.full_like(data["Z_imp"], np.nan)
    persist_imp[1:] = data["Z_imp"][:-1]

    m_pers_strict = eval_next_frame_metrics(data["Z_raw"], persist_strict, data["M"], test_eval)
    m_pers_imp = eval_next_frame_metrics(data["Z_raw"], persist_imp, data["M"], test_eval)
    m_ridge = eval_next_frame_metrics(data["Z_raw"], ridge_pred, data["M"], test_eval, persist_pred=persist_imp)
    m_wm = eval_next_frame_metrics(
        data["Z_raw"], wm_pred, data["M"], test_eval, persist_pred=persist_imp, ridge_pred=ridge_pred
    )

    surprise = surprise_series(data["Z_raw"], wm_pred, data["M"], data["val_mask"], args.window)
    probe = None if args.skip_surprise else surprise_discrimination_probe(data, surprise)

    write_diagnostic_plot(args.out_plot, data, m_pers_imp, m_ridge, m_wm, surprise, probe)

    def _clean(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if k != "per_feature_rmse"}

    beats_ridge_overall = (
        m_wm["mean_normalized_rmse"] is not None
        and m_ridge["mean_normalized_rmse"] is not None
        and m_wm["mean_normalized_rmse"] < m_ridge["mean_normalized_rmse"]
    )
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "smoke_test": bool(args.smoke_test),
        "parquet": str(args.parquet),
        "n_rows": int(len(data["days"])),
        "n_features": int(len(data["columns"])),
        "window": int(args.window),
        "splits": {
            "train_rows": int(data["train_mask"].sum()),
            "val_rows": int(data["val_mask"].sum()),
            "test_rows": int(data["test_mask"].sum()),
            "train_end": str(TRAIN_END.date()),
            "val_end": str(VAL_END.date()),
        },
        "model": model_meta,
        "next_day_test_metrics": {
            "persistence_strict_observed": _clean(m_pers_strict),
            "persistence_train_imputed": _clean(m_pers_imp),
            "ridge_ar30": _clean(m_ridge),
            "world_model": _clean(m_wm),
            "world_model_beats_ridge": beats_ridge_overall,
        },
        "surprise_probe": probe,
        "plot_path": str(args.out_plot),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== world model ({args.backend}, smoke={args.smoke_test}) ===")
    print(f"shape: {report['n_rows']} days x {report['n_features']} wave-1 features | elapsed {report['elapsed_seconds']}s")
    print(f"persistence (observed pairs) norm RMSE: {m_pers_strict['mean_normalized_rmse']}")
    print(f"persistence (train-imputed)  norm RMSE: {m_pers_imp['mean_normalized_rmse']}")
    print(f"ridge AR({args.window})             norm RMSE: {m_ridge['mean_normalized_rmse']}  (beats persist: {m_ridge.get('beats_persistence')})")
    print(f"world model ({args.backend}) norm RMSE: {m_wm['mean_normalized_rmse']}  (beats persist: {m_wm.get('beats_persistence')}, beats ridge: {m_wm.get('beats_ridge')})")
    if probe and probe.get("scores"):
        mah = probe["scores"].get("surprise_mahal", {})
        print(f"surprise probe (val q80={mah.get('val_q80')}, q90={mah.get('val_q90')}):")
        for row in sorted(mah.get("rows") or [], key=lambda r: (r["fisher_p_value"], -(r["relative_risk"] or 0)))[:8]:
            print(
                f"  {row['region']:10s} {row['horizon_days']:2d}d {row['threshold']} | "
                f"hits {row['n_high_hits']:2d}/{row['n_high_days']:3d} ({row['hit_rate_high']:.3f}) "
                f"vs rest {row['hit_rate_rest']:.3f} | RR={row['relative_risk']} OR={row['odds_ratio']} "
                f"p={row['fisher_p_value']} AUC={row['auroc']}"
            )


if __name__ == "__main__":
    main()
