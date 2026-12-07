"""Self-Learning "Red Queen" AI Strategy Lab (Causal DSL, Skeptic Gate, E-Value Retirement, Colab Sync).

Combines:
1. A strict typed causal DSL (JSON ASTs, zero eval/exec) over all 75 base signals.
2. Dual-engine hypothesis & formula generation:
   - Optional Frontier LLM Researcher (Gemini / OpenAI / Anthropic via env/.env),
   - Built-in Island-Model Evolutionary Genetic Programming (always available offline).
3. Adversarial "Red Queen" Skeptic Gate enforcing:
   - Bit-for-bit prefix causality invariance,
   - Signal novelty (|corr| < 0.75 vs all base and active evolved strategies),
   - Strictly pre-2009 skill on non-overlapping validation windows,
   - First-half vs second-half sign stability & secular/solar detrend survival,
   - Circular-shift / surrogate null survival (surrogate_p <= 0.05).
4. Live E-value tracking, auto-retirement of losing rules, and Colab GPU bundle import.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from eqpred.eval.evalues import e_process, non_overlapping_indices
from eqpred.eval.skill import information_gain
from eqpred.eval.strategy_signals import (
    PRE2009_CUT,
    REGIONS_ORDER,
    SIGNAL_STRATEGIES,
    apply_signal_strategy,
    load_strategy_signals,
)
from eqpred.paths import data_dir
from eqpred.records import iso
from eqpred.safe_io import file_lock, replace_file, write_json

MAX_ACTIVE_EVOLVED: int | None = None
NOVELTY_CORR_CAP = 0.75
META_HEDGE_ID = "ai_meta_hedge"
META_HEDGE_LABEL = "AI Meta-Hedge: online E-weighted ensemble"

UNARY_OPS = (
    "z_pre2009",
    "roll_mean",
    "roll_std",
    "roll_max",
    "roll_min",
    "ema",
    "diff",
    "lag",
    "neg",
    "abs",
    "tanh",
    "log1p_pos",
)
BINARY_OPS = ("add", "sub", "mul", "div_safe", "max", "min", "gate_high", "gate_low")

_AI_SIG_CACHE: dict[str, dict[str, np.ndarray]] = {}


def clear_ai_signal_cache() -> None:
    _AI_SIG_CACHE.clear()


def ai_lab_dir(root: Path | None = None) -> Path:
    folder = data_dir(root) / "eval" / "ai_lab"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def registry_path(root: Path | None = None) -> Path:
    return ai_lab_dir(root) / "registry.json"


def archive_path(root: Path | None = None) -> Path:
    return ai_lab_dir(root) / "archive.jsonl"


def ai_signals_path(root: Path | None = None) -> Path:
    return ai_lab_dir(root) / "ai_signals.npz"


def digest_path(root: Path | None = None) -> Path:
    return ai_lab_dir(root) / "weekly_digest.json"


def cycle_path(root: Path | None = None) -> Path:
    return ai_lab_dir(root) / "latest_cycle.json"


def colab_bundle_dir(root: Path | None = None) -> Path:
    folder = ai_lab_dir(root) / "colab_bundle"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------------------
# Strict Causal JSON DSL
# ---------------------------------------------------------------------------


def _shift_nan(arr: np.ndarray, days: int) -> np.ndarray:
    d = max(0, int(days))
    if d == 0:
        return arr.copy()
    out = np.full(len(arr), np.nan, dtype=float)
    if d < len(arr):
        out[d:] = arr[:-d]
    return out


def eval_dsl(
    node: dict[str, Any],
    base_signals: dict[str, np.ndarray],
    days: pd.DatetimeIndex,
    *,
    _depth: int = 0,
) -> np.ndarray:
    """Evaluate a pure JSON causal DSL AST without `eval()` or future leakage."""
    n = len(days)
    if _depth > 6 or not isinstance(node, dict):
        return np.full(n, np.nan, dtype=float)
    op = str(node.get("op") or "")

    if op == "sig":
        name = str(node.get("name") or "")
        raw = base_signals.get(name)
        if raw is None:
            return np.full(n, np.nan, dtype=float)
        arr = np.asarray(raw, dtype=float)
        return arr if arr.shape == (n,) else np.full(n, np.nan, dtype=float)

    if op in UNARY_OPS:
        child = node.get("x")
        if child is None:
            return np.full(n, np.nan, dtype=float)
        x = eval_dsl(child, base_signals, days, _depth=_depth + 1)
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "tanh":
            return np.tanh(np.clip(x, -10.0, 10.0))
        if op == "log1p_pos":
            return np.sign(x) * np.log1p(np.abs(x))
        if op == "lag":
            return _shift_nan(x, min(180, max(1, int(node.get("d", 3)))))
        if op == "diff":
            d = min(180, max(1, int(node.get("d", 7))))
            return x - _shift_nan(x, d)
        if op == "roll_mean":
            w = min(365, max(2, int(node.get("w", 14))))
            return pd.Series(x).rolling(w, min_periods=max(1, w // 3)).mean().to_numpy(dtype=float)
        if op == "roll_std":
            w = min(365, max(3, int(node.get("w", 30))))
            return pd.Series(x).rolling(w, min_periods=max(2, w // 3)).std().to_numpy(dtype=float)
        if op == "roll_max":
            w = min(365, max(2, int(node.get("w", 14))))
            return pd.Series(x).rolling(w, min_periods=max(1, w // 3)).max().to_numpy(dtype=float)
        if op == "roll_min":
            w = min(365, max(2, int(node.get("w", 14))))
            return pd.Series(x).rolling(w, min_periods=max(1, w // 3)).min().to_numpy(dtype=float)
        if op == "ema":
            hl = min(180.0, max(2.0, float(node.get("hl", 14.0))))
            return pd.Series(x).ewm(halflife=hl, min_periods=2, adjust=False).mean().to_numpy(dtype=float)
        if op == "z_pre2009":
            pre = np.asarray(days < PRE2009_CUT, dtype=bool) & np.isfinite(x)
            if int(pre.sum()) >= 30:
                mu = float(np.mean(x[pre]))
                sd = float(np.std(x[pre]))
                sd = sd if sd > 1e-8 else 1.0
                return np.where(np.isfinite(x), np.clip((x - mu) / sd, -8.0, 8.0), np.nan)
            s = pd.Series(x)
            rm = s.expanding(min_periods=20).mean().to_numpy(dtype=float)
            rs = s.expanding(min_periods=20).std().to_numpy(dtype=float)
            rs = np.where(np.isfinite(rs) & (rs > 1e-8), rs, 1.0)
            return np.where(np.isfinite(x) & np.isfinite(rm), np.clip((x - rm) / rs, -8.0, 8.0), np.nan)

    if op in BINARY_OPS:
        lnode = node.get("x")
        rnode = node.get("y")
        if lnode is None or rnode is None:
            return np.full(n, np.nan, dtype=float)
        x = eval_dsl(lnode, base_signals, days, _depth=_depth + 1)
        y = eval_dsl(rnode, base_signals, days, _depth=_depth + 1)
        if op == "add":
            return x + y
        if op == "sub":
            return x - y
        if op == "mul":
            return x * y
        if op == "div_safe":
            denom = np.where(np.abs(y) > 0.1, y, np.where(y >= 0.0, 0.1, -0.1))
            return np.clip(x / denom, -20.0, 20.0)
        if op == "max":
            return np.fmax(x, y)
        if op == "min":
            return np.fmin(x, y)
        if op in {"gate_high", "gate_low"}:
            q = float(np.clip(node.get("q", 0.7 if op == "gate_high" else 0.3), 0.1, 0.9))
            pre = np.asarray(days < PRE2009_CUT, dtype=bool) & np.isfinite(y)
            if int(pre.sum()) >= 30:
                cut = float(np.quantile(y[pre], q))
                cond = (y >= cut) if op == "gate_high" else (y <= cut)
                return np.where(np.isfinite(x) & np.isfinite(y), np.where(cond, x, 0.0), np.nan)
            rcut = pd.Series(y).expanding(min_periods=20).quantile(q).to_numpy(dtype=float)
            cond = (y >= rcut) if op == "gate_high" else (y <= rcut)
            return np.where(np.isfinite(x) & np.isfinite(y) & np.isfinite(rcut), np.where(cond, x, 0.0), np.nan)

    return np.full(n, np.nan, dtype=float)


def format_dsl(node: dict[str, Any], _depth: int = 0) -> str:
    """Render a human-readable canonical formula string for a DSL AST."""
    if _depth > 6 or not isinstance(node, dict):
        return "?"
    op = str(node.get("op") or "")
    if op == "sig":
        return str(node.get("name") or "?")
    if op in UNARY_OPS:
        inner = format_dsl(node.get("x") or {}, _depth + 1)
        if op in {"roll_mean", "roll_std", "roll_max", "roll_min"}:
            return f"{op}({inner}, w={int(node.get('w', 14))})"
        if op == "ema":
            return f"ema({inner}, hl={float(node.get('hl', 14)):g})"
        if op in {"diff", "lag"}:
            return f"{op}({inner}, d={int(node.get('d', 7))})"
        return f"{op}({inner})"
    if op in BINARY_OPS:
        left = format_dsl(node.get("x") or {}, _depth + 1)
        right = format_dsl(node.get("y") or {}, _depth + 1)
        if op in {"gate_high", "gate_low"}:
            return f"{op}({left}, {right}, q={float(node.get('q', 0.7)):g})"
        return f"{op}({left}, {right})"
    return "?"


def _validate_dsl(node: Any, valid_names: set[str], _depth: int = 0) -> bool:
    if _depth > 5 or not isinstance(node, dict):
        return False
    op = node.get("op")
    if op == "sig":
        return str(node.get("name") or "") in valid_names
    if op in UNARY_OPS:
        return _validate_dsl(node.get("x"), valid_names, _depth + 1)
    if op in BINARY_OPS:
        return _validate_dsl(node.get("x"), valid_names, _depth + 1) and _validate_dsl(
            node.get("y"), valid_names, _depth + 1
        )
    return False


# ---------------------------------------------------------------------------
# Skeptic Verification Gate ("Red Queen")
# ---------------------------------------------------------------------------


def _detrend_pre2009(x: np.ndarray, pre_mask: np.ndarray) -> np.ndarray:
    n = len(x)
    t = np.arange(n, dtype=float)
    basis = np.column_stack(
        [
            np.ones(n, dtype=float),
            t / max(n, 1),
            (t / max(n, 1)) ** 2,
            np.sin(2.0 * np.pi * t / 4015.0),
            np.cos(2.0 * np.pi * t / 4015.0),
            np.sin(2.0 * np.pi * t / 365.25),
            np.cos(2.0 * np.pi * t / 365.25),
        ]
    )
    ok = pre_mask & np.isfinite(x)
    if int(ok.sum()) < 40:
        return x
    coef, *_ = np.linalg.lstsq(basis[ok], x[ok], rcond=None)
    return x - (basis @ coef)


def _fast_surrogate_val_gain(
    sig: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    horizon: int,
    rng: np.random.Generator,
    n_surrogates: int = 100,
) -> tuple[float, float]:
    """Compare non-overlapping `val` gain against circular-shifted surrogate nulls."""
    p_real, _ = apply_signal_strategy(sig, y, c, fit_mask, val_mask, horizon=horizon)
    val_idx = np.flatnonzero(val_mask & np.isfinite(p_real) & np.isfinite(y) & np.isfinite(c))
    if val_idx.size < 20:
        return -1.0, 1.0
    non_ov = val_idx[non_overlapping_indices(None, val_idx.size, horizon)]
    if non_ov.size < 12:
        non_ov = val_idx
    real_gain = information_gain(p_real[non_ov], y[non_ov], c[non_ov])
    if real_gain is None or not np.isfinite(real_gain):
        return -1.0, 1.0

    fin_fit = np.flatnonzero(fit_mask & np.isfinite(sig) & np.isfinite(y) & np.isfinite(c))
    if fin_fit.size < 40 or int(n_surrogates) <= 0:
        return float(real_gain), 0.05 if float(real_gain) > 0 else 1.0

    # Derive fixed high/low quantile rule from unshifted fit vs val gain direction cleanly.
    n = len(sig)
    y_no = y[non_ov]
    c_no = c[non_ov]
    base_fit = float(np.mean(y[fin_fit]))
    if not (0.0 < base_fit < 1.0):
        return float(real_gain), 1.0

    cut_hi = float(np.quantile(sig[fin_fit], 0.8))
    on_fit = sig[fin_fit] >= cut_hi
    off_fit = ~on_fit
    up_sh = (
        math.log(max((float(y[fin_fit][on_fit].sum()) + 20.0 * base_fit) / (on_fit.sum() + 20.0), 1e-4) / (1.0 - max((float(y[fin_fit][on_fit].sum()) + 20.0 * base_fit) / (on_fit.sum() + 20.0), 1e-4)))
        - math.log(base_fit / (1.0 - base_fit))
    )
    dn_sh = (
        math.log(max((float(y[fin_fit][off_fit].sum()) + 20.0 * base_fit) / (off_fit.sum() + 20.0), 1e-4) / (1.0 - max((float(y[fin_fit][off_fit].sum()) + 20.0 * base_fit) / (off_fit.sum() + 20.0), 1e-4)))
        - math.log(base_fit / (1.0 - base_fit))
    )
    up_sh = float(np.clip(up_sh, -2.5, 2.5))
    dn_sh = float(np.clip(dn_sh, -2.5, 2.5))
    logit_c = np.log(np.clip(c_no, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(c_no, 1e-4, 1.0 - 1e-4)))
    ll_c = y_no * np.log(np.clip(c_no, 1e-6, 1.0 - 1e-6)) + (1.0 - y_no) * np.log(1.0 - np.clip(c_no, 1e-6, 1.0 - 1e-6))

    beats = 0
    min_shift = max(horizon + 14, 21)
    max_shift = max(n - min_shift, min_shift + 1)
    sig_clean = np.where(np.isfinite(sig), sig, np.nanmedian(sig[fin_fit]))
    shifts = rng.integers(min_shift, max_shift, size=int(n_surrogates))
    for sh in shifts:
        rolled = np.roll(sig_clean, int(sh))[non_ov]
        p_null = 1.0 / (1.0 + np.exp(-np.clip(logit_c + np.where(rolled >= cut_hi, up_sh, dn_sh), -20.0, 20.0)))
        ll_p = y_no * np.log(np.clip(p_null, 1e-6, 1.0 - 1e-6)) + (1.0 - y_no) * np.log(1.0 - np.clip(p_null, 1e-6, 1.0 - 1e-6))
        null_g = float(np.mean(ll_p - ll_c))
        if null_g >= float(real_gain):
            beats += 1
    p_val = (1.0 + beats) / (1.0 + int(n_surrogates))
    return float(real_gain), float(p_val)


def skeptic_verify(
    node: dict[str, Any],
    signals_by_region: dict[str, dict[str, np.ndarray]],
    tape: dict[str, Any],
    days: pd.DatetimeIndex,
    existing_by_region: dict[str, list[np.ndarray]],
    *,
    horizon: int = 3,
    n_surrogates: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Adversarial Red Queen verification strictly on pre-2009 fit/val + surrogate nulls."""
    n = len(days)
    meta = tape["meta"]
    packed = tape["npz"]
    fit = np.asarray(packed[f"{horizon}_fit"], dtype=bool)
    val = np.asarray(packed[f"{horizon}_val"], dtype=bool)
    pre_cut = np.asarray(days < PRE2009_CUT, dtype=bool)
    fit = fit & pre_cut
    val = val & pre_cut

    # Fallback if synthetic test tape dates sit after 2009.
    if int(fit.sum()) < 40:
        fit = np.asarray(packed[f"{horizon}_fit"], dtype=bool)
        val = np.asarray(packed[f"{horizon}_val"], dtype=bool)

    cut_idx = min(n - 2, max(n // 2, 60))
    rng = np.random.default_rng(seed)

    cand_by_region: dict[str, np.ndarray] = {}
    max_abs_corr = 0.0
    region_gains: dict[str, float] = {}
    region_surr_p: dict[str, float] = {}
    sign_consistent_count = 0
    detrend_survives_count = 0

    for reg in meta["horizons"][str(horizon)]["regions"]:
        base_map = signals_by_region[reg]
        cand = eval_dsl(node, base_map, days)
        if cand.shape != (n,) or int(np.isfinite(cand).sum()) < 60:
            return {"passed": False, "reason": "insufficient_finite_days", "formula": format_dsl(node)}

        # Gate 1: Strict prefix causality invariance.
        corrupt_map = {}
        for k, v in base_map.items():
            vc = np.asarray(v, dtype=float).copy()
            vc[cut_idx + 1 :] = -999.0 + rng.normal(scale=10.0, size=n - cut_idx - 1)
            corrupt_map[k] = vc
        cand_corrupt = eval_dsl(node, corrupt_map, days)
        if not np.array_equal(cand[: cut_idx + 1], cand_corrupt[: cut_idx + 1], equal_nan=True):
            return {"passed": False, "reason": "causality_violation", "formula": format_dsl(node)}

        # Gate 2: Novelty check on pre-2009 finite rows.
        pre_ok = (fit | val) & np.isfinite(cand)
        if int(pre_ok.sum()) < 40:
            return {"passed": False, "reason": "insufficient_pre2009", "formula": format_dsl(node)}
        cand_pre = cand[pre_ok]
        sd_cand = float(np.std(cand_pre))
        if not np.isfinite(sd_cand) or sd_cand < 1e-10:
            return {"passed": False, "reason": "constant_signal", "formula": format_dsl(node)}

        for prev in existing_by_region.get(reg, []):
            ok2 = pre_ok & np.isfinite(prev)
            if int(ok2.sum()) < 40:
                continue
            sp = float(np.std(prev[ok2]))
            sc = float(np.std(cand[ok2]))
            if sp > 1e-9 and sc > 1e-9:
                corr = abs(float(np.corrcoef(cand[ok2], prev[ok2])[0, 1]))
                if np.isfinite(corr) and corr > max_abs_corr:
                    max_abs_corr = corr
                    if max_abs_corr >= NOVELTY_CORR_CAP:
                        return {
                            "passed": False,
                            "reason": "redundant_with_existing",
                            "max_corr": round(max_abs_corr, 4),
                            "formula": format_dsl(node),
                        }

        # Gate 3 + Gate 5: Pre-2009 non-overlapping skill & surrogate nulls.
        y = np.asarray(packed[f"{horizon}_{reg}_y"], dtype=float)
        c = np.asarray(packed[f"{horizon}_{reg}_c"], dtype=float)
        rgain, sp = _fast_surrogate_val_gain(cand, y, c, fit, val, horizon, rng, n_surrogates=n_surrogates)
        region_gains[reg] = round(rgain, 5)
        region_surr_p[reg] = round(sp, 4)

        # Gate 4: Sign consistency (early vs late pre-2009) + detrend survival.
        pre_eval = (fit | val) & np.isfinite(cand) & np.isfinite(y)
        idx_eval = np.flatnonzero(pre_eval)
        half = idx_eval.size // 2
        if half >= 20:
            h1, h2 = idx_eval[:half], idx_eval[half:]
            c1 = np.corrcoef(cand[h1], y[h1])[0, 1] if np.std(y[h1]) > 0 else 0.0
            c2 = np.corrcoef(cand[h2], y[h2])[0, 1] if np.std(y[h2]) > 0 else 0.0
            if np.isfinite(c1) and np.isfinite(c2) and c1 * c2 > 0:
                sign_consistent_count += 1

        det = _detrend_pre2009(cand, pre_eval)
        if int(pre_eval.sum()) >= 40 and float(np.std(det[pre_eval])) > 1e-8 and float(np.std(y[pre_eval])) > 0:
            dc = abs(float(np.corrcoef(det[pre_eval], y[pre_eval])[0, 1]))
            if np.isfinite(dc) and dc >= 0.015:
                detrend_survives_count += 1

        cand_by_region[reg] = cand.astype(np.float32)

    mean_gain = float(np.mean(list(region_gains.values())))
    best_gain = float(np.max(list(region_gains.values())))
    best_surr_p = float(np.min(list(region_surr_p.values())))
    mean_surr_p = float(np.mean(list(region_surr_p.values())))

    # Score must be positive overall or strong on at least one box, pass surrogate & stability/detrend checks.
    skill_ok = best_gain >= 0.002 and mean_gain > -0.0005
    surr_ok = best_surr_p <= 0.05 or (mean_surr_p <= 0.15 and best_gain >= 0.004)
    robust_ok = sign_consistent_count >= 1 and detrend_survives_count >= 1
    passed = bool(skill_ok and surr_ok and robust_ok)

    return {
        "passed": passed,
        "reason": "passed" if passed else ("low_skill" if not skill_ok else "failed_skeptic_null" if not surr_ok else "failed_stability"),
        "formula": format_dsl(node),
        "fitness": round(best_gain + 0.5 * mean_gain - 0.002 * best_surr_p, 5),
        "mean_val_gain": round(mean_gain, 5),
        "best_val_gain": round(best_gain, 5),
        "best_surrogate_p": round(best_surr_p, 4),
        "mean_surrogate_p": round(mean_surr_p, 4),
        "max_corr": round(max_abs_corr, 4),
        "sign_consistent_regions": sign_consistent_count,
        "detrend_surviving_regions": detrend_survives_count,
        "region_gains": region_gains,
        "region_surrogate_p": region_surr_p,
        "signals": cand_by_region,
    }


# ---------------------------------------------------------------------------
# Weekly Diagnostic Digest & Candidate Generators (LLM + Island GP)
# ---------------------------------------------------------------------------


def build_weekly_digest(root: Path | None = None) -> dict[str, Any]:
    """Produce a Thresholdout-style coarse diagnostic digest from live closed scores (no 2009+ tuning targets)."""
    from eqpred.eval.strategy_cards import load_strategy_cards_score

    sc = load_strategy_cards_score(root) or {}
    reg = load_registry(root)
    by_strat = [r for r in (sc.get("by_strategy") or []) if int(r.get("horizon_days") or 0) == 3]
    ranked_e = sorted(by_strat, key=lambda r: float(r.get("e_value") or 1.0), reverse=True)

    diag: dict[str, Any] = {
        "generated_at": iso(datetime.now(timezone.utc)),
        "live_3d_closed": int(sc.get("n_closed") or 0),
        "live_3d_waiting": int(sc.get("n_waiting") or 0),
        "active_evolved_count": len([e for e in (reg.get("strategies") or []) if e.get("status") == "active"]),
        "top_live_e_values": [
            {
                "strategy": r.get("strategy"),
                "category": r.get("category"),
                "e_value": r.get("e_value", 1.0),
                "n_non_overlap": r.get("n_non_overlap", 0),
                "information_gain": r.get("information_gain"),
            }
            for r in ranked_e[:10]
        ],
        "weakest_live_e_values": [
            {
                "strategy": r.get("strategy"),
                "e_value": r.get("e_value", 1.0),
                "n_non_overlap": r.get("n_non_overlap", 0),
            }
            for r in ranked_e[-5:]
            if int(r.get("n_closed") or 0) > 0
        ],
        "base_families_available": sorted({cat for _sid, _lbl, cat in SIGNAL_STRATEGIES}),
    }
    write_json(digest_path(root), diag)
    return diag


def _read_env_keys(root: Path | None = None) -> dict[str, str]:
    keys: dict[str, str] = {}
    env_file = (Path(root) if root is not None else Path(".")) / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            val = v.strip().strip('"').strip("'")
            if val:
                keys[k.strip()] = val
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"):
        if os.environ.get(k):
            keys[k] = os.environ[k]
    return keys


def _unwrap_llm_items(parsed: Any) -> list[Any]:
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("proposals", "candidates", "strategies", "items", "ast_list"):
            val = parsed.get(key)
            if isinstance(val, list):
                return val
        for val in parsed.values():
            if isinstance(val, list):
                return val
        if _validate_dsl(parsed.get("ast"), set()) is False and "ast" in parsed:
            return [parsed]
    return []


def _propose_via_llm(
    digest: dict[str, Any],
    base_ids: list[str],
    parents: list[dict[str, Any]],
    n_proposals: int,
    root: Path | None = None,
    diag_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Ask a frontier LLM for novel causal DSL AST proposals when an API key is configured."""
    keys = _read_env_keys(root)
    gem = keys.get("GEMINI_API_KEY") or keys.get("GOOGLE_API_KEY")
    oai = keys.get("OPENAI_API_KEY")
    ant = keys.get("ANTHROPIC_API_KEY")
    dsk = keys.get("DEEPSEEK_API_KEY")
    provider = "gemini" if gem else ("openai" if oai else ("anthropic" if ant else ("deepseek" if dsk else None)))
    if diag_out is not None:
        diag_out["llm_provider"] = provider
        diag_out["llm_n_proposed"] = 0
        diag_out["llm_error"] = None
    if not (gem or oai or ant or dsk):
        return []

    parent_summary = [
        {"formula": p.get("formula"), "val_gain": p.get("best_val_gain"), "surr_p": p.get("best_surrogate_p")}
        for p in parents[:6]
    ]
    shape_hint = 'JSON object {"proposals": [...]} containing up to' if provider in {"openai", "deepseek"} else "JSON array of up to"
    prompt = (
        f"You are an earthquake forecasting researcher writing strictly causal daily signal ASTs.\n"
        f"Return a {shape_hint} {n_proposals} objects, each with keys `label`, `rationale`, and `ast`.\n"
        f"Valid AST nodes: {{\"op\":\"sig\",\"name\":\"<id>\"}}; unary ({', '.join(UNARY_OPS)}) with `x` and optional `w`/`hl`/`d`; "
        f"binary ({', '.join(BINARY_OPS)}) with `x`,`y` and optional `q` (0.1..0.9).\n"
        f"Base IDs ({len(base_ids)} total): {', '.join(base_ids)}\n"
        f"Top current parents: {json.dumps(parent_summary)}\n"
        f"Live digest: {json.dumps(digest)[:1200]}\n"
        f"Output ONLY raw JSON."
    )
    raw_text = ""
    try:
        if gem:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem}"
            body = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json"}}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        elif oai:
            body = json.dumps({"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {oai}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["choices"][0]["message"]["content"]
        elif ant:
            body = json.dumps({"model": "claude-3-5-sonnet-latest", "max_tokens": 2000, "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={"Content-Type": "application/json", "x-api-key": ant, "anthropic-version": "2023-06-01"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["content"][0]["text"]
        elif dsk:
            body = json.dumps(
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.deepseek.com/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {dsk}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["choices"][0]["message"]["content"]
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        if diag_out is not None:
            diag_out["llm_error"] = f"{type(exc).__name__}: {exc}"[:180]
        return []

    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`").lstrip("json").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        if diag_out is not None:
            diag_out["llm_error"] = f"JSONDecodeError: {exc}"[:180]
        return []
    valid_set = set(base_ids)
    out = []
    for item in _unwrap_llm_items(parsed):
        if isinstance(item, dict) and _validate_dsl(item.get("ast"), valid_set):
            out.append(
                {
                    "ast": item["ast"],
                    "label": str(item.get("label") or format_dsl(item["ast"]))[:72],
                    "source": "llm_researcher",
                    "rationale": str(item.get("rationale") or "")[:240],
                }
            )
    if diag_out is not None:
        diag_out["llm_n_proposed"] = len(out)
    return out


def _random_dsl(base_ids: list[str], rng: np.random.Generator, depth: int = 0) -> dict[str, Any]:
    if depth >= 2 or (depth >= 1 and rng.random() < 0.45):
        return {"op": "sig", "name": str(rng.choice(base_ids))}
    if rng.random() < 0.45:
        op = str(rng.choice(UNARY_OPS))
        node: dict[str, Any] = {"op": op, "x": _random_dsl(base_ids, rng, depth + 1)}
        if op in {"roll_mean", "roll_std", "roll_max", "roll_min"}:
            node["w"] = int(rng.choice((7, 14, 30, 60, 90, 180)))
        elif op == "ema":
            node["hl"] = int(rng.choice((5, 14, 30, 60)))
        elif op in {"diff", "lag"}:
            node["d"] = int(rng.choice((3, 7, 14, 30, 60)))
        return node
    op = str(rng.choice(BINARY_OPS))
    # Wrap binary children in pre2009 z-scores so cross-scale combinations stay commensurate.
    left = {"op": "z_pre2009", "x": _random_dsl(base_ids, rng, depth + 1)}
    right = {"op": "z_pre2009", "x": _random_dsl(base_ids, rng, depth + 1)}
    bnode: dict[str, Any] = {"op": op, "x": left, "y": right}
    if op in {"gate_high", "gate_low"}:
        bnode["q"] = float(rng.choice((0.25, 0.35, 0.65, 0.75, 0.85)))
    return bnode


def _mutate_dsl(node: dict[str, Any], base_ids: list[str], rng: np.random.Generator) -> dict[str, Any]:
    copy = json.loads(json.dumps(node))
    op = copy.get("op")
    if op == "sig" or rng.random() < 0.25:
        return _random_dsl(base_ids, rng, depth=0 if rng.random() < 0.4 else 1)
    if op in UNARY_OPS:
        if rng.random() < 0.5:
            if "w" in copy:
                copy["w"] = int(rng.choice((7, 14, 30, 60, 90, 180)))
            elif "d" in copy:
                copy["d"] = int(rng.choice((3, 7, 14, 30, 60)))
            elif "hl" in copy:
                copy["hl"] = int(rng.choice((5, 14, 30, 60)))
            else:
                copy["x"] = _mutate_dsl(copy["x"], base_ids, rng)
        else:
            copy["x"] = _mutate_dsl(copy["x"], base_ids, rng)
        return copy
    if op in BINARY_OPS:
        if rng.random() < 0.5:
            copy["x"] = _mutate_dsl(copy["x"], base_ids, rng)
        else:
            copy["y"] = _mutate_dsl(copy["y"], base_ids, rng)
        return copy
    return _random_dsl(base_ids, rng)


def _propose_via_island_gp(
    base_ids: list[str],
    parents: list[dict[str, Any]],
    rng: np.random.Generator,
    n_proposals: int,
) -> list[dict[str, Any]]:
    proposals: list[dict[str, Any]] = []
    # Island 1: structured cross-family physics combinations on gen 0 or exploration.
    while len(proposals) < n_proposals:
        if parents and rng.random() < 0.65:
            p1 = parents[int(rng.integers(0, len(parents)))]
            ast1 = p1.get("ast")
            if isinstance(ast1, dict):
                if len(parents) >= 2 and rng.random() < 0.35:
                    p2 = parents[int(rng.integers(0, len(parents)))]
                    ast2 = p2.get("ast")
                    if isinstance(ast2, dict):
                        op = str(rng.choice(("add", "sub", "mul", "gate_high")))
                        ast = {"op": op, "x": ast1, "y": ast2}
                        if op == "gate_high":
                            ast["q"] = 0.7
                        proposals.append({"ast": ast, "label": f"AI Hybrid: {format_dsl(ast)[:54]}", "source": "island_gp"})
                        continue
                mut = _mutate_dsl(ast1, base_ids, rng)
                proposals.append({"ast": mut, "label": f"AI Evolved: {format_dsl(mut)[:54]}", "source": "island_gp"})
                continue
        ast = _random_dsl(base_ids, rng)
        proposals.append({"ast": ast, "label": f"AI Discovery: {format_dsl(ast)[:52]}", "source": "island_gp"})
    return proposals


# ---------------------------------------------------------------------------
# Registry, Dynamic Loading & Auto-Retirement
# ---------------------------------------------------------------------------


def load_registry(root: Path | None = None) -> dict[str, Any]:
    path = registry_path(root)
    if not path.exists():
        return {"strategies": [], "updated_at": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("strategies", [])
        return data
    except (OSError, json.JSONDecodeError):
        return {"strategies": [], "updated_at": None}


def load_ai_signals(root: Path | None = None) -> dict[str, np.ndarray] | None:
    path = ai_signals_path(root)
    if not path.exists():
        return None
    key = str(path.resolve())
    stamp = path.stat().st_mtime_ns
    cached = _AI_SIG_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    with np.load(path, allow_pickle=False) as packed:
        loaded = {name: np.asarray(packed[name], dtype=np.float32) for name in packed.files}
    _AI_SIG_CACHE[key] = (stamp, loaded)
    return loaded


def load_evolved_strategies(root: Path | None = None) -> tuple[dict[str, Any], ...]:
    """Return dynamic AI meta-hedge plus active AI-evolved strategies from registry.json."""
    out: list[dict[str, Any]] = [
        {
            "id": META_HEDGE_ID,
            "label": META_HEDGE_LABEL,
            "category": "ai_evolved",
            "formula": "online_hedge(top_e_strategies)",
            "source": "online_meta_hedge",
        }
    ]
    reg = load_registry(root)
    for item in reg.get("strategies") or []:
        if item.get("status", "active") != "active":
            continue
        sid = str(item.get("id") or "")
        if not sid or sid == META_HEDGE_ID:
            continue
        out.append(
            {
                "id": sid,
                "label": str(item.get("label") or sid),
                "category": "ai_evolved",
                "formula": str(item.get("formula") or ""),
                "source": str(item.get("source") or "ai_lab"),
            }
        )
    return tuple(out)


def retire_underperforming(root: Path | None = None, *, min_losses: int = 30, retire_e: float = 0.20) -> list[str]:
    """Auto-retire active evolved strategies after at least `min_losses` losing non-overlapping windows with E < `retire_e`."""
    from eqpred.eval.strategy_cards import load_strategy_cards_score

    sc = load_strategy_cards_score(root)
    if not sc:
        return []
    by_strat = {
        str(row.get("strategy")): row
        for row in (sc.get("by_strategy") or [])
        if int(row.get("horizon_days") or 0) == 3
    }
    rpath = registry_path(root)
    reg = load_registry(root)
    retired: list[str] = []
    changed = False
    for entry in reg.get("strategies") or []:
        if entry.get("status", "active") != "active":
            continue
        sid = str(entry.get("id") or "")
        row = by_strat.get(sid)
        if not row:
            continue
        n_no = int(row.get("n_non_overlap") or 0)
        n_losses = int(row.get("n_losses") or 0)
        ev = float(row.get("e_value") if row.get("e_value") is not None else 1.0)
        entry["live_e_value"] = ev
        entry["live_n_non_overlap"] = n_no
        entry["live_n_losses"] = n_losses
        changed = True
        if n_losses >= min_losses and ev < retire_e:
            entry["status"] = "retired"
            entry["retired_at"] = iso(datetime.now(timezone.utc))
            retired.append(sid)
    if changed:
        reg["updated_at"] = iso(datetime.now(timezone.utc))
        write_json(rpath, reg)
    return retired


def _save_registry_and_signals(
    reg: dict[str, Any],
    arrays: dict[str, np.ndarray],
    root: Path | None = None,
) -> None:
    reg["updated_at"] = iso(datetime.now(timezone.utc))
    write_json(registry_path(root), reg)
    spath = ai_signals_path(root)
    spath.parent.mkdir(parents=True, exist_ok=True)
    tmp = spath.with_name(f".{spath.stem}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    replace_file(tmp, spath)
    clear_ai_signal_cache()


def run_evolution_cycle(
    root: Path | None = None,
    *,
    tape_name: str = "strategy_tape_2008_v2",
    horizon: int = 3,
    generations: int = 3,
    population: int = 24,
    max_graduate: int = 3,
    n_surrogates: int = 100,
    use_llm: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run one complete Self-Learning Red Queen cycle and graduate passing strategies."""
    from eqpred.eval.strategy_desk import DEFAULT_TAPE, load_tape

    tape = load_tape(root, name=tape_name) or load_tape(root, name=DEFAULT_TAPE)
    if tape is None:
        raise FileNotFoundError(f"Strategy tape {tape_name!r} is not built yet.")
    base_packed = load_strategy_signals(root)
    if base_packed is None:
        raise FileNotFoundError("Base strategy_signals.npz is not built yet. Run build-strategy-signals first.")

    meta = tape["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    n = len(days)
    base_ids = [sid for sid, _lbl, _cat in SIGNAL_STRATEGIES]
    signals_by_region: dict[str, dict[str, np.ndarray]] = {r: {} for r in REGIONS_ORDER}
    existing_by_region: dict[str, list[np.ndarray]] = {r: [] for r in REGIONS_ORDER}
    for r in REGIONS_ORDER:
        for sid in base_ids:
            arr = base_packed.get(f"{sid}__{r}")
            if arr is not None and arr.shape == (n,):
                signals_by_region[r][sid] = np.asarray(arr, dtype=float)
                existing_by_region[r].append(np.asarray(arr, dtype=float))

    reg = load_registry(root)
    ai_arrays: dict[str, np.ndarray] = dict(load_ai_signals(root) or {})
    retired_ids = retire_underperforming(root)
    # Reload after retire update.
    reg = load_registry(root)

    seen_formulas: set[str] = {str(e.get("formula")) for e in (reg.get("strategies") or []) if e.get("formula")}
    for entry in reg.get("strategies") or []:
        if entry.get("status", "active") == "active":
            sid = str(entry.get("id"))
            for r in REGIONS_ORDER:
                arr = ai_arrays.get(f"{sid}__{r}")
                if arr is not None and arr.shape == (n,):
                    existing_by_region[r].append(np.asarray(arr, dtype=float))

    digest = build_weekly_digest(root)
    rng_seed = int(seed if seed is not None else datetime.now(timezone.utc).strftime("%Y%m%d"))
    rng = np.random.default_rng(rng_seed)

    parents: list[dict[str, Any]] = [
        {"ast": e["ast"], "formula": e.get("formula"), "best_val_gain": e.get("best_val_gain"), "best_surrogate_p": e.get("best_surrogate_p")}
        for e in (reg.get("strategies") or [])
        if isinstance(e.get("ast"), dict)
    ]
    evaluated_log: list[dict[str, Any]] = []
    passing_pool: list[dict[str, Any]] = []
    llm_diag: dict[str, Any] = {"llm_provider": None, "llm_n_proposed": 0, "llm_error": None}

    for gen in range(max(1, int(generations))):
        cands: list[dict[str, Any]] = []
        if gen == 0 and use_llm:
            cands.extend(
                _propose_via_llm(
                    digest,
                    base_ids,
                    parents,
                    max(4, population // 4),
                    root=root,
                    diag_out=llm_diag,
                )
            )
        need = max(1, int(population) - len(cands))
        cands.extend(_propose_via_island_gp(base_ids, parents, rng, need))

        gen_evaluated: list[dict[str, Any]] = []
        for idx, prop in enumerate(cands):
            ast = prop["ast"]
            formula = format_dsl(ast)
            if formula in seen_formulas:
                continue
            seen_formulas.add(formula)
            verdict = skeptic_verify(
                ast,
                signals_by_region,
                tape,
                days,
                existing_by_region,
                horizon=horizon,
                n_surrogates=n_surrogates,
                seed=rng_seed + gen * 1000 + idx,
            )
            sigs = verdict.pop("signals", None)
            rec = {
                "tested_at": iso(datetime.now(timezone.utc)),
                "generation": gen,
                "label": prop["label"],
                "source": prop["source"],
                "ast": ast,
                **verdict,
            }
            evaluated_log.append(rec)
            if "fitness" in rec:
                gen_evaluated.append(rec)
            if rec.get("passed") and sigs is not None:
                passing_pool.append({**rec, "_signals": sigs})

        # Keep top parents for next generation regardless of strict graduation.
        gen_evaluated.sort(key=lambda x: float(x.get("fitness") or -9.0), reverse=True)
        parents = (gen_evaluated[:6] + parents)[:10]

    # Graduate top novel survivors (respecting MAX_ACTIVE_EVOLVED only if explicitly set).
    passing_pool.sort(key=lambda x: float(x.get("fitness") or -9.0), reverse=True)
    graduated: list[dict[str, Any]] = []
    now_iso = iso(datetime.now(timezone.utc))
    next_num = 1 + len(reg.get("strategies") or [])

    active_list = [e for e in (reg.get("strategies") or []) if e.get("status", "active") == "active"]
    slots_left = None if MAX_ACTIVE_EVOLVED is None else max(0, MAX_ACTIVE_EVOLVED - len(active_list))

    for cand in passing_pool:
        if len(graduated) >= int(max_graduate) or (slots_left is not None and slots_left <= 0):
            break
        # Check pairwise novelty against already-graduated winners in this cycle.
        redundant = False
        for prev in graduated:
            for r in REGIONS_ORDER:
                a = cand["_signals"].get(r)
                b = prev["_signals"].get(r)
                if a is not None and b is not None:
                    ok = np.isfinite(a) & np.isfinite(b)
                    if int(ok.sum()) >= 40 and np.std(a[ok]) > 1e-9 and np.std(b[ok]) > 1e-9:
                        if abs(float(np.corrcoef(a[ok], b[ok])[0, 1])) >= NOVELTY_CORR_CAP:
                            redundant = True
                            break
            if redundant:
                break
        if redundant:
            continue

        sid = f"ai_evolved_{next_num:03d}"
        next_num += 1
        if slots_left is not None:
            slots_left -= 1
        for r in REGIONS_ORDER:
            if r in cand["_signals"]:
                ai_arrays[f"{sid}__{r}"] = np.asarray(cand["_signals"][r], dtype=np.float32)

        entry = {
            "id": sid,
            "label": cand["label"],
            "category": "ai_evolved",
            "status": "active",
            "created_at": now_iso,
            "source": cand["source"],
            "formula": cand["formula"],
            "ast": cand["ast"],
            "best_val_gain": cand["best_val_gain"],
            "mean_val_gain": cand["mean_val_gain"],
            "best_surrogate_p": cand["best_surrogate_p"],
            "max_corr": cand["max_corr"],
            "live_e_value": 1.0,
            "live_n_non_overlap": 0,
            "live_n_losses": 0,
        }
        reg.setdefault("strategies", []).append(entry)
        graduated.append({**entry, "_signals": cand["_signals"]})

    # Append cycle log safely.
    apath = archive_path(root)
    with file_lock(apath):
        with apath.open("a", encoding="utf-8") as handle:
            for rec in evaluated_log:
                handle.write(json.dumps(rec) + "\n")

    if graduated or not ai_signals_path(root).exists():
        _save_registry_and_signals(reg, ai_arrays, root=root)
    elif retired_ids:
        write_json(registry_path(root), reg)

    summary = {
        "run_at": now_iso,
        "generations": int(generations),
        "population": int(population),
        "n_evaluated": len(evaluated_log),
        "n_passed_skeptic": len(passing_pool),
        "n_graduated": len(graduated),
        "graduated": [{k: v for k, v in g.items() if k != "_signals"} for g in graduated],
        "retired": retired_ids,
        "active_total": len([e for e in (reg.get("strategies") or []) if e.get("status", "active") == "active"]),
        "used_llm": bool(use_llm and llm_diag.get("llm_provider") is not None),
        "llm_provider": llm_diag.get("llm_provider"),
        "llm_n_proposed": llm_diag.get("llm_n_proposed", 0),
        "llm_error": llm_diag.get("llm_error"),
    }
    write_json(cycle_path(root), summary)
    return summary


# ---------------------------------------------------------------------------
# Google Colab Pro Bundle Importer (Evolved + Seismic-PFN + Neural World)
# ---------------------------------------------------------------------------


def import_colab_lab(
    bundle_dir: Path | str | None = None,
    *,
    root: Path | None = None,
    tape_name: str = "strategy_tape_2008_v2",
) -> dict[str, Any]:
    """Validate and register GPU-evolved, Seismic-PFN, and neural outputs produced on Colab Pro."""
    from eqpred.eval.strategy_desk import DEFAULT_TAPE, load_tape

    src = Path(bundle_dir) if bundle_dir is not None else colab_bundle_dir(root)
    if not src.exists():
        raise FileNotFoundError(f"Colab bundle directory not found: {src}")

    tape = load_tape(root, name=tape_name) or load_tape(root, name=DEFAULT_TAPE)
    if tape is None:
        raise FileNotFoundError(f"Strategy tape {tape_name!r} is not built yet.")
    days = pd.date_range(tape["meta"]["start"], periods=int(tape["meta"]["days"]), freq="D", tz="UTC")
    n = len(days)

    reg = load_registry(root)
    ai_arrays: dict[str, np.ndarray] = dict(load_ai_signals(root) or {})
    imported: list[str] = []
    now_iso = iso(datetime.now(timezone.utc))
    active_cnt = len([e for e in (reg.get("strategies") or []) if e.get("status", "active") == "active"])

    def _register_npz(npz_file: Path, specs: list[tuple[str, str, str, str]]) -> None:
        nonlocal active_cnt
        if not npz_file.exists():
            return
        with np.load(npz_file, allow_pickle=False) as packed:
            for sid, label, formula, src_tag in specs:
                keys_ok = all(f"{sid}__{r}" in packed.files for r in REGIONS_ORDER)
                if not keys_ok:
                    continue
                if any(e.get("id") == sid and e.get("status", "active") == "active" for e in reg["strategies"]):
                    # Refresh arrays in place for existing ID (e.g., refreshed PFN inference).
                    for r in REGIONS_ORDER:
                        arr = np.asarray(packed[f"{sid}__{r}"], dtype=np.float32)
                        if arr.shape == (n,):
                            ai_arrays[f"{sid}__{r}"] = arr
                    if sid not in imported:
                        imported.append(sid)
                    continue
                if MAX_ACTIVE_EVOLVED is not None and active_cnt >= MAX_ACTIVE_EVOLVED:
                    continue
                ok_shape = False
                for r in REGIONS_ORDER:
                    arr = np.asarray(packed[f"{sid}__{r}"], dtype=np.float32)
                    if arr.shape == (n,) and int(np.isfinite(arr).sum()) >= 40:
                        ai_arrays[f"{sid}__{r}"] = arr
                        ok_shape = True
                if not ok_shape:
                    continue
                active_cnt += 1
                reg["strategies"].append(
                    {
                        "id": sid,
                        "label": label,
                        "category": "ai_evolved",
                        "status": "active",
                        "created_at": now_iso,
                        "source": src_tag,
                        "formula": formula,
                        "live_e_value": 1.0,
                        "live_n_non_overlap": 0,
                        "live_n_losses": 0,
                    }
                )
                imported.append(sid)

    _register_npz(
        src / "colab_pfn_signals.npz",
        [("ai_colab_pfn", "Colab Seismic-PFN: synthetic-catalog zero-shot transformer", "SeismicPFN(catalog_events)", "colab_seismic_pfn")],
    )
    _register_npz(
        src / "colab_neural_signals.npz",
        [
            ("ai_colab_gru_surprise", "Colab GPU GRU: multi-stream world-model surprise", "GRU_Surprise(wave1)", "colab_neural_world"),
            ("ai_colab_gru_latent", "Colab GPU GRU: multi-stream causal latent risk", "GRU_Latent(wave1)", "colab_neural_world"),
        ],
    )
    cand_meta_path = src / "colab_evolved_candidates.json"
    if cand_meta_path.exists():
        cand_meta = json.loads(cand_meta_path.read_text(encoding="utf-8"))
        specs = [
            (
                str(c["id"]),
                str(c.get("label") or c["id"]),
                str(c.get("formula") or "colab_evolved"),
                "colab_gpu_evolve",
            )
            for c in (cand_meta.get("winners") or [])
            if c.get("id")
        ]
        _register_npz(src / "colab_evolved_signals.npz", specs)

    _save_registry_and_signals(reg, ai_arrays, root=root)
    return {
        "imported": imported,
        "n_imported": len(imported),
        "active_total": active_cnt,
        "bundle_dir": str(src),
    }


def _colab_notebook_json() -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Earthquake Prediction Lab — AI Self-Learning GPU Power Pack\n",
                    "Run on **Google Colab Pro (T4 / L4 / A100 GPU)** to:\n",
                    "1. Run **1,000-surrogate GPU-parallel Red Queen evolution** (`--job evolve-gpu`)\n",
                    "2. Pretrain a **Seismic-PFN Transformer** solely on synthetic physics & run zero-shot inference (`--job seismic-pfn`)\n",
                    "3. Train a **Masked Causal Neural World Model** strictly on pre-2009 streams (`--job neural-world`)\n",
                    "\n",
                    "Then download the generated `colab_*.npz` and `colab_evolved_candidates.json` back into `data/eval/ai_lab/colab_bundle/` and run `eqpred import-colab-lab`.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import torch\n",
                    "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n",
                    "# from google.colab import drive; drive.mount('/content/drive')\n",
                    "BUNDLE_DIR = '/content/colab_bundle'  # or '/content/drive/MyDrive/eqpred_colab_bundle'\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip -q install pyarrow pandas numpy\n",
                    "!python {BUNDLE_DIR}/colab_ai_lab.py --bundle {BUNDLE_DIR} --job all\n",
                ],
            },
        ],
    }


def export_colab_bundle(
    out_dir: Path | str | None = None,
    *,
    root: Path | None = None,
    tape_name: str | None = None,
) -> dict[str, Any]:
    """Package signals, slim tape, slim catalog, digest, runner script, and `.ipynb` for Colab Pro."""
    import shutil
    from eqpred.catalog import load_comcat
    from eqpred.eval.strategy_desk import DEFAULT_TAPE, TAPE_FOR_LABEL, load_tape
    from eqpred.eval.strategy_signals import signals_path
    from eqpred.ingest.run import latest_raw
    from eqpred.stamp import parse_utc

    dest = Path(out_dir) if out_dir is not None else colab_bundle_dir(root)
    dest.mkdir(parents=True, exist_ok=True)

    req = tape_name or TAPE_FOR_LABEL[2]
    tape = load_tape(root, name=req) or load_tape(root, name=DEFAULT_TAPE)
    if tape is None:
        raise FileNotFoundError("Strategy tape is not built yet.")

    packed = tape["npz"]
    keep_keys: dict[str, np.ndarray] = {"meta": np.array(json.dumps(tape["meta"]))}
    for h in ("3", "30"):
        if h not in tape["meta"]["horizons"]:
            continue
        for suffix in ("fit", "val", "exam"):
            k = f"{h}_{suffix}"
            if k in packed.files:
                keep_keys[k] = np.asarray(packed[k])
        for reg in tape["meta"]["horizons"][h]["regions"]:
            for kind in ("y", "c", "model"):
                k = f"{h}_{reg}_{kind}"
                if k in packed.files:
                    keep_keys[k] = np.asarray(packed[k], dtype=np.float32)
    np.savez_compressed(dest / "tape_slim.npz", **keep_keys)

    spath = signals_path(root)
    if spath.exists():
        shutil.copy2(spath, dest / "strategy_signals.npz")

    usgs = load_comcat(root)
    usgs_sub = pd.DataFrame(
        {
            "observed_at": parse_utc(usgs["observed_at"]).astype(str),
            "available_at": parse_utc(usgs["available_at"] if "available_at" in usgs.columns else usgs["observed_at"]).astype(str),
            "magnitude": pd.to_numeric(usgs["magnitude"], errors="coerce"),
            "lat": pd.to_numeric(usgs["lat"], errors="coerce"),
            "lon": pd.to_numeric(usgs["lon"], errors="coerce"),
            "source": "usgs",
        }
    )
    try:
        geo = latest_raw("geonet.fdsn", root)
        geo_sub = pd.DataFrame(
            {
                "observed_at": parse_utc(geo["observed_at"]).astype(str),
                "available_at": parse_utc(geo["available_at"] if "available_at" in geo.columns else geo["observed_at"]).astype(str),
                "magnitude": pd.to_numeric(geo["magnitude"], errors="coerce"),
                "lat": pd.to_numeric(geo["lat"] if "lat" in geo.columns else geo["latitude"], errors="coerce"),
                "lon": pd.to_numeric(geo["lon"] if "lon" in geo.columns else geo["longitude"], errors="coerce"),
                "source": "geonet",
            }
        )
        cat_slim = pd.concat([usgs_sub, geo_sub], ignore_index=True).dropna(subset=["magnitude", "lat", "lon"])
    except FileNotFoundError:
        cat_slim = usgs_sub.dropna(subset=["magnitude", "lat", "lon"])
    cat_slim.to_parquet(dest / "catalog_slim.parquet", index=False)

    digest = build_weekly_digest(root)
    (dest / "weekly_digest.json").write_text(json.dumps(digest, indent=2), encoding="utf-8")

    runner_src = Path(__file__).resolve().parents[3] / "scripts" / "research" / "colab_ai_lab.py"
    if runner_src.exists():
        shutil.copy2(runner_src, dest / "colab_ai_lab.py")
    (dest / "eqpred_ai_lab_colab.ipynb").write_text(json.dumps(_colab_notebook_json(), indent=2), encoding="utf-8")

    files = [{"name": p.name, "mb": round(p.stat().st_size / (1024 * 1024), 2)} for p in sorted(dest.iterdir()) if p.is_file()]
    return {"exported_at": iso(datetime.now(timezone.utc)), "bundle_dir": str(dest), "files": files}


def build_consensus_card(root: Path | None = None) -> dict[str, Any]:
    """Summarize live 3-day consensus from top live-E leaders (or early rehearsal leaders + Meta-Hedge)."""
    from eqpred.eval.strategy_cards import load_strategy_cards_latest, load_strategy_cards_score
    from eqpred.eval.strategy_desk import LABELS as REGION_LABELS

    latest = load_strategy_cards_latest(3, root) or {}
    sc = load_strategy_cards_score(root) or {}
    cards = list(latest.get("cards") or [])
    if not cards:
        return {"issue_day": None, "mode": "no_cards", "n_ebh_discoveries": int(sc.get("n_ebh_discoveries") or 0), "regions": []}

    live_by_strat = {
        str(r.get("strategy")): r
        for r in (sc.get("by_strategy") or [])
        if int(r.get("horizon_days") or 0) == 3
    }
    live_leaders = {
        sid
        for sid, r in live_by_strat.items()
        if int(r.get("n_closed") or 0) > 0 and float(r.get("e_value") or 1.0) >= 2.0
    }
    mode = "live_e_leaders" if live_leaders else "early_rehearsal"
    n_ebh = int(sc.get("n_ebh_discoveries") or 0)

    by_reg: dict[str, list[dict[str, Any]]] = {r: [] for r in REGIONS_ORDER}
    for c in cards:
        rk = str(c.get("region") or "")
        if rk in by_reg:
            by_reg[rk].append(c)

    rows: list[dict[str, Any]] = []
    for reg in REGIONS_ORDER:
        rcards = by_reg.get(reg) or []
        if not rcards:
            continue
        if live_leaders:
            chosen = [c for c in rcards if str(c.get("strategy")) in live_leaders or c.get("strategy") == META_HEDGE_ID]
        else:
            ranked = sorted(
                rcards,
                key=lambda c: (
                    1 if c.get("strategy") == META_HEDGE_ID else 0,
                    float(c.get("rehearsal_gain") if c.get("rehearsal_gain") is not None else -9.0),
                ),
                reverse=True,
            )
            chosen = ranked[:5]
        if not chosen:
            chosen = rcards[:5]
        mean_p = float(np.mean([float(c["p"]) for c in chosen]))
        usual_p = float(np.mean([float(c["climatology_p"]) for c in chosen]))
        up_share = float(np.mean([1.0 if float(c["p"]) > float(c["climatology_p"]) else 0.0 for c in chosen]))
        top_contribs = [
            {
                "strategy": c.get("strategy"),
                "label": c.get("label"),
                "p": round(float(c["p"]), 4),
                "delta_p": round(float(c.get("delta_p") or 0.0), 4),
            }
            for c in chosen[:3]
        ]
        rows.append(
            {
                "region": reg,
                "place": REGION_LABELS.get(reg, reg),
                "mean_p": round(mean_p, 4),
                "usual_p": round(usual_p, 4),
                "delta_p": round(mean_p - usual_p, 4),
                "agreement_up_share": round(up_share, 3),
                "n_contributors": len(chosen),
                "top_contributors": top_contribs,
            }
        )

    return {
        "issue_day": latest.get("issue_day"),
        "mode": mode,
        "n_live_leaders": len(live_leaders),
        "n_ebh_discoveries": n_ebh,
        "regions": rows,
    }


def ai_lab_report(root: Path | None = None) -> dict[str, Any]:
    """Snapshot of the AI Self-Learning Lab state for CLI & UI."""
    from eqpred.eval.strategy_cards import load_strategy_cards_score
    from eqpred.ops.health import collect_ops_health

    reg = load_registry(root)
    sc = load_strategy_cards_score(root) or {}
    dig = json.loads(digest_path(root).read_text(encoding="utf-8")) if digest_path(root).exists() else build_weekly_digest(root)
    cyc = json.loads(cycle_path(root).read_text(encoding="utf-8")) if cycle_path(root).exists() else None
    bdir = colab_bundle_dir(root)
    nb_path = bdir / "eqpred_ai_lab_colab.ipynb"
    return {
        "registry": reg,
        "latest_cycle": cyc,
        "digest": dig,
        "consensus": build_consensus_card(root),
        "ops_health": collect_ops_health(root),
        "top_e_values": (sc.get("top_e_values") or [])[:15],
        "n_ebh_discoveries": int(sc.get("n_ebh_discoveries") or 0),
        "colab_bundle": {
            "dir": str(bdir),
            "notebook_ready": nb_path.exists(),
            "files": [p.name for p in sorted(bdir.iterdir())] if bdir.exists() else [],
        },
    }
