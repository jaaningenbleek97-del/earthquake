"""Tests for Anytime E-values, causal Meta-Hedge, Red Queen Skeptic Lab, Colab import, UI API, and weekly script."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from eqpred.eval.ai_lab import (
    MAX_ACTIVE_EVOLVED,
    ai_signals_path,
    archive_path,
    cycle_path,
    format_dsl,
    import_colab_lab,
    load_ai_signals,
    load_registry,
    retire_underperforming,
    run_evolution_cycle,
    skeptic_verify,
)
from eqpred.eval.evalues import e_process, hedge_meta_series, non_overlapping_indices
from eqpred.eval.strategy_desk import score_strategy
from eqpred.eval.strategy_signals import REGIONS_ORDER, SIGNAL_STRATEGIES, signals_path
from eqpred.ui.server import LabHandler


def test_non_overlapping_indices_and_e_process_calibration():
    days = [f"2026-01-{d:02d}" for d in range(1, 21)]
    kept = non_overlapping_indices(days, len(days), horizon_days=3)
    assert list(kept) == [0, 3, 6, 9, 12, 15, 18]

    rng = np.random.default_rng(123)
    false_alarms = 0
    for _ in range(100):
        c = np.full(180, 0.2)
        p = np.clip(c + rng.normal(0.0, 0.08, size=180), 0.02, 0.85)
        y = (rng.random(180) < c).astype(float)
        res = e_process(p, y, c, damping=0.5, horizon_days=3)
        if res["max_e"] >= 20.0:
            false_alarms += 1
    assert false_alarms <= 5

    # True edge must grow to strong_edge.
    n = 300
    c = np.full(n, 0.15)
    sig = rng.random(n) > 0.75
    p_true = np.where(sig, 0.55, 0.08)
    y_true = (rng.random(n) < p_true).astype(float)
    edge = e_process(p_true, y_true, c, damping=0.5, horizon_days=3)
    assert edge["e_value"] >= 20.0
    assert edge["e_status"] == "strong_edge"

    # 25 losing non-overlapping windows (0 hits vs 0.10 climatology) stays neutral until 30 losses.
    few_losses = e_process(np.full(75, 0.55), np.zeros(75), np.full(75, 0.10), damping=0.5, horizon_days=3)
    assert few_losses["n_losses"] == 25
    assert few_losses["e_value"] < 0.25
    assert few_losses["e_status"] == "neutral"

    # Bad overconfident model must trigger retire_candidate once n_losses >= 30.
    y_bad = (rng.random(240) < 0.10).astype(float)
    bad = e_process(np.full(240, 0.55), y_bad, np.full(240, 0.10), damping=0.5, horizon_days=3)
    assert bad["n_losses"] >= 30
    assert bad["e_value"] < 0.25
    assert bad["e_status"] == "retire_candidate"


def test_hedge_meta_series_is_strictly_causal_and_favors_winner():
    rng = np.random.default_rng(7)
    n = 240
    c = np.full(n, 0.20)
    truth = (rng.random(n) < np.where(np.arange(n) % 4 == 0, 0.65, 0.08)).astype(float)
    good = np.where(np.arange(n) % 4 == 0, 0.62, 0.10)
    bad = np.where(np.arange(n) % 4 == 0, 0.08, 0.62)
    mat = np.column_stack([good, bad])

    out = hedge_meta_series(mat, truth, c, horizon=3, eta=0.35)
    assert out.shape == (n,)

    # Strict causality: mutating future entries at idx >= 80 cannot change out[:80].
    mat_mut = mat.copy()
    truth_mut = truth.copy()
    mat_mut[80:] = 0.5
    truth_mut[80:] = 1.0
    out_mut = hedge_meta_series(mat_mut, truth_mut, c, horizon=3, eta=0.35)
    assert np.allclose(out[:80], out_mut[:80], atol=1e-12)

    # Late predictions should sit closer to the accurate expert than the inverted one.
    assert np.mean(np.abs(out[120:] - good[120:])) < np.mean(np.abs(out[120:] - bad[120:]))


def _synthetic_tape_and_signals(root: Path, n: int = 360) -> tuple[dict, pd.DatetimeIndex, dict]:
    rng = np.random.default_rng(2026)
    days = pd.date_range("2006-01-01", periods=n, freq="D", tz="UTC")
    fit = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    exam = np.zeros(n, dtype=bool)
    fit[:180] = True
    val[180:300] = True
    exam[300:] = True

    base_sig = rng.normal(0.0, 1.0, size=n)
    base_sig_2 = rng.normal(0.0, 1.0, size=n)
    noise_sig = rng.normal(0.0, 1.0, size=n)

    # Plant a non-linear combination of two base signals that has true skill across both halves.
    planted_score = np.where((base_sig > 0.3) & (base_sig_2 > 0.2), 0.55, 0.10)

    meta = {
        "name": "strategy_tape_2008_v2",
        "start": "2006-01-01",
        "days": n,
        "fit_end": "2006-06-29",
        "val_end": "2006-10-27",
        "horizons": {"3": {"regions": list(REGIONS_ORDER)}},
    }
    npz_data = {
        "meta": np.array(json.dumps(meta)),
        "3_fit": fit,
        "3_val": val,
        "3_exam": exam,
    }
    for reg in REGIONS_ORDER:
        c_arr = np.full(n, 0.18, dtype=np.float32)
        p_arr = planted_score if reg in ("global", "hikurangi") else np.full(n, 0.18)
        y_arr = (rng.random(n) < p_arr).astype(np.float32)
        npz_data[f"3_{reg}_y"] = y_arr
        npz_data[f"3_{reg}_c"] = c_arr
        npz_data[f"3_{reg}_model"] = np.full(n, 0.18, dtype=np.float32)

    tape_dir = root / "data" / "eval" / "strategy_tape_2008_v2"
    tape_dir.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(meta)
    npz_data["__meta__"] = np.array(meta_json)
    np.savez_compressed(tape_dir / "tape.npz", **npz_data)
    (tape_dir / "meta.json").write_text(meta_json, encoding="utf-8")

    base_ids = [sid for sid, _lbl, _cat in SIGNAL_STRATEGIES]
    sig_npz = {}
    signals_by_region = {r: {} for r in REGIONS_ORDER}
    for reg in REGIONS_ORDER:
        for i, sid in enumerate(base_ids):
            if i == 0:
                arr = base_sig.astype(np.float32)
            elif i == 1:
                arr = base_sig_2.astype(np.float32)
            else:
                arr = (noise_sig + rng.normal(0.0, 0.3, size=n)).astype(np.float32)
            sig_npz[f"{sid}__{reg}"] = arr
            signals_by_region[reg][sid] = np.asarray(arr, dtype=float)

    spath = signals_path(root)
    spath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(spath, **sig_npz)

    tape = {"meta": meta, "npz": npz_data}
    return tape, days, signals_by_region


def test_skeptic_rejects_duplicate_and_noise_accepts_planted_rule(tmp_path):
    tape, days, signals_by_region = _synthetic_tape_and_signals(tmp_path, n=360)
    base_ids = [sid for sid, _lbl, _cat in SIGNAL_STRATEGIES]
    existing = {r: [signals_by_region[r][sid] for sid in base_ids] for r in REGIONS_ORDER}

    # Exact duplicate of existing signal must fail novelty gate.
    dup = skeptic_verify(
        {"op": "sig", "name": base_ids[0]},
        signals_by_region,
        tape,
        days,
        existing,
        n_surrogates=30,
    )
    assert not dup["passed"]
    assert dup["reason"] == "redundant_with_existing"

    # Non-linear planted conjunction should survive causality, novelty, validation gain, stability, and surrogates.
    planted_ast = {
        "op": "min",
        "x": {"op": "sig", "name": base_ids[0]},
        "y": {"op": "sig", "name": base_ids[1]},
    }
    good = skeptic_verify(
        planted_ast,
        signals_by_region,
        tape,
        days,
        existing,
        n_surrogates=40,
        seed=5,
    )
    assert good["passed"], f"Expected planted AST to pass Skeptic, got {good}"
    assert good["best_val_gain"] > 0.0
    assert format_dsl(planted_ast).startswith("min(")


def test_run_evolution_cycle_and_import_colab_lab(tmp_path):
    _synthetic_tape_and_signals(tmp_path, n=360)

    cycle = run_evolution_cycle(
        root=tmp_path,
        generations=2,
        population=12,
        max_graduate=2,
        n_surrogates=20,
        use_llm=False,
        seed=11,
    )
    assert 12 <= cycle["n_evaluated"] <= 24
    assert cycle_path(tmp_path).exists()
    assert archive_path(tmp_path).exists()

    # Package fake Colab GPU outputs matching tape days and verify clean ingestion.
    bdir = tmp_path / "data" / "eval" / "ai_lab" / "colab_bundle"
    bdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)
    pfn_arrays = {f"ai_colab_pfn__{r}": rng.uniform(0.05, 0.35, size=360).astype(np.float32) for r in REGIONS_ORDER}
    np.savez_compressed(bdir / "colab_pfn_signals.npz", **pfn_arrays)

    gru_arrays = {}
    for r in REGIONS_ORDER:
        gru_arrays[f"ai_colab_gru_surprise__{r}"] = rng.normal(0.0, 1.0, size=360).astype(np.float32)
        gru_arrays[f"ai_colab_gru_latent__{r}"] = rng.normal(0.0, 1.0, size=360).astype(np.float32)
    np.savez_compressed(bdir / "colab_neural_signals.npz", **gru_arrays)

    evo_arrays = {f"ai_colab_evolved_01__{r}": rng.normal(0.0, 1.0, size=360).astype(np.float32) for r in REGIONS_ORDER}
    np.savez_compressed(bdir / "colab_evolved_signals.npz", **evo_arrays)
    (bdir / "colab_evolved_candidates.json").write_text(
        json.dumps(
            {
                "winners": [
                    {
                        "id": "ai_colab_evolved_01",
                        "label": "Colab Evolved Signal",
                        "formula": "rank(x) * rank(y)",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    res = import_colab_lab(bdir, root=tmp_path)
    assert res["n_imported"] == 4
    assert "ai_colab_pfn" in res["imported"]
    assert "ai_colab_gru_surprise" in res["imported"]
    assert ai_signals_path(tmp_path).exists()
    reg_ids = {e["id"] for e in load_registry(tmp_path)["strategies"]}
    assert {"ai_colab_pfn", "ai_colab_gru_surprise", "ai_colab_gru_latent", "ai_colab_evolved_01"} <= reg_ids


def test_server_ai_lab_and_strategies_endpoints():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), LabHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base_url}/api/ai-lab", timeout=30) as resp:
            assert resp.status == 200
            lab = json.loads(resp.read())
        assert {"registry", "digest", "top_e_values", "colab_bundle"} <= set(lab.keys())

        with urllib.request.urlopen(f"{base_url}/api/strategies", timeout=30) as resp:
            assert resp.status == 200
            strat_pack = json.loads(resp.read())
        ids = {s["id"] for s in strat_pack["strategies"]}
        assert "ai_meta_hedge" in ids
        assert strat_pack["count"] >= 145
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ai_evolve_weekly_ps1_orchestration(tmp_path):
    shell = shutil.which("powershell.exe")
    if not shell:
        pytest.skip("Windows PowerShell required")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    fake = tmp_path / "fake.ps1"
    fake.write_text(
        '''$step = "$($args[0])"
"$step|$($args -join ' ')" | Out-File -Append -Encoding utf8 (Join-Path $PSScriptRoot "calls.txt")
$global:LASTEXITCODE = 0
''',
        encoding="utf-8",
    )
    source = (Path(__file__).parents[1] / "scripts" / "ai_evolve_weekly.ps1").read_text(encoding="utf-8")
    source = source.replace(
        '$eqpred = Join-Path $repo ".venv\\Scripts\\eqpred.exe"',
        '$eqpred = Join-Path $repo "fake.ps1"',
    )
    target = scripts / "ai_evolve_weekly.ps1"
    target.write_text(source, encoding="utf-8")

    proc = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(target)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = (tmp_path / "calls.txt").read_text(encoding="utf-8-sig").splitlines()
    steps = [line.split("|", 1)[0] for line in lines]
    assert steps == ["ai-evolve", "export-colab-lab", "score", "notify"]


def test_load_ai_signals_refreshes_on_mtime_and_default_shrink_nonzero(tmp_path):
    rng = np.random.default_rng(17)
    n = 260
    fit = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    exam = np.zeros(n, dtype=bool)
    fit[:120] = True
    val[120:200] = True
    exam[200:] = True

    sig = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    y = (rng.random(n) < np.where(sig > 0.3, 0.55, 0.08)).astype(np.float32)
    c = np.full(n, 0.18, dtype=np.float32)
    # Deliberately flat base model equal to climatology so _best_factor("shrink") would choose 0.0!
    base_model = c.copy()

    meta = {
        "name": "strategy_tape_2008_v2",
        "start": "2006-01-01",
        "days": n,
        "train_end": "2006-07-19",
        "holdout_start": "2006-07-20",
        "label_version": 2,
        "horizons": {
            "3": {
                "regions": list(REGIONS_ORDER),
                "mags": {r: 5.0 for r in REGIONS_ORDER},
                "groups": {r: [] for r in REGIONS_ORDER},
            }
        },
    }
    npz_data = {
        "__meta__": np.array(json.dumps(meta)),
        "matrix": np.zeros((n, 1), dtype=np.float32),
        "3_fit": fit,
        "3_val": val,
        "3_exam": exam,
    }
    for r in REGIONS_ORDER:
        npz_data[f"3_{r}_y"] = y
        npz_data[f"3_{r}_c"] = c
        npz_data[f"3_{r}_model"] = base_model
        npz_data[f"3_{r}_live"] = base_model
        npz_data[f"3_{r}_base"] = base_model

    tape_dir = tmp_path / "data" / "eval" / "strategy_tape_2008_v2"
    tape_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tape_dir / "tape.npz", **npz_data)
    (tape_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Register an active AI signal and verify mtime cache invalidation + default shrink=1.0.
    lab_dir = tmp_path / "data" / "eval" / "ai_lab"
    lab_dir.mkdir(parents=True, exist_ok=True)
    (lab_dir / "registry.json").write_text(
        json.dumps(
            {
                "strategies": [
                    {
                        "id": "ai_test_sig",
                        "label": "AI Test Signal",
                        "category": "ai_evolved",
                        "status": "active",
                        "formula": "sig",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ai_path = ai_signals_path(tmp_path)
    np.savez_compressed(ai_path, **{f"ai_test_sig__{r}": sig for r in REGIONS_ORDER})
    first = load_ai_signals(tmp_path)
    assert first is not None and float(first["ai_test_sig__global"][0]) == pytest.approx(float(sig[0]))

    res = score_strategy(
        horizon=3,
        region="global",
        strategy="ai_test_sig",
        shrink=None,
        odds=None,
        root=tmp_path,
        tape_name="strategy_tape_2008_v2",
        record=False,
    )
    assert res["ready"] is True
    assert res["choices"]["shrink"] == 1.0
    assert res["choices"]["odds"] == 1.0
    row = res["rows"][0]
    assert (row["n_above"] + row["n_below"]) > 0

    # Overwrite with shifted mtime_ns and verify cache refreshes automatically.
    updated_sig = (sig + 5.0).astype(np.float32)
    np.savez_compressed(ai_path, **{f"ai_test_sig__{r}": updated_sig for r in REGIONS_ORDER})
    st = ai_path.stat()
    os.utime(ai_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    refreshed = load_ai_signals(tmp_path)
    assert float(refreshed["ai_test_sig__global"][0]) == pytest.approx(float(updated_sig[0]))


def test_retire_after_30_losses_and_uncapped_active_ai(tmp_path):
    assert MAX_ACTIVE_EVOLVED is None
    _synthetic_tape_and_signals(tmp_path, n=360)

    lab_dir = tmp_path / "data" / "eval" / "ai_lab"
    lab_dir.mkdir(parents=True, exist_ok=True)
    many_active = [
        {"id": f"ai_existing_{i:02d}", "label": f"Existing {i}", "category": "ai_evolved", "status": "active"}
        for i in range(25)
    ]
    (lab_dir / "registry.json").write_text(json.dumps({"strategies": many_active}), encoding="utf-8")

    # 29 losses should keep strategy active even with E < 0.20; 30 losses retires it.
    sc_dir = tmp_path / "data" / "eval" / "strategy_cards"
    sc_dir.mkdir(parents=True, exist_ok=True)
    score_payload = {
        "by_strategy": [
            {"strategy": "ai_existing_00", "horizon_days": 3, "n_non_overlap": 40, "n_losses": 29, "e_value": 0.05}
        ]
    }
    (sc_dir / "score.json").write_text(json.dumps(score_payload), encoding="utf-8")
    assert retire_underperforming(tmp_path) == []
    assert load_registry(tmp_path)["strategies"][0]["status"] == "active"

    score_payload["by_strategy"][0]["n_losses"] = 30
    (sc_dir / "score.json").write_text(json.dumps(score_payload), encoding="utf-8")
    assert retire_underperforming(tmp_path) == ["ai_existing_00"]
    assert load_registry(tmp_path)["strategies"][0]["status"] == "retired"

    # Importing Colab signals succeeds cleanly even with 24+ active AI strategies already registered.
    bdir = lab_dir / "colab_bundle"
    bdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    np.savez_compressed(
        bdir / "colab_pfn_signals.npz",
        **{f"ai_colab_pfn__{r}": rng.uniform(0.05, 0.35, size=360).astype(np.float32) for r in REGIONS_ORDER},
    )
    res = import_colab_lab(bdir, root=tmp_path)
    assert "ai_colab_pfn" in res["imported"]
    assert res["active_total"] == 25
