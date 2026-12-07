"""Exercise the real daily & post-close orchestration with a local fake CLI, plus daily ingest helpers."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import urllib.error

import pandas as pd
import pytest


@pytest.fixture
def daily_runner(tmp_path):
    shell = shutil.which("powershell.exe")
    if not shell:
        pytest.skip("Windows PowerShell required")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    fake = tmp_path / "fake.ps1"
    fake.write_text('''$step = "$($args[0])"
$wave = if ($args.Count -ge 3 -and $args[1] -eq "--wave") { ":$($args[2])" } else { "" }
"$step$wave" | Out-File -Append -Encoding utf8 (Join-Path $PSScriptRoot "calls.txt")
if ($step -eq "predict") { $global:LASTEXITCODE = 7 }
elseif ($step -eq "watchdog" -and -not (Test-Path (Join-Path $PSScriptRoot "refreshed"))) { $global:LASTEXITCODE = 2 }
else { $global:LASTEXITCODE = 0 }
if ($step -eq "ingest") { New-Item -ItemType File -Force (Join-Path $PSScriptRoot "refreshed") | Out-Null }
''', encoding="utf-8")
    for script_name in ("daily_cards.ps1", "score_closed.ps1", "weekly_refresh.ps1", "strategy_cards_3d.ps1"):
        source = (Path(__file__).parents[1] / "scripts" / script_name).read_text(encoding="utf-8")
        source = source.replace('$eqpred = Join-Path $repo ".venv\\Scripts\\eqpred.exe"', '$eqpred = Join-Path $repo "fake.ps1"')
        (scripts / script_name).write_text(source, encoding="utf-8")

    def run(
        script_name="daily_cards.ps1",
        fresh=False,
        refresh=True,
        predict_exit=7,
        score_exit=0,
        archive_exit=0,
        ingest_exit=0,
    ):
        calls_file = tmp_path / "calls.txt"
        calls_file.unlink(missing_ok=True)
        (tmp_path / "refreshed").unlink(missing_ok=True)
        fake_source = '''$step = "$($args[0])"
$wave = if ($args.Count -ge 3 -and $args[1] -eq "--wave") { ":$($args[2])" } else { "" }
"$step$wave|$($args -join ' ')" | Out-File -Append -Encoding utf8 (Join-Path $PSScriptRoot "calls.txt")
if ($step -eq "predict") { $global:LASTEXITCODE = __PREDICT_EXIT__ }
elseif ($step -eq "score") { $global:LASTEXITCODE = __SCORE_EXIT__ }
elseif ($step -eq "archive-forecasts") { $global:LASTEXITCODE = __ARCHIVE_EXIT__ }
elseif ($step -eq "ingest") { $global:LASTEXITCODE = __INGEST_EXIT__ }
elseif ($step -eq "watchdog" -and -not (Test-Path (Join-Path $PSScriptRoot "refreshed"))) { $global:LASTEXITCODE = 2 }
else { $global:LASTEXITCODE = 0 }
if (__REFRESH_COND__) { New-Item -ItemType File -Force (Join-Path $PSScriptRoot "refreshed") | Out-Null }
'''
        fake_source = (
            fake_source.replace("__PREDICT_EXIT__", str(predict_exit))
            .replace("__SCORE_EXIT__", str(score_exit))
            .replace("__ARCHIVE_EXIT__", str(archive_exit))
            .replace("__INGEST_EXIT__", str(ingest_exit))
            .replace("__REFRESH_COND__", '$step -eq "ingest"' if refresh else "$false")
        )
        fake.write_text(fake_source, encoding="utf-8")
        if fresh:
            (tmp_path / "refreshed").touch()
        target = scripts / script_name
        proc = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(target)], capture_output=True, text=True)
        raw_calls = calls_file.read_text(encoding="utf-8-sig").splitlines() if calls_file.exists() else []
        calls = [line.split("|", 1)[0] for line in raw_calls]
        return proc, calls

    run.tmp_path = tmp_path
    return run


def test_daily_propagates_predict_failure(daily_runner):
    proc, calls = daily_runner(fresh=True)
    assert calls[-1] == "predict"
    assert proc.returncode != 0, proc.stdout + proc.stderr


def test_daily_refreshes_all_live_waves_before_staleness_gate(daily_runner):
    proc, calls = daily_runner()
    assert calls[:2] == ["ingest:daily", "watchdog"]
    assert "predict" in calls


def test_daily_still_blocks_issuance_if_refresh_does_not_recover(daily_runner):
    proc, calls = daily_runner(refresh=False)
    assert proc.returncode == 2
    assert calls == ["ingest:daily", "watchdog"]


def test_daily_returns_success_only_after_issuing_and_scoring(daily_runner):
    proc, calls = daily_runner(predict_exit=0)
    assert calls == [
        "ingest:daily",
        "watchdog",
        "features",
        "mainshock",
        "mainshock-v2",
        "predict",
        "archive-forecasts",
        "score",
    ]
    assert proc.returncode == 0


def test_strategy_cards_3d_refreshes_data_rebuilds_tape_issues_and_scores(daily_runner):
    proc, calls = daily_runner(script_name="strategy_cards_3d.ps1", predict_exit=0)
    assert calls == [
        "ingest:daily",
        "ingest:4",
        "ingest:4",
        "watchdog",
        "features",
        "tape",
        "build-strategy-signals",
        "issue-strategy-cards",
        "score",
        "notify",
    ]
    assert proc.returncode == 0

    proc_stale, stale_calls = daily_runner(script_name="strategy_cards_3d.ps1", refresh=False)
    assert proc_stale.returncode == 2
    assert stale_calls[-1] == "watchdog"


def test_score_closed_refreshes_catalogs_and_scores(daily_runner):
    proc, calls = daily_runner(script_name="score_closed.ps1")
    assert calls == ["ingest:catalogs", "score"]
    assert proc.returncode == 0

    proc_fail, _ = daily_runner(script_name="score_closed.ps1", score_exit=3)
    assert proc_fail.returncode == 1

    proc_ingest_fail, _ = daily_runner(script_name="score_closed.ps1", ingest_exit=4)
    assert proc_ingest_fail.returncode == 1


def test_daily_and_weekly_propagate_archive_and_score_failures_and_pass_through(daily_runner):
    proc_arch, _ = daily_runner(predict_exit=0, archive_exit=5)
    assert proc_arch.returncode == 1

    proc_weekly, calls_weekly = daily_runner(script_name="weekly_refresh.ps1")
    assert proc_weekly.returncode == 0
    assert "features" in calls_weekly
    raw_lines = (daily_runner.tmp_path / "calls.txt").read_text(encoding="utf-8-sig").splitlines()
    feat_line = next(line for line in raw_lines if line.startswith("features|"))
    assert "--through" in feat_line

    proc_weekly_score_fail, _ = daily_runner(script_name="weekly_refresh.ps1", score_exit=6)
    assert proc_weekly_score_fail.returncode == 1


def test_http_fetch_retries_transient_dns_then_succeeds(monkeypatch):
    from eqpred.ingest import http

    monkeypatch.setattr(http, "RETRY_DELAYS", (0.0, 0.0))
    calls = {"n": 0}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"ok-payload"

    def fake_urlopen(req, timeout=120):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("[Errno 11001] getaddrinfo failed")
        return _Resp()

    monkeypatch.setattr(http.urllib.request, "urlopen", fake_urlopen)
    assert http.fetch_bytes("https://example.test/data") == b"ok-payload"
    assert calls["n"] == 3


def test_donki_quiet_window_populates_available_at_and_silso_eisn_parses():
    from eqpred.ingest.donki import _hold_flags
    from eqpred.ingest.silso import parse_silso_eisn

    quiet = _hold_flags(
        pd.DataFrame(),
        datetime(2026, 11, 20, tzinfo=timezone.utc),
        datetime(2026, 11, 23, tzinfo=timezone.utc),
    )
    assert len(quiet) == 3
    assert quiet["available_at"].notna().all()
    assert quiet["available_at"].iloc[-1] == "2026-11-23T00:00:00Z"

    eisn = parse_silso_eisn("2026, 11, 26, 2026.903, 29, 6.2, 14, 15\n")
    assert len(eisn) == 1
    assert float(eisn["sunspot_number"].iloc[0]) == 29.0
    assert eisn["observed_at"].iloc[0] == "2026-11-26T00:00:00Z"


def test_effective_catalog_end_advances_on_live_quiet_day_without_touching_old_fixtures(tmp_path):
    from eqpred.ingest.run import effective_catalog_end

    state_dir = tmp_path / "data" / "raw" / "usgs.comcat"
    state_dir.mkdir(parents=True)
    (state_dir / "pull_state.json").write_text(
        json.dumps({"queried_through": "2026-11-27T00:30:00Z", "pulled_at": "2026-11-27T00:30:00Z"}),
        encoding="utf-8",
    )

    live_quakes = pd.DataFrame({"observed_at": ["2026-11-26T15:00:00Z"]})
    assert effective_catalog_end(live_quakes, tmp_path) == pd.Timestamp("2026-11-27T00:30:00Z")

    old_fixture = pd.DataFrame({"observed_at": ["2024-01-05T12:00:00Z"]})
    assert effective_catalog_end(old_fixture, tmp_path) == pd.Timestamp("2024-01-05T12:00:00Z")
