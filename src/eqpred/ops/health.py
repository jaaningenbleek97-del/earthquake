"""Automation health monitoring over scheduled task logs and Colab bundle exports."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eqpred.paths import data_dir
from eqpred.records import iso

SCHEDULED_JOBS: tuple[tuple[str, str, str, float], ...] = (
    ("strategy_cards_3d", "3-Day Strategy Deck", "strategy_cards_3d_", 4.0),
    ("daily_cards", "Daily Cards", "daily_cards_", 2.0),
    ("score_closed", "Auto Score Closed", "score_closed_", 2.0),
    ("weekly_refresh", "Weekly Sensor Refresh", "weekly_refresh_", 8.0),
    ("ai_evolve_weekly", "Weekly AI Evolution", "ai_evolve_weekly_", 8.0),
    ("colab_refresh_monthly", "Monthly Colab Pack", "colab_refresh_monthly_", 35.0),
)

_EXIT_CODE_RE = re.compile(r"finished with exit code (-?\d+)", re.IGNORECASE)


def _inspect_log(log_file: Path, max_age_days: float, now: datetime) -> dict[str, Any]:
    mtime = datetime.fromtimestamp(log_file.stat().st_mtime, tz=timezone.utc)
    age_hours = max(0.0, (now - mtime).total_seconds() / 3600.0)
    text = log_file.read_text(encoding="utf-8", errors="ignore")
    codes = [int(m.group(1)) for m in _EXIT_CODE_RE.finditer(text)]
    stale_gate = "required feeds are stale" in text.lower()
    failed = any(c != 0 for c in codes) or stale_gate
    if failed:
        status = "warn"
    elif age_hours > max_age_days * 24.0:
        status = "stale"
    else:
        status = "ok"
    note = ""
    if stale_gate:
        note = "blocked by watchdog freshness gate"
    elif any(c != 0 for c in codes):
        bad = [c for c in codes if c != 0][-1]
        note = f"last non-zero step exit {bad}"
    elif age_hours > max_age_days * 24.0:
        note = f"last run {age_hours / 24.0:.1f}d ago"
    else:
        note = f"{age_hours:.1f}h ago ({len(codes)} steps)"
    return {
        "log_file": log_file.name,
        "last_run_at": iso(mtime),
        "age_hours": round(age_hours, 2),
        "status": status,
        "step_codes": codes[-10:],
        "note": note,
    }


def collect_ops_health(root: Path | None = None) -> dict[str, Any]:
    """Summarize scheduled task log health and Colab bundle freshness."""
    now = datetime.now(timezone.utc)
    logs_dir = data_dir(root) / "logs"
    jobs: list[dict[str, Any]] = []

    for job_id, label, prefix, max_age_days in SCHEDULED_JOBS:
        matches = (
            sorted(logs_dir.glob(f"{prefix}*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
            if logs_dir.exists()
            else []
        )
        if not matches:
            jobs.append(
                {
                    "id": job_id,
                    "label": label,
                    "prefix": prefix,
                    "status": "never_run",
                    "last_run_at": None,
                    "age_hours": None,
                    "log_file": None,
                    "note": "awaiting first scheduled run",
                }
            )
            continue
        info = _inspect_log(matches[0], max_age_days, now)
        jobs.append({"id": job_id, "label": label, "prefix": prefix, **info})

    bdir = data_dir(root) / "eval" / "ai_lab" / "colab_bundle"
    nb = bdir / "eqpred_ai_lab_colab.ipynb"
    colab_age_days = None
    colab_exported_at = None
    if nb.exists():
        cm = datetime.fromtimestamp(nb.stat().st_mtime, tz=timezone.utc)
        colab_exported_at = iso(cm)
        colab_age_days = round(max(0.0, (now - cm).total_seconds() / 86400.0), 2)

    statuses = {j["status"] for j in jobs}
    if "warn" in statuses:
        overall = "warn"
    elif "stale" in statuses:
        overall = "stale"
    elif "ok" in statuses:
        overall = "ok"
    else:
        overall = "waiting"

    return {
        "checked_at": iso(now),
        "overall": overall,
        "jobs": jobs,
        "colab_bundle": {
            "ready": nb.exists(),
            "exported_at": colab_exported_at,
            "age_days": colab_age_days,
        },
    }
