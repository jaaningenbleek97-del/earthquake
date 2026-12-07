"""Digest builder and optional multi-channel notifications (Discord, Telegram, Email)."""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from eqpred.eval.ai_lab import (
    _read_env_keys,
    ai_lab_dir,
    build_consensus_card,
    cycle_path,
    load_registry,
)
from eqpred.eval.strategy_cards import load_strategy_cards_latest, load_strategy_cards_score
from eqpred.ops.health import collect_ops_health
from eqpred.records import iso
from eqpred.safe_io import write_json


def _all_env_map(root: Path | None = None) -> dict[str, str]:
    merged = dict(_read_env_keys(root))
    env_file = (Path(root) if root is not None else Path(".")) / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            val = v.strip().strip('"').strip("'")
            if val:
                merged[k.strip()] = val
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def build_digest_summary(root: Path | None = None, *, reason: str = "scheduled") -> dict[str, Any]:
    """Generate a concise human-readable digest of 3-day cards, E-values, AI Lab, and ops health."""
    now_iso = iso(datetime.now(timezone.utc))
    latest = load_strategy_cards_latest(3, root) or {}
    sc = load_strategy_cards_score(root) or {}
    reg = load_registry(root)
    cyc = json.loads(cycle_path(root).read_text(encoding="utf-8")) if cycle_path(root).exists() else None
    consensus = build_consensus_card(root)
    health = collect_ops_health(root)

    cards = list(latest.get("cards") or [])
    top_moves = sorted(cards, key=lambda c: abs(float(c.get("delta_p") or 0.0)), reverse=True)[:4]
    top_e = list(sc.get("top_e_values") or [])[:5]
    ebh_hits = [r for r in (sc.get("by_strategy") or []) if r.get("ebh_discovery")]

    lines: list[str] = [
        f"# Earthquake Lab Digest ({reason})",
        f"Generated: {now_iso}",
        "",
        f"## 3-Day Deck ({latest.get('issue_day') or 'none'})",
        f"- Active strategies: {latest.get('n_strategies', 0)} ({latest.get('n_cards', 0)} cards) · Answer key: {latest.get('tape', 'strategy_tape_2008_v2')}",
        f"- Closed cards: {sc.get('n_closed', 0)} scored ({sc.get('n_hits', 0)} hits), {sc.get('n_waiting', 0)} waiting · e-BH FDR discoveries: {len(ebh_hits)}",
    ]

    if top_moves:
        lines.append("- Largest probability moves today:")
        for c in top_moves:
            dp = float(c.get("delta_p") or 0.0) * 100.0
            lines.append(
                f"  - **{c.get('label', c.get('strategy'))}** ({c.get('place')} M>={c.get('magnitude_min')}): {c.get('chance_plain')} vs {c.get('usual_plain')} ({dp:+.1f} pt)"
            )

    if consensus.get("regions"):
        lines.append("")
        lines.append(f"## Consensus ({consensus.get('mode', 'early_rehearsal')})")
        for r in consensus["regions"]:
            dp = float(r.get("delta_p") or 0.0) * 100.0
            lines.append(
                f"- {r['place']}: **{r['mean_p'] * 100:.1f}%** vs {r['usual_p'] * 100:.1f}% ({dp:+.1f} pt) · {r['n_contributors']} strategies"
            )

    if top_e:
        lines.append("")
        lines.append("## Top Live E-Values")
        for r in top_e:
            ebh_tag = " [e-BH discovery]" if r.get("ebh_discovery") else ""
            lines.append(
                f"- {r.get('strategy')}: E={float(r.get('e_value') or 1.0):.2f} (adj={float(r.get('e_adj') or 0.0):.3f}{ebh_tag}, losses={r.get('n_losses', 0)})"
            )

    active_ai = [s for s in (reg.get("strategies") or []) if s.get("status", "active") == "active"]
    retired_ai = [s for s in (reg.get("strategies") or []) if s.get("status") == "retired"]
    lines.append("")
    lines.append(f"## AI Lab ({len(active_ai)} active, {len(retired_ai)} retired)")
    if cyc:
        lines.append(
            f"- Last cycle ({cyc.get('run_at', '')[:16]}): evaluated {cyc.get('n_evaluated', 0)}, LLM={cyc.get('llm_n_proposed', 0)} ({cyc.get('llm_provider', 'none')}), graduated {cyc.get('n_graduated', 0)}, retired {len(cyc.get('retired') or [])}"
        )

    lines.append("")
    lines.append(f"## Automation Health ({health.get('overall', 'unknown')})")
    for j in health.get("jobs") or []:
        lines.append(f"- {j['label']}: `{j['status']}` ({j.get('note', '')})")

    markdown = "\n".join(lines) + "\n"
    out_dir = ai_lab_dir(root)
    md_path = out_dir / "digest_latest.md"
    json_path = out_dir / "digest_latest.json"
    md_path.write_text(markdown, encoding="utf-8")

    payload = {
        "generated_at": now_iso,
        "reason": reason,
        "digest_path": str(md_path),
        "n_strategies": latest.get("n_strategies", 0),
        "n_cards": latest.get("n_cards", 0),
        "n_closed": sc.get("n_closed", 0),
        "n_ebh_discoveries": len(ebh_hits),
        "health_overall": health.get("overall"),
        "markdown": markdown,
    }
    write_json(json_path, payload)
    return payload


def send_digest(root: Path | None = None, *, reason: str = "scheduled") -> dict[str, Any]:
    """Write the digest markdown/JSON locally and dispatch to any configured webhook/bot/SMTP."""
    summary = build_digest_summary(root, reason=reason)
    env = _all_env_map(root)
    text = summary["markdown"]
    short_text = text[:1900] if len(text) > 1900 else text

    channels_sent: list[str] = []
    errors: list[str] = []

    discord_url = env.get("DISCORD_WEBHOOK_URL")
    if discord_url:
        try:
            body = json.dumps({"content": short_text}).encode("utf-8")
            req = urllib.request.Request(
                discord_url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "eqpred-ops/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20):
                channels_sent.append("discord")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append(f"discord: {exc}")

    tg_token = env.get("TELEGRAM_BOT_TOKEN")
    tg_chat = env.get("TELEGRAM_CHAT_ID")
    if tg_token and tg_chat:
        try:
            tg_url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
            body = json.dumps({"chat_id": tg_chat, "text": text[:4000]}).encode("utf-8")
            req = urllib.request.Request(
                tg_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20):
                channels_sent.append("telegram")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append(f"telegram: {exc}")

    smtp_host = env.get("SMTP_HOST")
    email_to = env.get("NOTIFY_EMAIL_TO")
    if smtp_host and email_to:
        try:
            msg = EmailMessage()
            msg["Subject"] = f"[eqpred] {reason} digest ({summary.get('health_overall', 'ok')})"
            msg["From"] = env.get("SMTP_FROM") or env.get("SMTP_USER") or "eqpred@localhost"
            msg["To"] = email_to
            msg.set_content(text)
            port = int(env.get("SMTP_PORT", "587"))
            with smtplib.SMTP(smtp_host, port, timeout=20) as client:
                client.starttls()
                if env.get("SMTP_USER") and env.get("SMTP_PASS"):
                    client.login(env["SMTP_USER"], env["SMTP_PASS"])
                client.send_message(msg)
            channels_sent.append("email")
        except (OSError, smtplib.SMTPException, ValueError) as exc:
            errors.append(f"email: {exc}")

    return {
        "generated_at": summary["generated_at"],
        "reason": reason,
        "digest_path": summary["digest_path"],
        "channels_sent": channels_sent,
        "errors": errors,
        "health_overall": summary["health_overall"],
        "n_ebh_discoveries": summary["n_ebh_discoveries"],
    }
