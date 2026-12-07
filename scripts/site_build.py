#!/usr/bin/env python
"""Build a static, self-contained snapshot of the earthquake lab UI for public hosting.

This reads the SAME read-only handlers the live `eqpred serve` page uses
(src/eqpred/ui/data.py + sources.py + eval load_* functions), dumps their JSON
into `site/`, and patches the front-end so it reads the bundled data instead of
calling a live Python backend. It is READ-ONLY with respect to data/, models/,
predictions/, the ledger and git: it only writes into ./site/.

Usage (from the checkout root, checkout venv):
    .venv/Scripts/python.exe scripts/site_build.py

Output: ./site/  (index.html, style.css, app.js, data.js, manifest.json, README.md)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
STATIC = ROOT / "src" / "eqpred" / "ui" / "static"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


def _js_embed(obj) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    # Keep the JSON from ever closing the <script> tag, and avoid raw U+2028/9.
    s = s.replace("</", "<\\/")
    s = s.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return s


def build_data(manifest: dict) -> dict:
    """Call every read-only handler the public tabs need. Returns the bundle.

    Each handler is isolated so one failing module cannot abort the build; the
    failure is recorded in the manifest (an honest null, not a silent skip).
    """
    os.chdir(ROOT)  # eqpred.paths resolves data/ relative to the checkout.

    from eqpred.ui import data as ui_data
    from eqpred.ui.sources import build_sources_inventory
    from eqpred.eval.hunt import load_hunt_fresh, load_hunt_sequence

    bundle: dict = {"data": {}, "hunt": {}, "ledgerRows": [], "days": {}, "series": None, "quakes": None}

    def run(key: str, fn):
        try:
            bundle["data"][key] = _jsonable(fn())
            manifest["endpoints"][key] = "ok"
        except Exception as exc:  # noqa: BLE001 — record, don't abort
            manifest["endpoints"][key] = f"FAILED: {type(exc).__name__}: {exc}"
            bundle["data"][key] = None

    run("/api/snapshot", lambda: ui_data.snapshot())
    run("/api/globe", lambda: ui_data.globe_view())
    run("/api/sources", lambda: build_sources_inventory())

    try:
        bundle["hunt"]["fresh"] = _jsonable(ui_data._trim_hunt(load_hunt_fresh()))
        manifest["endpoints"]["/api/hunt?fresh=1"] = "ok"
    except Exception as exc:  # noqa: BLE001
        manifest["endpoints"]["/api/hunt?fresh=1"] = f"FAILED: {type(exc).__name__}: {exc}"
        bundle["hunt"]["fresh"] = None

    try:
        bundle["hunt"]["sequence"] = _jsonable(ui_data._trim_hunt(load_hunt_sequence(), keep_catalog=True))
        manifest["endpoints"]["/api/hunt?sequence=1"] = "ok"
    except Exception as exc:  # noqa: BLE001
        manifest["endpoints"]["/api/hunt?sequence=1"] = f"FAILED: {type(exc).__name__}: {exc}"
        bundle["hunt"]["sequence"] = None

    try:
        series = ui_data.feature_series()
        # The full daily feature series is ~41 MB (8 years of ~70 columns).
        # Truncate to the most recent SERIES_DAYS so the bundle stays a
        # loadable size; the static shim still filters by start/end within it.
        series_days = int(os.environ.get("EQPRED_SITE_SERIES_DAYS", "180"))
        if series_days > 0 and series.get("days"):
            series["days"] = series["days"][-series_days:]
        bundle["series"] = _jsonable(series)
        manifest["endpoints"]["/api/series"] = "ok"
        manifest["series_days_kept"] = len(series.get("days", []))
    except Exception as exc:  # noqa: BLE001
        manifest["endpoints"]["/api/series"] = f"FAILED: {type(exc).__name__}: {exc}"

    try:
        bundle["quakes"] = _jsonable(ui_data.map_quakes(minmag=6.0))
        manifest["endpoints"]["/api/quakes"] = "ok"
    except Exception as exc:  # noqa: BLE001
        manifest["endpoints"]["/api/quakes"] = f"FAILED: {type(exc).__name__}: {exc}"

    # Full ledger (client-side filtering in data.js mirrors query_ledger()).
    try:
        full = ui_data.query_ledger(limit=100_000, offset=0)
        bundle["ledgerRows"] = full.get("rows", [])
        manifest["ledger_total"] = full.get("total", 0)
        manifest["endpoints"]["/api/ledger"] = "ok"
    except Exception as exc:  # noqa: BLE001
        manifest["endpoints"]["/api/ledger"] = f"FAILED: {type(exc).__name__}: {exc}"
        bundle["ledgerRows"] = []

    # One day view per distinct issue morning (powers the "All calls" drawer).
    # day_view() re-reads the full features/catalog/model files (~9s each), so
    # we bake only the most recent DAY_WINDOW mornings; older drawers degrade
    # to "no snapshot for that day". Raise DAY_WINDOW (or set it to 0 for none)
    # if full drill-down coverage is wanted.
    day_window = int(os.environ.get("EQPRED_SITE_DAY_WINDOW", "14"))
    days = sorted({(r.get("issued_at") or "")[:10] for r in bundle["ledgerRows"] if r.get("issued_at")})
    days = days[-day_window:] if day_window > 0 else []
    manifest["day_count"] = len(days)
    manifest["day_window"] = day_window
    manifest["distinct_issue_days_total"] = len({(r.get("issued_at") or "")[:10] for r in bundle["ledgerRows"] if r.get("issued_at")})
    for i, day in enumerate(days, 1):
        print(f"    day_view {i}/{len(days)}: {day}", flush=True)
        try:
            bundle["days"][day] = _jsonable(ui_data.day_view(day))
        except Exception as exc:  # noqa: BLE001
            manifest.setdefault("days_failed", []).append(f"{day}: {type(exc).__name__}: {exc}")

    # Workshop extras boot() always asks for; tolerant so a missing artifact
    # never blocks the public tabs.
    def run_extra(key: str, fn):
        try:
            bundle["data"][key] = _jsonable(fn())
            manifest["endpoints"][key] = "ok"
        except Exception as exc:  # noqa: BLE001
            manifest["endpoints"][key] = f"FAILED: {type(exc).__name__}: {exc}"
            bundle["data"][key] = None

    def backtest_meta():
        from eqpred.eval.backtest import available_lags, available_targets, list_drivers, load_backtest

        return {"drivers": list_drivers(), "lags": available_lags(), "targets": available_targets(), "pack": load_backtest()}

    def learn_pack():
        from eqpred.eval.brain import load_brain
        from eqpred.eval.promote import load_promote
        from eqpred.eval.transfer import load_transfer

        brain = load_brain() or {}
        return {
            "writes_issued_p": False,
            "brain": brain,
            "transfer": load_transfer(),
            "promote": load_promote(),
            "note": brain.get("note") or "Run eqpred learn.",
        }

    def strategies_pack():
        from eqpred.eval.strategy_cards import load_strategy_cards_latest, load_strategy_cards_score
        from eqpred.eval.strategy_desk import strategy_catalog

        catalog = list(strategy_catalog())
        return {
            "strategies": catalog,
            "count": len(catalog),
            "latest_3d": load_strategy_cards_latest(3),
            "scores": load_strategy_cards_score(),
        }

    def ai_lab_pack():
        from eqpred.eval.ai_lab import ai_lab_report

        return ai_lab_report()

    def saved_strategies_pack():
        from eqpred.eval.saved_strategies import score_saved

        return score_saved()

    def tapes_pack():
        from eqpred.eval.strategy_desk import DEFAULT_TAPE, TAPE_FOR_LABEL, list_tapes

        return {"default": DEFAULT_TAPE, "for_label": TAPE_FOR_LABEL, "tapes": list_tapes()}

    def ops_health_pack():
        from eqpred.ops.health import collect_ops_health

        return collect_ops_health()

    def separate_scores_pack():
        from eqpred.eval.separate_scores import load_separate_scores

        return load_separate_scores() or {"ready": False, "note": "Run eqpred separate-scores.", "cards": []}

    def ideas_pack():
        from eqpred.eval.idea_bench import load_idea_bench

        return load_idea_bench() or {"ready": False, "note": "Run eqpred idea-bench."}

    def catalog_card_pack():
        from eqpred.eval.catalog_card import load_catalog_card

        return load_catalog_card() or {"ready": False, "note": "Run eqpred catalog-card."}

    def attempts_pack():
        from eqpred.eval.attempts import list_attempts

        return list_attempts() or {"attempts": []}

    run_extra("/api/backtest", backtest_meta)
    run_extra("/api/learn", learn_pack)
    run_extra("/api/strategies", strategies_pack)
    run_extra("/api/ai-lab", ai_lab_pack)
    run_extra("/api/ops-health", ops_health_pack)
    run_extra("/api/saved-strategies", saved_strategies_pack)
    run_extra("/api/tapes", tapes_pack)
    run_extra("/api/separate-scores", separate_scores_pack)
    run_extra("/api/idea-bench", ideas_pack)
    run_extra("/api/catalog-card", catalog_card_pack)
    run_extra("/api/attempts", attempts_pack)

    return bundle


# --- front-end patching -----------------------------------------------------

STATIC_GET_SHIM = """async function get(url, tries = 3) {
  if (window.__EQ_STATIC__) {
    return await __eqStaticGet(url);
  }
  let last;
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url} ${res.status}`);
      return await res.json();
    } catch (err) {
      last = err;
      if (i + 1 < tries) await new Promise((r) => setTimeout(r, 400));
    }
  }
  throw last;
}"""

STATIC_POST_SHIM = """async function post(url, body) {
  if (window.__EQ_STATIC__) {
    throw new Error("This is a frozen snapshot - live controls are disabled.");
  }
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${url} ${res.status}`);
  return res.json();
}"""

OLD_GET = """async function get(url, tries = 3) {
  let last;
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url} ${res.status}`);
      return await res.json();
    } catch (err) {
      last = err;
      if (i + 1 < tries) await new Promise((r) => setTimeout(r, 400));
    }
  }
  throw last;
}"""

OLD_POST = """async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${url} ${res.status}`);
  return res.json();
}"""


def write_data_js(bundle: dict, built: str, source_head: str) -> Path:
    shim = r"""
async function __eqStaticGet(url) {
  const u = new URL(url, "https://snapshot.invalid/");
  const path = u.pathname;
  const q = u.searchParams;
  const S = window.__EQ_STATIC__;
  const data = S.data || {};
  if (path === "/api/hunt") {
    if (q.get("sequence") === "1") { if (S.hunt.sequence) return S.hunt.sequence; throw new Error("no sequence hunt snapshot"); }
    if (S.hunt.fresh) return S.hunt.fresh;
    throw new Error("no fresh hunt snapshot");
  }
  if (path === "/api/ledger") return __eqLedger(q);
  if (path === "/api/day") {
    const day = q.get("date") || q.get("day");
    const d = (S.days || {})[day];
    if (!d) throw new Error("No snapshot for " + day);
    return d;
  }
  if (path === "/api/series") {
    if (!S.series) throw new Error("no series snapshot");
    const start = q.get("start");
    const end = q.get("end");
    const days = (S.series.days || []).filter((d) => {
      const t = (d.issue_time || "").slice(0, 10);
      if (start && t < start) return false;
      if (end && t >= end) return false;
      return true;
    });
    return Object.assign({}, S.series, { days });
  }
  if (path === "/api/quakes") { if (S.quakes) return S.quakes; throw new Error("no quakes snapshot"); }
  if (path in data && data[path] != null) return data[path];
  throw new Error(path + " not in this snapshot");
}

function __eqLedger(q) {
  const S = window.__EQ_STATIC__;
  const limit = Math.min(parseInt(q.get("limit") || "150", 10) || 150, 1000);
  const offset = parseInt(q.get("offset") || "0", 10) || 0;
  const model = q.get("model") || "";
  const region = q.get("region") || "";
  const kind = q.get("kind") || "";
  const hit = q.get("hit") || "";
  let rows = (S.ledgerRows || []).slice();
  if (model) rows = rows.filter(r => r.model_id === model);
  if (region) rows = rows.filter(r => (r.region_name || (r.region && r.region.name)) === region);
  if (kind) rows = rows.filter(r => r.kind === kind);
  if (hit === "0" || hit === "1") rows = rows.filter(r => Number(r.hit) === Number(hit));
  else if (hit === "open") rows = rows.filter(r => (r.window_closed === false) || r.window_closed == null);
  else if (hit === "near") rows = rows.filter(r => {
    const near = Number(r.near_miss || 0);
    const anti = String(r.model_id || "").startsWith("anti.");
    const graded = (r.window_closed == null) ? true : r.window_closed;
    return graded && (((!anti) && Number(r.hit) === 0 && near > 0) || (anti && near > 0 && near < 1));
  });
  rows.sort((a, b) => String(b.issued_at || "").localeCompare(String(a.issued_at || "")));
  const total = rows.length;
  return { total, offset, limit, rows: rows.slice(offset, offset + limit) };
}
"""
    head = (
        "/* Static snapshot of the earthquake lab UI. Generated by scripts/site_build.py. */\n"
        f"window.__EQ_STATIC__ = {{\n  built: {_js_embed(built)},\n  source_head: {_js_embed(source_head)},\n"
        f"  data: {_js_embed(bundle['data'])},\n"
        f"  hunt: {_js_embed(bundle['hunt'])},\n"
        f"  ledgerRows: {_js_embed(bundle['ledgerRows'])},\n"
        f"  days: {_js_embed(bundle['days'])},\n"
        f"  series: {_js_embed(bundle['series'])},\n"
        f"  quakes: {_js_embed(bundle['quakes'])},\n"
        "};\n"
    )
    path = SITE / "data.js"
    path.write_text(head + shim, encoding="utf-8")
    return path


def patch_app_js() -> None:
    src = (STATIC / "app.js").read_text(encoding="utf-8")
    for old, new in ((OLD_GET, STATIC_GET_SHIM), (OLD_POST, STATIC_POST_SHIM)):
        assert old in src, "app.js get/post shim anchor not found"
        src = src.replace(old, new)
    # Drop only the Workshop tab from the static site so Strategies & AI Lab are browsable read-only.
    tabs = 'const TABS = ["overview", "saved", "how", "scoreboard", "ledger", "drivers", "earth", "aftershock", "strategies", "lab"];'
    tabs_new = 'const TABS = ["overview", "saved", "how", "scoreboard", "ledger", "drivers", "earth", "aftershock", "strategies"];'
    assert tabs in src, "app.js TABS anchor not found"
    src = src.replace(tabs, tabs_new)
    (SITE / "app.js").write_text(src, encoding="utf-8")


def patch_index_html() -> None:
    src = (STATIC / "index.html").read_text(encoding="utf-8")
    # Relative asset paths so the page works under a project sub-path
    # (GitHub Pages serves at /earthquake/, not /).
    src = src.replace('href="/style.css?v=earth-v12"', 'href="style.css?v=earth-v12"')
    src = src.replace('src="/app.js?v=earth-v55"', 'src="app.js?v=earth-v55"')
    # Inject the static data bundle before app.js.
    anchor = '<script src="app.js?v=earth-v55"></script>'
    assert anchor in src, "index.html app.js anchor not found"
    src = src.replace(anchor, '<script src="data.js"></script>\n  ' + anchor)
    # Hide only the interactive Workshop tab in the static build.
    line = '      <button type="button" class="tab" role="tab" aria-selected="false" data-tab="lab">Workshop</button>\n'
    assert line in src, f"index.html tab anchor not found: {line!r}"
    src = src.replace(line, "")
    (SITE / "index.html").write_text(src, encoding="utf-8")


def write_manifest(manifest: dict, built: str) -> None:
    manifest["built"] = built
    manifest["static_assets"] = {
        name: _sha256(SITE / name) for name in ("index.html", "style.css", "app.js", "data.js")
    }
    (SITE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def write_readme(built: str) -> None:
    (SITE / "README.md").write_text(
        "# Static snapshot of the earthquake prediction lab\n\n"
        f"Built {built} by `scripts/site_build.py` from the local checkout.\n\n"
        "This is a **frozen, read-only** copy of the public forecast view. It has no\n"
        "Python backend: the current forecast, saved calls, results, all-calls ledger,\n"
        "signals, Earth state and aftershock panels are baked in at build time.\n\n"
        "- Not a live dashboard — rebuild to refresh (the daily cards job can do this).\n"
        "- The internal **Workshop** and **Strategies** tabs are omitted here; they are\n"
        "  interactive lab tools that only make sense on the live local app.\n"
        "- Experimental research, **not a validated earthquake warning**.\n\n"
        "See `manifest.json` for which endpoints were captured and any that failed.\n",
        encoding="utf-8",
    )


def main() -> int:
    import subprocess

    try:
        source_head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        source_head = "unknown"

    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest: dict = {"endpoints": {}, "source_head": source_head, "note": "read-only; writes only into ./site/"}

    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir(parents=True, exist_ok=True)

    bundle = build_data(manifest)
    shutil.copy2(STATIC / "style.css", SITE / "style.css")
    patch_app_js()
    patch_index_html()
    write_data_js(bundle, built, source_head)
    write_manifest(manifest, built)
    write_readme(built)

    print(f"Built {SITE}")
    print(f"  source HEAD: {source_head}")
    print(f"  endpoints:")
    for k, v in manifest["endpoints"].items():
        print(f"    {k}: {v}")
    print(f"  ledger rows: {manifest.get('ledger_total', 0)}")
    print(f"  day views: {manifest.get('day_count', 0)}")
    if manifest.get("days_failed"):
        print(f"  day failures: {len(manifest['days_failed'])}")
        for d in manifest["days_failed"][:10]:
            print(f"    {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
