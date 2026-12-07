from __future__ import annotations

import gzip
import json
import math
import threading
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from eqpred.eval.backtest import (
    available_lags,
    available_targets,
    list_drivers,
    load_backtest,
    paper_trade,
)
from eqpred.eval.brain import load_brain, run_brain
from eqpred.eval.learn import run_learn
from eqpred.eval.promote import load_promote
from eqpred.eval.transfer import load_transfer, run_transfer
from eqpred.eval.hunt import load_hunt, load_hunt_fresh, load_hunt_sequence
from eqpred.eval.earth_state import load_earth_state, run_earth_state
from eqpred.eval.circus import load_circus, run_circus
from eqpred.eval.leftover import load_leftover, run_leftover
from eqpred.ui.data import _trim_hunt, day_view, feature_series, globe_view, map_quakes, query_ledger, snapshot
from eqpred.ui.sources import build_sources_inventory

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 1 << 20  # 1 MiB
_TRAINER_LOCK = threading.Lock()
_TRAINERS = {
    "/api/learn": run_learn,
    "/api/brain": run_brain,
    "/api/transfer": run_transfer,
    "/api/leftover": run_leftover,
    "/api/circus": run_circus,
    "/api/earth-state": run_earth_state,
}


class _HttpStatusError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


def _sanitize_json_value(obj: object) -> object:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _parse_int_param(raw: str | None, default: int, *, min_val: int | None = None, max_val: int | None = None, name: str = "param") -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return val


def _parse_float_param(raw: str | None, default: float | None, *, name: str = "param") -> float | None:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid number for {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _validate_tape_name(tape_name: str | None) -> str | None:
    if tape_name is None or tape_name == "":
        return None
    clean = str(tape_name).strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"Invalid tape name: {tape_name!r}")
    from eqpred.eval.strategy_desk import TAPE_FOR_LABEL, list_tapes

    allowed = {t["name"] for t in list_tapes()} | set(TAPE_FOR_LABEL.values())
    if clean not in allowed:
        raise ValueError(f"Unknown tape: {tape_name!r}")
    return clean


class LabHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        print(f"ui {self.address_string()} {fmt % args}")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if not parsed.path.startswith("/api/"):
            if parsed.path == "/":
                self.path = "/index.html"
            return super().do_GET()
        if not self._same_origin(post=False):
            return self._error(403, "Open the lab from its own address.")
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        self._guarded(self._api_get, parsed.path, query)

    def _guarded(self, handler, *args) -> None:
        """A bad request or a failed load answers with JSON instead of dropping the connection."""
        self._responded = False
        try:
            handler(*args)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return
        except _HttpStatusError as exc:
            self._fail(exc.status, exc.message)
        except (ValueError, KeyError) as exc:
            self._fail(400, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._fail(500, f"{type(exc).__name__}: {exc}")

    def _fail(self, status: int, message: str) -> None:
        if not getattr(self, "_responded", False):
            self._error(status, message)

    def _api_get(self, path: str, query: dict[str, str]) -> None:
        if path == "/api/ping":
            from eqpred.ui import data as ui_data
            return self._json(
                {
                    "ok": True,
                    "data_file": str(ui_data.__file__),
                    "has_hunt_fresh": "hunt_fresh" in snapshot.__code__.co_consts,
                    "has_hunt_sequence": "hunt_sequence" in snapshot.__code__.co_consts,
                }
            )
        if path == "/api/snapshot":
            return self._json(snapshot())
        if path == "/api/sources":
            return self._json(build_sources_inventory())
        if path == "/api/hunt":
            if (query.get("sequence") or "") in {"1", "true", "yes"}:
                return self._json(_trim_hunt(load_hunt_sequence(), keep_catalog=True))
            fresh = (query.get("fresh") or "1") not in {"0", "false", "no"}
            pack = load_hunt_fresh() if fresh else load_hunt()
            return self._json(_trim_hunt(pack))
        if path == "/api/ledger":
            limit = _parse_int_param(query.get("limit"), 150, min_val=1, max_val=1000, name="limit")
            offset = _parse_int_param(query.get("offset"), 0, min_val=0, name="offset")
            return self._json(
                query_ledger(
                    model=query.get("model") or None,
                    region=query.get("region") or None,
                    kind=query.get("kind") or None,
                    hit=query.get("hit") or None,
                    limit=limit,
                    offset=offset,
                )
            )
        if path == "/api/day":
            day = query.get("date") or query.get("day")
            if not day:
                return self._error(400, "date required")
            return self._json(day_view(day))
        if path == "/api/series":
            return self._json(feature_series(start=query.get("start"), end=query.get("end")))
        if path == "/api/quakes":
            minmag = _parse_float_param(query.get("minmag"), 6.0, name="minmag")
            return self._json(
                map_quakes(
                    start=query.get("start"),
                    end=query.get("end"),
                    minmag=float(minmag if minmag is not None else 6.0),
                )
            )
        if path == "/api/globe":
            return self._json(globe_view())
        if path == "/api/backtest":
            driver = query.get("driver")
            if not driver:
                return self._json(
                    {
                        "drivers": list_drivers(),
                        "lags": available_lags(),
                        "targets": available_targets(),
                        "pack": load_backtest(),
                    }
                )
            try:
                lag = _parse_int_param(query.get("lag"), 0, name="lag")
                share = _parse_float_param(query.get("share"), 0.2, name="share")
                mag = _parse_float_param(query.get("mag"), None, name="mag")
                return self._json(
                    paper_trade(
                        driver,
                        lag_days=lag,
                        region_id=query.get("region") or "global",
                        share=float(share if share is not None else 0.2),
                        magnitude_min=mag,
                        record=False,
                    )
                )
            except (ValueError, FileNotFoundError) as exc:
                return self._error(400, str(exc))
        if query.get("train") == "1" and path in _TRAINERS:
            return self._error(405, "Start training with a POST request from the lab page.")
        if path == "/api/brain":
            return self._json(load_brain() or {"writes_issued_p": False, "note": "Run eqpred brain or press Learn."})
        if path == "/api/transfer":
            return self._json(load_transfer() or {"writes_issued_p": False, "note": "Run eqpred transfer or Learn."})
        if path == "/api/promote":
            return self._json(load_promote() or {"pass": False, "writes_issued_p": False, "note": "Run eqpred learn."})
        if path == "/api/learn":
            brain = load_brain() or {}
            return self._json(
                {
                    "writes_issued_p": False,
                    "brain": brain,
                    "transfer": load_transfer(),
                    "promote": load_promote(),
                    "note": brain.get("note") or "Run eqpred learn.",
                }
            )
        if path == "/api/leftover":
            return self._json(load_leftover() or {"writes_issued_p": False, "note": "Run eqpred leftover."})
        if path == "/api/circus":
            return self._json(load_circus() or {"writes_issued_p": False, "note": "Run eqpred circus."})
        if path == "/api/earth-state":
            return self._json(
                load_earth_state()
                or {
                    "writes_issued_p": False,
                    "note": "Run eqpred analog to fit the Earth-state tools.",
                }
            )
        if path == "/api/strategies":
            from eqpred.eval.strategy_cards import load_strategy_cards_latest, load_strategy_cards_score
            from eqpred.eval.strategy_desk import strategy_catalog

            catalog = list(strategy_catalog())
            return self._json(
                {
                    "strategies": catalog,
                    "count": len(catalog),
                    "latest_3d": load_strategy_cards_latest(3),
                    "scores": load_strategy_cards_score(),
                }
            )
        if path == "/api/ai-lab":
            from eqpred.eval.ai_lab import ai_lab_report

            return self._json(ai_lab_report())
        if path == "/api/ops-health":
            from eqpred.ops.health import collect_ops_health

            return self._json(collect_ops_health())
        if path == "/api/strategy":
            from eqpred.eval.strategy_desk import score_strategy

            try:
                tape_name = _validate_tape_name(query.get("tape") or None)
                shrink = _parse_float_param(query.get("shrink"), None, name="shrink")
                odds = _parse_float_param(query.get("odds"), None, name="odds")
                alarm_share = _parse_float_param(query.get("alarm_share"), 0.2, name="alarm_share")
                rarity_n0 = _parse_float_param(query.get("rarity_n0"), 50.0, name="rarity_n0")
                matched_k_f = _parse_float_param(query.get("matched_k"), None, name="matched_k")
                lag_days_f = _parse_float_param(query.get("lag_days"), 0.0, name="lag_days")
                return self._json(
                    score_strategy(
                        horizon=_parse_int_param(query.get("horizon"), 3, min_val=1, name="horizon"),
                        region=query.get("region") or "all",
                        strategy=query.get("strategy") or "alarm_rarity",
                        shrink=shrink,
                        odds=odds,
                        alarm_share=float(alarm_share if alarm_share is not None else 0.2),
                        rarity_n0=float(rarity_n0 if rarity_n0 is not None else 50.0),
                        bins=_parse_int_param(query.get("bins"), 5, min_val=1, name="bins"),
                        agree_min=_parse_int_param(query.get("agree_min"), 3, min_val=1, name="agree_min"),
                        matched_k=None if matched_k_f is None else int(matched_k_f),
                        use_readings=query.get("use_readings") == "1",
                        lag_days=int(lag_days_f or 0),
                        tape_name=tape_name,
                        record=False,
                    )
                )
            except (ValueError, KeyError, OSError) as exc:
                return self._error(400, str(exc))
        if path == "/api/tapes":
            from eqpred.eval.strategy_desk import DEFAULT_TAPE, TAPE_FOR_LABEL, list_tapes

            return self._json({"default": DEFAULT_TAPE, "for_label": TAPE_FOR_LABEL, "tapes": list_tapes()})
        if path == "/api/catalog-card":
            from eqpred.eval.catalog_card import load_catalog_card

            pack = load_catalog_card()
            if pack is None:
                return self._json({"ready": False, "note": "Run eqpred catalog-card to score this benchmark."})
            return self._json(pack)
        if path == "/api/attempts":
            from eqpred.eval.attempts import list_attempts

            return self._json(list_attempts())
        if path == "/api/separate-scores":
            from eqpred.eval.separate_scores import load_separate_scores

            return self._json(load_separate_scores())
        if path == "/api/idea-bench":
            from eqpred.eval.idea_bench import load_idea_bench

            pack = load_idea_bench()
            if pack is None:
                return self._json({"ready": False, "note": "Run eqpred idea-bench to score the ten ideas."})
            return self._json({key: pack[key] for key in pack if key != "cards"})
        if path == "/api/saved-strategies":
            from eqpred.eval.saved_strategies import score_saved

            if query.get("drop"):
                return self._error(405, "Remove a saved card with a POST request from the lab page.")
            return self._json(score_saved())
        return self._error(404, "Unknown path.")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._same_origin(post=True):
            self._drain_body_safe()
            self._error(403, "Changes must come from this lab's own page as JSON.")
            return
        if parsed.path == "/api/saved-strategies":
            self._guarded(self._saved_strategy_action)
            return
        if parsed.path == "/api/strategy-cards/issue":
            self._guarded(self._issue_strategy_cards_action)
            return
        if parsed.path == "/api/ai-lab/evolve":
            self._guarded(self._ai_lab_evolve_action)
            return
        if parsed.path == "/api/ai-lab/export-colab":
            self._guarded(self._ai_lab_export_colab_action)
            return
        trainer = _TRAINERS.get(parsed.path)
        if trainer is not None:
            self._guarded(self._run_trainer, trainer)
            return
        self._guarded(self._not_found)

    def _not_found(self) -> None:
        self._drain_body()
        self._error(404, "Unknown path.")

    def _run_trainer(self, trainer) -> None:
        self._drain_body()
        if not _TRAINER_LOCK.acquire(blocking=False):
            raise _HttpStatusError(409, "Training already in progress.")
        try:
            self._json(trainer())
        finally:
            _TRAINER_LOCK.release()

    def _parse_content_length(self) -> int:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len == "":
            return 0
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length.") from exc
        if length < 0:
            raise ValueError("Negative Content-Length.")
        if length > MAX_BODY_BYTES:
            raise _HttpStatusError(413, "Request body exceeds 1 MiB limit.")
        return length

    def _drain_body_safe(self) -> None:
        try:
            self._drain_body()
        except Exception:
            return

    def _drain_body(self) -> None:
        # Windows resets the connection, and the client loses the reply, if a request body is left unread.
        length = self._parse_content_length()
        if length > 0:
            self.rfile.read(min(length, MAX_BODY_BYTES))

    def _read_json_body(self) -> dict:
        length = self._parse_content_length()
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid UTF-8 JSON.") from exc
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object.")
        return body

    def _issue_strategy_cards_action(self) -> None:
        from eqpred.eval.strategy_cards import issue_strategy_cards

        body = self._read_json_body()
        raw_h = body.get("horizon", 3)
        try:
            horizon = int(raw_h)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid horizon value: {raw_h!r}") from exc
        if horizon not in (1, 3, 7, 30):
            raise ValueError("Horizon must be 1, 3, 7, or 30.")
        tape_name = _validate_tape_name(body.get("tape")) if body.get("tape") is not None else None
        if not _TRAINER_LOCK.acquire(blocking=False):
            raise _HttpStatusError(409, "Training or card issuance already in progress.")
        try:
            payload = issue_strategy_cards(horizon=horizon, tape_name=tape_name)
            self._json(payload)
        finally:
            _TRAINER_LOCK.release()

    def _ai_lab_evolve_action(self) -> None:
        from eqpred.eval.ai_lab import ai_lab_report, run_evolution_cycle
        from eqpred.eval.strategy_cards import issue_strategy_cards, score_strategy_cards

        body = self._read_json_body()
        generations = max(1, min(8, int(body.get("generations", 3))))
        population = max(8, min(64, int(body.get("population", 24))))
        max_graduate = max(1, min(6, int(body.get("max_graduate", 3))))
        surrogates = max(20, min(500, int(body.get("surrogates", 100))))
        use_llm = bool(body.get("use_llm", True))
        if not _TRAINER_LOCK.acquire(blocking=False):
            raise _HttpStatusError(409, "Training, card issuance, or AI evolution already in progress.")
        try:
            cycle = run_evolution_cycle(
                generations=generations,
                population=population,
                max_graduate=max_graduate,
                n_surrogates=surrogates,
                use_llm=use_llm,
            )
            issue_strategy_cards(horizon=3)
            score_strategy_cards()
            self._json({"cycle": cycle, "lab": ai_lab_report()})
        finally:
            _TRAINER_LOCK.release()

    def _ai_lab_export_colab_action(self) -> None:
        from eqpred.eval.ai_lab import ai_lab_report, export_colab_bundle

        if not _TRAINER_LOCK.acquire(blocking=False):
            raise _HttpStatusError(409, "Training or export already in progress.")
        try:
            export = export_colab_bundle()
            self._json({"export": export, "lab": ai_lab_report()})
        finally:
            _TRAINER_LOCK.release()

    def _saved_strategy_action(self) -> None:
        from eqpred.eval.saved_strategies import drop_card, freeze_from_request, score_saved

        body = self._read_json_body()
        if body.get("action") == "drop":
            drop_card(str(body.get("id") or ""))
        else:
            if body.get("tape") is not None:
                _validate_tape_name(str(body["tape"]))
            freeze_from_request(body)
        self._json(score_saved())

    def _host_allowed(self, value: str | None) -> bool:
        host, port = self.server.server_address[:2]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if host not in ("0.0.0.0", "::", ""):
            allowed.add(f"{host}:{port}".lower())
        return (value or "").strip().lower() in allowed

    def _same_origin(self, post: bool) -> bool:
        """Only this lab's own page may read the API or change anything (blocks other sites and DNS rebinding)."""
        if not self._host_allowed(self.headers.get("Host")):
            return False
        if not post:
            return True
        if (self.headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
            return False
        origin = self.headers.get("Origin")
        if origin and not self._host_allowed(urlparse(origin).netloc):
            return False
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        return content_type == "application/json"

    def _json(self, payload: object, status: int = 200) -> None:
        clean = _sanitize_json_value(payload)
        body = json.dumps(clean, allow_nan=False, default=str).encode("utf-8")
        packed = len(body) > 1024 and "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
        if packed:
            body = gzip.compress(body, compresslevel=5)
        self._responded = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if packed:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        for off in range(0, len(body), 65536):
            self.wfile.write(body[off : off + 65536])
            self.wfile.flush()

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status=status)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    httpd = ThreadingHTTPServer((host, port), LabHandler)
    print(f"lab UI http://{host}:{port}", flush=True)
    httpd.serve_forever()
