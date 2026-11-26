"""Plain-language guardrails for the visible UI copy.

These tests pin the *honest, non-specialist* wording of the dashboard. They read
the static files directly (index.html and app.js) so they run without the server
or a scored ledger, and they fail when the copy drifts back toward stale dates,
overconfident frequency claims, or jargon.

Scope: src/eqpred/ui/static/{index.html,app.js}. This test does not touch
server.py, data.py, or any historical record.
"""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "src" / "eqpred" / "ui" / "static"


def _read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def html() -> str:
    return _read("index.html")


@pytest.fixture(scope="module")
def js() -> str:
    return _read("app.js")


# --- Stale dates and the "untouched exam" claim ---------------------------------

@pytest.mark.parametrize(
    "stale",
    [
        "21 September 2026",
        "21 October 2026",
        "Years from 2019 on are the exam",
        "Those 30-day windows close around",
    ],
)
def test_how_page_has_no_stale_exam_dates(html, stale):
    assert stale not in html


def test_how_page_calls_2019_onward_later_checks_not_exam(html):
    # 2019+ has been explored repeatedly while building the model, so it is not
    # a pristine holdout ("exam"). The page must say so instead of calling it one.
    assert "later-year checks" in html
    assert "not an untouched exam" in html


# --- Overconfident frequency readings -------------------------------------------

@pytest.mark.parametrize(
    "overconfident",
    [
        "we would expect",
        "we would expect about",
        "means about 20 times in 100 mornings",
    ],
)
def test_how_page_has_no_expected_frequency_claims(html, overconfident):
    assert overconfident not in html


def test_how_page_frames_numbers_as_model_estimates(html):
    assert "model’s estimate" in html
    assert "not a proven" in html or "not a measured" in html


# --- Prospective vs backfilled; first shock vs aftershock -----------------------

def test_how_page_distinguishes_prospective_from_backfilled(html):
    # written_at matters: only on-time cards count as forecasts.
    assert "written on time" in html
    assert "genuine forecasts" in html


def test_how_page_keeps_first_shock_vs_aftershock_distinction(html):
    assert "first large earthquake" in html
    assert "do not count aftershocks" in html


# --- The 3-day ceiling/floor explanation is self-consistent ---------------------

def test_how_page_explains_three_day_ceiling_and_floor(html):
    # The 2.5x ceiling and 0.5x floor must both be spelled out so the "2.5x"
    # number cannot be read as a prediction of the quake's size.
    assert "two and a half times" in html
    assert "half the usual rate" in html


# --- JS-generated copy does not re-introduce an "expect" framing -----------------

def test_app_js_has_no_expected_frequency_claims(js):
    assert "we would expect" not in js


# --- Display-label terminology -------------------------------------------------

def test_app_js_labels_climatology_as_usual_rate(js):
    # "Typical year" implies an annual rate; the number is the rate over the
    # same forecast window, so the label should say "usual rate".
    assert "Typical year" not in js
    assert "typical year" not in js
    assert "typical-year" not in js
    assert "Usual rate" in js


# --- Favicon --------------------------------------------------------------------

def test_favicon_is_inline_data_uri(html):
    # An inline data favicon stops the browser from requesting /favicon.ico
    # (which 404s) on every page load.
    assert 'rel="icon"' in html
    assert "data:image/svg+xml" in html
    assert "favicon.ico" not in html
