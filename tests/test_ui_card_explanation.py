from copy import deepcopy

from eqpred.ui.data import _attach_mainshock


def test_working_card_explains_estimate_without_reusing_stale_model_text():
    card = {"region": "global", "value": 0.82, "magnitude_min": 7.0}
    pack = {"week": [{
        "region": "global", "p": 0.82, "fresh_raw_p": 0.82,
        "magnitude_min": 7.0, "horizon_days": 30,
        "climatology_p": 0.67, "held_to_climatology": True,
        "sentence": "One shared encoder read every live family. It did not leave the rolling five-year rate.",
    }]}
    before = deepcopy(pack)
    result = _attach_mainshock(card, pack)
    text = result["fresh_sentence"]
    assert "experimental estimate" in text
    assert "next 30 days" in text
    assert "82 in 100" in text and "67 in 100" in text
    assert "shared encoder" not in text
    assert "did not leave" not in text
    assert "not a validated warning" in text
    assert pack == before
    assert result["fresh_p"] == 0.82


def test_latest_live_row_also_replaces_the_stale_narrative():
    from eqpred.ui.data import _apply_live_row
    row = {"region": "global", "p": 0.82, "climatology_p": 0.67,
           "magnitude_min": 7.0, "horizon_days": 30,
           "sentence": "One shared encoder. It did not leave the rolling five-year rate."}
    result = _apply_live_row(None, row)
    assert "experimental estimate" in result["fresh_sentence"]
    assert "shared encoder" not in result["fresh_sentence"]
    assert result["p"] == 0.82
    assert result["track"] == "working_30d"


def test_attach_last_week_preserves_last_week_state():
    from eqpred.ui.data import _attach_last_week

    card = {"region": "global", "week_state": "beat"}
    pack = {
        "last_week": {
            "week": [
                {
                    "region": "global",
                    "p": 0.2,
                    "held_to_climatology": True,
                    "week_state": "rate",
                }
            ]
        }
    }
    out = _attach_last_week(card, pack)
    assert out["last_week_state"] == "rate"
