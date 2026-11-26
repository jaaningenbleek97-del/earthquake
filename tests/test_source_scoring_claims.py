from eqpred.ui.sources import _scoring_explainer


def test_sources_explainer_does_not_claim_calibration_is_proven():
    text = str(_scoring_explainer())
    assert 'not evidence of reliable calibration' in text
    assert 'Known exceptions in earlier research scripts' in text
    assert 'This probability is calibrated' not in text
