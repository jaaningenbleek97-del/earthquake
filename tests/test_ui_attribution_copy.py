from pathlib import Path


def test_technical_input_list_is_not_presented_as_a_local_explanation():
    text = Path('src/eqpred/ui/static/app.js').read_text(encoding='utf-8')
    assert '<summary>Technical model details</summary>' in text
    assert 'These labels are model diagnostics, not measured causes or contributions to this particular estimate.' in text
    card_renderer = text.split('function callCardHtml(', 1)[1].split('function researchCardsHtml(', 1)[0]
    assert '<p class="why">Uses ${why}.</p>' not in card_renderer
