import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/research'))

ISSUED = '2026-12-01T14:56:03+00:00'
ENDS = '2027-03-01T14:56:03+00:00'


def issue(**over):
    base = {'issued_at': ISSUED, 'window_ends': ENDS, 'min_magnitude': 7.5,
            'max_depth_km': 70, 'alarm_count': 1, 'covered_sites': 2,
            'sites': [
                {'station': 'A', 'lat': 0.0, 'lon': 0.0, 'covered': True, 'masked_by': [],
                 'alarm': True, 'catalog_rank_rate': 0.5},
                {'station': 'B', 'lat': 0.0, 'lon': 5.0, 'covered': True, 'masked_by': [],
                 'alarm': False, 'catalog_rank_rate': 0.25},
                {'station': 'C', 'lat': 0.0, 'lon': 10.0, 'covered': False, 'masked_by': ['x'],
                 'alarm': None, 'catalog_rank_rate': 0.75}]}
    base.update(over)
    return base


def event(event_id, lat, lon, when='2027-01-01T00:00:00+00:00', mag=7.6, depth=10.0):
    return {'event_id': event_id, 'lat': lat, 'lon': lon, 'observed_at': when,
            'magnitude': mag, 'depth_km': depth}


def test_maturity_requires_the_window_to_have_ended():
    from gravity_shadow_score import maturity
    ok, why = maturity(issue(), pd.Timestamp('2026-12-02T00:00:00Z'))
    assert not ok and 'window' in why.lower()
    ok, why = maturity(issue(), pd.Timestamp('2027-03-01T14:56:03Z'))
    assert ok
    ok, why = maturity(issue(), pd.Timestamp('2027-03-02T00:00:00Z'))
    assert ok


def test_assignment_is_nearest_frozen_station_before_mask_and_never_reassigns():
    from gravity_shadow_score import assign_events
    sites = [{'station': 'A', 'lat': 0.0, 'lon': 0.0, 'covered': False, 'masked_by': ['m']},
             {'station': 'B', 'lat': 0.0, 'lon': 5.0, 'covered': True, 'masked_by': []}]
    out = assign_events([event('e1', 0.1, 0.1)], sites)
    assert out[0]['station'] == 'A'
    assert out[0]['coverage'] == 'masked'
    assert out[0]['distance_km'] < 30


def test_event_beyond_500_km_is_unassigned_not_reassigned():
    from gravity_shadow_score import assign_events
    sites = [{'station': 'A', 'lat': 0.0, 'lon': 0.0, 'covered': True, 'masked_by': []}]
    out = assign_events([event('e1', 20.0, 20.0)], sites)
    assert out[0]['station'] is None
    assert out[0]['coverage'] == 'no_station'


def test_scoring_counts_distinct_hits_after_issue_and_false_alerts():
    from gravity_shadow_score import score_hits
    ass = [{'event_id': 'e1', 'station': 'A', 'coverage': 'covered',
            'observed_at': pd.Timestamp('2027-01-01T00:00:00Z'), 'distance_km': 10.0},
           {'event_id': 'e1', 'station': 'A', 'coverage': 'covered',
            'observed_at': pd.Timestamp('2027-01-01T00:00:00Z'), 'distance_km': 10.0},
           {'event_id': 'e2', 'station': 'B', 'coverage': 'covered',
            'observed_at': pd.Timestamp('2027-01-01T00:00:00Z'), 'distance_km': 10.0},
           {'event_id': 'e3', 'station': 'A', 'coverage': 'covered',
            'observed_at': pd.Timestamp('2026-11-01T00:00:00Z'), 'distance_km': 10.0}]
    out = score_hits(issue(), ass)
    assert out['hits'] == 1                      # e1 only: e2 station B has no alarm
    assert out['hit_events'] == ['e1']
    assert out['false_alerts'] == []
    assert out['coverage_gaps'] == 0


def test_masked_assignment_counts_as_a_coverage_gap_not_a_miss():
    from gravity_shadow_score import score_hits
    ass = [{'event_id': 'e1', 'station': 'C', 'coverage': 'masked',
            'observed_at': pd.Timestamp('2027-01-01T00:00:00Z'), 'distance_km': 10.0}]
    out = score_hits(issue(), ass)
    assert out['hits'] == 0
    assert out['coverage_gaps'] == 1
    assert out['false_alerts'] == ['A']


def test_equal_budget_selection_is_deterministic_and_reports_boundary_ties():
    from gravity_shadow_score import equal_budget
    sites = [{'station': 'S1', 'covered': True, 'alarm': True, 'catalog_rank_rate': 0.9},
             {'station': 'S0', 'covered': True, 'alarm': True, 'catalog_rank_rate': 0.2},
             {'station': 't4', 'covered': True, 'alarm': True, 'catalog_rank_rate': 0.1},
             {'station': 't1', 'covered': True, 'alarm': True, 'catalog_rank_rate': 0.1},
             {'station': 't3', 'covered': True, 'alarm': True, 'catalog_rank_rate': 0.1},
             {'station': 't2', 'covered': True, 'alarm': True, 'catalog_rank_rate': 0.1}]
    out = equal_budget(sites, 4)
    assert out['selected'] == ['S1', 'S0', 't1', 't2']
    assert out['tie']['rate'] == pytest.approx(0.1)
    assert out['tie']['size'] == 4 and out['tie']['slots'] == 2
    assert out['tie']['ambiguous'] is True


def test_equal_budget_expected_boundary_hits_uses_the_tie_fraction():
    from gravity_shadow_score import expected_boundary_hits
    assert expected_boundary_hits(tie_hits=2, tie_size=4, slots=2) == pytest.approx(1.0)
    assert expected_boundary_hits(tie_hits=3, tie_size=3, slots=0) == 0.0


def test_provenance_requires_coverage_of_the_whole_window_and_matching_digest(tmp_path):
    from gravity_shadow_score import check_provenance
    path = tmp_path / 'catalog.json'
    path.write_text('[]')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    good = {'local': str(path), 'sha256': digest, 'coverage_start': '2026-12-01',
            'coverage_end': '2027-03-02', 'finished_at': '2027-03-04T00:00:00+00:00'}
    out = check_provenance(good, path, pd.Timestamp(ISSUED), pd.Timestamp(ENDS))
    assert out['sha256'] == digest
    bad = dict(good, coverage_end='2027-01-01')
    with pytest.raises(ValueError):
        check_provenance(bad, path, pd.Timestamp(ISSUED), pd.Timestamp(ENDS))
    with pytest.raises(ValueError):
        check_provenance(dict(good, sha256='0' * 64), path, pd.Timestamp(ISSUED), pd.Timestamp(ENDS))


def test_evaluate_refuses_the_real_issue_while_catalog_is_unmatured(tmp_path):
    from gravity_shadow_score import evaluate, NotMature
    cat = tmp_path / 'empty.json'
    cat.write_text('[]')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([{'local': str(cat),
                                     'sha256': hashlib.sha256(cat.read_bytes()).hexdigest(),
                                     'coverage_start': '2026-12-01', 'coverage_end': '2027-03-02',
                                     'finished_at': '2027-03-04T00:00:00+00:00'}]))
    with pytest.raises(NotMature):
        evaluate(issue(), cat, manifest, pd.Timestamp('2026-12-02T00:00:00Z'))


def test_evaluate_synthetic_matured_issue_reports_both_sides(tmp_path):
    from gravity_shadow_score import evaluate
    cat = tmp_path / 'catalog.json'
    cat.write_text(json.dumps([dict(event('e1', 0.1, 0.1), v2_main=True)]))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([{'local': str(cat),
                                     'sha256': hashlib.sha256(cat.read_bytes()).hexdigest(),
                                     'coverage_start': '2026-12-01', 'coverage_end': '2027-03-02',
                                     'finished_at': '2027-03-04T00:00:00+00:00'}]))
    out = evaluate(issue(), cat, manifest, pd.Timestamp('2027-03-05T00:00:00Z'))
    assert out['gravity']['alerts'] == 1
    assert out['gravity']['hits'] == 1
    assert out['baseline']['alerts'] == 1       # equal budget
    assert out['baseline']['hits'] == 1         # rank rate 0.5 is the highest covered rate
    assert out['distinct_events'] == 1
    assert out['budget_fraction'] == pytest.approx(0.5)


def test_select_events_requires_v2_mainshock_and_the_frozen_window_floor():
    from gravity_shadow_score import select_events
    frame = pd.DataFrame([
        dict(event_id='a', lat=0, lon=0, observed_at='2027-01-01T00:00:00Z',
             magnitude=7.6, depth_km=10, v2_main=True),
        dict(event_id='b', lat=0, lon=0, observed_at='2027-01-01T00:00:00Z',
             magnitude=7.6, depth_km=10, v2_main=False),
        dict(event_id='c', lat=0, lon=0, observed_at='2026-11-01T00:00:00Z',
             magnitude=7.6, depth_km=10, v2_main=True),
        dict(event_id='d', lat=0, lon=0, observed_at='2027-01-01T00:00:00Z',
             magnitude=7.4, depth_km=10, v2_main=True),
        dict(event_id='e', lat=0, lon=0, observed_at='2027-01-01T00:00:00Z',
             magnitude=7.6, depth_km=100, v2_main=True)])
    assert select_events(frame, issue()).event_id.tolist() == ['a']


def test_manifest_loader_accepts_json_lines(tmp_path):
    from gravity_shadow_score import load_manifest
    path = tmp_path / 'manifest.jsonl'
    path.write_text('{"local":"a"}\n{"local":"b"}\n')
    assert [row['local'] for row in load_manifest(path)] == ['a', 'b']


@pytest.mark.parametrize('field', ['v2_main', 'magnitude', 'depth_km'])
def test_select_events_rejects_missing_target_fields(field):
    from gravity_shadow_score import select_events
    row = dict(event('e1', 0.1, 0.1), v2_main=True)
    del row[field]
    with pytest.raises(ValueError, match=field):
        select_events(pd.DataFrame([row]), issue())


def test_catalog_comparison_counts_distinct_events_not_occupied_stations(tmp_path):
    from gravity_shadow_score import evaluate
    cat = tmp_path / 'catalog.json'
    cat.write_text(json.dumps([dict(event('e1', 0.1, 0.1), v2_main=True),
                               dict(event('e2', 0.2, 0.2), v2_main=True)]))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([{'local': str(cat),
                                     'sha256': hashlib.sha256(cat.read_bytes()).hexdigest(),
                                     'coverage_start': '2026-12-01',
                                     'coverage_end': '2027-03-02',
                                     'finished_at': '2027-03-04T00:00:00+00:00'}]))
    out = evaluate(issue(), cat, manifest, pd.Timestamp('2027-03-05T00:00:00Z'))
    assert out['gravity']['hit_events'] == out['baseline']['hit_events'] == ['e1', 'e2']
    assert out['baseline']['false_alerts'] == []
