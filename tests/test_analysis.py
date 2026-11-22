import pytest

pytest.importorskip('matplotlib')
from scripts.plot_evaluation import GAP, align, summarize, wilson


@pytest.mark.parametrize('truth,predicted,expected', [
    ('AB', 'AB', [('A', 'A'), ('B', 'B')]),
    ('AB', 'AC', [('A', 'A'), ('B', 'C')]),
    ('AB', '', [('A', GAP), ('B', GAP)]),
    ('', 'AB', [(GAP, 'A'), (GAP, 'B')]),
    ('ABC', 'AC', [('A', 'A'), ('B', GAP), ('C', 'C')]),
])
def test_character_alignment(truth, predicted, expected):
    assert align(truth, predicted) == expected


def test_no_reads_are_included_in_character_error_rate():
    records = [
        {'expected': '34 AB 12', 'predictions': ['34 AB 12'], 'status': 200},
        {'expected': '06 CD 34', 'predictions': [], 'status': 200},
    ]
    summary, pairs = summarize(records)
    assert summary['accuracy'] == .5
    assert summary['cer'] == .5
    assert summary['operations']['deletion'] == 6
    assert len(pairs) == 12


def test_wilson_interval_for_measured_baseline():
    low, high = wilson(3, 100)
    assert low == pytest.approx(.010254524)
    assert high == pytest.approx(.084519364)
