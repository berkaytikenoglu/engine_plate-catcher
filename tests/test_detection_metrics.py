import pytest

from scripts.evaluate_detector import match


def test_perfect_single_class_detection():
    result = match([{'file': 'a', 'ground_truth': [[0, 0, 10, 10]],
                     'predictions': [{'bbox': [0, 0, 10, 10], 'detection_confidence': .9}]}], .5)
    assert result['true_positives'] == 1
    assert result['precision'] == result['recall'] == result['ap101'] == 1


def test_duplicate_prediction_does_not_match_same_truth_twice():
    result = match([{'file': 'a', 'ground_truth': [[0, 0, 10, 10]],
                     'predictions': [{'bbox': [0, 0, 10, 10], 'detection_confidence': .9},
                                     {'bbox': [0, 0, 10, 10], 'detection_confidence': .8}]}], .5)
    assert result['true_positives'] == 1
    assert result['false_positives'] == 1
    assert result['false_negatives'] == 0
    assert result['precision'] == .5


def test_missing_truth_limits_recall_and_ap():
    result = match([{'file': 'a', 'ground_truth': [[0, 0, 10, 10], [20, 20, 30, 30]],
                     'predictions': [{'bbox': [0, 0, 10, 10], 'detection_confidence': .9}]}], .5)
    assert result['false_negatives'] == 1
    assert result['recall'] == .5
    assert result['ap101'] == pytest.approx(51/101)
