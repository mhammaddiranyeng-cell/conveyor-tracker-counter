import numpy as np

from conveyor_tracker.geometry import Detection, greedy_match, iou_matrix


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    m = iou_matrix(a, b)
    assert m.shape == (1, 2)
    assert m[0, 0] == 1.0
    assert m[0, 1] == 0.0


def test_iou_half_overlap():
    m = iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[5, 0, 15, 10]]))
    assert abs(m[0, 0] - 50 / 150) < 1e-9


def test_iou_empty_inputs():
    assert iou_matrix(np.zeros((0, 4)), np.array([[0, 0, 1, 1]])).shape == (0, 1)


def test_greedy_match_prefers_cheapest_and_respects_gate():
    cost = np.array([[0.1, 0.5], [0.2, 0.9]])
    assert greedy_match(cost, max_cost=0.6) == [(0, 0)]
    assert sorted(greedy_match(cost, max_cost=1.0)) == [(0, 0), (1, 1)]


def test_detection_center():
    assert Detection(0, 0, 10, 20, "PET").center == (5.0, 10.0)
