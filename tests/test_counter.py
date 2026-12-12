import pytest

from conveyor_tracker import ConveyorTracker, Detection, LineCounter


def run(xs_per_frame, line_x=100, direction=1):
    tr = ConveyorTracker()
    lc = LineCounter(line_x, direction=direction)
    for xs in xs_per_frame:
        tr.update([Detection(x - 10, 0, x + 10, 20, "PET") for x in xs])
        lc.update(tr.tracks)
    return lc


def test_counts_crossing_once():
    lc = run([[x] for x in range(40, 200, 10)])
    assert len(lc.events) == 1
    assert lc.totals["PET"] == 1
    assert lc.events[0].overshoot_px == 0


def test_object_that_never_crosses_is_not_counted():
    assert run([[x] for x in range(0, 90, 10)]).events == []


def test_reverse_direction_not_counted_by_default():
    assert run([[x] for x in range(200, 0, -10)]).events == []
    assert len(run([[x] for x in range(200, 0, -10)], direction=-1).events) == 1


def test_crossing_during_missed_frame_still_counted():
    frames = [[60], [75], [], [], [120], [135]]
    lc = run(frames)
    assert len(lc.events) == 1
    assert lc.events[0].overshoot_px == 20


def test_invalid_direction():
    with pytest.raises(ValueError):
        LineCounter(10, direction=0)
