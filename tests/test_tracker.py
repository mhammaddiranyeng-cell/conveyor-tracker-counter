from conveyor_tracker import ConveyorTracker, Detection


def moving(x, cls="PET", y=100, size=40, ref=None):
    return Detection(x, y, x + size, y + size, cls, 0.9, ref=ref)


def test_single_object_keeps_one_id_and_learns_speed():
    tr = ConveyorTracker()
    for f in range(10):
        tr.update([moving(10 + 15 * f)])
    assert len(tr.all_tracks()) == 1
    t = tr.tracks[0]
    assert t.hits == 10
    assert abs(t.velocity[0] - 15) < 1e-6


def test_survives_missed_detections_by_coasting():
    tr = ConveyorTracker(max_misses=3)
    for f in range(12):
        dets = [] if f in (4, 5, 6) else [moving(10 + 20 * f)]
        tr.update(dets)
    assert len(tr.all_tracks()) == 1
    assert tr.tracks[0].hits == 9


def test_track_deleted_after_too_many_misses():
    tr = ConveyorTracker(max_misses=2)
    tr.update([moving(0)])
    for _ in range(3):
        tr.update([])
    assert tr.tracks == []
    assert len(tr.finished) == 1


def test_two_objects_keep_separate_ids():
    tr = ConveyorTracker()
    for f in range(8):
        tr.update([moving(10 + 12 * f, ref=1), moving(200 + 12 * f, ref=2)])
    tracks = tr.all_tracks()
    assert len(tracks) == 2
    assert {t.ref for t in tracks} == {1, 2}


def test_fast_object_matched_by_distance_stage():
    # 45 px/frame with 40 px boxes: predicted box overlaps only once speed is known,
    # the first association must come from the centre-distance stage.
    tr = ConveyorTracker(max_distance=60)
    for f in range(5):
        tr.update([moving(45 * f)])
    assert len(tr.all_tracks()) == 1


def test_class_vote_overrides_single_mislabel():
    tr = ConveyorTracker()
    labels = ["PET", "PET", "glass", "PET", "PET"]
    for f, cls in enumerate(labels):
        tr.update([moving(10 + 10 * f, cls=cls)])
    assert tr.tracks[0].cls == "PET"


def test_min_hits_hides_unconfirmed_tracks():
    tr = ConveyorTracker(min_hits=3)
    assert tr.update([moving(0)]) == []
    assert tr.update([moving(10)]) == []
    assert len(tr.update([moving(20)])) == 1


def test_edge_clipped_boxes_ignored_for_speed():
    # Object entering from the left edge: its clipped box centre moves 2x faster.
    tr = ConveyorTracker(frame_width=640)
    for f in range(8):
        x2 = 10 + 10 * f
        x1 = max(0, x2 - 60)
        tr.update([Detection(x1, 100, x2, 160, "PET")])
    assert abs(tr.tracks[0].velocity[0] - 10) < 1e-6
