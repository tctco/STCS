import numpy as np
from stcs_track.tracking import Detection, MaskTracker, assign_slots


def detection(x, score=0.9):
    mask = np.zeros((24, 24), np.uint8)
    mask[3:12, x : x + 5] = 1
    return Detection(mask, score)


def test_track_ids_are_local_and_empty_frames_expire_tracks():
    for _ in range(2):
        tracker = MaskTracker(max_age=2, farneback=False)
        assert [obs.tracklet for obs in tracker.update([detection(3)])] == [0]
        assert tracker.update([]) == []
        assert [obs.tracklet for obs in tracker.update([detection(3)])] == [0]
        assert tracker.update([]) == []
        assert tracker.update([]) == []
        assert tracker.update([]) == []
        assert [obs.tracklet for obs in tracker.update([detection(3)])] == [1]
        assert tracker.stats()[0].intervals == [(0, 0), (2, 2)]


def test_legacy_slots_preserve_detection_order_and_count_collisions():
    tracker = MaskTracker(farneback=False)
    observations = tracker.update([detection(3, 0.99), detection(14, 0.8)])
    rows, collisions, unassigned = assign_slots(observations, {0: 1, 1: 1})
    assert (collisions, unassigned, rows[0].tracklet) == (1, 0, 1)
