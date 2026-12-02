import logging

import numpy as np
from stcs_track.merger import Interval, Merger, Tracklet


def test_classification_cannot_reassign_locked_seeds(tmp_path):
    first = Tracklet([Interval(0, 0, 59)], assigned_id=0)
    second = Tracklet([Interval(1, 0, 59)], assigned_id=1)
    extra = Tracklet([Interval(2, 60, 90)])
    merger = Merger([first, second, extra], 2, None, tmp_path, logging.getLogger(__name__), [])
    merger.assigned_tracklets = [first, second]

    def predict_identity():
        first.pred_score = np.array([0.01, 0.99])
        second.pred_score = np.array([0.99, 0.01])
        extra.pred_score = np.array([0.02, 0.98])

    merger.predict_identity = predict_identity
    merger.merge_by_appearance(processing_dumped=True)
    assert first.get_ids() == {0}
    assert second.get_ids() == {1, 2}
    assert (first.assigned_id, second.assigned_id) == (0, 1)
