import numpy as np
from stcs_track import pipeline
from stcs_track.tracking import Detection


def test_neither_training_crops_nor_track_statistics_include_suffix(monkeypatch):
    image = np.full((40, 40, 3), 100, np.uint8)
    first = np.zeros((40, 40), np.uint8)
    first[2:9, 2:9] = 1
    second = np.roll(first, 13, axis=1)
    new = np.roll(first, 25, axis=0)

    class FrozenModel:
        def predict_images(self, images):
            assert len(images) == 1
            return np.array([[0.1, 0.9]])

    def fit(tracker, shapes, crops, *args, **kwargs):
        assert tracker.frame == 1
        assert [stat.intervals for stat in tracker.stats()] == [[(0, 1)], [(0, 1)]]
        assert len(shapes) == len(list(crops.glob("*/*.jpg"))) == 4
        assert kwargs["force"] is True
        return {0: 1, 1: 2}, FrozenModel()

    monkeypatch.setattr(pipeline, "_fit", fit)

    frames = [
        (image, [Detection(first), Detection(second)]),
        (image, [Detection(first), Detection(second)]),
        (image, [Detection(first), Detection(new)]),
    ]
    result = pipeline.track_frames(frames, 2, farneback=False, training_frames=2)
    assert result.training_frames == 2
    assert result.assignments == {0: 1, 1: 2, 2: 2}
    assert len(result.rows) == 6
