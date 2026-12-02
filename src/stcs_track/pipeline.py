"""Run STCS from a video, a previously sealed mask cache, or frame detections."""

import logging
from dataclasses import dataclass
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from .appearance import AppearanceClassifier
from .assets import DETECTOR, OSNET, model_path
from .crops import appearance_crop
from .detector import RTMDet
from .merger import Interval, Merger, Tracklet
from .replay import MaskCache
from .tracking import MaskTracker, Observation, assign_slots

LOG = logging.getLogger(__name__)


@dataclass
class TrackingResult:
    """Zero-based frame and tracklet indices, and one-based exported IDs."""

    frames: int
    observations: list[Observation]
    assignments: dict[int, int]
    rows: list[Observation]
    collisions: int
    unassigned: int
    stage_seconds: tuple[float, float]
    suffix_seconds: float
    training_frames: int | None
    osnet: dict | None


def _observe(tracker, image, detections, observations):
    current = tracker.update(detections, image)
    observations.extend(current)
    if (tracker.frame + 1) % 250 == 0:
        LOG.info("Stage 1 tracked %d frames and %d detections", tracker.frame + 1, len(observations))
    return current


def _collect_prefix(frames, tracker, observations, crops):
    shapes = []
    for image, detections in frames:
        current = _observe(tracker, image, detections, observations)
        if crops is None:
            continue
        for detection, observation in zip(detections, current, strict=True):
            crop = appearance_crop(image, detection)
            shapes.append(crop.shape[:2])
            folder = crops / str(observation.tracklet)
            folder.mkdir(exist_ok=True)
            path = folder / f"{observation.frame:08d}.jpg"
            ok, encoded = cv2.imencode(".jpg", crop)
            if not ok:
                raise OSError(f"Could not encode appearance crop {path}")
            path.write_bytes(encoded.tobytes())
    return shapes


def _fit(tracker, shapes, crops, animals, model_dir, batch_size, device, seed, *, force):
    stats = tracker.stats()
    if not stats:
        if force:
            raise ValueError("No detections available to train OSNet")
        return {}, None
    weights = model_path(OSNET, model_dir)
    model = AppearanceClassifier(weights, animals, shapes, batch_size, device, seed)
    tracks = [
        Tracklet([Interval(item.tracklet, first, last) for first, last in item.intervals]) for item in stats
    ]
    merger = Merger(
        tracks, animals, model, crops, LOG, stats, confidence_threshold=0.9, batch_size=batch_size, seed=seed
    )
    merger.merge(force_training=force)
    assignments = {
        raw: identity
        for identity, track in enumerate(merger.assigned_tracklets, 1)
        for raw in track.get_ids()
    }
    return assignments, model


def _infer_suffix(frames, tracker, observations, model, assignments, batch_size):
    first_new_id = len(tracker.stats())
    scores = {}
    crops, ids = [], []

    def flush():
        if not crops:
            return
        for raw_id, posterior in zip(ids, model.predict_images(crops), strict=True):
            if raw_id in scores:
                scores[raw_id] += posterior
            else:
                scores[raw_id] = posterior.copy()
        crops.clear()
        ids.clear()

    for image, detections in frames:
        current = _observe(tracker, image, detections, observations)
        for detection, observation in zip(detections, current, strict=True):
            if observation.tracklet >= first_new_id:
                crops.append(appearance_crop(image, detection))
                ids.append(observation.tracklet)
                if len(crops) == batch_size:
                    flush()
    flush()
    assignments.update({raw_id: int(score.argmax()) + 1 for raw_id, score in scores.items()})
    LOG.info("Frozen OSNet inferred %d new tracklets", len(scores))


def track_frames(
    frames,
    animals,
    *,
    model_dir=None,
    batch_size=256,
    device="cpu",
    farneback=True,
    stage1_only=False,
    seed=0,
    scratch=None,
    training_frames=None,
    keep_osnet=False,
):
    """Track frame/detection pairs, with optional prefix-only OSNet training."""
    if animals < 1 or batch_size < 1:
        raise ValueError("Animal count and classifier batch size must be positive")
    if training_frames is not None and training_frames < 1:
        raise ValueError("Training frame count must be positive")
    if (training_frames is not None or keep_osnet) and (stage1_only or animals == 1):
        raise ValueError("OSNet training options require Stage 2 with at least two animals")
    tracker = MaskTracker(farneback=farneback)
    observations = []
    frames = iter(frames)
    started = perf_counter()
    with TemporaryDirectory(dir=scratch, prefix="stcs-track-") as directory:
        crops = Path(directory)
        shapes = _collect_prefix(
            islice(frames, training_frames),
            tracker,
            observations,
            crops if not stage1_only and animals > 1 else None,
        )
        prefix_count = tracker.frame + 1
        if not prefix_count:
            raise ValueError("Video contains no readable frames")
        LOG.info(
            "Stage 1 tracked %d frames, %d detections, %d tracklets",
            prefix_count,
            len(observations),
            len(tracker.stats()),
        )
        stage1 = perf_counter() - started
        started = perf_counter()
        model = None
        if stage1_only:
            assignments = {item.tracklet: item.tracklet + 1 for item in tracker.stats()}
        elif animals == 1:
            assignments = {item.tracklet: 1 for item in tracker.stats()}
        else:
            if training_frames is not None:
                LOG.info("Fitting OSNet using the first %d frames", prefix_count)
            assignments, model = _fit(
                tracker,
                shapes,
                crops,
                animals,
                model_dir,
                batch_size,
                device,
                seed,
                force=training_frames is not None or keep_osnet,
            )
        stage2 = perf_counter() - started
        suffix_seconds = 0.0
        if training_frames is not None:
            LOG.info("Continuing with frozen OSNet after frame %d", prefix_count)
            started = perf_counter()
            _infer_suffix(frames, tracker, observations, model, assignments, batch_size)
            suffix_seconds = perf_counter() - started
        rows, collisions, unassigned = assign_slots(observations, assignments)
        return TrackingResult(
            tracker.frame + 1,
            observations,
            assignments,
            rows,
            collisions,
            unassigned,
            (stage1, stage2),
            suffix_seconds,
            prefix_count if training_frames is not None else None,
            model.checkpoint() if keep_osnet else None,
        )


def _video_frames(video, limit=None, expected=None):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        count = 0
        while limit is None or count < limit:
            ok, image = capture.read()
            if not ok:
                break
            count += 1
            yield image
        if expected is not None and count != expected:
            raise ValueError(f"Decoded {count} frames, expected {expected} from the mask cache")
    finally:
        capture.release()


def _detect_frames(images, detector):
    while batch := list(islice(images, 8)):
        yield from zip(batch, detector.predict(batch), strict=True)


def _training_frames(video, minutes):
    if not isfinite(minutes) or minutes <= 0:
        raise ValueError("Training minutes must be finite and positive")
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("A positive video frame rate is required for prefix training")
        frames = minutes * 60 * fps
        if not isfinite(frames):
            raise ValueError("Training window is too large")
        return ceil(frames)
    finally:
        capture.release()


def track_video(
    video,
    animals,
    *,
    mask_cache=None,
    poses=None,
    native_poses=False,
    model_dir=None,
    limit=None,
    train_minutes=None,
    **options,
):
    """Track a video with the release RTMDet or replay cached instance masks."""
    if limit is not None and limit < 1:
        raise ValueError("Frame limit must be positive")
    if poses is not None and mask_cache is None:
        raise ValueError("Pose replay requires a mask cache")
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(video)
    prefix = _training_frames(video, train_minutes) if train_minutes is not None else None
    if mask_cache is not None:
        cache = MaskCache(mask_cache, video, poses, native_poses=native_poses)
        count = min(limit, cache.frames) if limit is not None else cache.frames
        frames = cache.read(_video_frames(video, count, count))
    else:
        detector = RTMDet(model_path(DETECTOR, model_dir), animals, options.get("device", "cpu"))
        frames = _detect_frames(_video_frames(video, limit), detector)
    try:
        return track_frames(frames, animals, model_dir=model_dir, training_frames=prefix, **options)
    finally:
        frames.close()
