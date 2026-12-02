"""Mask association adapted from STCS backend/app/algorithm/tracker.py."""

from dataclasses import dataclass, field
from math import isfinite

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Detection:
    """Binary instance mask in source pixels, with optional head-to-tail direction."""

    mask: np.ndarray
    score: float = 1.0
    orientation: np.ndarray | None = None
    point: np.ndarray | None = None
    box: tuple[int, int, int, int] = field(init=False)

    def __post_init__(self):
        if np.ndim(self.mask) != 2 or not isfinite(self.score):
            raise ValueError("Expected a 2D mask and a finite score")
        self.mask = (np.asarray(self.mask) != 0).astype(np.uint8)
        x, y, width, height = cv2.boundingRect(self.mask)
        if not width or not height:
            raise ValueError("Empty detection mask")
        self.box = (x, y, x + width, y + height)


@dataclass(frozen=True)
class Observation:
    frame: int
    tracklet: int
    box: tuple[int, int, int, int]
    score: float
    point: tuple[float, float]


@dataclass
class TrackletStats:
    tracklet: int
    intervals: list[tuple[int, int]]
    mask_area: float
    confidence: float

    @property
    def lifespan(self):
        return self.intervals[-1][1] - self.intervals[0][0] + 1


@dataclass
class _Tracklet:
    stats: TrackletStats
    mask: np.ndarray
    box: tuple[int, int, int, int]
    count: int = 1

    def update(self, detection, frame):
        start, end = self.stats.intervals[-1]
        if frame == end + 1:
            self.stats.intervals[-1] = (start, frame)
        else:
            self.stats.intervals.append((frame, frame))
        self.mask, self.box = detection.mask, detection.box
        self.count += 1
        self.stats.mask_area += (cv2.countNonZero(self.mask) - self.stats.mask_area) / self.count
        self.stats.confidence += (detection.score - self.stats.confidence) / self.count


def geometry(detection):
    if detection.orientation is not None and detection.point is not None:
        return np.asarray(detection.orientation), np.asarray(detection.point)
    ys, xs = np.nonzero(detection.mask)
    xy = np.column_stack((xs, ys)).astype(np.float32)
    center = xy.mean(axis=0)
    _, axes = cv2.PCACompute(xy, mean=center[None], maxComponents=1)
    axis = axes[0] if len(xy) > 1 else np.array([0, 1], dtype=np.float32)
    if axis[0] < 0:
        axis = -axis
    orientation = detection.orientation
    if orientation is None:
        orientation = np.stack((center + axis, center - axis))
    return np.asarray(orientation), center if detection.point is None else np.asarray(detection.point)


def _overlap(detection, tracklet):
    ax1, ay1, ax2, ay2 = detection.box
    bx1, by1, bx2, by2 = tracklet.box
    if min(ax2, bx2) <= max(ax1, bx1) or min(ay2, by2) <= max(ay1, by1):
        return 0.0
    roi = np.s_[min(ay1, by1) : max(ay2, by2), min(ax1, bx1) : max(ax2, bx2)]
    a, b = detection.mask[roi], tracklet.mask[roi]
    area = max(cv2.countNonZero(a), cv2.countNonZero(b))
    return cv2.countNonZero(cv2.bitwise_and(a, b)) / area if area else 0.0


def padded_box(box, shape):
    """Expand the last observed box by the upstream 10% crop/warp margin."""
    x1, y1, x2, y2 = box
    h, w = shape
    dx, dy = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
    return max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)


def _warp(tracklet, flow, kernel):
    x1, y1, x2, y2 = padded_box(tracklet.box, tracklet.mask.shape)
    y, x = np.nonzero(tracklet.mask[y1:y2, x1:x2])
    y, x = y + y1, x + x1
    h, w = tracklet.mask.shape
    dx, dy = np.rint(flow[y, x]).astype(np.intp).T
    warped = np.zeros_like(tracklet.mask)
    warped[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)] = 1
    tracklet.mask = cv2.morphologyEx(warped, cv2.MORPH_CLOSE, kernel)


class MaskTracker:
    """Run Stage 1 in chronological order, including frames without detections."""

    def __init__(self, max_age=30, threshold=0.7, *, farneback=True):
        if max_age < 0 or not 0 <= threshold <= 1:
            raise ValueError("Invalid track age or overlap threshold")
        self.max_age, self.threshold, self.farneback = max_age, threshold, farneback
        self.frame = -1
        self._tracks = []
        self._stats = []
        self._previous_gray = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._shape = None

    def stats(self):
        return self._stats.copy()

    def update(self, detections, image=None):
        """Return observations in detection order. Image is BGR for Farnebäck."""
        if self.farneback and image is None:
            raise ValueError("Farnebäck tracking requires each video frame")
        shape = image.shape[:2] if image is not None else self._shape
        if shape is None and len(detections):
            shape = detections[0].mask.shape
        if (self._shape is not None and shape != self._shape) or any(
            det.mask.shape != shape for det in detections
        ):
            raise ValueError("Inconsistent video or mask dimensions")
        self._shape = shape
        self.frame += 1
        if self.farneback:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if self._previous_gray is not None and self._tracks:
                flow = cv2.calcOpticalFlowFarneback(self._previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                for tracklet in self._tracks:
                    _warp(tracklet, flow, self._kernel)
            self._previous_gray = gray

        ids = {}
        unmatched = list(range(len(detections)))
        if len(detections) and self._tracks:
            overlaps = np.array([[_overlap(det, track) for track in self._tracks] for det in detections])
            rows, cols = linear_sum_assignment(-overlaps)
            unmatched = sorted(set(unmatched).difference(rows))
            for row, col in zip(rows, cols, strict=True):
                if overlaps[row, col] > self.threshold:
                    track = self._tracks[col]
                    track.update(detections[row], self.frame)
                    ids[row] = track.stats.tracklet
                else:
                    unmatched.append(row)
        for row in unmatched:
            det = detections[row]
            tracklet = len(self._stats)
            stats = TrackletStats(
                tracklet, [(self.frame, self.frame)], float(cv2.countNonZero(det.mask)), det.score
            )
            self._stats.append(stats)
            self._tracks.append(_Tracklet(stats, det.mask, det.box))
            ids[row] = tracklet

        self._tracks = [
            track for track in self._tracks if self.frame <= track.stats.intervals[-1][1] + self.max_age
        ]
        return [
            Observation(self.frame, ids[i], det.box, det.score, tuple(map(float, geometry(det)[1])))
            for i, det in enumerate(detections)
        ]


def assign_slots(observations, assignments):
    """Reproduce the benchmark's last-observation-wins export policy."""
    slots = {}
    collisions = unassigned = 0
    for observation in observations:
        identity = assignments.get(observation.tracklet)
        if identity is None:
            unassigned += 1
        else:
            key = (observation.frame, identity)
            collisions += key in slots
            slots[key] = observation
    return list(slots.values()), collisions, unassigned
