"""Read the STCS benchmark's frame-aligned COCO-RLE mask cache."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .assets import sha256
from .tracking import Detection

CORE = np.r_[0:14, 20:27]


def decode_rle(encoded, shape):
    """Decode the COCO compressed RLE string in column-major order."""
    runs = []
    value = bits = total = 0
    limit = shape[0] * shape[1]
    for char in encoded:
        code = ord(char) - 48
        if not 0 <= code <= 63 or bits > limit.bit_length() + 5:
            raise ValueError("Malformed mask RLE")
        value |= (code & 31) << bits
        bits += 5
        if code & 32:
            continue
        if code & 16:
            value -= 1 << bits
        if len(runs) > 2:
            value += runs[-2]
        total += value
        if value < 0 or total > limit:
            raise ValueError("Mask RLE exceeds its dimensions")
        runs.append(value)
        value = bits = 0
    if bits or total != limit:
        raise ValueError("Incomplete mask RLE")
    return np.repeat(np.arange(len(runs), dtype=np.uint8) % 2, runs).reshape(shape, order="F")


def _read_frame(stream, index):
    line = stream.readline()
    if not line:
        raise ValueError(f"Cache ends before video frame {index}")
    row = json.loads(line)
    if row["frame"] != index:
        raise ValueError(f"Expected cache frame {index}, found {row['frame']}")
    return row


def _pose_geometry(detections, proposals, shape, scale, padding):
    candidates = []
    height, width = shape
    for item in proposals:
        pose = np.asarray(item["keypoints"], dtype=np.float64)
        pose[:, :2] = (pose[:, :2] - padding) * scale
        box = (np.asarray(item["box"]).reshape(2, 2) - padding) * scale
        visible = pose[CORE, :2][pose[CORE, 2] >= 0.5]
        points = np.rint(visible[np.isfinite(visible).all(axis=1)]).astype(np.int32)
        points = points.clip(0, [width - 1, height - 1])
        hull = cv2.convexHull(points) if len(points) >= 3 else None
        mask = np.zeros(shape, np.uint8)
        if hull is None or cv2.contourArea(hull) < 1:
            lo, hi = np.rint(box).astype(int).clip(0, [width - 1, height - 1])
            cv2.rectangle(mask, tuple(lo), tuple(hi), 1, thickness=-1)
        else:
            cv2.fillConvexPoly(mask, hull, 1)
        orientation = pose[[0, 13], :2]
        point = pose[9, :2] if pose[9, 2] >= 0.5 else box.mean(0)
        candidates.append((mask, orientation, point))
    overlaps = np.zeros((len(candidates), len(detections)))
    for i, (mask, _, _) in enumerate(candidates):
        for j, detection in enumerate(detections):
            overlaps[i, j] = cv2.countNonZero(cv2.bitwise_and(mask, detection.mask)) / cv2.countNonZero(
                cv2.bitwise_or(mask, detection.mask)
            )
    eligible = overlaps >= 0.2
    rows, cols = linear_sum_assignment(np.where(eligible, overlaps + 2, 0), maximize=True)
    for i, j in zip(rows, cols, strict=True):
        if eligible[i, j]:
            detections[j].orientation = candidates[i][1]
            detections[j].point = candidates[i][2]


class MaskCache:
    def __init__(self, directory, video, poses=None, *, native_poses=False):
        directory = Path(directory)
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        self.path = directory / "masks.jsonl"
        self.shape = tuple(receipt["mask_shape"])
        self.frames = int(receipt["frames"])
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError("Invalid mask cache dimensions")
        for key, path in (("mask_sha256", self.path), ("video_sha256", video)):
            if key in receipt and sha256(path) != receipt[key]:
                raise ValueError(f"Cache receipt checksum mismatch: {path}")
        self.poses = poses
        self.scale, self.padding = np.ones(2), np.zeros(2)
        if poses is not None and not native_poses:
            dims = receipt["spec"]["dimensions"]
            self.scale = np.asarray(dims["source"]) / dims["resized"]
            self.padding = np.asarray(dims["pad"])

    def read(self, images):
        with self.path.open(encoding="utf-8") as masks:
            if self.poses is None:
                yield from self._read(images, masks)
            else:
                with Path(self.poses).open(encoding="utf-8") as poses:
                    yield from self._read(images, masks, poses)

    def _read(self, images, masks, poses=None):
        for index, image in enumerate(images):
            shape = image.shape[:2]
            row = _read_frame(masks, index)
            detections = [
                Detection(
                    cv2.resize(
                        decode_rle(item["rle"], self.shape), shape[::-1], interpolation=cv2.INTER_NEAREST
                    ),
                    item["score"],
                )
                for item in row["masks"]
            ]
            if poses is not None:
                _pose_geometry(
                    detections, _read_frame(poses, index)["predictions"], shape, self.scale, self.padding
                )
            yield image, detections
