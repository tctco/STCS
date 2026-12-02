"""Inference for the published STCS RTMDet-Ins tiny model."""

from math import ceil

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .tracking import Detection


def soft_nms(boxes, scores):
    """Linear Soft-NMS in MMCV selection order, including its swap-and-prune behavior."""
    order = np.arange(len(scores))
    scores = scores.copy()
    max_size = len(order)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    position = 0
    while position < max_size:
        best = position + scores[position:max_size].argmax()
        scores[position], scores[best] = scores[best], scores[position]
        order[position], order[best] = order[best], order[position]
        current = order[position]
        index = position + 1
        while index < max_size:
            other = order[index]
            extent = np.minimum(boxes[current, 2:], boxes[other, 2:]) - np.maximum(
                boxes[current, :2], boxes[other, :2]
            )
            intersection = np.maximum(extent, 0).prod()
            union = areas[current] + areas[other] - intersection
            overlap = intersection / union if union > 0 else 0
            if overlap >= 0.5:
                scores[index] *= 1 - overlap
            if scores[index] < 0.001:
                max_size -= 1
                order[index], scores[index] = order[max_size], scores[max_size]
            else:
                index += 1
        position += 1
    return order[:max_size], scores[:max_size]


def _grid(height, width, stride, reference):
    rows = torch.arange(height, device=reference.device, dtype=reference.dtype) * stride
    cols = torch.arange(width, device=reference.device, dtype=reference.dtype) * stride
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((x.flatten(), y.flatten()), dim=-1)


def _mask_logits(prototypes, kernels, points, strides):
    n = len(points)
    h, w = prototypes.shape[-2:]
    grid = _grid(h, w, 8, prototypes)
    relative = ((points[:, None] - grid) / (8 * strides[:, None, None])).transpose(1, 2)
    data = torch.cat((relative.reshape(n, 2, h, w), prototypes.expand(n, -1, -1, -1)), dim=1)
    x = data.reshape(1, 10 * n, h, w)
    w1, w2, w3, b1, b2, b3 = kernels.split((80, 64, 8, 8, 8, 1), dim=1)
    x = F.relu(F.conv2d(x, w1.reshape(n * 8, 10, 1, 1), b1.flatten(), groups=n))
    x = F.relu(F.conv2d(x, w2.reshape(n * 8, 8, 1, 1), b2.flatten(), groups=n))
    return F.conv2d(x, w3.reshape(n, 8, 1, 1), b3.flatten(), groups=n)


class RTMDet:
    """Detect mice from BGR frames using the release TorchScript export."""

    def __init__(self, weights, animals, device="cpu"):
        if animals < 1:
            raise ValueError("Expected at least one animal")
        self.device = torch.device(device)
        self.model = torch.jit.load(str(weights), map_location=self.device).eval()
        self.animals = animals
        self.mean = torch.tensor([103.53, 116.28, 123.675], device=self.device)[:, None, None]
        self.std = torch.tensor([57.375, 57.12, 58.395], device=self.device)[:, None, None]

    @torch.inference_mode()
    def predict(self, images):
        if not len(images):
            return []
        h, w = images[0].shape[:2]
        if min(h, w) > 640:
            scale = 640 / max(h, w)
            small = (int(w * scale), int(h * scale))
        else:
            small = (w, h)
        ratio = 640 / max(small)
        resized_w, resized_h = (max(1, int(side * ratio + 0.5)) for side in small)
        tensors = []
        for image in images:
            if image.shape[:2] != (h, w):
                raise ValueError("Expected frames with the same dimensions")
            resized = cv2.resize(cv2.resize(image, small), (resized_w, resized_h))
            padded = cv2.copyMakeBorder(
                resized, 0, 640 - resized_h, 0, 640 - resized_w, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
            tensors.append(padded.transpose(2, 0, 1))
        inputs = torch.tensor(np.stack(tensors), dtype=torch.float32, device=self.device)
        scores, boxes, kernels, prototypes = self.model((inputs - self.mean) / self.std)
        return [
            self._decode(i, scores, boxes, kernels, prototypes, small, (resized_w, resized_h), (w, h))
            for i in range(len(images))
        ]

    def _decode(self, i, score_maps, box_maps, kernel_maps, prototypes, small, resized, original):
        scores, boxes, kernels, points, strides = [], [], [], [], []
        for score_map, box_map, kernel_map, stride in zip(
            score_maps, box_maps, kernel_maps, (8, 16, 32), strict=True
        ):
            score = score_map[i].flatten().sigmoid()
            indices = torch.where(score > 0.5)[0]
            indices = indices[score[indices].argsort(descending=True)[:1000]]
            point = _grid(*score_map.shape[-2:], stride, score)[indices]
            distances = box_map[i].flatten(1).T[indices]
            box = torch.cat((point - distances[:, :2], point + distances[:, 2:]), dim=1)
            box[:, 0::2].clamp_(0, resized[0])
            box[:, 1::2].clamp_(0, resized[1])
            boxes.append(box)
            scores.append(score[indices])
            kernels.append(kernel_map[i].flatten(1).T[indices])
            points.append(point)
            strides.append(torch.full_like(score[indices], stride))

        scale_x, scale_y = (small[j] / resized[j] for j in range(2))
        box = torch.cat(boxes).cpu().numpy()
        box *= np.array([scale_x, scale_y, scale_x, scale_y], dtype=box.dtype)
        score = torch.cat(scores).cpu().numpy()
        valid = np.flatnonzero(((box[:, 2:] - box[:, :2]) > 0).all(axis=1))
        order, first_scores = soft_nms(box[valid], score[valid])
        selected = valid[order[:100]]
        first_scores = first_scores[:100]
        order, _ = soft_nms(box[selected], first_scores)
        order = order[first_scores[order] > 0.5][: self.animals]
        if not len(order):
            return []
        indices = selected[order]
        logits = _mask_logits(
            prototypes[i : i + 1],
            torch.cat(kernels)[indices],
            torch.cat(points)[indices],
            torch.cat(strides)[indices],
        )
        logits = F.interpolate(logits, scale_factor=8, mode="bilinear", align_corners=False)
        logits = F.interpolate(
            logits, size=(ceil(640 * scale_y), ceil(640 * scale_x)), mode="bilinear", align_corners=False
        )
        masks = (logits[0, :, : small[1], : small[0]] > 0).to(torch.uint8).cpu().numpy()
        return [
            Detection(cv2.resize(mask, original, interpolation=cv2.INTER_NEAREST), float(score))
            for mask, score in zip(masks, first_scores[order], strict=True)
            if mask.any()
        ]
