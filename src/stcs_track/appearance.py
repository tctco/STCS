"""Per-video OSNet and ArcFace training for Stage 2."""

import logging
from collections import Counter
from math import ceil, cos, pi, sin, sqrt
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .osnet import OSNet

LOG = logging.getLogger(__name__)


class _Classifier(nn.Module):
    def __init__(self, animals, seed):
        super().__init__()
        self.backbone = OSNet("osnet_x0_25")
        self.head = nn.Parameter(torch.empty(animals, 128))
        generator = torch.Generator().manual_seed(seed)
        nn.init.uniform_(self.head, -1 / sqrt(128), 1 / sqrt(128), generator=generator)

    def forward(self, inputs, labels=None):
        features = self.backbone(inputs)[0].mean(dim=(2, 3))
        cosine = F.linear(F.normalize(features), F.normalize(self.head)).clamp(-1, 1)
        if labels is not None:
            margin = torch.cos(torch.acos(cosine) + 0.5)
            margin = torch.where(cosine > cos(pi - 0.5), margin, cosine - sin(0.5) * 0.5)
            cosine = torch.where(F.one_hot(labels, self.head.shape[0]).bool(), margin, cosine)
        return cosine * 64


def crop_dimensions(shapes):
    dimensions = np.percentile(shapes, 90, axis=0) // 32 * 32 + 32
    scale = min(1.0, 256 / float(max(dimensions)))
    # OSNet has two spatial downsampling stages below its stride-four stem.
    return tuple(max(16, int(value * scale)) for value in dimensions), scale


def _average_precision(scores, labels):
    ranked = scores.argsort(dim=0, descending=True)
    classes = torch.arange(scores.shape[1])
    positives = (labels[ranked] == classes).float()
    position = torch.arange(1, len(labels) + 1)[:, None]
    return float(((positives.cumsum(0) / position * positives).sum(0) / positives.sum(0).clamp_min(1)).mean())


class AppearanceClassifier:
    """Train using the STCS crop normalization, ArcFace objective and mAP checkpoints."""

    def __init__(self, weights, animals, shapes, batch_size, device, seed=0):
        self.weights = Path(weights)
        self.animals = animals
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.shape, self.scale = crop_dimensions(shapes)
        self.seed = seed
        self.random = np.random.RandomState(seed)
        self.generator = torch.Generator().manual_seed(seed)
        self.model = None
        self.train_seconds = 0.0
        self.predict_seconds = 0.0
        self.mean = torch.tensor([123.675, 116.28, 103.53], device=self.device)[:, None, None]
        self.std = torch.tensor([58.395, 57.12, 57.375], device=self.device)[:, None, None]

    def _load_backbone(self):
        model = _Classifier(self.animals, self.seed)
        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        model.backbone.load_state_dict(
            {
                name.removeprefix("backbone."): value
                for name, value in state.items()
                if name.startswith("backbone.")
            }
        )
        return model.to(self.device)

    def _prepare(self, image, training):
        if self.scale < 1:
            height, width = image.shape[:2]
            image = cv2.resize(
                image, (max(1, int(width * self.scale + 0.5)), max(1, int(height * self.scale + 0.5)))
            )
        h, w = self.shape
        height, width = image.shape[:2]
        pad_y, pad_x = ceil(max(0, h - height) / 2), ceil(max(0, w - width) / 2)
        if pad_y or pad_x:
            image = cv2.copyMakeBorder(
                image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
        if image.shape[:2] != (h, w):
            y = self.random.randint(0, image.shape[0] - h + 1)
            x = self.random.randint(0, image.shape[1] - w + 1)
            image = image[y : y + h, x : x + w]
        if training and self.random.rand() < 0.05:
            image = cv2.rotate(image, cv2.ROTATE_180)
        return image[..., ::-1].transpose(2, 0, 1)

    def _batch(self, images, training=False):
        pixels = np.stack([self._prepare(image, training) for image in images])
        tensor = torch.as_tensor(pixels, dtype=torch.float32, device=self.device)
        return (tensor - self.mean) / self.std

    @staticmethod
    def _read_crop(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read appearance crop {path}")
        return image

    @torch.inference_mode()
    def predict_images(self, images):
        start = perf_counter()
        self.model.eval()
        scores = self.model(self._batch(images)).softmax(1).cpu().numpy()
        self.predict_seconds += perf_counter() - start
        return scores

    @torch.inference_mode()
    def predict(self, paths):
        scores = [
            self.predict_images([self._read_crop(path) for path in paths[i : i + self.batch_size]])
            for i in range(0, len(paths), self.batch_size)
        ]
        return np.concatenate(scores) if scores else np.empty((0, self.animals))

    def checkpoint(self):
        return {
            "state_dict": {key: value.detach().cpu() for key, value in self.model.state_dict().items()},
            "num_classes": self.animals,
            "crop_shape": self.shape,
            "crop_scale": self.scale,
        }

    def train(self, train, val, *, patience):
        if not train or not val:
            raise ValueError("Stage 2 needs appearance crops for training and validation")
        started = perf_counter()
        if self.model is None:
            self.model = self._load_backbone()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        labels = Counter(row["gt_label"] for row in train)
        train = [
            row
            for row in train
            for _ in range(ceil(max(1.0, sqrt(len(train) / (self.animals * labels[row["gt_label"]])))))
        ]
        validation_labels = torch.tensor([row["gt_label"] for row in val])
        validation_paths = [row["img_path"] for row in val]
        best_map = meaningful_map = -1.0
        stale = 0
        for epoch in range(60):
            self.model.train()
            indices = torch.randperm(len(train), generator=self.generator).tolist()
            for i in range(0, len(indices), self.batch_size):
                batch = [train[j] for j in indices[i : i + self.batch_size]]
                target = torch.tensor([row["gt_label"] for row in batch], device=self.device)
                optimizer.zero_grad()
                crops = [self._read_crop(row["img_path"]) for row in batch]
                logits = self.model(self._batch(crops, True), target)
                loss = F.cross_entropy(logits, target, label_smoothing=0.1)
                loss.backward()
                optimizer.step()

            scores = torch.from_numpy(self.predict(validation_paths))
            mean_ap = _average_precision(scores, validation_labels)
            LOG.info("Stage 2 OSNet epoch %d, validation mAP %.4f", epoch + 1, mean_ap)
            if mean_ap > best_map:
                best_map = mean_ap
                best_state = {
                    key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()
                }
            if mean_ap >= 0.995:
                break
            if mean_ap > meaningful_map + 0.005:
                meaningful_map, stale = mean_ap, 0
            else:
                stale += 1
                if stale >= patience:
                    break
        self.model.load_state_dict(best_state)
        self.train_seconds += perf_counter() - started
