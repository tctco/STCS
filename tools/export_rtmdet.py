"""Export the release RTMDet-Ins tensor heads for the standalone runtime.

Requires MMDetection 3.3 only in the export environment.
"""

import argparse
from hashlib import file_digest
from pathlib import Path

import torch
from torch import nn

RELEASE_SHA256 = "c24af422ae363e3e548884fed3a502fe720b2ad67ea6e44799ca72f87e2fc42e"


class TensorHeads(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.neck = model.neck
        self.head = model.bbox_head

    def forward(self, image):
        scores, boxes, kernels, prototypes = self.head(self.neck(self.backbone(image)))
        return tuple(scores), tuple(boxes), tuple(kernels), prototypes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    from mmdet.apis import init_detector

    with args.checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != RELEASE_SHA256:
            parser.error("Expected the published STCS RTMDet checkpoint")
    torch.set_num_threads(4)
    model = init_detector(str(args.config), palette="random", device="cpu")
    # The verified release checkpoint contains MMEngine metadata.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    with torch.no_grad():
        image = torch.zeros(1, 3, 640, 640)
        tensor_heads = TensorHeads(model).eval()
        traced = torch.jit.trace(tensor_heads, image)
        traced.save(str(args.output))


if __name__ == "__main__":
    main()
