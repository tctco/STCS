# STCS Track

STCS Track runs the original mouse segmentation and two-stage tracking pipeline as a Python API or CLI. It uses PyTorch, OpenCV, NumPy, SciPy and NetworkX. It runs on CPU or on a CUDA-capable PyTorch installation.

## Install

Download the wheel from the [GitHub release](https://github.com/tctco/STCS/releases/tag/stcs-track-v0.1.0), then install it with Python 3.11 or newer.

```bash
python -m pip install stcs_track-0.1.0-py3-none-any.whl
stcs-track download-models
```

Models are downloaded from the same release and verified against SHA-256. To run offline, download both model assets into a local directory and pass `--model-dir models`. For CUDA, install the PyTorch build for your platform before installing the wheel.

## Run a benchmark

```bash
stcs-track track video.mp4 output --animals 4 --device cuda
stcs-track track video.mp4 output-prefix --animals 4 --train-minutes 5 --save-osnet
```

The default runs RTMDet-Ins, Farnebäck mask association and progressive OSNet identity merging over the full recording. `--train-minutes K` fits OSNet on the first K minutes using the video frame rate. Choose a prefix with all expected mice visible together so STCS can seed the identities. The suffix keeps identities assigned in the prefix. New tracklets use their mean frozen-model prediction. Unassigned prefix tracklets remain unassigned. Crops for suffix inference stay in memory.

Without `--save-osnet`, model adaptation leaves no per-video checkpoint. With it, the output contains a single `osnet.pt` with the final selected weights and crop settings. `--batch-size` tunes the classifier's memory use. `--limit 600` processes a short pilot, `--stage1-only` exports raw tracklets, and `--no-farneback` selects static mask association.

The output contains `tracks.mot.txt` (MOTChallenge, frame and identity both one-based), `tracks.jsonl` (zero-based frame and raw tracklet, one-based identity, source-pixel box and point), `tracklet_ids.json`, and `receipt.json`. The receipt reports missing assignments and overwritten duplicate frame/identity slots. Duplicate slots use the benchmark's last-observation-wins rule. `stage_seconds` contains Stage 1 and Stage 2 elapsed seconds. In prefix mode it covers the prefix, and `suffix_seconds` captures the rest of the video. Stage 1 timing includes detection when no mask cache is supplied.

### Replay frozen observations

```bash
stcs-track track video.mp4 output-replay --animals 4 --mask-cache cache --poses tracks.jsonl
```

The cache directory contains `masks.jsonl` with zero-based `frame` and `masks` fields. Each mask has a COCO compressed RLE string in `rle` and a `score`. The `receipt.json` contains `mask_shape` as `[height, width]`, `frames`, and optional `mask_sha256` and `video_sha256`. The optional Nano pose JSONL supplies 27 `[x, y, confidence]` landmarks and an XYXY `box` per entry in each frame's `predictions`. Its letterbox transform comes from `receipt.json` under `spec.dimensions` (`source`, `resized`, `pad`, ordered X then Y). Pass `--native-poses` for poses already in source pixels. A mask's principal axis provides crop orientation when no pose matches it.

### Python API

```python
from stcs_track import track_video

result = track_video("video.mp4", animals=4, train_minutes=5, device="cuda")
print(result.frames, result.training_frames, len(result.rows))
```

`stcs_track.track_frames` accepts an iterable of `(BGR ndarray, detections)` pairs. Create a `stcs_track.Detection(mask, score)` for each binary instance mask in source pixels. Set `training_frames` to enable the prefix workflow with frame counts.

## Model and benchmark provenance

The tracker is based on [STCS commit 9ac32d0](https://github.com/tctco/STCS/tree/9ac32d0cfa433cf553210e587f9a7655f8d7ee17) and the [OSNet backbone in MMPretrain commit 4c8ca2e](https://github.com/tctco/mmpretrain/tree/4c8ca2e4995b3b098d64413abd99a0b66b47f66f). The detector bundle traces RTMDet-Ins tiny's tensor heads using the released epoch-155 mouse model. The OSNet initialization is the published x0.25 ImageNet backbone checkpoint, with a fresh head fitted per recording.

Both released model assets originate in the [STCS v0.0.1 supplement](https://github.com/tctco/STCS/releases/tag/v0.0.1). The detector's source checkpoint SHA-256 is `c24af422ae363e3e548884fed3a502fe720b2ad67ea6e44799ca72f87e2fc42e`. Export uses [tools/export_rtmdet.py](tools/export_rtmdet.py) and [tools/rtmdet-ins_tiny.py](tools/rtmdet-ins_tiny.py) with MMDetection 3.3 in the build environment.

The benchmark compatibility fixes remove the compiled box-overlap dependency, use a single classifier resize, and deduplicate tracks marked for removal. The merger keeps assigned seed identities when the classifier disagrees. The plain-PyTorch training port can produce different identity assignments because sampling and training do not run through MMEngine.

See [the STCS paper](https://doi.org/10.1016/j.patter.2024.101057) for the method and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licensing.
