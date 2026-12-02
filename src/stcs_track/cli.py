"""Command-line interface for running STCS benchmarks."""

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from .assets import DETECTOR, OSNET, model_path
from .pipeline import track_video


def _export(result, output, arguments):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".stcs-output-") as draft:
        pending = Path(draft) / "result"
        pending.mkdir()
        with (
            (pending / "tracks.mot.txt").open("w", encoding="utf-8") as mot,
            (pending / "tracks.jsonl").open("w", encoding="utf-8") as tracks,
        ):
            for row in sorted(result.rows, key=lambda row: (row.frame, result.assignments[row.tracklet])):
                identity = result.assignments[row.tracklet]
                x1, y1, x2, y2 = row.box
                mot.write(
                    f"{row.frame + 1},{identity},{x1},{y1},{x2 - x1},{y2 - y1},{row.score:.8f},-1,-1,-1\n"
                )
                tracks.write(
                    json.dumps(
                        {
                            "frame": row.frame,
                            "id": identity,
                            "tracklet": row.tracklet,
                            "box": row.box,
                            "point": row.point,
                            "score": row.score,
                        }
                    )
                    + "\n"
                )
        (pending / "tracklet_ids.json").write_text(
            json.dumps(result.assignments, sort_keys=True) + "\n", encoding="utf-8"
        )
        if result.osnet is not None:
            torch.save(result.osnet, pending / "osnet.pt")
        receipt = {
            "frames": result.frames,
            "animals": arguments.animals,
            "farneback": arguments.farneback,
            "stage1_only": arguments.stage1_only,
            "device": arguments.device,
            "seed": arguments.seed,
            "batch_size": arguments.batch_size,
            "source": "mask-cache" if arguments.mask_cache else "rtmdet",
            "observations": len(result.observations),
            "exported": len(result.rows),
            "train_minutes": arguments.train_minutes,
            "training_frames": result.training_frames,
            "overwritten_duplicate_slots": result.collisions,
            "unassigned": result.unassigned,
            "stage_seconds": result.stage_seconds,
            "suffix_seconds": result.suffix_seconds,
        }
        (pending / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        pending.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download-models", help="Download and check the release models")
    download.add_argument("--model-dir", type=Path, help="Check a local directory instead of downloading")
    run = commands.add_parser("track", help="Track one video and export JSONL and MOTChallenge rows")
    run.add_argument("video", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--animals", type=int, required=True)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--batch-size", type=int, default=256, help="Stage 2 classifier batch size")
    run.add_argument("--model-dir", type=Path, help="Use checked model files from this directory")
    run.add_argument("--mask-cache", type=Path)
    run.add_argument("--poses", type=Path, help="Optional Nano benchmark pose JSONL for crop orientation")
    run.add_argument(
        "--native-poses", action="store_true", help="Pose coordinates are already in source pixels"
    )
    run.add_argument("--farneback", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--stage1-only", action="store_true")
    run.add_argument(
        "--train-minutes", type=float, help="Fit OSNet on the first K minutes and then freeze it"
    )
    run.add_argument("--save-osnet", action="store_true", help="Save one final OSNet state as osnet.pt")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--scratch", type=Path, help="Directory for temporary appearance crops")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        if args.command == "download-models":
            for name in (DETECTOR, OSNET):
                print(model_path(name, args.model_dir))
            return
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(1)
        result = track_video(
            args.video,
            args.animals,
            mask_cache=args.mask_cache,
            poses=args.poses,
            native_poses=args.native_poses,
            model_dir=args.model_dir,
            limit=args.limit,
            batch_size=args.batch_size,
            device=args.device,
            farneback=args.farneback,
            stage1_only=args.stage1_only,
            seed=args.seed,
            scratch=args.scratch,
            train_minutes=args.train_minutes,
            keep_osnet=args.save_osnet,
        )
        _export(result, args.output, args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"stcs-track: {error}\n")


if __name__ == "__main__":
    main()
