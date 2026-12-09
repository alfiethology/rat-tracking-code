#!/usr/bin/env python3
"""Train the rat-centre pose model. See README.md for the study settings."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO rat-centre pose model.")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolo26l-pose.pt",
        help="Pretrained YOLO-pose weights.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "models" / "model_rat_centre_pose2" / "data.yaml",
        help="YOLO-pose dataset YAML.",
    )
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "runs" / "pose",
        help="Output project directory (default: <repository>/runs/pose).",
    )
    parser.add_argument("--name", default="rat_centre_pose")
    parser.add_argument(
        "--optimizer",
        default="AdamW",
        help="Explicit optimizer; avoids unstable automatic choices on this small dataset.",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.0001,
        help="Initial learning rate (conservative default for the large pose model).",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None, help="For example 0 or cpu.")
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Allow reuse of an existing run directory with the same name.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.model.is_file():
        raise FileNotFoundError(f"Pose model weights do not exist: {args.model}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {args.data}")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.imgsz < 32:
        raise ValueError("--imgsz must be at least 32")
    if args.batch == 0:
        raise ValueError("--batch cannot be zero")
    if args.patience < 0:
        raise ValueError("--patience cannot be negative")
    if args.lr0 <= 0:
        raise ValueError("--lr0 must be greater than zero")


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_project = args.project.expanduser().resolve()
    output_project.mkdir(parents=True, exist_ok=True)

    print(f"Model: {args.model.resolve()}")
    print(f"Dataset: {args.data.resolve()}")
    print(f"Training outputs: {output_project / args.name}")

    model = YOLO(str(args.model.resolve()))
    train_options = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "project": str(output_project),
        "name": args.name,
        "exist_ok": args.exist_ok,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "workers": args.workers,
        "seed": 42,
        "deterministic": True,
        "rect": True,
        # Large mosaic/scale transforms make the already-small rats tiny and
        # were harmful with this small pose dataset.
        "mosaic": 0.0,
        "scale": 0.2,
        "plots": True,
    }
    if args.device is not None:
        train_options["device"] = args.device
    model.train(**train_options)


if __name__ == "__main__":
    main()
