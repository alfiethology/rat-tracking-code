#!/usr/bin/env python3
"""Convert LabelMe skeleton annotations into YOLO-pose train/val datasets.

The LabelMe skeleton format used in ``centre_test_labelled_frames`` contains
four bounding-box corner points followed by one or more keypoints. Each output
row uses the YOLO-pose format:

    class x_center y_center width height keypoint_x keypoint_y visibility ...

Example:
cd /path/to/rat-tracking
python \
    scripts/splitting_pose_to_train_val.py \
    --origin_paths centre_test_labelled_frames \
    --output_paths models/model_rat_centre_pose3 \
    --split_train_ratios 80 \
    --skeleton_label rat_centre \
    --class_name rat \
    --keypoint_names rat_centre \
    --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BOX_POINT_COUNT = 4


@dataclass(frozen=True)
class PoseSample:
    image_path: Path
    json_path: Path
    output_stem: str
    yolo_lines: tuple[str, ...]


class AnnotationError(ValueError):
    """Raised when an annotation cannot safely be converted."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert LabelMe skeleton annotations to YOLO-pose format and "
            "create reproducible train/validation splits."
        )
    )
    parser.add_argument(
        "--origin_paths",
        nargs="+",
        required=True,
        help="Folders containing images and matching LabelMe JSON files.",
    )
    parser.add_argument(
        "--output_paths",
        nargs="+",
        required=True,
        help="One output directory for each requested train percentage.",
    )
    parser.add_argument(
        "--split_train_ratios",
        nargs="+",
        type=float,
        required=True,
        help="Train percentages, matched by position to --output_paths.",
    )
    parser.add_argument(
        "--skeleton_label",
        default="rat_centre",
        help="LabelMe label identifying each skeleton instance (default: rat_centre).",
    )
    parser.add_argument(
        "--class_name",
        default="rat",
        help="YOLO class name written to data.yaml (default: rat).",
    )
    parser.add_argument(
        "--keypoint_names",
        nargs="+",
        default=["rat_centre"],
        help=(
            "Keypoint names in the same order as points after the four box "
            "corners (default: rat_centre)."
        ),
    )
    parser.add_argument(
        "--flip_idx",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Keypoint index mapping for image flips. Defaults to identity, "
            "which is correct for the single rat-centre point."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace train/, val/, data.yaml, and split_manifest.csv in outputs.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if len(args.output_paths) != len(args.split_train_ratios):
        raise ValueError(
            "--output_paths and --split_train_ratios must have the same length"
        )
    if len(set(args.output_paths)) != len(args.output_paths):
        raise ValueError("Duplicate output paths are not allowed")
    if any(not 0 < ratio < 100 for ratio in args.split_train_ratios):
        raise ValueError(
            "Every train split percentage must be greater than 0 and less than 100"
        )
    if not args.class_name.strip():
        raise ValueError("--class_name cannot be empty")
    if not args.keypoint_names or any(not name.strip() for name in args.keypoint_names):
        raise ValueError("--keypoint_names must contain at least one non-empty name")

    if args.flip_idx is None:
        args.flip_idx = list(range(len(args.keypoint_names)))
    if len(args.flip_idx) != len(args.keypoint_names):
        raise ValueError("--flip_idx must have one index for every keypoint")
    if sorted(args.flip_idx) != list(range(len(args.keypoint_names))):
        raise ValueError("--flip_idx must be a permutation of the keypoint indices")


def collect_pairs(origin_paths: list[str]) -> tuple[list[tuple[Path, Path, str]], int]:
    """Find recursively matched image/JSON pairs and count all discovered images."""
    pairs: list[tuple[Path, Path, str]] = []
    image_count = 0
    seen_output_stems: dict[str, Path] = {}

    for origin_value in origin_paths:
        origin = Path(origin_value).expanduser().resolve()
        if not origin.is_dir():
            raise FileNotFoundError(
                f"Origin path does not exist or is not a directory: {origin}"
            )

        for image_path in sorted(origin.rglob("*")):
            if (
                not image_path.is_file()
                or image_path.suffix.lower() not in IMAGE_EXTENSIONS
            ):
                continue
            image_count += 1
            json_path = image_path.with_suffix(".json")
            if not json_path.is_file():
                continue

            relative_parent = image_path.parent.relative_to(origin)
            prefix_parts = [origin.name]
            if relative_parent != Path("."):
                prefix_parts.extend(relative_parent.parts)
            output_stem = "__".join((*prefix_parts, image_path.stem))
            previous = seen_output_stems.get(output_stem)
            if previous is not None:
                raise ValueError(
                    f"Output filename collision between {previous} and {image_path}. "
                    "Rename one file or use origin folders with distinct names."
                )
            seen_output_stems[output_stem] = image_path
            pairs.append((image_path, json_path, output_stem))
    return pairs, image_count


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise AnnotationError(f"{path}: could not read valid JSON: {error}") from error


def validate_point(
    point: Any, json_path: Path, description: str
) -> tuple[float, float]:
    if not isinstance(point, list) or len(point) != 2:
        raise AnnotationError(f"{json_path}: {description} must be an [x, y] point")
    try:
        return float(point[0]), float(point[1])
    except (TypeError, ValueError) as error:
        raise AnnotationError(
            f"{json_path}: {description} contains non-numeric values"
        ) from error


def normalise(value: float, size: int) -> float:
    return value / size


def skeleton_to_yolo_line(
    shape: dict[str, Any],
    image_width: int,
    image_height: int,
    keypoint_count: int,
    json_path: Path,
) -> str:
    points = shape.get("points")
    expected_points = BOX_POINT_COUNT + keypoint_count
    if not isinstance(points, list) or len(points) != expected_points:
        actual = len(points) if isinstance(points, list) else "invalid"
        raise AnnotationError(
            f"{json_path}: skeleton requires {expected_points} points "
            f"(4 box corners + {keypoint_count} keypoints), found {actual}"
        )

    parsed_points = [
        validate_point(point, json_path, f"point {index}")
        for index, point in enumerate(points)
    ]
    for index, (x, y) in enumerate(parsed_points):
        if not 0 <= x <= image_width or not 0 <= y <= image_height:
            raise AnnotationError(
                f"{json_path}: point {index} ({x}, {y}) is outside the "
                f"{image_width}x{image_height} image"
            )

    box_points = parsed_points[:BOX_POINT_COUNT]
    x_min = min(point[0] for point in box_points)
    x_max = max(point[0] for point in box_points)
    y_min = min(point[1] for point in box_points)
    y_max = max(point[1] for point in box_points)
    if x_max <= x_min or y_max <= y_min:
        raise AnnotationError(
            f"{json_path}: skeleton bounding box has zero width or height"
        )

    values = [
        0,
        normalise((x_min + x_max) / 2, image_width),
        normalise((y_min + y_max) / 2, image_height),
        normalise(x_max - x_min, image_width),
        normalise(y_max - y_min, image_height),
    ]
    for x, y in parsed_points[BOX_POINT_COUNT:]:
        values.extend((normalise(x, image_width), normalise(y, image_height), 2))

    return " ".join(
        str(value) if isinstance(value, int) else f"{value:.8f}" for value in values
    )


def prepare_samples(
    pairs: list[tuple[Path, Path, str]],
    skeleton_label: str,
    keypoint_count: int,
) -> tuple[list[PoseSample], int]:
    """Validate every annotation before any output dataset is changed."""
    samples: list[PoseSample] = []
    empty_annotation_count = 0
    for image_path, json_path, output_stem in pairs:
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        data = load_json(json_path)

        declared_width = data.get("imageWidth")
        declared_height = data.get("imageHeight")
        if declared_width is not None and int(declared_width) != image_width:
            raise AnnotationError(
                f"{json_path}: imageWidth is {declared_width}, but the image is {image_width}"
            )
        if declared_height is not None and int(declared_height) != image_height:
            raise AnnotationError(
                f"{json_path}: imageHeight is {declared_height}, but the image is {image_height}"
            )

        shapes = data.get("shapes", [])
        if not isinstance(shapes, list):
            raise AnnotationError(f"{json_path}: 'shapes' must be a list")
        if not shapes:
            # Auto-annotation intentionally creates empty JSON files when no
            # rat passes its thresholds. These are not pose training samples.
            empty_annotation_count += 1
            continue

        matching_shapes = [
            shape for shape in shapes if shape.get("label") == skeleton_label
        ]
        if not matching_shapes:
            raise AnnotationError(
                f"{json_path}: no shape with label {skeleton_label!r} was found"
            )

        lines = []
        for shape in matching_shapes:
            if shape.get("shape_type") != "skeleton":
                raise AnnotationError(
                    f"{json_path}: label {skeleton_label!r} has shape_type "
                    f"{shape.get('shape_type')!r}, expected 'skeleton'"
                )
            lines.append(
                skeleton_to_yolo_line(
                    shape, image_width, image_height, keypoint_count, json_path
                )
            )
        samples.append(PoseSample(image_path, json_path, output_stem, tuple(lines)))
    return samples, empty_annotation_count


def clean_generated_output(output_path: Path) -> None:
    for child_name in ("train", "val"):
        child = output_path / child_name
        if child.exists():
            shutil.rmtree(child)
    for filename in ("data.yaml", "split_manifest.csv"):
        path = output_path / filename
        if path.exists():
            path.unlink()


def make_output_dirs(output_path: Path, overwrite: bool) -> dict[str, Path]:
    generated = [
        output_path / "train",
        output_path / "val",
        output_path / "data.yaml",
        output_path / "split_manifest.csv",
    ]
    if not overwrite and any(path.exists() for path in generated):
        raise FileExistsError(
            f"{output_path} already contains generated dataset files; "
            "use --overwrite to replace them"
        )
    output_path.mkdir(parents=True, exist_ok=True)
    if overwrite:
        clean_generated_output(output_path)

    destinations = {
        "train_images": output_path / "train" / "images",
        "train_labels": output_path / "train" / "labels",
        "val_images": output_path / "val" / "images",
        "val_labels": output_path / "val" / "labels",
    }
    for path in destinations.values():
        path.mkdir(parents=True, exist_ok=True)
    return destinations


def write_split(
    samples: list[PoseSample],
    split: str,
    images_dir: Path,
    labels_dir: Path,
    manifest_writer: csv.writer,
) -> None:
    for sample in samples:
        output_image = (
            images_dir / f"{sample.output_stem}{sample.image_path.suffix.lower()}"
        )
        output_label = labels_dir / f"{sample.output_stem}.txt"
        shutil.copy2(sample.image_path, output_image)
        output_label.write_text("\n".join(sample.yolo_lines) + "\n", encoding="utf-8")
        manifest_writer.writerow(
            [split, sample.image_path, sample.json_path, output_image, output_label]
        )


def yaml_string(value: str) -> str:
    """JSON strings are valid quoted YAML strings and safely escape paths/names."""
    return json.dumps(value)


def write_data_yaml(
    output_path: Path, class_name: str, keypoint_names: list[str], flip_idx: list[int]
) -> Path:
    yaml_path = output_path / "data.yaml"
    lines = [
        f"path: {yaml_string(str(output_path.resolve()))}",
        "train: train/images",
        "val: val/images",
        "",
        f"kpt_shape: [{len(keypoint_names)}, 3]",
        f"flip_idx: [{', '.join(map(str, flip_idx))}]",
        "",
        "names:",
        f"  0: {yaml_string(class_name)}",
        "",
        "kpt_names:",
        "  0:",
        *[f"    - {yaml_string(name)}" for name in keypoint_names],
        "",
    ]
    yaml_path.write_text("\n".join(lines), encoding="utf-8")
    return yaml_path


def build_dataset(
    output_path: Path,
    samples: list[PoseSample],
    split_index: int,
    args: argparse.Namespace,
) -> tuple[int, int, Path]:
    destinations = make_output_dirs(output_path, args.overwrite)
    train_samples = samples[:split_index]
    val_samples = samples[split_index:]
    manifest_path = output_path / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(
            ["split", "source_image", "source_json", "output_image", "output_label"]
        )
        write_split(
            train_samples,
            "train",
            destinations["train_images"],
            destinations["train_labels"],
            writer,
        )
        write_split(
            val_samples,
            "val",
            destinations["val_images"],
            destinations["val_labels"],
            writer,
        )
    yaml_path = write_data_yaml(
        output_path, args.class_name, args.keypoint_names, args.flip_idx
    )
    return len(train_samples), len(val_samples), yaml_path


def main() -> None:
    args = parse_args()
    validate_args(args)
    pairs, total_images = collect_pairs(args.origin_paths)
    if not pairs:
        raise SystemExit("No matching image/LabelMe JSON pairs were found")

    print(f"Images found: {total_images}")
    print(f"Matched annotated image/JSON pairs: {len(pairs)}")
    print(f"Unlabelled images excluded: {total_images - len(pairs)}")
    print("Validating all pose annotations before writing output...")
    samples, empty_annotation_count = prepare_samples(
        pairs, args.skeleton_label, len(args.keypoint_names)
    )
    print(f"Empty JSON annotations skipped: {empty_annotation_count}")
    print(f"Usable pose annotations: {len(samples)}")
    if not samples:
        raise SystemExit("No non-empty pose annotations were found")

    random.Random(args.seed).shuffle(samples)
    for output_value, train_ratio in zip(args.output_paths, args.split_train_ratios):
        split_index = int(len(samples) * train_ratio / 100.0)
        if split_index == 0 or split_index == len(samples):
            raise ValueError(
                f"A {train_ratio:g}% split of {len(samples)} samples would leave "
                "the train or validation set empty"
            )
        output_path = Path(output_value).expanduser().resolve()
        train_count, val_count, yaml_path = build_dataset(
            output_path, samples, split_index, args
        )
        print("")
        print(f"Output: {output_path}")
        print(f"Train: {train_count}, validation: {val_count}")
        print(f"YOLO-pose YAML: {yaml_path}")


if __name__ == "__main__":
    main()
