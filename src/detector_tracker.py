"""L2 Detector + Tracker scaffolding.

This module defines contracts for running YOLOv8 pretrained detection on each
video frame, applying ByteTrack for multi-object tracking, and exporting
trajectory records to Parquet.

Implementation is intentionally omitted in this scaffold.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import cv2
import pandas as pd
from tqdm import tqdm


@dataclass(frozen=True)
class DetectorTrackerConfig:
    """Configuration contract for L2 detector/tracker.

    Inputs:
    - video_path: Path to input CCTV video.
    - output_parquet_path: Destination path for trajectory Parquet output.
    - model_weights: YOLOv8 pretrained checkpoint path/name (for example, yolov8n.pt).
    - tracker_config: ByteTrack config file (for example, bytetrack.yaml).
    - classes_of_interest: Optional class-name filter for exported records.
    - conf_threshold: Detection confidence threshold.
    - iou_threshold: NMS IoU threshold.
    - device: Runtime device selector, "0" for CUDA GPU index or "cpu".

    Outputs:
    - Immutable config object consumed by the L2 pipeline.
    """

    video_path: Path
    output_parquet_path: Path
    model_weights: str
    tracker_config: str
    classes_of_interest: Sequence[str] | None
    conf_threshold: float
    iou_threshold: float
    device: str


@dataclass(frozen=True)
class TrajectoryRecord:
    """Single trajectory record contract.

    Parquet schema (required):
    - frame: int
    - track_id: int
    - class_name: str
    - x: float
    - y: float
    - width: float
    - height: float

    Field semantics:
    - frame: 0-based frame index.
    - track_id: Stable ByteTrack object identity.
    - class_name: Human-readable class label from YOLO model metadata.
    - x, y: Bounding-box center pixel coordinates.
    - width, height: Bounding-box size in pixels.
    """

    frame: int
    track_id: int
    class_name: str
    x: float
    y: float
    width: float
    height: float


def validate_config(config: DetectorTrackerConfig) -> None:
    """Validate L2 detector/tracker configuration.

    Inputs:
    - config: DetectorTrackerConfig with paths, thresholds, and runtime options.

    Outputs:
    - None. Raises exceptions for invalid configuration.
    """

    if not config.video_path.exists():
        raise FileNotFoundError(f"Video not found: {config.video_path}")

    if config.output_parquet_path.suffix.lower() != ".parquet":
        raise ValueError(
            "output_parquet_path must end with .parquet, "
            f"got: {config.output_parquet_path}"
        )

    if not 0.0 <= config.conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be in [0, 1]")

    if not 0.0 <= config.iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")

    if not config.model_weights.strip():
        raise ValueError("model_weights must be a non-empty string")

    if not config.tracker_config.strip():
        raise ValueError("tracker_config must be a non-empty string")

    if config.classes_of_interest is not None:
        filtered = [c.strip() for c in config.classes_of_interest if c.strip()]
        if not filtered:
            raise ValueError("classes_of_interest cannot be an empty list of values")

    config.output_parquet_path.parent.mkdir(parents=True, exist_ok=True)


def _video_frame_count(video_path: Path) -> int | None:
    """Return total frame count if available; else None."""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return total if total > 0 else None
    finally:
        cap.release()


def run_tracking_inference(config: DetectorTrackerConfig) -> object:
    """Run YOLOv8 + ByteTrack inference stream over the input video.

    Inputs:
    - config.video_path: Source video.
    - config.model_weights: YOLOv8 pretrained checkpoint.
    - config.tracker_config: ByteTrack configuration reference.
    - config.conf_threshold / config.iou_threshold: Inference thresholds.
    - config.device: Inference device selection.

    Outputs:
    - Raw tracking output object/iterator from the inference backend.

    Notes:
    - Intended backend call pattern: YOLO model.track(..., tracker="bytetrack.yaml").
    """

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "Ultralytics is required for L2 tracking. Install with: pip install ultralytics"
        ) from exc

    print("[L2] Loading YOLO model...")
    model = YOLO(config.model_weights)

    print("[L2] Starting streaming track inference...")
    device_arg: str | int = 0 if config.device == "0" else config.device
    stream = model.track(
        source=str(config.video_path),
        tracker=config.tracker_config,
        conf=config.conf_threshold,
        iou=config.iou_threshold,
        device=device_arg,
        stream=True,
        persist=True,
        verbose=False,
    )

    # Return a compact runtime bundle so extraction can stay frame-streamed.
    return {
        "stream": stream,
        "names": model.names,
        "total_frames": _video_frame_count(config.video_path),
    }


def extract_trajectory_records(
    tracking_output: object,
    config: DetectorTrackerConfig,
) -> list[TrajectoryRecord]:
    """Convert raw tracking output into trajectory records.

    Inputs:
    - tracking_output: Raw result stream/object from run_tracking_inference.
    - config.classes_of_interest: Optional class-name filter.

    Outputs:
    - List of TrajectoryRecord values following the required schema.

    Notes:
    - Records should include one row per tracked detection per frame.
    - x/y are center coordinates; width/height are box dimensions.
    """

    if isinstance(tracking_output, dict):
        stream = tracking_output.get("stream")
        names = tracking_output.get("names")
        total_frames = tracking_output.get("total_frames")
    else:
        stream = tracking_output
        names = {}
        total_frames = None

    if stream is None:
        raise ValueError("tracking_output must include a stream iterator")

    allowed_classes = (
        {c.strip() for c in config.classes_of_interest if c.strip()}
        if config.classes_of_interest is not None
        else None
    )

    def class_name_from_index(class_index: int) -> str:
        if isinstance(names, dict):
            return str(names.get(class_index, class_index))
        if isinstance(names, (list, tuple)) and 0 <= class_index < len(names):
            return str(names[class_index])
        return str(class_index)

    records: list[TrajectoryRecord] = []
    for frame_idx, result in enumerate(
        tqdm(
            stream,
            total=total_frames,
            desc="[L2] Extracting trajectories",
            unit="frame",
        )
    ):
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        # Track IDs are required for trajectory rows.
        if getattr(boxes, "id", None) is None:
            continue

        xywh = boxes.xywh.cpu().numpy()
        track_ids = boxes.id.int().cpu().numpy()
        class_ids = boxes.cls.int().cpu().numpy()

        for i in range(len(track_ids)):
            class_name = class_name_from_index(int(class_ids[i]))
            if allowed_classes is not None and class_name not in allowed_classes:
                continue

            x, y, w, h = [float(v) for v in xywh[i].tolist()]
            records.append(
                TrajectoryRecord(
                    frame=int(frame_idx),
                    track_id=int(track_ids[i]),
                    class_name=class_name,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                )
            )

    print(f"[L2] Extracted trajectory rows: {len(records)}")
    return records


def write_trajectories_parquet(
    records: Sequence[TrajectoryRecord],
    output_path: Path,
) -> None:
    """Persist trajectory records to Parquet.

    Inputs:
    - records: Trajectory rows in memory.
    - output_path: Destination Parquet file path.

    Outputs:
    - None. Writes a Parquet file with schema:
      frame (int), track_id (int), class_name (str),
      x (float), y (float), width (float), height (float).
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("[L2] Writing trajectories Parquet...")
    if records:
        rows = [
            {
                "frame": r.frame,
                "track_id": r.track_id,
                "class_name": r.class_name,
                "x": r.x,
                "y": r.y,
                "width": r.width,
                "height": r.height,
            }
            for r in records
        ]
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(
            columns=["frame", "track_id", "class_name", "x", "y", "width", "height"]
        )

    df = df.astype(
        {
            "frame": "int64",
            "track_id": "int64",
            "class_name": "string",
            "x": "float64",
            "y": "float64",
            "width": "float64",
            "height": "float64",
        }
    )
    df.to_parquet(output_path, engine="pyarrow", index=False)
    print(f"[L2] Parquet written: {output_path} ({len(df)} rows)")


def run_detector_tracker(config: DetectorTrackerConfig) -> Path:
    """Orchestrate the full L2 pipeline and return output path.

    Pipeline contract:
    - validate_config
    - run_tracking_inference
    - extract_trajectory_records
    - write_trajectories_parquet

    Inputs:
    - config: DetectorTrackerConfig.

    Outputs:
    - Path to the created trajectory Parquet file.
    """

    print("[L2] Detector+Tracker pipeline started")
    validate_config(config)

    tracking_output = run_tracking_inference(config)
    records = extract_trajectory_records(tracking_output, config)
    write_trajectories_parquet(records, config.output_parquet_path)

    print("[L2] Detector+Tracker pipeline completed")
    return config.output_parquet_path


def build_default_config(video_path: Path, output_parquet_path: Path) -> DetectorTrackerConfig:
    """Build default config for initial L2 runs.

    Inputs:
    - video_path: Input CCTV video path.
    - output_parquet_path: Target trajectory Parquet file path.

    Outputs:
    - DetectorTrackerConfig with default model and tracker references.
    """

    return DetectorTrackerConfig(
        video_path=video_path,
        output_parquet_path=output_parquet_path,
        model_weights="yolov8n.pt",
        tracker_config="bytetrack.yaml",
        classes_of_interest=["car", "motorcycle", "person", "bus", "truck"],
        conf_threshold=0.3,
        iou_threshold=0.5,
        device="cpu",
    )


def main() -> None:
    """CLI entrypoint contract for manual L2 execution.

    Inputs:
    - Command-line arguments for input video and output parquet path.

    Outputs:
    - None. Intended to run run_detector_tracker.
    """

    parser = argparse.ArgumentParser(description="L2 detector + tracker")
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument(
        "--output-parquet",
        type=Path,
        default=Path("accident_analysis") / "data" / "trajectories.parquet",
        help="Output Parquet path",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional YOLOv8 weights override (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=None,
        help="Optional tracker config override (default: bytetrack.yaml)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional detection confidence threshold override",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="Optional IoU threshold override",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override: 'cpu' or '0'",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Optional comma-separated class-name filter override",
    )

    args = parser.parse_args()
    config = build_default_config(args.video, args.output_parquet)

    if args.weights is not None:
        config = replace(config, model_weights=args.weights)
    if args.tracker is not None:
        config = replace(config, tracker_config=args.tracker)
    if args.conf is not None:
        config = replace(config, conf_threshold=args.conf)
    if args.iou is not None:
        config = replace(config, iou_threshold=args.iou)
    if args.device is not None:
        config = replace(config, device=args.device)
    if args.classes is not None:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        config = replace(config, classes_of_interest=classes)

    output_path = run_detector_tracker(config)
    print(f"[L2] Output: {output_path}")


if __name__ == "__main__":
    main()
