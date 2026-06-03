"""L3 Event Detector scaffolding.

This module defines contracts for detecting traffic risk events from trajectory
records only (no model inference), using data produced by L2 and static scene
artifacts from L1.

Event types:
- hard_brake
- swerve
- near_miss
- divider_contact
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


EventType = Literal["hard_brake", "swerve", "near_miss", "divider_contact"]


@dataclass(frozen=True)
class EventDetectorConfig:
    """Configuration contract for L3 event detection.

    Inputs:
    - trajectories_parquet_path: Path to L2 trajectory parquet.
    - divider_mask_path: Path to L1 divider mask (.npy).
    - output_csv_path: Destination CSV path for detected events.
    - video_path: Path to source video used for evidence frame extraction.
    - evidence_output_dir: Directory where event evidence .jpg files are saved.
    - fps: Video frame rate used for temporal derivatives.
    - hard_brake_accel_threshold: Negative acceleration threshold for hard_brake.
    - swerve_heading_delta_threshold_deg: Heading-change threshold (degrees) for swerve.
    - near_miss_distance_threshold_px: Pixel-distance threshold for near_miss.

    Outputs:
    - Immutable config object consumed by the L3 pipeline.
    """

    trajectories_parquet_path: Path
    divider_mask_path: Path
    output_csv_path: Path
    video_path: Path
    evidence_output_dir: Path
    fps: float
    hard_brake_accel_threshold: float
    swerve_heading_delta_threshold_deg: float
    near_miss_distance_threshold_px: float


@dataclass(frozen=True)
class TrajectoryPoint:
    """Single trajectory sample contract.

    Inputs:
    - frame: 0-based frame index.
    - track_id: Track identity from ByteTrack.
    - class_name: Object class label.
    - x, y: Center coordinates (pixels).
    - width, height: Bounding-box dimensions (pixels).

    Outputs:
    - Immutable per-frame trajectory point for one track.
    """

    frame: int
    track_id: int
    class_name: str
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class DetectedEvent:
    """Detected event row contract.

    Required output CSV schema:
    - event_type: str
    - frame: int
    - track_id: int
    - x: float
    - y: float

    Notes:
    - For near_miss involving two tracks, one output row should be emitted per
      involved track ID so the schema remains unchanged.
    """

    event_type: EventType
    frame: int
    track_id: int
    x: float
    y: float


def validate_config(config: EventDetectorConfig) -> None:
    """Validate L3 event detector configuration.

    Inputs:
    - config: EventDetectorConfig with input paths and thresholds.

    Outputs:
    - None. Raises exceptions for invalid configuration values or paths.
    """

    if not config.trajectories_parquet_path.exists():
        raise FileNotFoundError(
            f"Trajectories parquet not found: {config.trajectories_parquet_path}"
        )

    if not config.divider_mask_path.exists():
        raise FileNotFoundError(f"Divider mask not found: {config.divider_mask_path}")

    if not config.video_path.exists():
        raise FileNotFoundError(f"Video file not found: {config.video_path}")

    if config.output_csv_path.suffix.lower() != ".csv":
        raise ValueError("output_csv_path must end with .csv")

    if config.fps <= 0:
        raise ValueError("fps must be > 0")

    if config.hard_brake_accel_threshold <= 0:
        raise ValueError("hard_brake_accel_threshold must be > 0")

    if config.swerve_heading_delta_threshold_deg <= 0:
        raise ValueError("swerve_heading_delta_threshold_deg must be > 0")

    if config.near_miss_distance_threshold_px <= 0:
        raise ValueError("near_miss_distance_threshold_px must be > 0")

    config.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    config.evidence_output_dir.mkdir(parents=True, exist_ok=True)


def load_trajectories(trajectories_parquet_path: Path) -> object:
    """Load trajectory parquet into an in-memory tabular structure.

    Inputs:
    - trajectories_parquet_path: Path to L2 trajectory parquet.

    Outputs:
    - Tabular trajectory object (for example, pandas DataFrame) containing at
      least: frame, track_id, class_name, x, y, width, height.
    """

    print("[L3] Loading trajectories parquet...")
    df = pd.read_parquet(trajectories_parquet_path)

    required_columns = ["frame", "track_id", "class_name", "x", "y", "width", "height"]
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Trajectories parquet missing required columns: {missing}")

    out = df[required_columns].copy()
    out["frame"] = out["frame"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    out["class_name"] = out["class_name"].astype(str)
    out["x"] = out["x"].astype(float)
    out["y"] = out["y"].astype(float)
    out["width"] = out["width"].astype(float)
    out["height"] = out["height"].astype(float)

    print(f"[L3] Loaded trajectory rows: {len(out)}")
    return out


def load_divider_mask(divider_mask_path: Path) -> object:
    """Load divider mask artifact used for divider_contact detection.

    Inputs:
    - divider_mask_path: Path to L1 divider_mask.npy file.

    Outputs:
    - 2D binary mask object aligned with video pixel coordinates.
    """

    print("[L3] Loading divider mask...")
    mask = np.load(divider_mask_path)
    if mask.ndim != 2:
        raise ValueError(
            f"divider_mask must be 2D. Got shape {mask.shape} from {divider_mask_path}"
        )
    return mask.astype(bool)


def detect_hard_brake_events(
    trajectories: object,
    fps: float,
    hard_brake_accel_threshold: float,
) -> list[DetectedEvent]:
    """Detect hard_brake events from per-track acceleration profiles.

    Definition:
    - hard_brake = large negative acceleration on one track.

    Inputs:
    - trajectories: Tabular trajectory data.
    - fps: Frame rate used to convert frame deltas to time.
    - hard_brake_accel_threshold: Negative acceleration threshold.

    Outputs:
    - List of DetectedEvent rows with event_type='hard_brake'.
    """

    if not isinstance(trajectories, pd.DataFrame):
        raise TypeError("trajectories must be a pandas DataFrame")

    events: list[DetectedEvent] = []
    grouped = trajectories.groupby("track_id", sort=False)

    for track_id, group in tqdm(
        grouped,
        total=grouped.ngroups,
        desc="[L3] hard_brake",
        unit="track",
    ):
        g = group.sort_values("frame").reset_index(drop=True)
        if len(g) < 3:
            continue

        dx = g["x"].diff()
        dy = g["y"].diff()
        speed = np.sqrt(dx * dx + dy * dy)
        accel = speed.diff()

        hit_mask = accel < (-hard_brake_accel_threshold)
        if not hit_mask.any():
            continue

        hits = g.loc[hit_mask, ["frame", "x", "y"]]
        for row in hits.itertuples(index=False):
            events.append(
                DetectedEvent(
                    event_type="hard_brake",
                    frame=int(row.frame),
                    track_id=int(track_id),
                    x=float(row.x),
                    y=float(row.y),
                )
            )

    print(f"[L3] hard_brake events: {len(events)}")
    return events


def detect_swerve_events(
    trajectories: object,
    swerve_heading_delta_threshold_deg: float,
) -> list[DetectedEvent]:
    """Detect swerve events from abrupt heading change on one track.

    Definition:
    - swerve = abrupt heading change on one track.

    Inputs:
    - trajectories: Tabular trajectory data.
    - swerve_heading_delta_threshold_deg: Heading delta threshold in degrees.

    Outputs:
    - List of DetectedEvent rows with event_type='swerve'.
    """

    if not isinstance(trajectories, pd.DataFrame):
        raise TypeError("trajectories must be a pandas DataFrame")

    min_speed_px = 1.0
    events: list[DetectedEvent] = []
    grouped = trajectories.groupby("track_id", sort=False)

    for track_id, group in tqdm(
        grouped,
        total=grouped.ngroups,
        desc="[L3] swerve",
        unit="track",
    ):
        g = group.sort_values("frame").reset_index(drop=True)
        if len(g) < 3:
            continue

        dx = g["x"].diff()
        dy = g["y"].diff()
        speed = np.sqrt(dx * dx + dy * dy)
        heading = np.degrees(np.arctan2(dy, dx))

        heading_delta = (heading - heading.shift(1) + 180.0) % 360.0 - 180.0
        heading_delta = heading_delta.abs()

        moving_mask = speed >= min_speed_px
        hit_mask = moving_mask & (heading_delta > swerve_heading_delta_threshold_deg)
        if not hit_mask.any():
            continue

        hits = g.loc[hit_mask, ["frame", "x", "y"]]
        for row in hits.itertuples(index=False):
            events.append(
                DetectedEvent(
                    event_type="swerve",
                    frame=int(row.frame),
                    track_id=int(track_id),
                    x=float(row.x),
                    y=float(row.y),
                )
            )

    print(f"[L3] swerve events: {len(events)}")
    return events


def detect_near_miss_events(
    trajectories: object,
    near_miss_distance_threshold_px: float,
) -> list[DetectedEvent]:
    """Detect near_miss events from pairwise same-frame track proximity.

    Definition:
    - near_miss = two tracks come within a pixel distance threshold in the same frame.

    Inputs:
    - trajectories: Tabular trajectory data.
    - near_miss_distance_threshold_px: Pixel proximity threshold.

    Outputs:
    - List of DetectedEvent rows with event_type='near_miss'.

    Notes:
    - Output schema has a single track_id per row. Emit one row per involved
      track for each near-miss pair/frame.
    """

    if not isinstance(trajectories, pd.DataFrame):
        raise TypeError("trajectories must be a pandas DataFrame")

    events: list[DetectedEvent] = []
    grouped = trajectories.groupby("frame", sort=True)

    for frame, group in tqdm(
        grouped,
        total=grouped.ngroups,
        desc="[L3] near_miss",
        unit="frame",
    ):
        if len(group) < 2:
            continue

        pts = group[["x", "y"]].to_numpy(dtype=float)
        track_ids = group["track_id"].to_numpy(dtype=int)

        # Pairwise distances using vectorized broadcasting.
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=2))

        i_idx, j_idx = np.triu_indices(len(group), k=1)
        pair_mask = dists[i_idx, j_idx] < near_miss_distance_threshold_px
        if not np.any(pair_mask):
            continue

        for i, j in zip(i_idx[pair_mask], j_idx[pair_mask]):
            events.append(
                DetectedEvent(
                    event_type="near_miss",
                    frame=int(frame),
                    track_id=int(track_ids[i]),
                    x=float(pts[i, 0]),
                    y=float(pts[i, 1]),
                )
            )
            events.append(
                DetectedEvent(
                    event_type="near_miss",
                    frame=int(frame),
                    track_id=int(track_ids[j]),
                    x=float(pts[j, 0]),
                    y=float(pts[j, 1]),
                )
            )

    print(f"[L3] near_miss events: {len(events)}")
    return events


def detect_divider_contact_events(
    trajectories: object,
    divider_mask: object,
) -> list[DetectedEvent]:
    """Detect divider_contact events from track center overlap with divider mask.

    Definition:
    - divider_contact = a track's x,y falls within the divider_mask region.

    Inputs:
    - trajectories: Tabular trajectory data.
    - divider_mask: 2D binary divider mask.

    Outputs:
    - List of DetectedEvent rows with event_type='divider_contact'.
    """

    if not isinstance(trajectories, pd.DataFrame):
        raise TypeError("trajectories must be a pandas DataFrame")

    mask = np.asarray(divider_mask).astype(bool)
    if mask.ndim != 2:
        raise ValueError("divider_mask must be a 2D array")

    h, w = mask.shape
    events: list[DetectedEvent] = []

    for row in tqdm(
        trajectories.itertuples(index=False),
        total=len(trajectories),
        desc="[L3] divider_contact",
        unit="row",
    ):
        xi = int(round(float(row.x)))
        yi = int(round(float(row.y)))
        if xi < 0 or yi < 0 or xi >= w or yi >= h:
            continue
        if mask[yi, xi]:
            events.append(
                DetectedEvent(
                    event_type="divider_contact",
                    frame=int(row.frame),
                    track_id=int(row.track_id),
                    x=float(row.x),
                    y=float(row.y),
                )
            )

    print(f"[L3] divider_contact events: {len(events)}")
    return events


def merge_and_sort_events(
    event_groups: Sequence[Sequence[DetectedEvent]],
) -> list[DetectedEvent]:
    """Merge event lists from all detectors into one sorted output list.

    Inputs:
    - event_groups: Collection of event lists by event detector.

    Outputs:
    - Unified event list sorted by frame, then event_type, then track_id.
    """

    merged: list[DetectedEvent] = []
    for group in event_groups:
        merged.extend(group)

    merged.sort(key=lambda e: (e.frame, e.event_type, e.track_id))
    return merged


def write_events_csv(events: Sequence[DetectedEvent], output_csv_path: Path) -> None:
    """Write detected events to CSV with required schema.

    Required CSV columns:
    - event_type
    - frame
    - track_id
    - x
    - y

    Inputs:
    - events: Sequence of DetectedEvent rows.
    - output_csv_path: Destination CSV path.

    Outputs:
    - None. Writes CSV file to disk.
    """

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "event_type": e.event_type,
            "frame": int(e.frame),
            "track_id": int(e.track_id),
            "x": float(e.x),
            "y": float(e.y),
        }
        for e in events
    ]

    df = pd.DataFrame(rows, columns=["event_type", "frame", "track_id", "x", "y"])
    if not df.empty:
        df = df.astype(
            {
                "event_type": "string",
                "frame": "int64",
                "track_id": "int64",
                "x": "float64",
                "y": "float64",
            }
        )
    df.to_csv(output_csv_path, index=False)
    print(f"[L3] Events CSV written: {output_csv_path} ({len(df)} rows)")


def save_event_evidence_images(
    events: Sequence[DetectedEvent],
    trajectories: object,
    video_path: Path,
    evidence_output_dir: Path,
) -> int:
    """Save per-event evidence JPGs while reading each unique frame only once."""

    if not events:
        print("[L3] Evidence screenshots saved: 0")
        return 0

    evidence_output_dir.mkdir(parents=True, exist_ok=True)

    if not isinstance(trajectories, pd.DataFrame):
        raise TypeError("trajectories must be a pandas DataFrame")

    bbox_required_columns = ["frame", "track_id", "x", "y", "width", "height"]
    missing_bbox_cols = [
        c for c in bbox_required_columns if c not in trajectories.columns
    ]
    if missing_bbox_cols:
        raise ValueError(
            f"Trajectories missing bbox columns for evidence drawing: {missing_bbox_cols}"
        )

    bbox_rows = trajectories[bbox_required_columns].drop_duplicates(
        subset=["frame", "track_id"],
        keep="last",
    )
    bbox_lookup: dict[tuple[int, int], tuple[float, float, float, float]] = {
        (int(row.frame), int(row.track_id)): (
            float(row.x),
            float(row.y),
            float(row.width),
            float(row.height),
        )
        for row in bbox_rows.itertuples(index=False)
    }

    events_by_frame: dict[int, list[DetectedEvent]] = {}
    for event in events:
        events_by_frame.setdefault(int(event.frame), []).append(event)

    unique_frames = sorted(events_by_frame.keys())
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for evidence extraction: {video_path}")

    saved_count = 0
    written_paths: set[Path] = set()

    try:
        for frame_idx in tqdm(
            unique_frames,
            total=len(unique_frames),
            desc="[L3] evidence_screenshots",
            unit="frame",
        ):
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ok, frame_img = cap.read()
            if not ok or frame_img is None:
                print(f"[L3] Warning: unable to read frame {frame_idx} for evidence")
                continue

            img_h, img_w = frame_img.shape[:2]

            for event in events_by_frame[frame_idx]:
                image_name = (
                    f"{event.event_type}_frame{int(event.frame):05d}_"
                    f"track{int(event.track_id)}.jpg"
                )
                image_path = evidence_output_dir / image_name

                if image_path in written_paths:
                    continue

                drawn = frame_img.copy()
                bbox_key = (int(event.frame), int(event.track_id))
                bbox = bbox_lookup.get(bbox_key)

                if bbox is None:
                    print(
                        "[L3] Warning: missing trajectory bbox for "
                        f"frame={event.frame} track={event.track_id}; saving unannotated"
                    )
                else:
                    center_x, center_y, box_w, box_h = bbox
                    x1 = int(round(center_x - (box_w / 2.0)))
                    y1 = int(round(center_y - (box_h / 2.0)))
                    x2 = int(round(center_x + (box_w / 2.0)))
                    y2 = int(round(center_y + (box_h / 2.0)))

                    x1 = max(0, min(x1, img_w - 1))
                    y1 = max(0, min(y1, img_h - 1))
                    x2 = max(0, min(x2, img_w - 1))
                    y2 = max(0, min(y2, img_h - 1))

                    if x2 > x1 and y2 > y1:
                        red = (0, 0, 255)
                        cv2.rectangle(drawn, (x1, y1), (x2, y2), red, 2)

                        label = f"{event.event_type} | track {int(event.track_id)}"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.5
                        thickness = 1
                        (text_w, text_h), _ = cv2.getTextSize(
                            label,
                            font,
                            font_scale,
                            thickness,
                        )

                        label_x = max(0, min(x1, img_w - text_w - 1))
                        label_y = y1 - 6
                        if label_y < text_h + 1:
                            label_y = min(img_h - 1, y1 + text_h + 6)

                        cv2.putText(
                            drawn,
                            label,
                            (label_x, label_y),
                            font,
                            font_scale,
                            (255, 255, 255),
                            thickness,
                            cv2.LINE_AA,
                        )

                ok_write = cv2.imwrite(str(image_path), drawn)
                if ok_write:
                    written_paths.add(image_path)
                    saved_count += 1
                else:
                    print(f"[L3] Warning: failed writing evidence image {image_path}")
    finally:
        cap.release()

    print(f"[L3] Evidence screenshots saved: {saved_count}")
    return saved_count


def run_event_detector(config: EventDetectorConfig) -> Path:
    """Orchestrate full L3 event detection pipeline.

    Pipeline contract:
    - validate_config
    - load_trajectories
    - load_divider_mask
    - detect_hard_brake_events
    - detect_swerve_events
    - detect_near_miss_events
    - detect_divider_contact_events
    - merge_and_sort_events
    - write_events_csv

    Inputs:
    - config: EventDetectorConfig.

    Outputs:
    - Path to the created events CSV file.
    """

    print("[L3] Event detector started")
    validate_config(config)

    trajectories = load_trajectories(config.trajectories_parquet_path)
    divider_mask = load_divider_mask(config.divider_mask_path)

    hard_brake_events = detect_hard_brake_events(
        trajectories=trajectories,
        fps=config.fps,
        hard_brake_accel_threshold=config.hard_brake_accel_threshold,
    )
    swerve_events = detect_swerve_events(
        trajectories=trajectories,
        swerve_heading_delta_threshold_deg=config.swerve_heading_delta_threshold_deg,
    )
    near_miss_events = detect_near_miss_events(
        trajectories=trajectories,
        near_miss_distance_threshold_px=config.near_miss_distance_threshold_px,
    )
    divider_contact_events = detect_divider_contact_events(
        trajectories=trajectories,
        divider_mask=divider_mask,
    )

    merged_events = merge_and_sort_events(
        [hard_brake_events, swerve_events, near_miss_events, divider_contact_events]
    )
    write_events_csv(merged_events, config.output_csv_path)
    save_event_evidence_images(
        events=merged_events,
        trajectories=trajectories,
        video_path=config.video_path,
        evidence_output_dir=config.evidence_output_dir,
    )

    print("[L3] Event detector completed")
    return config.output_csv_path


def build_default_config(
    trajectories_parquet_path: Path,
    divider_mask_path: Path,
    output_csv_path: Path,
) -> EventDetectorConfig:
    """Build default L3 config for initial runs.

    Inputs:
    - trajectories_parquet_path: Input trajectory parquet path.
    - divider_mask_path: Input divider mask path.
    - output_csv_path: Output events CSV path.

    Outputs:
    - EventDetectorConfig with conservative default thresholds.
    """

    return EventDetectorConfig(
        trajectories_parquet_path=trajectories_parquet_path,
        divider_mask_path=divider_mask_path,
        output_csv_path=output_csv_path,
        video_path=Path("cctv_junction_clip.mp4"),
        evidence_output_dir=output_csv_path.parent / "evidence",
        fps=30.0,
        hard_brake_accel_threshold=5.0,
        swerve_heading_delta_threshold_deg=30.0,
        near_miss_distance_threshold_px=50.0,
    )


def main() -> None:
    """CLI entrypoint contract for manual L3 execution.

    Inputs:
    - Command-line arguments for trajectories parquet, divider mask, and output CSV.

    Outputs:
    - None. Intended to invoke run_event_detector.
    """

    parser = argparse.ArgumentParser(description="L3 event detector")
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=Path("accident_analysis") / "data" / "trajectories.parquet",
        help="Input trajectories parquet path",
    )
    parser.add_argument(
        "--divider-mask",
        type=Path,
        default=Path("accident_analysis") / "scene" / "divider_mask.npy",
        help="Input divider mask .npy path",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("accident_analysis") / "data" / "events.csv",
        help="Output events CSV path",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=Path("cctv_junction_clip.mp4"),
        help="Input video path used for evidence screenshot extraction",
    )
    parser.add_argument(
        "--evidence-output-dir",
        type=Path,
        default=None,
        help="Optional evidence output directory (default: <output-csv-dir>/evidence)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional FPS override (default: 30.0)",
    )
    parser.add_argument(
        "--hard-brake-threshold",
        type=float,
        default=None,
        help="Optional hard-brake acceleration threshold override",
    )
    parser.add_argument(
        "--swerve-threshold-deg",
        type=float,
        default=None,
        help="Optional swerve heading-delta threshold override",
    )
    parser.add_argument(
        "--near-miss-threshold-px",
        type=float,
        default=None,
        help="Optional near-miss distance threshold override",
    )
    args = parser.parse_args()

    config = build_default_config(
        trajectories_parquet_path=args.trajectories,
        divider_mask_path=args.divider_mask,
        output_csv_path=args.output_csv,
    )

    evidence_output_dir = (
        args.evidence_output_dir
        if args.evidence_output_dir is not None
        else config.output_csv_path.parent / "evidence"
    )

    config = EventDetectorConfig(
        trajectories_parquet_path=config.trajectories_parquet_path,
        divider_mask_path=config.divider_mask_path,
        output_csv_path=config.output_csv_path,
        video_path=args.video_path,
        evidence_output_dir=evidence_output_dir,
        fps=config.fps,
        hard_brake_accel_threshold=config.hard_brake_accel_threshold,
        swerve_heading_delta_threshold_deg=config.swerve_heading_delta_threshold_deg,
        near_miss_distance_threshold_px=config.near_miss_distance_threshold_px,
    )

    if args.fps is not None:
        config = EventDetectorConfig(
            trajectories_parquet_path=config.trajectories_parquet_path,
            divider_mask_path=config.divider_mask_path,
            output_csv_path=config.output_csv_path,
            video_path=config.video_path,
            evidence_output_dir=config.evidence_output_dir,
            fps=args.fps,
            hard_brake_accel_threshold=config.hard_brake_accel_threshold,
            swerve_heading_delta_threshold_deg=config.swerve_heading_delta_threshold_deg,
            near_miss_distance_threshold_px=config.near_miss_distance_threshold_px,
        )
    if args.hard_brake_threshold is not None:
        config = EventDetectorConfig(
            trajectories_parquet_path=config.trajectories_parquet_path,
            divider_mask_path=config.divider_mask_path,
            output_csv_path=config.output_csv_path,
            video_path=config.video_path,
            evidence_output_dir=config.evidence_output_dir,
            fps=config.fps,
            hard_brake_accel_threshold=args.hard_brake_threshold,
            swerve_heading_delta_threshold_deg=config.swerve_heading_delta_threshold_deg,
            near_miss_distance_threshold_px=config.near_miss_distance_threshold_px,
        )
    if args.swerve_threshold_deg is not None:
        config = EventDetectorConfig(
            trajectories_parquet_path=config.trajectories_parquet_path,
            divider_mask_path=config.divider_mask_path,
            output_csv_path=config.output_csv_path,
            video_path=config.video_path,
            evidence_output_dir=config.evidence_output_dir,
            fps=config.fps,
            hard_brake_accel_threshold=config.hard_brake_accel_threshold,
            swerve_heading_delta_threshold_deg=args.swerve_threshold_deg,
            near_miss_distance_threshold_px=config.near_miss_distance_threshold_px,
        )
    if args.near_miss_threshold_px is not None:
        config = EventDetectorConfig(
            trajectories_parquet_path=config.trajectories_parquet_path,
            divider_mask_path=config.divider_mask_path,
            output_csv_path=config.output_csv_path,
            video_path=config.video_path,
            evidence_output_dir=config.evidence_output_dir,
            fps=config.fps,
            hard_brake_accel_threshold=config.hard_brake_accel_threshold,
            swerve_heading_delta_threshold_deg=config.swerve_heading_delta_threshold_deg,
            near_miss_distance_threshold_px=args.near_miss_threshold_px,
        )

    output_path = run_event_detector(config)
    print(f"[L3] Output: {output_path}")


if __name__ == "__main__":
    main()
