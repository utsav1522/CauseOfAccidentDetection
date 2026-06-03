"""Lightweight runtime checks for selected scene_mapper functions.

This script validates and exercises only:
- validate_config
- sample_video_frames
- compute_curvature_map

It intentionally avoids calling Grounding DINO or SAM-related functions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.scene_mapper import SceneMapperConfig, compute_curvature_map, sample_video_frames, validate_config


def _build_config(video_path: Path, sampled_frames: int) -> SceneMapperConfig:
    """Build a minimal config needed for validation and frame sampling tests."""

    output_dir = Path("accident_analysis") / "scene_test_outputs"
    prompts = {
        "road": "road",
        "divider": "road divider, road barrier, median",
        "blocker": "wall, building, sightline obstruction",
    }
    return SceneMapperConfig(
        video_path=video_path,
        output_dir=output_dir,
        prompts=prompts,
        sampled_frame_count=sampled_frames,
        detection_box_threshold=0.25,
        detection_text_threshold=0.20,
        mask_consensus_ratio=0.6,
        curvature_threshold=0.04,
        device="cpu",
    )


def _build_road_mask_from_first_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Create a simple synthetic road mask from the first frame.

    The lower half of the frame is treated as road so curvature computation can
    be tested in isolation without any model inference.
    """

    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=bool)

    # Lower trapezoid-like region approximating road footprint.
    top_y = int(h * 0.50)
    bottom_y = h - 1
    left_top = int(w * 0.30)
    right_top = int(w * 0.70)
    left_bottom = int(w * 0.10)
    right_bottom = int(w * 0.90)

    polygon = np.array(
        [
            [left_top, top_y],
            [right_top, top_y],
            [right_bottom, bottom_y],
            [left_bottom, bottom_y],
        ],
        dtype=np.int32,
    )

    tmp = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(tmp, [polygon], 1)
    mask = tmp.astype(bool)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated checks for validate_config, sample_video_frames, and compute_curvature_map"
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to a real video file",
    )
    parser.add_argument(
        "--sampled-frames",
        type=int,
        default=5,
        help="How many frames to sample for the test",
    )
    args = parser.parse_args()

    print("[1/3] Building config and running validate_config...")
    config = _build_config(args.video, args.sampled_frames)
    try:
        validate_config(config)
        print("  PASS: validate_config")
    except Exception as exc:
        print(f"  FAIL: validate_config -> {exc}")
        raise SystemExit(1)

    print("[2/3] Running sample_video_frames...")
    try:
        frames = sample_video_frames(config)
    except Exception as exc:
        print(f"  FAIL: sample_video_frames -> {exc}")
        raise SystemExit(1)

    if not frames:
        print("  FAIL: sample_video_frames returned 0 frames")
        raise SystemExit(1)

    first = frames[0]
    print(
        "  PASS: sample_video_frames"
        f" | sampled={len(frames)}"
        f" | first_frame_index={first.frame_index}"
        f" | first_timestamp={first.timestamp_sec:.3f}s"
        f" | frame_shape={first.image_bgr.shape}"
    )

    print("[3/3] Running compute_curvature_map on a synthetic road mask...")
    road_mask = _build_road_mask_from_first_frame(first.image_bgr)
    try:
        curvature = compute_curvature_map(road_mask)
    except Exception as exc:
        print(f"  FAIL: compute_curvature_map -> {exc}")
        raise SystemExit(1)

    if curvature.shape != road_mask.shape:
        print(
            "  FAIL: compute_curvature_map shape mismatch"
            f" | expected={road_mask.shape} got={curvature.shape}"
        )
        raise SystemExit(1)

    if curvature.dtype != np.float32:
        print(
            "  FAIL: compute_curvature_map dtype mismatch"
            f" | expected=float32 got={curvature.dtype}"
        )
        raise SystemExit(1)

    min_v = float(np.min(curvature))
    max_v = float(np.max(curvature))
    mean_v = float(np.mean(curvature))

    print(
        "  PASS: compute_curvature_map"
        f" | shape={curvature.shape}"
        f" | dtype={curvature.dtype}"
        f" | min={min_v:.6f}"
        f" | max={max_v:.6f}"
        f" | mean={mean_v:.6f}"
    )

    print("Done. All isolated checks passed.")


if __name__ == "__main__":
    main()
