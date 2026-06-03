"""L6 visualiser for heatmap and cause-report overlay rendering.

CLI:
  python visualiser.py --video path --heatmap path --cause-report path --output path
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def save_heatmap_overlay(
    video_path: Path,
    heatmap_path: Path,
    cause_report_path: Path,
    output_path: Path,
) -> Path:
    """Create and save a heatmap overlay image with numbered hotspot labels."""

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not heatmap_path.exists():
        raise FileNotFoundError(f"Heatmap not found: {heatmap_path}")
    if not cause_report_path.exists():
        raise FileNotFoundError(f"Cause report not found: {cause_report_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        ok, frame_bgr = cap.read()
    finally:
        cap.release()

    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame 0 from video: {video_path}")

    heatmap = np.load(heatmap_path)
    if heatmap.ndim != 2:
        raise ValueError(f"heatmap.npy must be a 2D array, got shape {heatmap.shape}")

    frame_h, frame_w = frame_bgr.shape[:2]
    if heatmap.shape != (frame_h, frame_w):
        heatmap = cv2.resize(
            heatmap.astype(np.float32),
            (frame_w, frame_h),
            interpolation=cv2.INTER_LINEAR,
        )

    heatmap_f32 = heatmap.astype(np.float32)
    h_min = float(np.min(heatmap_f32))
    h_max = float(np.max(heatmap_f32))
    if h_max > h_min:
        normalized = (heatmap_f32 - h_min) / (h_max - h_min)
    else:
        normalized = np.zeros_like(heatmap_f32, dtype=np.float32)

    heatmap_u8 = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    # 40% heatmap opacity, 60% original frame.
    overlay = cv2.addWeighted(frame_bgr, 0.6, heatmap_color, 0.4, 0.0)

    with cause_report_path.open("r", encoding="utf-8") as f:
        cause_rows = json.load(f)

    if not isinstance(cause_rows, list):
        raise ValueError("cause_report.json must contain a JSON list")

    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, row in enumerate(cause_rows, start=1):
        if not isinstance(row, dict):
            continue

        cx = int(round(float(row.get("center_x", 0.0))))
        cy = int(round(float(row.get("center_y", 0.0))))
        cx = max(0, min(cx, frame_w - 1))
        cy = max(0, min(cy, frame_h - 1))

        causes_raw = row.get("causes", [])
        if isinstance(causes_raw, list):
            causes = [str(c).strip() for c in causes_raw if str(c).strip()]
        else:
            causes = []
        cause_text = ", ".join(causes) if causes else "none"

        cv2.circle(overlay, (cx, cy), 9, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 9, (0, 0, 0), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(idx),
            (cx - 4, cy + 4),
            font,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        label = f"#{idx} {cause_text}"
        label_x = min(cx + 14, frame_w - 5)
        label_y = max(16, min(cy - 10, frame_h - 8))
        cv2.putText(
            overlay,
            label,
            (label_x, label_y),
            font,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (label_x, label_y),
            font,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise RuntimeError(f"Failed to write heatmap overlay image: {output_path}")

    return output_path


def main() -> None:
    """CLI entrypoint for heatmap/cause visualisation."""

    parser = argparse.ArgumentParser(description="Save heatmap overlay visualisation")
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--heatmap", type=Path, required=True, help="Path to heatmap.npy")
    parser.add_argument(
        "--cause-report",
        type=Path,
        required=True,
        help="Path to cause_report.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output image path (for example, data/heatmap_overlay.jpg)",
    )

    args = parser.parse_args()
    output = save_heatmap_overlay(
        video_path=args.video,
        heatmap_path=args.heatmap,
        cause_report_path=args.cause_report,
        output_path=args.output,
    )
    print(f"[L6] Heatmap overlay saved: {output}")


if __name__ == "__main__":
    main()
