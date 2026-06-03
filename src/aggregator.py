"""L4 Aggregator: build smoothed risk heatmap and spatial hotspots.

This module consumes L3 events CSV and produces:
- heatmap.npy: 2D float grid (frame-aligned) with Gaussian smoothing.
- hotspots.json: DBSCAN-derived spatial hotspot clusters with summary stats.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.cluster import DBSCAN
from tqdm import tqdm


@dataclass(frozen=True)
class AggregatorConfig:
    """Configuration for L4 aggregation and hotspot extraction."""

    events_csv_path: Path
    heatmap_output_path: Path
    hotspots_output_path: Path
    frame_height: int
    frame_width: int
    gaussian_sigma: float
    dbscan_eps: float
    dbscan_min_samples: int


@dataclass(frozen=True)
class Hotspot:
    """Serializable hotspot summary."""

    cluster_id: int
    center_x: float
    center_y: float
    event_count: int
    dominant_event_type: str


REQUIRED_EVENT_COLUMNS = ["event_type", "frame", "track_id", "x", "y"]


def validate_config(config: AggregatorConfig) -> None:
    """Validate config values and output destinations."""

    if not config.events_csv_path.exists():
        raise FileNotFoundError(f"events.csv not found: {config.events_csv_path}")

    if config.events_csv_path.suffix.lower() != ".csv":
        raise ValueError("events_csv_path must end with .csv")

    if config.heatmap_output_path.suffix.lower() != ".npy":
        raise ValueError("heatmap_output_path must end with .npy")

    if config.hotspots_output_path.suffix.lower() != ".json":
        raise ValueError("hotspots_output_path must end with .json")

    if config.frame_height <= 0 or config.frame_width <= 0:
        raise ValueError("frame_height and frame_width must be > 0")

    if config.gaussian_sigma <= 0:
        raise ValueError("gaussian_sigma must be > 0")

    if config.dbscan_eps <= 0:
        raise ValueError("dbscan_eps must be > 0")

    if config.dbscan_min_samples <= 0:
        raise ValueError("dbscan_min_samples must be > 0")

    config.heatmap_output_path.parent.mkdir(parents=True, exist_ok=True)
    config.hotspots_output_path.parent.mkdir(parents=True, exist_ok=True)


def load_events(events_csv_path: Path) -> pd.DataFrame:
    """Load and normalize L3 events CSV."""

    print("[L4] Loading events CSV...")
    df = pd.read_csv(events_csv_path)

    missing = [c for c in REQUIRED_EVENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"events.csv missing required columns: {missing}")

    out = df[REQUIRED_EVENT_COLUMNS].copy()
    out["event_type"] = out["event_type"].astype(str)
    out["frame"] = out["frame"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    out["x"] = out["x"].astype(float)
    out["y"] = out["y"].astype(float)

    print(f"[L4] Loaded events: {len(out)}")
    return out


def build_smoothed_heatmap(
    events: pd.DataFrame,
    frame_height: int,
    frame_width: int,
    gaussian_sigma: float,
) -> np.ndarray:
    """Accumulate event points into a frame-sized grid and smooth it."""

    heatmap = np.zeros((frame_height, frame_width), dtype=np.float32)

    if events.empty:
        print("[L4] No events found; returning zero heatmap")
        return heatmap

    for row in tqdm(
        events[["x", "y"]].itertuples(index=False),
        total=len(events),
        desc="[L4] accumulating_heatmap",
        unit="event",
    ):
        xi = int(round(float(row.x)))
        yi = int(round(float(row.y)))
        if 0 <= xi < frame_width and 0 <= yi < frame_height:
            heatmap[yi, xi] += 1.0

    smoothed = gaussian_filter(heatmap, sigma=gaussian_sigma)
    return smoothed.astype(np.float32)


def extract_hotspots(
    events: pd.DataFrame,
    eps: float,
    min_samples: int,
) -> list[Hotspot]:
    """Run DBSCAN over event coordinates and summarize each cluster."""

    if events.empty:
        return []

    points = events[["x", "y"]].to_numpy(dtype=np.float32)
    clusterer = DBSCAN(eps=eps, min_samples=min_samples)
    labels = clusterer.fit_predict(points)

    clustered = events.copy()
    clustered["cluster_id"] = labels.astype(int)
    clustered = clustered[clustered["cluster_id"] >= 0]
    if clustered.empty:
        return []

    hotspots: list[Hotspot] = []
    grouped = clustered.groupby("cluster_id", sort=True)

    for cluster_id, group in grouped:
        dominant = group["event_type"].value_counts().idxmax()
        hotspots.append(
            Hotspot(
                cluster_id=int(cluster_id),
                center_x=float(group["x"].mean()),
                center_y=float(group["y"].mean()),
                event_count=int(len(group)),
                dominant_event_type=str(dominant),
            )
        )

    hotspots.sort(key=lambda h: (-h.event_count, h.cluster_id))
    return hotspots


def save_heatmap(heatmap: np.ndarray, output_path: Path) -> None:
    """Persist heatmap array to .npy."""

    np.save(output_path, heatmap)
    print(f"[L4] Heatmap saved: {output_path} (shape={heatmap.shape})")


def save_hotspots_json(hotspots: list[Hotspot], output_path: Path) -> None:
    """Persist hotspot summaries to JSON."""

    payload = [
        {
            "cluster_id": h.cluster_id,
            "center_x": h.center_x,
            "center_y": h.center_y,
            "event_count": h.event_count,
            "dominant_event_type": h.dominant_event_type,
        }
        for h in hotspots
    ]

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[L4] Hotspots JSON saved: {output_path} ({len(payload)} hotspots)")


def print_hotspot_summary(hotspots: list[Hotspot]) -> None:
    """Print concise hotspot summary to terminal."""

    print(f"[L4] Hotspots found: {len(hotspots)}")
    if not hotspots:
        return

    for h in hotspots:
        print(
            "[L4] "
            f"cluster_id={h.cluster_id} "
            f"center=({h.center_x:.2f}, {h.center_y:.2f}) "
            f"event_count={h.event_count} "
            f"dominant_event_type={h.dominant_event_type}"
        )


def run_aggregator(config: AggregatorConfig) -> tuple[Path, Path]:
    """Run complete L4 aggregation pipeline."""

    print("[L4] Aggregator started")
    validate_config(config)

    events = load_events(config.events_csv_path)
    heatmap = build_smoothed_heatmap(
        events=events,
        frame_height=config.frame_height,
        frame_width=config.frame_width,
        gaussian_sigma=config.gaussian_sigma,
    )
    hotspots = extract_hotspots(
        events=events,
        eps=config.dbscan_eps,
        min_samples=config.dbscan_min_samples,
    )

    save_heatmap(heatmap, config.heatmap_output_path)
    save_hotspots_json(hotspots, config.hotspots_output_path)
    print_hotspot_summary(hotspots)

    print("[L4] Aggregator completed")
    return config.heatmap_output_path, config.hotspots_output_path


def build_default_config(
    events_csv_path: Path,
    heatmap_output_path: Path,
    hotspots_output_path: Path,
) -> AggregatorConfig:
    """Build default L4 config as requested."""

    return AggregatorConfig(
        events_csv_path=events_csv_path,
        heatmap_output_path=heatmap_output_path,
        hotspots_output_path=hotspots_output_path,
        frame_height=360,
        frame_width=640,
        gaussian_sigma=6.0,
        dbscan_eps=30.0,
        dbscan_min_samples=5,
    )


def main() -> None:
    """CLI entrypoint for L4 aggregation."""

    parser = argparse.ArgumentParser(description="L4 heatmap/hotspot aggregator")
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=Path("accident_analysis") / "data" / "events.csv",
        help="Input L3 events CSV path",
    )
    parser.add_argument(
        "--heatmap-output",
        type=Path,
        default=Path("accident_analysis") / "data" / "heatmap.npy",
        help="Output heatmap .npy path",
    )
    parser.add_argument(
        "--hotspots-output",
        type=Path,
        default=Path("accident_analysis") / "data" / "hotspots.json",
        help="Output hotspots JSON path",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=360,
        help="Frame height in pixels (default: 360)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Frame width in pixels (default: 640)",
    )
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=6.0,
        help="Gaussian smoothing sigma (default: 6.0)",
    )
    parser.add_argument(
        "--dbscan-eps",
        type=float,
        default=30.0,
        help="DBSCAN eps in pixels (default: 30)",
    )
    parser.add_argument(
        "--dbscan-min-samples",
        type=int,
        default=5,
        help="DBSCAN min_samples (default: 5)",
    )
    args = parser.parse_args()

    config = AggregatorConfig(
        events_csv_path=args.events_csv,
        heatmap_output_path=args.heatmap_output,
        hotspots_output_path=args.hotspots_output,
        frame_height=args.height,
        frame_width=args.width,
        gaussian_sigma=args.gaussian_sigma,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
    )

    heatmap_path, hotspots_path = run_aggregator(config)
    print(f"[L4] Outputs: {heatmap_path} | {hotspots_path}")


if __name__ == "__main__":
    main()
