"""L5 Cause Attribution from hotspot centers and static scene artifacts.

Consumes L4 hotspots and L1 scene masks/maps, assigns ranked causes per hotspot,
and writes a cause report JSON.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm


CAUSE_PRIORITY = {
    "dangerous_divider": 3,
    "blind_spot": 2,
    "sharp_bend": 1,
}


@dataclass(frozen=True)
class CauseAttributionConfig:
    """Configuration for L5 cause attribution."""

    hotspots_json_path: Path
    scene_dir: Path
    output_json_path: Path


@dataclass(frozen=True)
class HotspotRecord:
    """Hotspot input row from L4 hotspots.json."""

    cluster_id: int
    center_x: float
    center_y: float
    event_count: int
    dominant_event_type: str


@dataclass(frozen=True)
class CauseReportEntry:
    """Output row for L5 cause report."""

    cluster_id: int
    center_x: float
    center_y: float
    event_count: int
    dominant_event_type: str
    causes: list[str]
    risk_score: float


def validate_config(config: CauseAttributionConfig) -> None:
    """Validate paths and ensure required scene artifacts exist."""

    if not config.hotspots_json_path.exists():
        raise FileNotFoundError(f"hotspots.json not found: {config.hotspots_json_path}")

    if config.hotspots_json_path.suffix.lower() != ".json":
        raise ValueError("--hotspots-json must be a .json file")

    if not config.scene_dir.exists() or not config.scene_dir.is_dir():
        raise NotADirectoryError(f"scene directory not found: {config.scene_dir}")

    required_scene_files = [
        config.scene_dir / "road_mask.npy",
        config.scene_dir / "divider_mask.npy",
        config.scene_dir / "blocker_mask.npy",
        config.scene_dir / "curvature_map.npy",
    ]
    missing = [str(p) for p in required_scene_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing scene artifacts: {missing}")

    if config.output_json_path.suffix.lower() != ".json":
        raise ValueError("--output-json must be a .json file")

    config.output_json_path.parent.mkdir(parents=True, exist_ok=True)


def load_hotspots(hotspots_json_path: Path) -> list[HotspotRecord]:
    """Load and validate hotspots from JSON."""

    print("[L5] Loading hotspots JSON...")
    with hotspots_json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list):
        raise ValueError("hotspots.json must contain a JSON list")

    records: list[HotspotRecord] = []
    required = {
        "cluster_id",
        "center_x",
        "center_y",
        "event_count",
        "dominant_event_type",
    }

    for idx, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ValueError(f"hotspots.json row {idx} must be an object")

        missing = required.difference(row.keys())
        if missing:
            raise ValueError(f"hotspots.json row {idx} missing keys: {sorted(missing)}")

        records.append(
            HotspotRecord(
                cluster_id=int(row["cluster_id"]),
                center_x=float(row["center_x"]),
                center_y=float(row["center_y"]),
                event_count=int(row["event_count"]),
                dominant_event_type=str(row["dominant_event_type"]),
            )
        )

    print(f"[L5] Loaded hotspots: {len(records)}")
    return records


def load_scene_artifacts(scene_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load road/divider/blocker masks and curvature map from scene dir."""

    print("[L5] Loading scene artifacts...")
    road_mask = np.load(scene_dir / "road_mask.npy")
    divider_mask = np.load(scene_dir / "divider_mask.npy")
    blocker_mask = np.load(scene_dir / "blocker_mask.npy")
    curvature_map = np.load(scene_dir / "curvature_map.npy")

    arrays = [road_mask, divider_mask, blocker_mask, curvature_map]
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"Scene artifact shapes must match. Got: {sorted(shapes)}")

    if road_mask.ndim != 2:
        raise ValueError(f"road_mask must be 2D. Got shape: {road_mask.shape}")
    if divider_mask.ndim != 2:
        raise ValueError(f"divider_mask must be 2D. Got shape: {divider_mask.shape}")
    if blocker_mask.ndim != 2:
        raise ValueError(f"blocker_mask must be 2D. Got shape: {blocker_mask.shape}")
    if curvature_map.ndim != 2:
        raise ValueError(f"curvature_map must be 2D. Got shape: {curvature_map.shape}")

    return (
        road_mask.astype(bool),
        divider_mask.astype(bool),
        blocker_mask.astype(bool),
        curvature_map.astype(np.float32),
    )


def _rank_causes(causes: list[str]) -> list[str]:
    """Sort causes by predefined severity priority."""

    return sorted(causes, key=lambda c: (-CAUSE_PRIORITY[c], c))


def _in_bounds(xi: int, yi: int, width: int, height: int) -> bool:
    """Check if integer pixel index lies within frame bounds."""

    return 0 <= xi < width and 0 <= yi < height


def attribute_causes(
    hotspots: list[HotspotRecord],
    road_mask: np.ndarray,
    divider_mask: np.ndarray,
    blocker_mask: np.ndarray,
    curvature_map: np.ndarray,
) -> list[CauseReportEntry]:
    """Assign ranked causes and normalized risk scores for each hotspot."""

    if not hotspots:
        return []

    height, width = road_mask.shape
    max_event_count = max(h.event_count for h in hotspots)
    denom = float(max(max_event_count, 1))

    out: list[CauseReportEntry] = []
    for h in tqdm(hotspots, desc="[L5] attributing_causes", unit="hotspot"):
        xi = int(round(h.center_x))
        yi = int(round(h.center_y))

        causes: list[str] = []
        if _in_bounds(xi, yi, width, height):
            if float(curvature_map[yi, xi]) > 0.04:
                causes.append("sharp_bend")
            if bool(divider_mask[yi, xi]):
                causes.append("dangerous_divider")
            if bool(blocker_mask[yi, xi]):
                causes.append("blind_spot")

        ranked_causes = _rank_causes(causes)
        risk_score = float(h.event_count) / denom

        out.append(
            CauseReportEntry(
                cluster_id=h.cluster_id,
                center_x=h.center_x,
                center_y=h.center_y,
                event_count=h.event_count,
                dominant_event_type=h.dominant_event_type,
                causes=ranked_causes,
                risk_score=risk_score,
            )
        )

    out.sort(key=lambda r: (-r.risk_score, -r.event_count, r.cluster_id))
    return out


def write_cause_report(entries: list[CauseReportEntry], output_json_path: Path) -> None:
    """Write cause report list to JSON."""

    payload = [
        {
            "cluster_id": e.cluster_id,
            "center_x": e.center_x,
            "center_y": e.center_y,
            "event_count": e.event_count,
            "dominant_event_type": e.dominant_event_type,
            "causes": e.causes,
            "risk_score": e.risk_score,
        }
        for e in entries
    ]

    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[L5] Cause report saved: {output_json_path} ({len(payload)} entries)")


def print_ranked_summary(entries: list[CauseReportEntry]) -> None:
    """Print human-readable ranked findings summary."""

    print("[L5] Ranked findings summary")
    print(f"[L5] Hotspots evaluated: {len(entries)}")

    if not entries:
        print("[L5] No hotspots found. Nothing to rank.")
        return

    for i, e in enumerate(entries, start=1):
        cause_text = ", ".join(e.causes) if e.causes else "none"
        print(
            f"[L5] #{i} "
            f"cluster={e.cluster_id} "
            f"center=({e.center_x:.2f}, {e.center_y:.2f}) "
            f"events={e.event_count} "
            f"risk_score={e.risk_score:.3f} "
            f"dominant_event_type={e.dominant_event_type} "
            f"causes={cause_text}"
        )


def run_cause_attribution(config: CauseAttributionConfig) -> Path:
    """Run full L5 cause attribution pipeline."""

    print("[L5] Cause attribution started")
    validate_config(config)

    hotspots = load_hotspots(config.hotspots_json_path)
    road_mask, divider_mask, blocker_mask, curvature_map = load_scene_artifacts(
        config.scene_dir
    )

    entries = attribute_causes(
        hotspots=hotspots,
        road_mask=road_mask,
        divider_mask=divider_mask,
        blocker_mask=blocker_mask,
        curvature_map=curvature_map,
    )

    write_cause_report(entries, config.output_json_path)
    print_ranked_summary(entries)

    print("[L5] Cause attribution completed")
    return config.output_json_path


def main() -> None:
    """CLI entrypoint for L5 cause attribution."""

    parser = argparse.ArgumentParser(description="L5 cause attribution")
    parser.add_argument(
        "--hotspots-json",
        type=Path,
        default=Path("accident_analysis") / "data" / "hotspots.json",
        help="Input hotspots JSON path",
    )
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=Path("accident_analysis") / "scene",
        help="Directory containing road_mask.npy, divider_mask.npy, blocker_mask.npy, curvature_map.npy",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("accident_analysis") / "data" / "cause_report.json",
        help="Output cause report JSON path",
    )
    args = parser.parse_args()

    config = CauseAttributionConfig(
        hotspots_json_path=args.hotspots_json,
        scene_dir=args.scene_dir,
        output_json_path=args.output_json,
    )

    output_path = run_cause_attribution(config)
    print(f"[L5] Output: {output_path}")


if __name__ == "__main__":
    main()
