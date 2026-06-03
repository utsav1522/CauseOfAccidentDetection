"""Facade pipeline orchestrating L1-L5 accident analysis stages.

CLI:
  python pipeline.py --video path/to/video.mp4 --output-dir path/to/output
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from aggregator import build_default_config as build_l4_config
from aggregator import run_aggregator
from cause_attribution import CauseAttributionConfig, run_cause_attribution
from detector_tracker import build_default_config as build_l2_config
from detector_tracker import run_detector_tracker
from event_detector import build_default_config as build_l3_config
from event_detector import run_event_detector
from scene_mapper import _resolve_runtime_device
from scene_mapper import build_default_config as build_l1_config
from scene_mapper import run_scene_mapper
from visualiser import save_heatmap_overlay


class AccidentAnalysisPipeline:
    """Facade class that runs L1-L5 plus final visualisation."""

    def __init__(self, video_path: Path, output_dir: Path) -> None:
        self.video_path = Path(video_path)
        self.output_dir = Path(output_dir)

        self.scene_dir = self.output_dir / "scene"
        self.data_dir = self.output_dir / "data"

        self.trajectories_path = self.data_dir / "trajectories.parquet"
        self.events_csv_path = self.data_dir / "events.csv"
        self.evidence_dir = self.data_dir / "evidence"
        self.heatmap_path = self.data_dir / "heatmap.npy"
        self.hotspots_path = self.data_dir / "hotspots.json"
        self.cause_report_path = self.data_dir / "cause_report.json"
        self.heatmap_overlay_path = self.data_dir / "heatmap_overlay.jpg"

    @staticmethod
    def _print_stage_banner(stage: int, total: int, title: str, subtitle: str) -> None:
        print("=" * 60)
        print(f"STAGE {stage} of {total} - {title}")
        print(subtitle)
        print("=" * 60)

    def _print_final_summary(self) -> None:
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE - OUTPUT SUMMARY")
        print("=" * 60)
        print(f"scene_dir: {self.scene_dir}")
        print(f"trajectories_parquet: {self.trajectories_path}")
        print(f"events_csv: {self.events_csv_path}")
        print(f"evidence_dir: {self.evidence_dir}")
        print(f"heatmap_npy: {self.heatmap_path}")
        print(f"hotspots_json: {self.hotspots_path}")
        print(f"cause_report_json: {self.cause_report_path}")
        print(f"heatmap_overlay_jpg: {self.heatmap_overlay_path}")

        print("\nTop findings (from cause_report.json):")
        if not self.cause_report_path.exists():
            print("- cause_report.json not found")
            return

        with self.cause_report_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, list) or not payload:
            print("- No findings")
            return

        for idx, row in enumerate(payload[:5], start=1):
            cluster_id = row.get("cluster_id", "n/a")
            risk_score = row.get("risk_score", "n/a")
            event_count = row.get("event_count", "n/a")
            dominant_event_type = row.get("dominant_event_type", "n/a")
            causes = row.get("causes", [])
            cause_text = ", ".join(causes) if causes else "none"
            print(
                f"{idx}. cluster={cluster_id} | risk={risk_score} | "
                f"events={event_count} | dominant={dominant_event_type} | causes={cause_text}"
            )

    def run(self) -> None:
        """Execute L1-L5 and final visualisation in order."""

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scene_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._print_stage_banner(
            stage=1,
            total=6,
            title="SCENE MAPPING (L1)",
            subtitle="Building static scene map from video frames...",
        )
        l1_config = build_l1_config(
            video_path=self.video_path,
            output_dir=self.scene_dir,
            device=_resolve_runtime_device(),
        )
        run_scene_mapper(l1_config)

        self._print_stage_banner(
            stage=2,
            total=6,
            title="DETECTION + TRACKING (L2)",
            subtitle="Running detection and ByteTrack trajectory extraction...",
        )
        l2_config = build_l2_config(
            video_path=self.video_path,
            output_parquet_path=self.trajectories_path,
        )
        run_detector_tracker(l2_config)

        self._print_stage_banner(
            stage=3,
            total=6,
            title="EVENT DETECTION (L3)",
            subtitle="Detecting risk events and saving evidence screenshots...",
        )
        l3_default = build_l3_config(
            trajectories_parquet_path=self.trajectories_path,
            divider_mask_path=self.scene_dir / "divider_mask.npy",
            output_csv_path=self.events_csv_path,
        )
        l3_config = replace(
            l3_default,
            video_path=self.video_path,
            evidence_output_dir=self.evidence_dir,
        )
        run_event_detector(l3_config)

        self._print_stage_banner(
            stage=4,
            total=6,
            title="AGGREGATION + HOTSPOTS (L4)",
            subtitle="Building heatmap and clustering hotspot regions...",
        )
        l4_config = build_l4_config(
            events_csv_path=self.events_csv_path,
            heatmap_output_path=self.heatmap_path,
            hotspots_output_path=self.hotspots_path,
        )
        run_aggregator(l4_config)

        self._print_stage_banner(
            stage=5,
            total=6,
            title="CAUSE ATTRIBUTION (L5)",
            subtitle="Attributing likely causes to hotspot clusters...",
        )
        l5_config = CauseAttributionConfig(
            hotspots_json_path=self.hotspots_path,
            scene_dir=self.scene_dir,
            output_json_path=self.cause_report_path,
        )
        run_cause_attribution(l5_config)

        self._print_stage_banner(
            stage=6,
            total=6,
            title="HEATMAP VISUALISATION (L6)",
            subtitle="Rendering heatmap and cause markers over frame 0...",
        )
        save_heatmap_overlay(
            video_path=self.video_path,
            heatmap_path=self.heatmap_path,
            cause_report_path=self.cause_report_path,
            output_path=self.heatmap_overlay_path,
        )

        self._print_final_summary()


def main() -> None:
    """CLI entrypoint for full L1-L5 pipeline orchestration."""

    parser = argparse.ArgumentParser(description="Run full accident analysis pipeline")
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory root for scene and data artifacts",
    )

    args = parser.parse_args()

    pipeline = AccidentAnalysisPipeline(
        video_path=args.video,
        output_dir=args.output_dir,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
