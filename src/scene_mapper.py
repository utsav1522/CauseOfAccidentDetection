"""L1 Static Scene Mapper.

This module generates per-camera static scene artifacts used by upper layers
of the accident analysis pipeline.

Implemented here:
- Config validation
- Frame sampling
- Consensus mask aggregation
- Sharp-bend thresholding
- Artifact persistence
- Pipeline orchestration and CLI

Includes:
- Grounding DINO detection
- SAM segmentation
- Curvature computation
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
from tqdm import tqdm


MaskClass = Literal["road", "divider", "blocker"]


@dataclass(frozen=True)
class SceneMapperConfig:
    """Configuration contract for static scene mapping.

    Inputs:
    - video_path: Path to a fixed-camera CCTV input video.
    - output_dir: Directory where static artifacts are written.
    - prompts: Text prompts used by Grounding DINO for static classes.
    - sampled_frame_count: Number of frames to sample for consensus mapping.
    - detection_box_threshold: Grounding DINO box confidence threshold.
    - detection_text_threshold: Grounding DINO text confidence threshold.
    - mask_consensus_ratio: Fraction of sampled frames that must vote a pixel in.
    - curvature_threshold: Threshold used to classify sharp-bend pixels.
    - device: "0" for GPU index when available, or "cpu" fallback.

    Outputs:
    - Immutable config object consumed by all mapper functions.
    """

    video_path: Path
    output_dir: Path
    prompts: dict[MaskClass, str]
    sampled_frame_count: int
    detection_box_threshold: float
    detection_text_threshold: float
    mask_consensus_ratio: float
    curvature_threshold: float
    device: str


@dataclass(frozen=True)
class SampledFrame:
    """Single sampled frame contract.

    Inputs:
    - frame_index: 0-based frame index in source video.
    - timestamp_sec: Wall-clock offset in seconds from video start.
    - image_bgr: Frame pixels in OpenCV BGR format, shape (H, W, 3).

    Outputs:
    - Immutable sampled-frame object passed into detection/segmentation steps.
    """

    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray


@dataclass(frozen=True)
class DetectionBox:
    """Grounding DINO detection contract for one object.

    Inputs:
    - label: Target static class label associated with the box.
    - confidence: Detection confidence score in [0, 1].
    - bbox_xyxy: Bounding box as (x_min, y_min, x_max, y_max) in pixel coords.

    Outputs:
    - Immutable detection consumed by SAM mask generation.
    """

    label: MaskClass
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class FrameDetections:
    """Detections for one sampled frame.

    Inputs:
    - frame_index: Frame index associated with these detections.
    - detections: All static-scene detections found in that frame.

    Outputs:
    - Immutable per-frame detection container used by segmentation stage.
    """

    frame_index: int
    detections: Sequence[DetectionBox]


@dataclass(frozen=True)
class FrameMasks:
    """Per-frame binary masks from SAM.

    Inputs:
    - frame_index: Frame index associated with these masks.
    - road_mask: Binary mask with shape (H, W), dtype bool.
    - divider_mask: Binary mask with shape (H, W), dtype bool.
    - blocker_mask: Binary mask with shape (H, W), dtype bool.

    Outputs:
    - Immutable mask bundle used for cross-frame consensus.
    """

    frame_index: int
    road_mask: np.ndarray
    divider_mask: np.ndarray
    blocker_mask: np.ndarray


@dataclass(frozen=True)
class SceneArtifacts:
    """Final static-scene artifacts contract.

    Inputs:
    - road_mask: Consensus road mask, shape (H, W), dtype bool.
    - divider_mask: Consensus divider mask, shape (H, W), dtype bool.
    - blocker_mask: Consensus blocker mask, shape (H, W), dtype bool.
    - curvature_map: Per-pixel curvature estimate, shape (H, W), dtype float32.
    - sharp_bend_mask: Binary mask where curvature exceeds threshold.

    Outputs:
    - Immutable artifact package that gets saved to disk and reused.
    """

    road_mask: np.ndarray
    divider_mask: np.ndarray
    blocker_mask: np.ndarray
    curvature_map: np.ndarray
    sharp_bend_mask: np.ndarray


def validate_config(config: SceneMapperConfig) -> None:
    """Validate scene-mapper configuration.

    Inputs:
    - config: SceneMapperConfig with runtime paths and thresholds.

    Outputs:
    - None. Raises ValueError/FileNotFoundError for invalid configuration.

    Notes:
    - This is a contract-only stub; validation logic is not implemented.
    """

    if not config.video_path.exists():
        raise FileNotFoundError(f"Video not found: {config.video_path}")

    if config.sampled_frame_count <= 0:
        raise ValueError("sampled_frame_count must be > 0")

    for name, value in {
        "detection_box_threshold": config.detection_box_threshold,
        "detection_text_threshold": config.detection_text_threshold,
        "mask_consensus_ratio": config.mask_consensus_ratio,
    }.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")

    if config.curvature_threshold < 0:
        raise ValueError("curvature_threshold must be >= 0")

    required_prompt_keys = {"road", "divider", "blocker"}
    missing = required_prompt_keys.difference(config.prompts)
    if missing:
        raise ValueError(f"Missing prompts for classes: {sorted(missing)}")

    for key, prompt in config.prompts.items():
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Prompt for '{key}' must be a non-empty string")

    config.output_dir.mkdir(parents=True, exist_ok=True)


def sample_video_frames(config: SceneMapperConfig) -> list[SampledFrame]:
    """Sample N representative frames from the source CCTV video.

    Inputs:
    - config.video_path: Video file to read.
    - config.sampled_frame_count: Number of frames to sample.

    Outputs:
    - List of SampledFrame objects in ascending frame order.

    Notes:
    - Intended to avoid per-frame static segmentation on full video.
    - This is a contract-only stub; frame extraction is not implemented.
    """

    cap = cv2.VideoCapture(str(config.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {config.video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 30.0

        if total_frames <= 0:
            raise RuntimeError("Video reports zero frames")

        count = min(config.sampled_frame_count, total_frames)
        # Evenly spread sampled indices across the full video duration.
        sampled_indices = np.linspace(0, total_frames - 1, num=count, dtype=int)

        sampled_frames: list[SampledFrame] = []
        for idx in tqdm(
            sampled_indices,
            desc="[L1] Sampling frames",
            unit="frame",
            total=len(sampled_indices),
        ):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            sampled_frames.append(
                SampledFrame(
                    frame_index=int(idx),
                    timestamp_sec=float(idx / fps),
                    image_bgr=frame,
                )
            )

        if not sampled_frames:
            raise RuntimeError("Failed to sample any frames from video")

        sampled_frames.sort(key=lambda f: f.frame_index)
        return sampled_frames
    finally:
        cap.release()


def detect_static_objects(
    frames: Sequence[SampledFrame],
    config: SceneMapperConfig,
) -> list[FrameDetections]:
    """Run Grounding DINO on sampled frames for static-scene classes.

    Inputs:
    - frames: Sampled frames produced by sample_video_frames.
    - config.prompts: Prompt map for road/divider/blocker detection.
    - config.detection_box_threshold/text_threshold: Detection thresholds.
    - config.device: Inference device selection.

    Outputs:
    - List of FrameDetections, one item per sampled frame.

    Notes:
    - Uses Transformers Grounding DINO (base) with class-specific prompts.
    """
    if not frames:
        raise ValueError("frames must not be empty")

    try:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except Exception as exc:
        raise RuntimeError(
            "Grounding DINO dependencies unavailable. Ensure transformers and torch are installed."
        ) from exc

    device = (
        torch.device("cuda:0")
        if config.device == "0" and torch.cuda.is_available()
        else torch.device("cpu")
    )

    model_id = "IDEA-Research/grounding-dino-base"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    outputs: list[FrameDetections] = []

    for frame in tqdm(
        frames,
        desc="[L1] Grounding DINO (frames)",
        unit="frame",
        total=len(frames),
    ):
        frame_detections: list[DetectionBox] = []
        image_rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        for class_label in ("road", "divider", "blocker"):
            prompt = config.prompts[class_label]
            inputs = processor(images=image_rgb, text=prompt, return_tensors="pt")
            for key, value in inputs.items():
                if hasattr(value, "to"):
                    inputs[key] = value.to(device)

            with torch.no_grad():
                model_outputs = model(**inputs)

            processed = processor.post_process_grounded_object_detection(
                outputs=model_outputs,
                input_ids=inputs["input_ids"],
                box_threshold=config.detection_box_threshold,
                text_threshold=config.detection_text_threshold,
                target_sizes=[(h, w)],
            )

            result = processed[0]
            boxes = result.get("boxes", [])
            scores = result.get("scores", [])

            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                x1 = max(0.0, min(x1, float(w - 1)))
                x2 = max(0.0, min(x2, float(w - 1)))
                y1 = max(0.0, min(y1, float(h - 1)))
                y2 = max(0.0, min(y2, float(h - 1)))
                if x2 <= x1 or y2 <= y1:
                    continue

                if class_label == "road":
                    box_area = (x2 - x1) * (y2 - y1)
                    if y1 < (h * 0.10) or box_area > (h * w * 0.85):
                        continue

                frame_detections.append(
                    DetectionBox(
                        label=class_label,
                        confidence=float(score.item() if hasattr(score, "item") else score),
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )

        frame_detections.sort(key=lambda d: d.confidence, reverse=True)
        outputs.append(
            FrameDetections(frame_index=frame.frame_index, detections=frame_detections)
        )

    return outputs


def segment_static_masks(
    frames: Sequence[SampledFrame],
    detections: Sequence[FrameDetections],
    config: SceneMapperConfig,
) -> list[FrameMasks]:
    """Run SAM on detected boxes and build per-frame class masks.

    Inputs:
    - frames: Sampled frames.
    - detections: Grounding DINO detections aligned by frame_index.
    - config.device: Inference device selection.

    Outputs:
    - List of FrameMasks containing per-class binary masks per frame.

    Notes:
    - Uses SAM ViT-B predictor and combines all detections per class with OR.
    """
    if not frames:
        raise ValueError("frames must not be empty")

    detection_map = {d.frame_index: d for d in detections}

    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except Exception as exc:
        raise RuntimeError(
            "SAM dependencies unavailable. Ensure segment-anything and torch are installed."
        ) from exc

    checkpoint_path = Path(
        r"C:\Users\utsav.jain\Desktop\openSourceMOdel-2\accident_analysis\models\sam_vit_b_01ec64.pth"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "SAM checkpoint not found at "
            f"{checkpoint_path}. Download sam_vit_b_01ec64.pth first."
        )

    # Fail fast with a friendly message if the checkpoint is truncated/corrupted.
    checkpoint_size = checkpoint_path.stat().st_size
    if checkpoint_size < 300_000_000:
        raise RuntimeError(
            "SAM checkpoint appears incomplete/corrupted "
            f"(size={checkpoint_size} bytes): {checkpoint_path}\n"
            "Delete and re-download with:\n"
            "  Remove-Item \""
            + str(checkpoint_path)
            + "\" -Force\n"
            "  Invoke-WebRequest -Uri "
            "\"https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth\" "
            "-OutFile \""
            + str(checkpoint_path)
            + "\""
        )

    try:
        with checkpoint_path.open("rb") as f:
            # Loading to CPU here only validates checkpoint readability.
            _ = torch.load(BytesIO(f.read()), map_location="cpu")
    except Exception as exc:
        raise RuntimeError(
            "SAM checkpoint could not be read by torch (likely corrupted): "
            f"{checkpoint_path}\n"
            "Delete and re-download with:\n"
            "  Remove-Item \""
            + str(checkpoint_path)
            + "\" -Force\n"
            "  Invoke-WebRequest -Uri "
            "\"https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth\" "
            "-OutFile \""
            + str(checkpoint_path)
            + "\""
        ) from exc

    device = "cuda:0" if config.device == "0" and torch.cuda.is_available() else "cpu"
    sam_model = sam_model_registry["vit_b"](checkpoint=str(checkpoint_path))
    sam_model.to(device=device)
    predictor = SamPredictor(sam_model)

    frame_masks_out: list[FrameMasks] = []
    for frame in tqdm(
        frames,
        desc="[L1] SAM segmentation (frames)",
        unit="frame",
        total=len(frames),
    ):
        image_rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        road_mask = np.zeros((h, w), dtype=bool)
        divider_mask = np.zeros((h, w), dtype=bool)
        blocker_mask = np.zeros((h, w), dtype=bool)

        frame_detection = detection_map.get(frame.frame_index)
        if frame_detection is None or not frame_detection.detections:
            frame_masks_out.append(
                FrameMasks(
                    frame_index=frame.frame_index,
                    road_mask=road_mask,
                    divider_mask=divider_mask,
                    blocker_mask=blocker_mask,
                )
            )
            continue

        predictor.set_image(image_rgb)

        for det in frame_detection.detections:
            box = np.asarray(det.bbox_xyxy, dtype=np.float32)
            masks, _, _ = predictor.predict(box=box, multimask_output=False)
            if masks.size == 0:
                continue

            mask = masks[0].astype(bool)
            if det.label == "road":
                road_mask |= mask
            elif det.label == "divider":
                divider_mask |= mask
            elif det.label == "blocker":
                blocker_mask |= mask

        frame_masks_out.append(
            FrameMasks(
                frame_index=frame.frame_index,
                road_mask=road_mask,
                divider_mask=divider_mask,
                blocker_mask=blocker_mask,
            )
        )

    return frame_masks_out


def _validate_binary_mask(mask: np.ndarray, expected_shape: tuple[int, int]) -> None:
    """Ensure mask is a 2D binary-like array with expected shape."""

    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D, got ndim={mask.ndim}")
    if mask.shape != expected_shape:
        raise ValueError(
            f"Mask shape mismatch: expected {expected_shape}, got {mask.shape}"
        )


def build_consensus_masks(
    frame_masks: Sequence[FrameMasks],
    consensus_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-frame masks into stable, per-camera consensus masks.

    Inputs:
    - frame_masks: Per-frame SAM outputs for each class.
    - consensus_ratio: Pixel vote threshold in range (0, 1].

    Outputs:
    - Tuple of (road_mask, divider_mask, blocker_mask), each binary (H, W).

    Notes:
    - This is a contract-only stub; consensus aggregation is not implemented.
    """

    if not frame_masks:
        raise ValueError("frame_masks must not be empty")
    if not 0.0 < consensus_ratio <= 1.0:
        raise ValueError("consensus_ratio must be in (0, 1]")

    base_shape = frame_masks[0].road_mask.shape

    road_stack: list[np.ndarray] = []
    divider_stack: list[np.ndarray] = []
    blocker_stack: list[np.ndarray] = []

    for fm in frame_masks:
        _validate_binary_mask(fm.road_mask, base_shape)
        _validate_binary_mask(fm.divider_mask, base_shape)
        _validate_binary_mask(fm.blocker_mask, base_shape)

        road_stack.append(fm.road_mask.astype(bool))
        divider_stack.append(fm.divider_mask.astype(bool))
        blocker_stack.append(fm.blocker_mask.astype(bool))

    road_votes = np.stack(road_stack, axis=0)
    divider_votes = np.stack(divider_stack, axis=0)
    blocker_votes = np.stack(blocker_stack, axis=0)

    vote_threshold = int(np.ceil(consensus_ratio * len(frame_masks)))

    road_consensus = (road_votes.sum(axis=0) >= vote_threshold).astype(bool)
    divider_consensus = (divider_votes.sum(axis=0) >= vote_threshold).astype(bool)
    blocker_consensus = (blocker_votes.sum(axis=0) >= vote_threshold).astype(bool)

    return road_consensus, divider_consensus, blocker_consensus


def compute_curvature_map(road_mask: np.ndarray) -> np.ndarray:
    """Compute per-pixel road curvature map from a binary road mask.

    Inputs:
    - road_mask: Binary road region mask, shape (H, W).

    Outputs:
    - curvature_map: Float32 array, shape (H, W), larger values imply sharper turn.

    Notes:
    - Approximates centerline bend intensity from derivatives of the road
      distance field; higher values indicate locally sharper geometry change.
    """
    if road_mask.ndim != 2:
        raise ValueError(f"road_mask must be 2D, got ndim={road_mask.ndim}")

    road_bool = road_mask.astype(bool)
    if not np.any(road_bool):
        return np.zeros_like(road_bool, dtype=np.float32)

    road_u8 = (road_bool.astype(np.uint8) * 255)
    road_u8 = cv2.medianBlur(road_u8, 5)

    dist = cv2.distanceTransform(road_u8, cv2.DIST_L2, 5).astype(np.float32)
    dist = cv2.GaussianBlur(dist, (0, 0), sigmaX=2.0, sigmaY=2.0)

    dx = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)
    dxx = cv2.Sobel(dx, cv2.CV_32F, 1, 0, ksize=3)
    dyy = cv2.Sobel(dy, cv2.CV_32F, 0, 1, ksize=3)
    dxy = cv2.Sobel(dx, cv2.CV_32F, 0, 1, ksize=3)

    grad_sq = dx * dx + dy * dy
    eps = 1e-6
    numerator = np.abs(dx * dx * dyy - 2.0 * dx * dy * dxy + dy * dy * dxx)
    denominator = np.power(grad_sq + eps, 1.5)

    curvature = np.zeros_like(dist, dtype=np.float32)
    valid = road_bool & (grad_sq > eps)
    curvature[valid] = (numerator[valid] / denominator[valid]).astype(np.float32)

    # Normalize robustly so thresholds remain stable across cameras.
    if np.any(valid):
        scale = float(np.percentile(curvature[valid], 99))
        if scale > eps:
            curvature = np.clip(curvature / scale, 0.0, 1.0)

    curvature[~road_bool] = 0.0
    return curvature.astype(np.float32)


def build_sharp_bend_mask(
    curvature_map: np.ndarray,
    curvature_threshold: float,
) -> np.ndarray:
    """Threshold curvature map into a binary sharp-bend mask.

    Inputs:
    - curvature_map: Per-pixel curvature values.
    - curvature_threshold: Scalar threshold for bend classification.

    Outputs:
    - Binary mask with True for sharp-bend pixels.

    Notes:
    - This is a contract-only stub; thresholding logic is not implemented.
    """

    if curvature_map.ndim != 2:
        raise ValueError(f"curvature_map must be 2D, got ndim={curvature_map.ndim}")
    if curvature_threshold < 0:
        raise ValueError("curvature_threshold must be >= 0")

    return (curvature_map >= curvature_threshold).astype(bool)


def save_scene_artifacts(artifacts: SceneArtifacts, output_dir: Path) -> None:
    """Persist static-scene artifacts as .npy files.

    Inputs:
    - artifacts: SceneArtifacts containing all generated static outputs.
    - output_dir: Destination directory for persisted files.

    Outputs:
    - None. Writes files:
      - road_mask.npy
      - divider_mask.npy
      - blocker_mask.npy
      - curvature_map.npy

    Notes:
    - This is a contract-only stub; persistence logic is not implemented.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "road_mask.npy", artifacts.road_mask.astype(bool))
    np.save(output_dir / "divider_mask.npy", artifacts.divider_mask.astype(bool))
    np.save(output_dir / "blocker_mask.npy", artifacts.blocker_mask.astype(bool))
    np.save(output_dir / "curvature_map.npy", artifacts.curvature_map.astype(np.float32))


def save_scene_visualisation(
    artifacts: SceneArtifacts,
    sample_frame: SampledFrame,
    output_path: Path,
) -> None:
    """Save a blended scene-overlay image for quick visual inspection.

    Color mapping (OpenCV BGR):
    - road_mask: green
    - divider_mask: red
    - blocker_mask: blue
    - sharp_bend_mask: yellow
    """

    frame_bgr = sample_frame.image_bgr
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("sample_frame.image_bgr must be a BGR image with shape (H, W, 3)")

    h, w = frame_bgr.shape[:2]
    expected_shape = (h, w)

    masks = {
        "road_mask": artifacts.road_mask,
        "divider_mask": artifacts.divider_mask,
        "blocker_mask": artifacts.blocker_mask,
        "sharp_bend_mask": artifacts.sharp_bend_mask,
    }
    for name, mask in masks.items():
        if mask.shape != expected_shape:
            raise ValueError(
                f"{name} shape {mask.shape} does not match frame shape {expected_shape}"
            )

    overlay = np.zeros_like(frame_bgr, dtype=np.uint8)
    road_mask = artifacts.road_mask.astype(bool)
    divider_mask = artifacts.divider_mask.astype(bool)
    blocker_mask = artifacts.blocker_mask.astype(bool)
    sharp_bend_mask = artifacts.sharp_bend_mask.astype(bool)

    overlay[road_mask] = (0, 255, 0)
    overlay[divider_mask] = (0, 0, 255)
    overlay[blocker_mask] = (255, 0, 0)
    overlay[sharp_bend_mask] = (0, 255, 255)

    blended = frame_bgr.copy()
    any_mask = road_mask | divider_mask | blocker_mask | sharp_bend_mask
    blended[any_mask] = cv2.addWeighted(
        frame_bgr[any_mask],
        0.5,
        overlay[any_mask],
        0.5,
        0.0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), blended):
        raise RuntimeError(f"Failed to write scene visualisation image: {output_path}")


def _write_run_metadata(
    output_dir: Path,
    config: SceneMapperConfig,
    frames: Sequence[SampledFrame],
    artifacts: SceneArtifacts,
) -> None:
    """Persist run metadata for traceability/debugging."""

    payload = {
        "video_path": str(config.video_path),
        "sampled_frame_count": len(frames),
        "sampled_frame_indices": [f.frame_index for f in frames],
        "thresholds": {
            "detection_box_threshold": config.detection_box_threshold,
            "detection_text_threshold": config.detection_text_threshold,
            "mask_consensus_ratio": config.mask_consensus_ratio,
            "curvature_threshold": config.curvature_threshold,
        },
        "shapes": {
            "road_mask": list(artifacts.road_mask.shape),
            "divider_mask": list(artifacts.divider_mask.shape),
            "blocker_mask": list(artifacts.blocker_mask.shape),
            "curvature_map": list(artifacts.curvature_map.shape),
        },
    }
    (output_dir / "scene_mapper_run.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def run_scene_mapper(config: SceneMapperConfig) -> SceneArtifacts:
    """Orchestrate full L1 static scene mapping pipeline for one camera.

    Inputs:
    - config: SceneMapperConfig with paths, prompts, thresholds, and device.

    Outputs:
    - SceneArtifacts object containing reusable static-scene outputs.

    Pipeline contract:
    - validate_config -> sample_video_frames -> detect_static_objects
    - segment_static_masks -> build_consensus_masks -> compute_curvature_map
    - build_sharp_bend_mask -> save_scene_artifacts

    Notes:
    - This is a contract-only stub; orchestration logic is not implemented.
    """

    validate_config(config)

    frames = sample_video_frames(config)
    detections = detect_static_objects(frames, config)
    per_frame_masks = segment_static_masks(frames, detections, config)

    road_mask, divider_mask, blocker_mask = build_consensus_masks(
        per_frame_masks,
        config.mask_consensus_ratio,
    )

    curvature_map = compute_curvature_map(road_mask)
    sharp_bend_mask = build_sharp_bend_mask(curvature_map, config.curvature_threshold)

    artifacts = SceneArtifacts(
        road_mask=road_mask,
        divider_mask=divider_mask,
        blocker_mask=blocker_mask,
        curvature_map=curvature_map.astype(np.float32),
        sharp_bend_mask=sharp_bend_mask,
    )

    save_scene_artifacts(artifacts, config.output_dir)
    middle_frame = frames[len(frames) // 2]
    save_scene_visualisation(
        artifacts=artifacts,
        sample_frame=middle_frame,
        output_path=config.output_dir / "scene_overlay.jpg",
    )
    _write_run_metadata(config.output_dir, config, frames, artifacts)

    return artifacts


def build_default_config(
    video_path: Path,
    output_dir: Path,
    device: str,
) -> SceneMapperConfig:
    """Create a default configuration for initial L1 runs.

    Inputs:
    - video_path: Fixed-camera video to map.
    - output_dir: Artifact output directory.
    - device: Runtime device string, e.g., "0" or "cpu".

    Outputs:
    - SceneMapperConfig with conservative default prompts and thresholds.

    Notes:
    - This is a contract-only stub; default value selection is not implemented.
    """

    prompts: dict[MaskClass, str] = {
        "road": "asphalt road surface . tarmac . road pavement",
        "divider": "concrete median . painted road divider . yellow line divider . physical road barrier . kerb divider",
        "blocker": "building wall . compound wall . large structure blocking view",
    }

    return SceneMapperConfig(
        video_path=video_path,
        output_dir=output_dir,
        prompts=prompts,
        sampled_frame_count=5,
        detection_box_threshold=0.30,
        detection_text_threshold=0.25,
        mask_consensus_ratio=0.75,
        curvature_threshold=0.04,
        device=device,
    )


def _resolve_runtime_device() -> str:
    """Resolve runtime device with required GPU fallback rule."""

    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main() -> None:
    """CLI entrypoint contract for manual scene-mapper execution.

    Inputs:
    - Command-line arguments for input video, output directory, and options.

    Outputs:
    - None. Intended to trigger run_scene_mapper and write artifacts.

    Notes:
    - This is a contract-only stub; argument parsing is not implemented.
    """

    parser = argparse.ArgumentParser(description="L1 static scene mapper")
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to fixed-camera CCTV video",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("accident_analysis") / "scene",
        help="Directory for static scene artifacts",
    )
    parser.add_argument(
        "--sampled-frames",
        type=int,
        default=None,
        help="Optional override for sampled frame count",
    )
    parser.add_argument(
        "--consensus-ratio",
        type=float,
        default=None,
        help="Optional override for mask consensus ratio",
    )
    parser.add_argument(
        "--curvature-threshold",
        type=float,
        default=None,
        help="Optional override for sharp-bend threshold",
    )
    args = parser.parse_args()

    config = build_default_config(
        video_path=args.video,
        output_dir=args.output_dir,
        device=_resolve_runtime_device(),
    )

    if args.sampled_frames is not None:
        config = SceneMapperConfig(
            **{**config.__dict__, "sampled_frame_count": args.sampled_frames}
        )
    if args.consensus_ratio is not None:
        config = SceneMapperConfig(
            **{**config.__dict__, "mask_consensus_ratio": args.consensus_ratio}
        )
    if args.curvature_threshold is not None:
        config = SceneMapperConfig(
            **{**config.__dict__, "curvature_threshold": args.curvature_threshold}
        )

    run_scene_mapper(config)


if __name__ == "__main__":
    main()
