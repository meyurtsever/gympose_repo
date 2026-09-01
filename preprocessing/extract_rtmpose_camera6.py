#!/usr/bin/env python3
"""RTMPose-X/HALPE26 extraction for the selected GymPose Camera 6 frames.

Camera 6 is stored as ``3.Aci`` in the source dataset. The
legacy ``3aci`` output names are retained so completed runs remain resumable.

The pose settings intentionally match ``tcf_rtmpose_extraction.py``:
full-frame top-down inference, RTMPose-X 384x288, HALPE-26, horizontal
flip TTA, and confidence-weighted coordinate averaging.  Frame indices are
not sampled again; they are read from the completed ViTPose per-video JSONs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


os.environ["MMCV_WITH_OPS"] = "0"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

POSE_CONFIG = Path(
    "configs/body_2d_keypoint/rtmpose/body8/"
    "rtmpose-x_8xb256-700e_body8-halpe26-384x288.py"
)
POSE_CHECKPOINT = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-"
    "7fb6e239_20230606.pth"
)
DET_CONFIG = Path(
    "projects/rtmpose/yolox/humanart/yolox_x_8xb8-300e_humanart.py"
)
DET_CHECKPOINT = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "yolox_x_8xb8-300e_humanart-a39d44ed.pth"
)
KPT_THR = 0.55
EXPECTED_ANGLE = 3
EXPECTED_VIDEOS = 1731
EXPECTED_FRAMES = 16791
EXPECTED_SAMPLING_SIGNATURE = "legacy_tcf_16791_capacity_adjusted_v2"
EXTRACTION_SIGNATURE = "rtmpose_x_halpe26_384x288_fullframe_flip_tta_v1"

HALPE26_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe",
    "right_small_toe", "left_heel", "right_heel",
]

# Preserve the class order used by the previous RTMPose experiment.  Its last
# two IDs differ from the newer ViTPose manifest order.
CLASS_BY_CODE = {
    "ff": (0, "TCF Flik Flak"),
    "gts": (1, "TCF Geriye Toplu Salto"),
    "gs": (2, "TCF Geyik Sicrama"),
    "mg": (3, "TCF Makasli Geyik"),
    "sp": (4, "TCF Spagat"),
    "mgy": (5, "TCF_Makasli_Geyik_Yarim"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract RTMPose HALPE-26 keypoints from the TCF 3rd angle"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--vitpose-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--skip-detector-init",
        action="store_true",
        help="Skip initialization of the legacy, unused YOLOX detector",
    )
    parser.add_argument(
        "--skip-visualizations",
        action="store_true",
        help="Do not write pose-overlay JPG files",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def validate_and_load_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    for label, path, kind in (
        ("manifest", args.manifest, "file"),
        ("stage directory", args.stage_dir, "dir"),
        ("ViTPose video-results directory", args.vitpose_results, "dir"),
    ):
        exists = path.is_file() if kind == "file" else path.is_dir()
        if not exists:
            raise FileNotFoundError(f"Missing {label}: {path}")

    manifest = read_json(args.manifest)
    records = manifest.get("records")
    if manifest.get("selected_angle") != EXPECTED_ANGLE:
        raise ValueError(
            f"Expected selected_angle={EXPECTED_ANGLE}, got "
            f"{manifest.get('selected_angle')!r}"
        )
    if not isinstance(records, list) or len(records) != EXPECTED_VIDEOS:
        raise ValueError(
            f"Expected {EXPECTED_VIDEOS} manifest records, got "
            f"{len(records) if isinstance(records, list) else type(records).__name__}"
        )

    plan: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_frames = 0
    class_frame_counts = {code: 0 for code in CLASS_BY_CODE}

    for record in records:
        video_id = str(record.get("video_id", ""))
        if not video_id or video_id in seen_ids:
            raise ValueError(f"Invalid or duplicate video_id: {video_id!r}")
        seen_ids.add(video_id)

        if int(record.get("angle_id", -1)) != EXPECTED_ANGLE:
            raise ValueError(f"{video_id}: expected angle 3")
        class_code = str(record.get("class_code", ""))
        if class_code not in CLASS_BY_CODE:
            raise ValueError(f"{video_id}: unknown class_code {class_code!r}")
        phase_source_id = int(record.get("phase_id", -1))
        if phase_source_id not in (1, 2, 3):
            raise ValueError(f"{video_id}: invalid phase_id {phase_source_id}")
        phase_id = phase_source_id - 1
        phase_name = f"{phase_source_id}.Bolum"

        video_path = args.stage_dir / str(record["staged_relative"])
        if not video_path.is_file():
            raise FileNotFoundError(f"{video_id}: staged video missing: {video_path}")
        expected_size = int(record.get("source_size", -1))
        if expected_size >= 0 and video_path.stat().st_size != expected_size:
            raise ValueError(
                f"{video_id}: staged video size differs from manifest "
                f"({video_path.stat().st_size} != {expected_size})"
            )

        sampling_path = args.vitpose_results / f"{video_id}.json"
        if not sampling_path.is_file():
            raise FileNotFoundError(f"{video_id}: ViTPose result missing: {sampling_path}")
        sampling = read_json(sampling_path)
        if sampling.get("video", {}).get("video_id") != video_id:
            raise ValueError(f"{video_id}: video ID mismatch in {sampling_path}")
        signature = sampling.get("configuration", {}).get("sampling_signature")
        if signature != EXPECTED_SAMPLING_SIGNATURE:
            raise ValueError(
                f"{video_id}: unexpected sampling signature {signature!r}"
            )
        indices = sampling.get("source_frame_indices")
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"{video_id}: source_frame_indices is empty or invalid")
        indices = [int(value) for value in indices]
        if indices != sorted(set(indices)) or indices[0] < 0:
            raise ValueError(f"{video_id}: frame indices must be sorted and unique")
        if int(sampling.get("processed_frame_count", -1)) != len(indices):
            raise ValueError(f"{video_id}: processed-frame count does not match indices")

        class_id, class_name = CLASS_BY_CODE[class_code]
        item = dict(record)
        item.update(
            {
                "video_path": video_path,
                "source_frame_indices": indices,
                "class_id_rtmpose": class_id,
                "class_name_rtmpose": class_name,
                "phase_id_rtmpose": phase_id,
                "phase_name_rtmpose": phase_name,
                "combined_class_id": class_id * 3 + phase_id,
            }
        )
        plan.append(item)
        total_frames += len(indices)
        class_frame_counts[class_code] += len(indices)

    if total_frames != EXPECTED_FRAMES:
        raise ValueError(
            f"Expected {EXPECTED_FRAMES} selected frames, got {total_frames}"
        )

    print("Validation passed.")
    print(f"  Angle: {EXPECTED_ANGLE}")
    print(f"  Videos: {len(plan)}")
    print(f"  Selected frames: {total_frames}")
    print(f"  Sampling signature: {EXPECTED_SAMPLING_SIGNATURE}")
    for code, count in class_frame_counts.items():
        class_id, class_name = CLASS_BY_CODE[code]
        print(f"  Class {class_id}: {class_name} -> {count} frames")
    return plan


def csv_headers(include_phase: bool) -> list[str]:
    headers = ["image_path", "class_name", "class_id"]
    if include_phase:
        headers.extend(["phase_name", "phase_id", "combined_class_id"])
    headers.extend(["player_name", "image_width", "image_height"])
    for index, name in enumerate(HALPE26_KEYPOINTS):
        prefix = f"kpt_{index:02d}_{name}"
        headers.extend(
            [f"{prefix}_x", f"{prefix}_y", f"{prefix}_x_norm",
             f"{prefix}_y_norm", f"{prefix}_conf"]
        )
    return headers


def frame_row(item: dict[str, Any], frame: dict[str, Any], include_phase: bool) -> list[Any]:
    if include_phase:
        combined_id = int(item["combined_class_id"])
        combined_name = (
            f"{item['class_name_rtmpose']}_{item['phase_name_rtmpose']}"
        )
        row: list[Any] = [
            frame["image_path"], combined_name, combined_id,
            item["phase_name_rtmpose"], item["phase_id_rtmpose"], combined_id,
        ]
    else:
        row = [
            frame["image_path"], item["class_name_rtmpose"],
            item["class_id_rtmpose"],
        ]
    row.extend([frame["player_name"], frame["image_width"], frame["image_height"]])
    for keypoint, normalized, score in zip(
        frame["keypoints"], frame["keypoints_norm"], frame["scores"]
    ):
        row.extend(
            [keypoint[0], keypoint[1], normalized[0], normalized[1], score]
        )
    return row


def cache_matches(item: dict[str, Any], payload: dict[str, Any]) -> bool:
    return bool(
        payload.get("complete") is True
        and payload.get("video", {}).get("video_id") == item["video_id"]
        and payload.get("configuration", {}).get("extraction_signature")
        == EXTRACTION_SIGNATURE
        and payload.get("source_frame_indices") == item["source_frame_indices"]
        and len(payload.get("frames", [])) == len(item["source_frame_indices"])
    )


def valid_cache(item: dict[str, Any], cache_dir: Path) -> dict[str, Any] | None:
    path = cache_dir / f"{item['video_id']}.json"
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    return payload if cache_matches(item, payload) else None


def write_csv_files(
    plan: list[dict[str, Any]], cache_dir: Path, csv6: Path, csv18: Path
) -> tuple[int, int]:
    csv6.parent.mkdir(parents=True, exist_ok=True)
    tmp6 = csv6.with_suffix(csv6.suffix + ".tmp")
    tmp18 = csv18.with_suffix(csv18.suffix + ".tmp")
    rows = 0
    cached_videos = 0
    with (
        tmp6.open("w", encoding="utf-8", newline="") as handle6,
        tmp18.open("w", encoding="utf-8", newline="") as handle18,
    ):
        writer6 = csv.writer(handle6)
        writer18 = csv.writer(handle18)
        writer6.writerow(csv_headers(False))
        writer18.writerow(csv_headers(True))
        for item in plan:
            payload = valid_cache(item, cache_dir)
            if payload is None:
                continue
            cached_videos += 1
            for frame in payload["frames"]:
                writer6.writerow(frame_row(item, frame, False))
                writer18.writerow(frame_row(item, frame, True))
                rows += 1
    os.replace(tmp6, csv6)
    os.replace(tmp18, csv18)
    return cached_videos, rows


def append_video_csv(
    item: dict[str, Any], frames: Iterable[dict[str, Any]], csv6: Path, csv18: Path
) -> None:
    with (
        csv6.open("a", encoding="utf-8", newline="") as handle6,
        csv18.open("a", encoding="utf-8", newline="") as handle18,
    ):
        writer6 = csv.writer(handle6)
        writer18 = csv.writer(handle18)
        for frame in frames:
            writer6.writerow(frame_row(item, frame, False))
            writer18.writerow(frame_row(item, frame, True))
        handle6.flush()
        handle18.flush()


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def infer_pose(frame: np.ndarray, pose_model: Any, inference_topdown: Any) -> dict[str, Any] | None:
    height, width = frame.shape[:2]
    bbox = np.array([[0, 0, width, height]], dtype=np.float32)
    original = inference_topdown(pose_model, frame, bbox, bbox_format="xyxy")
    flipped_frame = cv2.flip(frame, 1)
    flipped = inference_topdown(pose_model, flipped_frame, bbox, bbox_format="xyxy")
    if not original or not flipped:
        return None

    keypoints_original = to_numpy(original[0].pred_instances.keypoints[0])
    scores_original = to_numpy(original[0].pred_instances.keypoint_scores[0])
    keypoints_flipped = to_numpy(flipped[0].pred_instances.keypoints[0])
    scores_flipped = to_numpy(flipped[0].pred_instances.keypoint_scores[0])
    keypoints_flipped[:, 0] = width - keypoints_flipped[:, 0]

    weight_original = float(np.mean(scores_original))
    weight_flipped = float(np.mean(scores_flipped))
    total_weight = weight_original + weight_flipped
    if total_weight > 0.0:
        keypoints = (
            keypoints_original * weight_original
            + keypoints_flipped * weight_flipped
        ) / total_weight
        scores = (scores_original + scores_flipped) / 2.0
    else:
        keypoints = keypoints_original
        scores = scores_original

    if keypoints.shape != (26, 2) or scores.shape != (26,):
        raise ValueError(
            f"Unexpected HALPE-26 output shapes: {keypoints.shape}, {scores.shape}"
        )
    normalized = keypoints.copy()
    normalized[:, 0] /= width
    normalized[:, 1] /= height
    original[0].pred_instances.keypoints[0] = keypoints
    original[0].pred_instances.keypoint_scores[0] = scores
    return {
        "keypoints": keypoints,
        "keypoints_norm": normalized,
        "scores": scores,
        "image_width": width,
        "image_height": height,
        "pose_results": original[0],
    }


def write_visualization(
    visualizer: Any, frame: np.ndarray, pose_result: Any, output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visualizer.add_datasample(
        "result",
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        data_sample=pose_result,
        draw_gt=False,
        draw_bbox=False,
        kpt_thr=KPT_THR,
        show_kpt_idx=False,
        skeleton_style="mmpose",
        show=False,
        out_file=str(output_path),
    )


def initialize_models(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    sys.path.insert(0, str(Path.cwd()))
    from mmpose.apis import inference_topdown, init_model
    from mmpose.registry import VISUALIZERS

    if not args.skip_detector_init:
        try:
            from mmdet.apis import init_detector
            import mmengine

            mmengine.init_default_scope("mmdet")
            print("Initializing legacy YOLOX detector (kept for experiment parity)...")
            _detector = init_detector(
                str(DET_CONFIG), DET_CHECKPOINT, device=args.device
            )
            print("  Detector initialized; extraction remains full-frame pose-only.")
        except (ImportError, Exception) as error:
            print(f"  Detector initialization unavailable: {error}")
            print("  Continuing with the same full-frame pose-only inference.")

    print("Initializing RTMPose-X HALPE-26...")
    pose_model = init_model(str(POSE_CONFIG), POSE_CHECKPOINT, device=args.device)
    visualizer = VISUALIZERS.build(pose_model.cfg.visualizer)
    visualizer.set_dataset_meta(pose_model.dataset_meta, skeleton_style="mmpose")
    return pose_model, visualizer, inference_topdown


def process_video(
    item: dict[str, Any], pose_model: Any, visualizer: Any,
    inference_topdown: Any, vis_root: Path, skip_visualizations: bool,
) -> dict[str, Any]:
    target_indices = item["source_frame_indices"]
    targets = set(target_indices)
    final_index = target_indices[-1]
    capture = cv2.VideoCapture(str(item["video_path"]))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {item['video_path']}")

    frames: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    decoded = 0
    try:
        while decoded <= final_index:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index = decoded
            decoded += 1
            if frame_index not in targets:
                continue
            try:
                result = infer_pose(frame, pose_model, inference_topdown)
                if result is None:
                    raise RuntimeError("RTMPose returned no pose")
                image_path = (
                    f"{item['video_path'].resolve().as_posix()}#frame={frame_index:06d}"
                )
                frame_result = {
                    "frame_index": frame_index,
                    "image_path": image_path,
                    "player_name": f"{item['athlete_id']}.sporcu",
                    "image_width": int(result["image_width"]),
                    "image_height": int(result["image_height"]),
                    "keypoints": result["keypoints"].astype(float).tolist(),
                    "keypoints_norm": result["keypoints_norm"].astype(float).tolist(),
                    "scores": result["scores"].astype(float).tolist(),
                }
                frames.append(frame_result)
                if not skip_visualizations:
                    vis_path = (
                        vis_root / item["video_id"]
                        / f"frame_{frame_index:06d}_pose.jpg"
                    )
                    try:
                        write_visualization(
                            visualizer, frame, result["pose_results"], vis_path
                        )
                    except Exception as error:
                        print(
                            f"  Warning: visualization failed for "
                            f"{item['video_id']} frame {frame_index}: {error}"
                        )
            except Exception as error:
                failures.append({"frame_index": frame_index, "error": str(error)})
    finally:
        capture.release()

    received = [frame["frame_index"] for frame in frames]
    missing = sorted(targets.difference(received).difference(
        failure["frame_index"] for failure in failures
    ))
    failures.extend(
        {"frame_index": index, "error": "selected frame was not decoded"}
        for index in missing
    )
    return {
        "schema_version": 1,
        "complete": not failures and len(frames) == len(target_indices),
        "video": {
            key: value for key, value in item.items()
            if key not in {"video_path", "source_frame_indices"}
        },
        "configuration": {
            "extraction_signature": EXTRACTION_SIGNATURE,
            "pose_config": str(POSE_CONFIG),
            "pose_checkpoint": POSE_CHECKPOINT,
            "device": str(pose_model.data_preprocessor.device),
            "flip_test": True,
            "full_frame_bbox": True,
            "kpt_threshold_visualization": KPT_THR,
            "source_sampling_signature": EXPECTED_SAMPLING_SIGNATURE,
        },
        "source_frame_indices": target_indices,
        "decoded_until_frame": decoded - 1,
        "frames": frames,
        "failures": failures,
    }


def write_mappings(output_dir: Path) -> None:
    mapping6 = {name: class_id for class_id, name in CLASS_BY_CODE.values()}
    mapping18: dict[str, int] = {}
    for class_id, class_name in CLASS_BY_CODE.values():
        for phase_id in range(3):
            mapping18[f"{class_name}_{phase_id + 1}.Bolum"] = class_id * 3 + phase_id
    atomic_json(output_dir / "tcf_pose_keypoints_3aci_6class_mapping.json", mapping6)
    atomic_json(output_dir / "tcf_pose_keypoints_3aci_18class_mapping.json", mapping18)


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def main() -> int:
    args = parse_args()
    plan = validate_and_load_plan(args)
    if args.validate_only:
        print("No inference or training was started.")
        return 0

    if not POSE_CONFIG.is_file():
        raise FileNotFoundError(
            f"Run this script from the MMPose repository root; missing {POSE_CONFIG}"
        )

    output_dir = args.output_dir.resolve()
    cache_dir = output_dir / "video_results"
    vis_root = output_dir / "visualizations"
    csv6 = output_dir / "tcf_pose_keypoints_3aci_6class.csv"
    csv18 = output_dir / "tcf_pose_keypoints_3aci_18class.csv"
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_mappings(output_dir)

    cached_videos, cached_rows = write_csv_files(plan, cache_dir, csv6, csv18)
    print(
        f"Resume scan: {cached_videos}/{len(plan)} complete videos, "
        f"{cached_rows}/{EXPECTED_FRAMES} CSV rows rebuilt."
    )

    if cached_videos == len(plan):
        pose_model = visualizer = inference_topdown = None
    else:
        pose_model, visualizer, inference_topdown = initialize_models(args)

    for position, item in enumerate(plan, start=1):
        cached = valid_cache(item, cache_dir)
        if cached is not None:
            print(
                f"[{position}/{len(plan)}] {item['video_id']}: "
                f"{len(cached['frames'])} frames (resumed)"
            )
            continue

        started = time.perf_counter()
        payload = process_video(
            item, pose_model, visualizer, inference_topdown, vis_root,
            args.skip_visualizations,
        )
        cache_path = cache_dir / f"{item['video_id']}.json"
        atomic_json(cache_path, payload)
        elapsed = time.perf_counter() - started
        if not payload["complete"]:
            print(
                f"[{position}/{len(plan)}] {item['video_id']}: FAILED "
                f"({len(payload['failures'])} frame errors, {elapsed:.1f}s)"
            )
            raise RuntimeError(
                f"Incomplete video result written to {cache_path}; rerun retries it"
            )
        append_video_csv(item, payload["frames"], csv6, csv18)
        print(
            f"[{position}/{len(plan)}] {item['video_id']}: "
            f"{len(payload['frames'])} frames ({elapsed:.1f}s)"
        )

    # A final deterministic rebuild removes any possibility of duplicate or
    # partially appended rows after an interrupted earlier run.
    complete_videos, complete_rows = write_csv_files(plan, cache_dir, csv6, csv18)
    rows6 = count_csv_rows(csv6)
    rows18 = count_csv_rows(csv18)
    if (
        complete_videos != EXPECTED_VIDEOS
        or complete_rows != EXPECTED_FRAMES
        or rows6 != EXPECTED_FRAMES
        or rows18 != EXPECTED_FRAMES
    ):
        raise RuntimeError(
            "Final integrity check failed: "
            f"videos={complete_videos}, cache_rows={complete_rows}, "
            f"csv6={rows6}, csv18={rows18}"
        )

    print("RTMPose extraction complete.")
    print(f"  6-class CSV: {csv6} ({rows6} rows)")
    print(f"  18-class CSV: {csv18} ({rows18} rows)")
    print(f"  Per-video JSON: {cache_dir}")
    if not args.skip_visualizations:
        print(f"  Pose overlays: {vis_root}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed per-video JSON files remain resumable.")
        raise SystemExit(130)
