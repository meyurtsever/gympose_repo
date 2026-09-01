#!/usr/bin/env python3
"""Prepare and process the GymPose Camera 6 videos.

This is the multi-angle counterpart of ``process_gymnastics_dataset.py``.
The source dataset stores Camera 6 as ``3.Aci``; ``--angle 3`` therefore
selects the Camera 6 recordings.
It intentionally leaves the source dataset untouched and performs these steps:

1. Select only angle 3 from TCF_DATASET_MULTIPLE_ANGLE.
2. Parse the phase from each video filename and validate that every repetition
   has exactly one video for 1.Bolum, 2.Bolum, and 3.Bolum.
3. Copy the selected videos to a short-path staging directory.
4. Run the same ViTPose-H + YOLO11x configuration used by the original table.
5. Keep the highest-scoring person per frame and create both the 6-class and
   18-class CSV datasets used by the existing training scripts.

The model is loaded once, but it is configured with ``is_video=False`` so each
video frame is inferred independently, matching the original image pipeline
(no SORT tracking between frames).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


CLASS_CONFIG = {
    "Flik_Flak": (0, "TCF Flik Flak", "ff"),
    "Geriye_Toplu_Salto": (1, "TCF Geriye Toplu Salto", "gts"),
    "Geyik_Sicrama": (2, "TCF Geyik Sicrama", "gs"),
    "Makasli_Geyik": (3, "TCF Makasli Geyik", "mg"),
    "Makaslı_Geyik_Yarim_Donuslu": (4, "TCF Makasli Geyik Yarim", "mgy"),
    "Spagat": (5, "TCF Spagat", "sp"),
}

# Raw JPG counts from the original angle-1 TCF_DATASET, normalized to the
# canonical 1.Bolum/2.Bolum/3.Bolum phase names. Sampling these exact quotas
# preserves the original 6-class and 18-class data balance (16,791 frames).
LEGACY_CLASS_PHASE_FRAME_QUOTAS = {
    (0, 1): 407,
    (0, 2): 352,
    (0, 3): 411,
    (1, 1): 436,
    (1, 2): 356,
    (1, 3): 395,
    (2, 1): 589,
    (2, 2): 414,
    (2, 3): 494,
    (3, 1): 2653,
    (3, 2): 1565,
    (3, 3): 2535,
    (4, 1): 1804,
    (4, 2): 1125,
    (4, 3): 1439,
    (5, 1): 682,
    (5, 2): 659,
    (5, 3): 475,
}
LEGACY_SAMPLING_SIGNATURE = "legacy_tcf_16791_capacity_adjusted_v2"

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}


@dataclass
class VideoRecord:
    video_id: str
    source_relative: str
    staged_relative: str
    source_size: int
    source_class_folder: str
    class_id: int
    class_name: str
    class_code: str
    athlete_id: int
    angle_id: int
    repetition_id: int
    phase_id: int
    phase_name: str
    phase_inferred: bool


def ascii_text(value: str) -> str:
    replacements = str.maketrans({
        "ı": "i", "İ": "I", "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G",
        "ü": "u", "Ü": "U", "ö": "o", "Ö": "O", "ç": "c", "Ç": "C",
    })
    return value.translate(replacements)


def parse_labeled_number(value: str, token: str, label: str, source: Path) -> int:
    """Parse numbers such as ``2.sporcu`` and ``7.Hareket`` unambiguously."""
    match = re.search(rf"(\d+)\s*\.\s*{re.escape(token)}\b", ascii_text(value), re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not parse {label} from '{value}' ({source})")
    return int(match.group(1))


def parse_angle(value: str) -> int | None:
    match = re.search(r"(?<!\d)(\d+)\s*\.\s*aci(?:\b|$)", ascii_text(value), re.IGNORECASE)
    return int(match.group(1)) if match else None


def parse_phase(filename: str) -> int | None:
    # Path.stem removes the final .mp4. Some source names still end in artifacts
    # such as '.mp' or 'mp4', so remove those before matching the phase token.
    value = ascii_text(Path(filename).stem).strip()
    value = re.sub(r"(?i)(?:\.?mp4?|\.?mp)+\s*$", "", value).strip()
    match = re.search(r"(?i)([123])\s*\.?\s*b(?:olum)?\s*$", value)
    return int(match.group(1)) if match else None


def discover_records(input_root: Path, stage_dir: Path, angle_id: int) -> list[VideoRecord]:
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input dataset does not exist: {input_root}")

    pending: list[dict[str, Any]] = []
    for source_class, (class_id, class_name, class_code) in CLASS_CONFIG.items():
        class_dir = input_root / source_class
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory is missing: {class_dir}")

        for source in class_dir.rglob("*"):
            if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            relative = source.relative_to(input_root)
            parts = relative.parts
            if len(parts) != 5:
                raise ValueError(
                    "Expected class/athlete/angle/repetition/video structure, "
                    f"but found {len(parts)} levels: {relative}"
                )

            current_angle = parse_angle(parts[2])
            if current_angle != angle_id:
                continue

            athlete_id = parse_labeled_number(parts[1], "sporcu", "athlete", source)
            repetition_id = parse_labeled_number(parts[3], "hareket", "repetition", source)
            pending.append({
                "source": source,
                "source_relative": relative.as_posix(),
                "source_class_folder": source_class,
                "class_id": class_id,
                "class_name": class_name,
                "class_code": class_code,
                "athlete_id": athlete_id,
                "angle_id": current_angle,
                "repetition_id": repetition_id,
                "phase_id": parse_phase(source.name),
                "phase_inferred": False,
            })

    if not pending:
        raise RuntimeError(f"No angle {angle_id} videos were found under {input_root}")

    # Resolve a malformed phase only when the repetition has three videos, two
    # distinct known phases, and exactly one missing phase. This safely handles
    # the observed '6.Bolum', '3.Bmp4.mp4', and missing-Bolum source names.
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for item in pending:
        key = (item["class_id"], item["athlete_id"], item["repetition_id"])
        groups.setdefault(key, []).append(item)

    for key, items in groups.items():
        known = [item["phase_id"] for item in items if item["phase_id"] is not None]
        unknown = [item for item in items if item["phase_id"] is None]
        missing = sorted({1, 2, 3} - set(known))
        if len(items) == 3 and len(unknown) == 1 and len(missing) == 1:
            unknown[0]["phase_id"] = missing[0]
            unknown[0]["phase_inferred"] = True

        phases = [item["phase_id"] for item in items]
        if len(items) != 3 or sorted(phases) != [1, 2, 3]:
            paths = "\n  ".join(item["source_relative"] for item in items)
            raise ValueError(
                f"Invalid phase set for class/athlete/repetition {key}: {phases}\n  {paths}"
            )

    records: list[VideoRecord] = []
    seen_ids: set[str] = set()
    for item in pending:
        phase_id = int(item["phase_id"])
        video_id = (
            f"{item['class_code']}_s{item['athlete_id']:02d}_"
            f"r{item['repetition_id']:02d}_p{phase_id}"
        )
        if video_id in seen_ids:
            raise ValueError(f"Duplicate logical video ID: {video_id}")
        seen_ids.add(video_id)

        staged_path = stage_dir / "videos" / f"{video_id}{item['source'].suffix.lower()}"
        records.append(VideoRecord(
            video_id=video_id,
            source_relative=item["source_relative"],
            staged_relative=staged_path.relative_to(stage_dir).as_posix(),
            source_size=item["source"].stat().st_size,
            source_class_folder=item["source_class_folder"],
            class_id=item["class_id"],
            class_name=item["class_name"],
            class_code=item["class_code"],
            athlete_id=item["athlete_id"],
            angle_id=item["angle_id"],
            repetition_id=item["repetition_id"],
            phase_id=phase_id,
            phase_name=f"{phase_id}.Bolum",
            phase_inferred=item["phase_inferred"],
        ))

    records.sort(key=lambda r: (r.class_id, r.athlete_id, r.repetition_id, r.phase_id))
    return records


def print_inventory(records: list[VideoRecord]) -> None:
    print(f"Selected videos: {len(records)}")
    print(f"Logical repetitions: {len(records) // 3}")
    for _, class_name, _ in CLASS_CONFIG.values():
        count = sum(record.class_name == class_name for record in records)
        print(f"  {class_name}: {count} videos")
    for phase_id in (1, 2, 3):
        count = sum(record.phase_id == phase_id for record in records)
        print(f"  {phase_id}.Bolum: {count} videos")
    inferred = [record for record in records if record.phase_inferred]
    print(f"Inferred malformed phase names: {len(inferred)}")
    for record in inferred:
        print(f"  {record.source_relative} -> {record.phase_name}")


def stage_records(
    records: list[VideoRecord], input_root: Path, stage_dir: Path, force: bool
) -> None:
    videos_dir = stage_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(records, 1):
        source = input_root / Path(record.source_relative)
        destination = stage_dir / Path(record.staged_relative)
        if destination.exists():
            if not force and destination.stat().st_size == record.source_size:
                continue
            if not force:
                raise FileExistsError(
                    f"Staged file differs from source; use --force-restage: {destination}"
                )
        shutil.copy2(source, destination)
        if index % 100 == 0 or index == len(records):
            print(f"Staged {index}/{len(records)} videos")

    manifest = {
        "schema_version": 1,
        "input_root": str(input_root.resolve()),
        "selected_angle": records[0].angle_id,
        "video_count": len(records),
        "records": [asdict(record) for record in records],
    }
    write_json_atomic(stage_dir / "manifest_3aci.json", manifest)


def write_json_atomic(path: Path, payload: Any, encoder: type[json.JSONEncoder] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, cls=encoder)
    os.replace(temporary, path)


def build_legacy_sampling_plan(
    records: list[VideoRecord], stage_dir: Path, cv2_module: Any
) -> dict[str, set[int]]:
    grouped: dict[tuple[int, int], list[VideoRecord]] = {}
    for record in records:
        grouped.setdefault((record.class_id, record.phase_id), []).append(record)

    if set(grouped) != set(LEGACY_CLASS_PHASE_FRAME_QUOTAS):
        missing = sorted(set(LEGACY_CLASS_PHASE_FRAME_QUOTAS) - set(grouped))
        unexpected = sorted(set(grouped) - set(LEGACY_CLASS_PHASE_FRAME_QUOTAS))
        raise ValueError(
            f"Sampling groups do not match legacy quotas; missing={missing}, "
            f"unexpected={unexpected}"
        )

    plan: dict[str, set[int]] = {}
    carried_deficit_by_class: dict[int, int] = {}
    for group_key in sorted(grouped):
        group_records = grouped[group_key]
        capacities: list[int] = []
        for record in group_records:
            source = stage_dir / Path(record.staged_relative)
            capture = cv2_module.VideoCapture(str(source))
            if not capture.isOpened():
                raise IOError(f"Video cannot be opened while planning sampling: {source}")
            try:
                frame_count = int(capture.get(cv2_module.CAP_PROP_FRAME_COUNT))
            finally:
                capture.release()
            if frame_count < 1:
                raise ValueError(f"Video has no reported frames: {source}")
            capacities.append(frame_count)

        requested = LEGACY_CLASS_PHASE_FRAME_QUOTAS[group_key]
        class_id = group_key[0]
        target = requested + carried_deficit_by_class.get(class_id, 0)
        available = sum(capacities)
        if available < target:
            carried_deficit_by_class[class_id] = target - available
            target = available
        else:
            carried_deficit_by_class[class_id] = 0

        # Round-robin allocation keeps videos represented as evenly as their
        # individual frame capacities permit.
        allocations = [0] * len(group_records)
        remaining = target
        while remaining:
            progressed = False
            for index, capacity in enumerate(capacities):
                if remaining == 0:
                    break
                if allocations[index] < capacity:
                    allocations[index] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                raise RuntimeError(f"Could not allocate frame quota for {group_key}")

        for record, frame_count, selected_count in zip(
            group_records, capacities, allocations
        ):
            selected = np.linspace(
                0, frame_count - 1, num=selected_count, dtype=int
            ).tolist()
            if len(set(selected)) != selected_count:
                raise RuntimeError(f"Duplicate sampled frame index for {record.video_id}")
            plan[record.video_id] = set(selected)

        print(
            f"Sampling class/phase {group_key}: requested={requested}, "
            f"selected={target}, available={available}, videos={len(group_records)}"
        )

    planned_total = sum(len(indices) for indices in plan.values())
    expected_total = sum(LEGACY_CLASS_PHASE_FRAME_QUOTAS.values())
    if planned_total != expected_total:
        raise RuntimeError(f"Planned {planned_total} frames, expected {expected_total}")
    print(f"Legacy-matched sampling plan: {planned_total} frames")
    return plan


def valid_cached_result(
    path: Path, record: VideoRecord, sampling_signature: str | None = None
) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return (
            data["video"]["video_id"] == record.video_id
            and data["video"]["source_size"] == record.source_size
            and (
                sampling_signature is None
                or data["configuration"].get("sampling_signature") == sampling_signature
            )
            and data["processed_frame_count"] == len(data["keypoints"])
            and data["processed_frame_count"] == len(data["detection_scores"])
            and data["processed_frame_count"] == len(data["source_frame_indices"])
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def valid_visualization_cache(
    output_dir: Path, record: VideoRecord, sampling_signature: str
) -> bool:
    marker_path = output_dir / "pose_visualizations" / record.video_id / "complete.json"
    if not marker_path.is_file():
        return False
    try:
        with marker_path.open("r", encoding="utf-8") as handle:
            marker = json.load(handle)
        return (
            marker["video_id"] == record.video_id
            and marker["source_size"] == record.source_size
            and marker["sampling_signature"] == sampling_signature
            and marker["image_count"] == marker["processed_frame_count"]
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def run_pose_inference(
    records: list[VideoRecord],
    stage_dir: Path,
    output_dir: Path,
    model_path: Path,
    yolo_path: Path,
    model_name: str,
    yolo_size: int,
    configured_confidence: float,
    frame_step: int,
    sampling_mode: str,
    force: bool,
) -> None:
    import cv2
    from easy_ViTPose.inference import VitInference
    from easy_ViTPose.vit_utils.inference import NumpyEncoder
    from easy_ViTPose.vit_utils.visualization import draw_points_and_skeleton, joints_dict

    results_dir = output_dir / "video_results"
    visualizations_dir = output_dir / "pose_visualizations"
    results_dir.mkdir(parents=True, exist_ok=True)
    visualizations_dir.mkdir(parents=True, exist_ok=True)
    if sampling_mode == "legacy-quota":
        sampling_plan = build_legacy_sampling_plan(records, stage_dir, cv2)
        sampling_signature = LEGACY_SAMPLING_SIGNATURE
    else:
        sampling_plan = None
        sampling_signature = f"frame_step_{frame_step}_v1"

    missing = [
        record for record in records
        if (
            force
            or not valid_cached_result(
                results_dir / f"{record.video_id}.json", record, sampling_signature
            )
            or not valid_visualization_cache(output_dir, record, sampling_signature)
        )
    ]
    if not missing:
        print("All video inference and visualization results are complete; using cache.")
        return

    print("Loading ViTPose-H and YOLO11x once...")
    # is_video=False intentionally preserves independent image inference and
    # disables SORT, matching the original TCF_DATASET image pipeline.
    model = VitInference(
        str(model_path),
        str(yolo_path),
        model_name=model_name,
        det_class="human",
        dataset=None,
        yolo_size=yolo_size,
        is_video=False,
        single_pose=False,
        yolo_step=1,
    )
    joint_definition = joints_dict()[model.dataset]
    keypoint_definition = joint_definition["keypoints"]
    skeleton_edges = joint_definition["skeleton"]

    overall_start = time.time()
    for video_index, record in enumerate(missing, 1):
        source = stage_dir / Path(record.staged_relative)
        result_path = results_dir / f"{record.video_id}.json"
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise IOError(f"Video cannot be opened: {source}")

        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        keypoints: list[Any] = []
        detection_scores: list[Any] = []
        source_frame_indices: list[int] = []
        selected_frame_indices = (
            sampling_plan[record.video_id] if sampling_plan is not None else None
        )
        visualization_dir = visualizations_dir / record.video_id
        visualization_dir.mkdir(parents=True, exist_ok=True)
        visualization_image_count = 0
        source_frame_index = 0
        started = time.time()
        model.reset()
        for stale_image in visualization_dir.glob("frame_*.jpg"):
            stale_image.unlink()
        completion_marker = visualization_dir / "complete.json"
        if completion_marker.exists():
            completion_marker.unlink()
        try:
            while True:
                was_read, frame_bgr = capture.read()
                if not was_read:
                    break
                should_process = (
                    source_frame_index in selected_frame_indices
                    if selected_frame_indices is not None
                    else source_frame_index % frame_step == 0
                )
                if should_process:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frame_keypoints = model.inference(frame_rgb)
                    frame_scores = (
                        model._scores_bbox.copy() if hasattr(model, "_scores_bbox") else {}
                    )
                    keypoints.append(frame_keypoints)
                    detection_scores.append(frame_scores)
                    source_frame_indices.append(source_frame_index)

                    annotated = frame_bgr.copy()
                    selected_points, _ = select_best_person(frame_keypoints, frame_scores)
                    if selected_points is not None:
                        annotated = draw_points_and_skeleton(
                            annotated,
                            np.asarray(selected_points),
                            skeleton_edges,
                            confidence_threshold=0.5,
                        )
                    else:
                        cv2.putText(
                            annotated,
                            "NO POSE DETECTED",
                            (12, 62),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    cv2.putText(
                        annotated,
                        f"{record.video_id} | frame {source_frame_index}",
                        (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    image_path = visualization_dir / f"frame_{source_frame_index:06d}.jpg"
                    if not cv2.imwrite(str(image_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                        raise IOError(f"Annotated frame could not be written: {image_path}")
                    visualization_image_count += 1
                source_frame_index += 1
        finally:
            capture.release()

        if (
            selected_frame_indices is not None
            and len(source_frame_indices) != len(selected_frame_indices)
        ):
            raise ValueError(
                f"Decoded only {len(source_frame_indices)}/"
                f"{len(selected_frame_indices)} planned frames for {record.video_id}"
            )

        payload = {
            "video": asdict(record),
            "configuration": {
                "model_path": str(model_path),
                "yolo_path": str(yolo_path),
                "model_name": model_name,
                "yolo_size": yolo_size,
                "det_class": "human",
                "configured_conf_threshold": configured_confidence,
                "effective_yolo_threshold_from_easy_vitpose": 0.35,
                "frame_step": frame_step,
                "sampling_mode": sampling_mode,
                "sampling_signature": sampling_signature,
                "independent_frame_inference": True,
                "sort_tracking": False,
            },
            "reported_source_frame_count": reported_frames,
            "decoded_source_frame_count": source_frame_index,
            "processed_frame_count": len(keypoints),
            "source_fps": fps,
            "runtime_seconds": time.time() - started,
            "keypoints": keypoints,
            "detection_scores": detection_scores,
            "source_frame_indices": source_frame_indices,
            "skeleton": keypoint_definition,
        }
        write_json_atomic(result_path, payload, NumpyEncoder)
        write_json_atomic(
            visualization_dir / "complete.json",
            {
                "video_id": record.video_id,
                "source_size": record.source_size,
                "frame_step": frame_step,
                "sampling_mode": sampling_mode,
                "sampling_signature": sampling_signature,
                "processed_frame_count": len(keypoints),
                "image_count": visualization_image_count,
                "confidence_threshold": 0.5,
                "selection": "highest_detection_score",
            },
        )
        print(
            f"[{video_index}/{len(missing)}] {record.video_id}: "
            f"{len(keypoints)} frames + JPGs ({time.time() - started:.1f}s)"
        )

    print(f"Pose inference completed in {(time.time() - overall_start) / 60:.1f} minutes")


def select_best_person(
    frame_keypoints: dict[str, list[list[float]]], frame_scores: dict[str, float]
) -> tuple[list[list[float]] | None, bool]:
    valid_ids = [
        person_id
        for person_id, points in frame_keypoints.items()
        if points is not None and len(points) > 0
    ]
    if not valid_ids:
        return None, False

    def score(person_id: Any) -> float:
        value = frame_scores.get(person_id, frame_scores.get(str(person_id), 0.0))
        return float(value)

    best_id = max(valid_ids, key=score)
    return frame_keypoints[best_id], len(valid_ids) > 1


def create_csv_header() -> list[str]:
    header = ["class_id", "class_name", "image_path"]
    for name in KEYPOINT_NAMES:
        header.extend([f"{name}_x", f"{name}_y", f"{name}_conf"])
    return header


def flatten_keypoints(points: list[list[float]], context: str) -> list[float]:
    if len(points) != len(KEYPOINT_NAMES):
        raise ValueError(
            f"Expected {len(KEYPOINT_NAMES)} keypoints, found {len(points)} ({context})"
        )
    return [value for point in points for value in point[:3]]


def create_training_csvs(records: list[VideoRecord], stage_dir: Path, output_dir: Path) -> None:
    csv_6_path = output_dir / "tcf_poses_dataset_vit_3aci_6class.csv"
    csv_18_path = output_dir / "tcf_poses_dataset_vit_3aci_18class.csv"
    header = create_csv_header()

    total_frames = 0
    retained_frames = 0
    zero_detection_frames = 0
    multiple_person_frames = 0
    per_class: dict[str, int] = {name: 0 for _, name, _ in CLASS_CONFIG.values()}
    per_phase: dict[str, int] = {f"{phase}.Bolum": 0 for phase in (1, 2, 3)}

    output_dir.mkdir(parents=True, exist_ok=True)
    with csv_6_path.open("w", newline="", encoding="utf-8") as file_6, csv_18_path.open(
        "w", newline="", encoding="utf-8"
    ) as file_18:
        writer_6 = csv.writer(file_6)
        writer_18 = csv.writer(file_18)
        writer_6.writerow(header)
        writer_18.writerow(header)

        for index, record in enumerate(records, 1):
            result_path = output_dir / "video_results" / f"{record.video_id}.json"
            if not valid_cached_result(result_path, record):
                raise ValueError(f"Missing or invalid inference result: {result_path}")
            with result_path.open("r", encoding="utf-8") as handle:
                result = json.load(handle)

            keypoint_frames = result["keypoints"]
            score_frames = result["detection_scores"]
            if len(keypoint_frames) != len(score_frames):
                raise ValueError(f"Keypoint/score length mismatch: {result_path}")

            source_frame_indices = result["source_frame_indices"]
            if len(keypoint_frames) != len(source_frame_indices):
                raise ValueError(f"Keypoint/source-index length mismatch: {result_path}")

            frame_step = int(result["configuration"]["frame_step"])
            for processed_index, (frame_keypoints, frame_scores) in enumerate(
                zip(keypoint_frames, score_frames)
            ):
                total_frames += 1
                points, was_multiple = select_best_person(frame_keypoints, frame_scores)
                if points is None:
                    zero_detection_frames += 1
                    continue
                if was_multiple:
                    multiple_person_frames += 1

                retained_frames += 1
                per_class[record.class_name] += 1
                per_phase[record.phase_name] += 1
                source_frame = int(source_frame_indices[processed_index])
                frame_reference = (
                    f"{(stage_dir / Path(record.staged_relative)).as_posix()}"
                    f"#frame={source_frame:06d}"
                )
                features = flatten_keypoints(points, f"{record.video_id} frame {source_frame}")

                writer_6.writerow([
                    record.class_id,
                    record.class_name,
                    frame_reference,
                    *features,
                ])

                combined_class_id = record.class_id * 3 + (record.phase_id - 1)
                combined_class_name = f"{record.class_name}_{record.phase_name}"
                writer_18.writerow([
                    combined_class_id,
                    combined_class_name,
                    frame_reference,
                    *features,
                ])

            if index % 100 == 0 or index == len(records):
                print(f"Aggregated {index}/{len(records)} video results")

    mapping_6 = {name: class_id for _, (class_id, name, _) in CLASS_CONFIG.items()}
    mapping_18 = {
        f"{name}_{phase}.Bolum": class_id * 3 + phase - 1
        for _, (class_id, name, _) in CLASS_CONFIG.items()
        for phase in (1, 2, 3)
    }
    write_json_atomic(output_dir / "tcf_poses_dataset_vit_3aci_6class_mapping.json", mapping_6)
    write_json_atomic(output_dir / "tcf_poses_dataset_vit_3aci_18class_mapping.json", mapping_18)

    summary = {
        "paper_camera_id": 6,
        "selected_angle": records[0].angle_id,
        "source_video_count": len(records),
        "logical_repetition_count": len(records) // 3,
        "decoded_and_sampled_frames": total_frames,
        "retained_frames": retained_frames,
        "excluded_zero_detection_frames": zero_detection_frames,
        "multiple_person_frames_reduced_to_best_score": multiple_person_frames,
        "per_class_retained_frames": per_class,
        "per_phase_retained_frames": per_phase,
        "csv_6class": str(csv_6_path),
        "csv_18class": str(csv_18_path),
    }
    write_json_atomic(output_dir / "processing_summary_3aci.json", summary)
    print(f"6-class CSV:  {csv_6_path}")
    print(f"18-class CSV: {csv_18_path}")
    print(f"Retained frames: {retained_frames}; zero detections: {zero_detection_frames}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process GymPose Camera 6 videos (dataset label: 3.Aci)"
    )
    parser.add_argument("--input-root", type=Path, default=Path("TCF_DATASET_MULTIPLE_ANGLE"))
    parser.add_argument("--stage-dir", type=Path, default=Path("TCF_3ACI_STAGE"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output_TCF_3ACI_yolo11x_640px_04threshold"),
    )
    parser.add_argument("--angle", type=int, default=3)
    parser.add_argument("--model-path", type=Path, default=Path("models/vitpose-h-coco_25.pth"))
    parser.add_argument("--yolo-path", type=Path, default=Path("models/yolo11x.pt"))
    parser.add_argument("--model-name", choices=["s", "b", "l", "h"], default="h")
    parser.add_argument("--yolo-size", type=int, default=640)
    parser.add_argument("--conf-threshold", type=float, default=0.4)
    parser.add_argument(
        "--sampling-mode",
        choices=["legacy-quota", "frame-step"],
        default="legacy-quota",
        help="Match the original 16,791-frame class/phase distribution (default).",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Process every Nth frame only when --sampling-mode=frame-step.",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-restage", action="store_true")
    parser.add_argument("--force-inference", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.frame_step < 1:
        raise ValueError("--frame-step must be at least 1")

    input_root = args.input_root.resolve()
    stage_dir = args.stage_dir.resolve()
    output_dir = args.output_dir.resolve()
    model_path = args.model_path.resolve()
    yolo_path = args.yolo_path.resolve()

    records = discover_records(input_root, stage_dir, args.angle)
    print_inventory(records)
    if args.validate_only:
        print("Validation completed; no files were copied and no model was run.")
        return 0

    stage_records(records, input_root, stage_dir, args.force_restage)
    if args.prepare_only:
        print("Preparation completed; pose inference was not run.")
        return 0

    if not model_path.is_file():
        raise FileNotFoundError(f"ViTPose model is missing: {model_path}")
    if not yolo_path.is_file():
        raise FileNotFoundError(f"YOLO model is missing: {yolo_path}")

    run_pose_inference(
        records=records,
        stage_dir=stage_dir,
        output_dir=output_dir,
        model_path=model_path,
        yolo_path=yolo_path,
        model_name=args.model_name,
        yolo_size=args.yolo_size,
        configured_confidence=args.conf_threshold,
        frame_step=args.frame_step,
        sampling_mode=args.sampling_mode,
        force=args.force_inference,
    )
    create_training_csvs(records, stage_dir, output_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed per-video JSON files can be resumed on the next run.")
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
