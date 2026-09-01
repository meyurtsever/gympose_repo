# Table 9 — RTMPose-annotated GymPose results for camera angle 3

**Table 9. Classification performance on the RTMPose-annotated GymPose dataset (camera angle 3).**

| Model | Metric | GymPose-18 | GymPose-6 |
|---|---|---:|---:|
| DenseNet121 | Accuracy | 66.19 ± 0.47 | 80.67 ± 1.07 |
|  | Top-5 Acc. | 96.95 ± 0.32 | 99.96 ± 0.05 |
|  | Precision | 65.08 ± 0.51 | 79.33 ± 1.36 |
|  | Recall | 66.19 ± 0.47 | 80.67 ± 1.07 |
| ResNeXt50 | Accuracy | 60.53 ± 1.31 | 77.03 ± 1.07 |
|  | Top-5 Acc. | 95.72 ± 0.34 | 100.00 ± 0.00 |
|  | Precision | 59.25 ± 1.03 | 75.72 ± 1.72 |
|  | Recall | 60.53 ± 1.31 | 77.03 ± 1.07 |
| FT-Transformer | Accuracy | 62.94 ± 0.51 | 77.82 ± 0.83 |
|  | Top-5 Acc. | 94.71 ± 0.67 | 99.80 ± 0.14 |
|  | Precision | 61.81 ± 0.37 | 76.51 ± 0.99 |
|  | Recall | 62.94 ± 0.51 | 77.82 ± 0.83 |
| XGBoost | Accuracy | 64.87 ± 0.58 | 79.94 ± 0.41 |
|  | Top-5 Acc. | 95.01 ± 0.10 | 100.00 ± 0.00 |
|  | Precision | 63.74 ± 0.77 | 79.20 ± 0.59 |
|  | Recall | 64.87 ± 0.58 | 79.94 ± 0.41 |

## Reporting details

- All values are percentages reported as mean ± standard deviation over five runs.
- Precision is weighted precision; recall is weighted recall, matching the metric convention in the reference table.
- Runs use seeds 42–46 and the existing stratified 70/15/15 train/validation/test procedure.
- Each classifier receives 52 raw coordinate features: the x and y coordinates of 26 HALPE keypoints.
- Pose annotations were produced with RTMPose-X at 384×288 resolution using HALPE-26, full-frame top-down inference, and horizontal-flip test-time augmentation.

## Processed dataset

- Camera angle: 3
- Source videos: 1,731
- Logical repetitions: 577
- Selected frames: 16,791
- RTMPose keypoint rows retained: 16,791
- Completed per-video JSON files: 1,731
- Pose-overlay images: 16,791
- GymPose-6 class IDs: 0–5
- GymPose-18 class IDs: 0–17

## Result provenance

The table was compiled from each model's `*_average_results.json` file under this result directory:

- `densenet121_18class_5run_results` and `densenet121_6class_5run_results`
- `resnext50_18class_5run_results` and `resnext50_6class_5run_results`
- `fttransformer_18class_5run_results` and `fttransformer_6class_5run_results`
- `xgboost_18class_5run_results` and `xgboost_6class_5run_results`

The processed-data counts were verified against:

- `micro-action-recognition/mmpose/output/tcf_3aci_rtmpose_halpe26/tcf_pose_keypoints_3aci_6class.csv`
- `micro-action-recognition/mmpose/output/tcf_3aci_rtmpose_halpe26/tcf_pose_keypoints_3aci_18class.csv`
- `micro-action-recognition/mmpose/output/tcf_3aci_rtmpose_halpe26/video_results`
- `micro-action-recognition/mmpose/output/tcf_3aci_rtmpose_halpe26/visualizations`
