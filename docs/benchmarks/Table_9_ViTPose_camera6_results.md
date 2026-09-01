# Table 9 — ViTPose-annotated GymPose results for camera angle 3

**Table 9. Classification performance on the ViTPose-annotated GymPose dataset (camera angle 3).**

| Model | Metric | GymPose-18 | GymPose-6 |
|---|---|---:|---:|
| DenseNet121 | Accuracy | 73.98 ± 0.50 | 89.78 ± 0.78 |
|  | Top-5 Acc. | 98.09 ± 0.21 | 100.00 ± 0.00 |
|  | Precision | 75.97 ± 0.59 | 89.41 ± 0.88 |
|  | Recall | 73.98 ± 0.50 | 89.78 ± 0.78 |
| ResNeXt50 | Accuracy | 68.42 ± 1.43 | 84.47 ± 0.46 |
|  | Top-5 Acc. | 96.98 ± 0.15 | 99.98 ± 0.03 |
|  | Precision | 70.78 ± 1.22 | 84.04 ± 0.55 |
|  | Recall | 68.42 ± 1.43 | 84.47 ± 0.46 |
| FT-Transformer | Accuracy | 74.28 ± 0.93 | 90.85 ± 0.52 |
|  | Top-5 Acc. | 98.41 ± 0.12 | 99.90 ± 0.06 |
|  | Precision | 75.25 ± 0.81 | 90.58 ± 0.55 |
|  | Recall | 74.28 ± 0.93 | 90.85 ± 0.52 |
| XGBoost | Accuracy | 77.48 ± 0.73 | 92.56 ± 0.59 |
|  | Top-5 Acc. | 98.22 ± 0.19 | 100.00 ± 0.00 |
|  | Precision | 76.78 ± 0.63 | 92.62 ± 0.63 |
|  | Recall | 77.48 ± 0.73 | 92.56 ± 0.59 |

## Reporting details

- All values are percentages reported as mean ± standard deviation over five runs.
- Precision is weighted precision; recall is weighted recall, matching the metric convention in the reference table.
- Runs use seeds 42–46 and the existing stratified 70/15/15 train/validation/test procedure.
- Pose annotations were produced with ViTPose-H and YOLO11x from camera angle 3.

## Processed dataset

- Source videos: 1,731
- Logical repetitions: 577
- Sampled frames: 16,791
- Retained frames with a pose detection: 16,642
- Excluded zero-detection frames: 149
- Multi-person frames reduced to the highest detection score: 15,246

## Result provenance

The table was compiled from each model's `*_average_results.json` file under:

- `densenet121_18class_5run_results` and `densenet121_6class_5run_results`
- `resnext50_18class_5run_results` and `resnext50_6class_5run_results`
- `fttransformer_18class_5run_results` and `fttransformer_6class_5run_results`
- `xgboost_18class_5run_results` and `xgboost_6class_5run_results`

The processed-data counts come from `output_TCF_3ACI_yolo11x_640px_04threshold/processing_summary_3aci.json`.
