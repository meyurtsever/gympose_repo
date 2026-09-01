<#
.SYNOPSIS
Runs the reproducible ViTPose experiment for GymPose Camera 6.

.DESCRIPTION
Camera 6 is named 3.Aci in the source dataset. This wrapper
activates the repository conda environment, validates/stages the selected
videos, extracts ViTPose-H keypoints, creates GymPose-6 and GymPose-18 CSVs,
and then runs the four shared five-run classifiers unless training is skipped.

Generated videos, JSON/JPEG pose artifacts, CSVs, checkpoints, and result
directories are excluded from Git by the repository .gitignore.
#>
[CmdletBinding()]
param(
    [switch]$ValidateOnly,
    [switch]$PrepareOnly,
    [switch]$SkipPose,
    [switch]$SkipTraining,
    [string]$RunName = "tcf_3aci_vitpose_results",
    [string]$EasyViTPoseRoot = "",
    [string]$CondaEnvironment = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$gymposeRepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($EasyViTPoseRoot)) {
    $EasyViTPoseRoot = Split-Path -Parent $gymposeRepoRoot
}
if ([string]::IsNullOrWhiteSpace($CondaEnvironment)) {
    $CondaEnvironment = Join-Path $EasyViTPoseRoot ".conda"
}
$repoRoot = $EasyViTPoseRoot
$condaHook = Join-Path $env:LOCALAPPDATA "anaconda3\shell\condabin\conda-hook.ps1"
$expectedPython = Join-Path $CondaEnvironment "python.exe"
$processor = Join-Path $gymposeRepoRoot "preprocessing\process_gymnastics_camera6.py"
$datasetRoot = Join-Path $repoRoot "TCF_DATASET_MULTIPLE_ANGLE"
$stageDirectory = Join-Path $repoRoot "TCF_3ACI_STAGE"
$poseOutput = Join-Path $repoRoot "output_TCF_3ACI_yolo11x_640px_04threshold"

Write-Host "GymPose Camera 6 experiment (source dataset label: 3.Aci)"

if (-not (Test-Path -LiteralPath $condaHook -PathType Leaf)) {
    throw "Conda hook was not found: $condaHook"
}
if (-not (Test-Path -LiteralPath $expectedPython -PathType Leaf)) {
    throw "Project environment was not found: $CondaEnvironment"
}

& $condaHook
conda activate $CondaEnvironment
if ($LASTEXITCODE -ne 0) {
    throw "Could not activate project conda environment: $CondaEnvironment"
}

$activePython = (Get-Command python).Source
if ([IO.Path]::GetFullPath($activePython) -ne [IO.Path]::GetFullPath($expectedPython)) {
    throw "Unexpected Python executable. Expected '$expectedPython', found '$activePython'."
}

Set-Location -LiteralPath $repoRoot

if ($ValidateOnly) {
    & $expectedPython $processor `
        --input-root $datasetRoot `
        --stage-dir $stageDirectory `
        --output-dir $poseOutput `
        --angle 3 `
        --model-path (Join-Path $repoRoot "models\vitpose-h-coco_25.pth") `
        --yolo-path (Join-Path $repoRoot "models\yolo11x.pt") `
        --model-name h `
        --yolo-size 640 `
        --conf-threshold 0.4 `
        --sampling-mode legacy-quota `
        --frame-step 1 `
        --validate-only
    exit $LASTEXITCODE
}

if ($PrepareOnly) {
    & $expectedPython $processor `
        --input-root $datasetRoot `
        --stage-dir $stageDirectory `
        --output-dir $poseOutput `
        --angle 3 `
        --model-path (Join-Path $repoRoot "models\vitpose-h-coco_25.pth") `
        --yolo-path (Join-Path $repoRoot "models\yolo11x.pt") `
        --model-name h `
        --yolo-size 640 `
        --conf-threshold 0.4 `
        --sampling-mode legacy-quota `
        --frame-step 1 `
        --prepare-only
    exit $LASTEXITCODE
}

if (-not $SkipPose) {
    & $expectedPython $processor `
        --input-root $datasetRoot `
        --stage-dir $stageDirectory `
        --output-dir $poseOutput `
        --angle 3 `
        --model-path (Join-Path $repoRoot "models\vitpose-h-coco_25.pth") `
        --yolo-path (Join-Path $repoRoot "models\yolo11x.pt") `
        --model-name h `
        --yolo-size 640 `
        --conf-threshold 0.4 `
        --sampling-mode legacy-quota `
        --frame-step 1
    if ($LASTEXITCODE -ne 0) {
        throw "Pose extraction or CSV generation failed with exit code $LASTEXITCODE."
    }
}

$csv6 = Join-Path $poseOutput "tcf_poses_dataset_vit_3aci_6class.csv"
$csv18 = Join-Path $poseOutput "tcf_poses_dataset_vit_3aci_18class.csv"
if (-not (Test-Path -LiteralPath $csv6 -PathType Leaf)) {
    throw "6-class CSV was not found: $csv6"
}
if (-not (Test-Path -LiteralPath $csv18 -PathType Leaf)) {
    throw "18-class CSV was not found: $csv18"
}

if ($SkipTraining) {
    Write-Host "Pose extraction and CSV generation are complete. Training was skipped."
    exit 0
}

# Existing trainers write to a relative 'results' directory. Run them in an
# isolated working directory so previous experiments can never be overwritten.
$trainingStage = Join-Path $repoRoot ("results\." + $RunName + "_training_stage")
$finalResults = Join-Path $repoRoot ("results\" + $RunName)
if (Test-Path -LiteralPath $trainingStage) {
    throw "Training staging directory already exists: $trainingStage"
}
if (Test-Path -LiteralPath $finalResults) {
    throw "Final result directory already exists: $finalResults"
}
New-Item -ItemType Directory -Path $trainingStage | Out-Null

$models = @(
    @{ Name = "xgboost"; Script = "average_train_xgboost_classifier.py" },
    @{ Name = "resnext50"; Script = "average_train_resnext50_classifier.py" },
    @{ Name = "densenet121"; Script = "average_train_densenet121_classifier.py" },
    @{ Name = "fttransformer"; Script = "average_train_fttransformer_classifier.py" }
)

Push-Location -LiteralPath $trainingStage
try {
    foreach ($model in $models) {
        $scriptPath = Join-Path $PSScriptRoot $model.Script
        & $expectedPython $scriptPath --data $csv6
        if ($LASTEXITCODE -ne 0) {
            throw "$($model.Name) 6-class training failed with exit code $LASTEXITCODE."
        }
    }

    foreach ($model in $models) {
        $scriptPath = Join-Path $PSScriptRoot $model.Script
        & $expectedPython $scriptPath --data $csv18
        if ($LASTEXITCODE -ne 0) {
            throw "$($model.Name) 18-class training failed with exit code $LASTEXITCODE."
        }

        # The legacy detector calls every 7-20 class dataset '20class'. The
        # model really receives 18 class IDs; rename only the output directory,
        # exactly as was done for the previous GymPose table.
        $legacyDirectory = Join-Path $trainingStage ("results\" + $model.Name + "_20class_5run_results")
        $correctDirectory = Join-Path $trainingStage ("results\" + $model.Name + "_18class_5run_results")
        if (-not (Test-Path -LiteralPath $legacyDirectory -PathType Container)) {
            throw "Expected legacy 18-class output was not found: $legacyDirectory"
        }
        Move-Item -LiteralPath $legacyDirectory -Destination $correctDirectory
    }
}
finally {
    Pop-Location
}

$generatedResults = Join-Path $trainingStage "results"
if (-not (Test-Path -LiteralPath $generatedResults -PathType Container)) {
    throw "Training completed without a results directory: $generatedResults"
}
Move-Item -LiteralPath $generatedResults -Destination $finalResults

Write-Host ""
Write-Host "Pipeline complete."
Write-Host "6-class CSV:  $csv6"
Write-Host "18-class CSV: $csv18"
Write-Host "Results:      $finalResults"
