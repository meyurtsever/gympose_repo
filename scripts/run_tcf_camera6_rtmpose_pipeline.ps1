<#
.SYNOPSIS
Runs the reproducible RTMPose experiment for GymPose Camera 6.

.DESCRIPTION
Camera 6 is named 3.Aci in the source dataset. This wrapper
uses the frame indices selected by the ViTPose Camera 6 preparation, extracts
RTMPose-X/HALPE-26 keypoints, creates GymPose-6 and GymPose-18 CSVs, and then
runs the same four shared five-run classifiers unless training is skipped.

MMPose paths default to a sibling micro-action-recognition checkout but can be
overridden for another machine with the parameters below.
#>
[CmdletBinding()]
param(
    [switch]$ValidateOnly,
    [switch]$SkipExtraction,
    [switch]$SkipTraining,
    [string]$Device = "cpu",
    [string]$RunName = "tcf_3aci_rtmpose_results",
    [string]$EasyViTPoseRoot = "",
    [string]$MMPoseRoot = "",
    [string]$RTMPoseEnvironment = "",
    [string]$TrainingEnvironment = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$gymposeRepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($EasyViTPoseRoot)) {
    $EasyViTPoseRoot = Split-Path -Parent $gymposeRepoRoot
}
$easyRoot = $EasyViTPoseRoot
$checkoutRoot = Split-Path -Parent $easyRoot
if ([string]::IsNullOrWhiteSpace($MMPoseRoot)) {
    $MMPoseRoot = Join-Path $checkoutRoot "micro-action-recognition\mmpose"
}
if ([string]::IsNullOrWhiteSpace($RTMPoseEnvironment)) {
    $RTMPoseEnvironment = Join-Path $checkoutRoot "micro-action-recognition\.conda"
}
if ([string]::IsNullOrWhiteSpace($TrainingEnvironment)) {
    $TrainingEnvironment = Join-Path $easyRoot ".conda"
}
$condaHook = Join-Path $env:LOCALAPPDATA "anaconda3\shell\condabin\conda-hook.ps1"
$extractor = Join-Path $gymposeRepoRoot "preprocessing\extract_rtmpose_camera6.py"
$manifest = Join-Path $easyRoot "TCF_3ACI_STAGE\manifest_3aci.json"
$stageDirectory = Join-Path $easyRoot "TCF_3ACI_STAGE"
$vitposeVideoResults = Join-Path $easyRoot "output_TCF_3ACI_yolo11x_640px_04threshold\video_results"
$poseOutput = Join-Path $MMPoseRoot "output\tcf_3aci_rtmpose_halpe26"
$csv6 = Join-Path $poseOutput "tcf_pose_keypoints_3aci_6class.csv"
$csv18 = Join-Path $poseOutput "tcf_pose_keypoints_3aci_18class.csv"
$expectedRows = 16791

function Activate-ProjectEnvironment {
    param(
        [Parameter(Mandatory = $true)][string]$EnvironmentPath
    )
    $expectedPython = Join-Path $EnvironmentPath "python.exe"
    if (-not (Test-Path -LiteralPath $expectedPython -PathType Leaf)) {
        throw "Project environment was not found: $EnvironmentPath"
    }
    conda activate $EnvironmentPath
    if ($LASTEXITCODE -ne 0) {
        throw "Could not activate conda environment: $EnvironmentPath"
    }
    $activePython = (Get-Command python).Source
    if ([IO.Path]::GetFullPath($activePython) -ne [IO.Path]::GetFullPath($expectedPython)) {
        throw "Unexpected Python. Expected '$expectedPython', found '$activePython'."
    }
    return $expectedPython
}

if (-not (Test-Path -LiteralPath $condaHook -PathType Leaf)) {
    throw "Conda hook was not found: $condaHook"
}
if (-not (Test-Path -LiteralPath $MMPoseRoot -PathType Container)) {
    throw "MMPose repository was not found: $MMPoseRoot"
}
if (-not (Test-Path -LiteralPath $extractor -PathType Leaf)) {
    throw "Updated RTMPose extractor was not found: $extractor"
}

. $condaHook
$rtmposePython = Activate-ProjectEnvironment -EnvironmentPath $RTMPoseEnvironment
Set-Location -LiteralPath $MMPoseRoot

Write-Host "GymPose Camera 6 experiment (source dataset label: 3.Aci)"

$extractArguments = @(
    $extractor,
    "--manifest", $manifest,
    "--stage-dir", $stageDirectory,
    "--vitpose-results", $vitposeVideoResults,
    "--output-dir", $poseOutput,
    "--device", $Device
)

if ($ValidateOnly) {
    & $rtmposePython @extractArguments --validate-only
    exit $LASTEXITCODE
}

if (-not $SkipExtraction) {
    & $rtmposePython @extractArguments
    if ($LASTEXITCODE -ne 0) {
        throw "RTMPose extraction failed with exit code $LASTEXITCODE."
    }
}

foreach ($csvPath in @($csv6, $csv18)) {
    if (-not (Test-Path -LiteralPath $csvPath -PathType Leaf)) {
        throw "Expected CSV was not found: $csvPath"
    }
    $rowCount = (Get-Content -LiteralPath $csvPath | Measure-Object -Line).Lines - 1
    if ($rowCount -ne $expectedRows) {
        throw "Expected $expectedRows rows in '$csvPath', found $rowCount."
    }
}

$classIds6 = @(Import-Csv -LiteralPath $csv6 | Select-Object -ExpandProperty class_id -Unique)
$classIds18 = @(Import-Csv -LiteralPath $csv18 | Select-Object -ExpandProperty class_id -Unique)
if ($classIds6.Count -ne 6) {
    throw "6-class CSV contains $($classIds6.Count) distinct class IDs."
}
if ($classIds18.Count -ne 18) {
    throw "18-class CSV contains $($classIds18.Count) distinct class IDs."
}

if ($SkipTraining) {
    Write-Host "RTMPose extraction and CSV validation are complete. Training was skipped."
    exit 0
}

$easyPython = Activate-ProjectEnvironment -EnvironmentPath $TrainingEnvironment
$trainingStage = Join-Path $easyRoot ("results\." + $RunName + "_training_stage")
$finalResults = Join-Path $easyRoot ("results\" + $RunName)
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
        & $easyPython $scriptPath --data $csv6
        if ($LASTEXITCODE -ne 0) {
            throw "$($model.Name) 6-class training failed with exit code $LASTEXITCODE."
        }
    }

    foreach ($model in $models) {
        $scriptPath = Join-Path $PSScriptRoot $model.Script
        & $easyPython $scriptPath --data $csv18
        if ($LASTEXITCODE -ne 0) {
            throw "$($model.Name) 18-class training failed with exit code $LASTEXITCODE."
        }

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
Write-Host "RTMPose 3rd-angle pipeline complete."
Write-Host "6-class CSV:  $csv6"
Write-Host "18-class CSV: $csv18"
Write-Host "Results:      $finalResults"
