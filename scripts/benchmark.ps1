# Runs raylidar_kitti_eval --compare on both KITTI-360 streets and saves one log per run in $OutputDirectory.
# Summarize the logs with: python python/benchmark_table.py build/benchmark
#
#   scripts/benchmark.ps1 -Mesh4615 <bundle> -Gaussian4615 <bundle> -Mesh1820 <bundle> -Gaussian1820 <bundle>
#   scripts/benchmark.ps1 ... -Runs 5 -ExtraArgs @("--gaussian-blas", "17")
# Run it from the repository root; relative paths resolve against the current directory.
param(
    [Parameter(Mandatory)] [string] $Mesh4615,
    [Parameter(Mandatory)] [string] $Gaussian4615,
    [Parameter(Mandatory)] [string] $Mesh1820,
    [Parameter(Mandatory)] [string] $Gaussian1820,
    [int] $Runs = 5,
    [string] $OutputDirectory = "build/benchmark",
    [string[]] $ExtraArgs = @()
)

$ErrorActionPreference = "Stop"

$root = Split-Path $PSScriptRoot -Parent
$build = Join-Path $root "build/windows-release"
$evaluator = Join-Path $build "raylidar_kitti_eval.exe"
$meshShader = Join-Path $build "shaders/LidarTrace.spv"
$gaussianShader = Join-Path $build "shaders/GaussianTrace.spv"
$sigmaCutoff = "3"
$alphaThreshold = "0.5"

$streets = [ordered]@{
    "4615" = @($Mesh4615, $Gaussian4615)
    "1820" = @($Mesh1820, $Gaussian1820)
}

New-Item -ItemType Directory -Force $OutputDirectory | Out-Null

# Streets alternate within each run, so GPU warm-up and thermal throttling affect both alike.
foreach ($run in 1..$Runs) {
    foreach ($street in $streets.Keys) {
        $meshBundle, $gaussianBundle = $streets[$street]
        $log = Join-Path $OutputDirectory "${street}_$run.txt"
        & $evaluator --compare $meshShader $gaussianShader $meshBundle $gaussianBundle $sigmaCutoff $alphaThreshold `
            @ExtraArgs | Out-File -Encoding utf8 $log
        if ($LASTEXITCODE -ne 0) {
            throw "raylidar_kitti_eval failed for $street, run ${run}: see $log"
        }
    }
    Write-Host "Run $run of $Runs done"
}
