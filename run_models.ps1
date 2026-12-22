# Baseline and Sat-JEPA model runner. Prepare inputs as described in docs/reproduction.md.
# Usage: .\run_models.ps1 [-Py <python with torch+CUDA>]
param([string]$Py = $(if ($env:SEAGRASS_PY) { $env:SEAGRASS_PY } else { "python" }))
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force datapack\train_logs | Out-Null
$steps = @(
  @("labels",      "scripts\build_labels.py", "burgas", "sozopol", "nesebar"),
  @("composites",  "scripts\composites.py", "burgas", "sozopol", "nesebar"),
  @("rf_features", "scripts\rf_baseline.py"),
  @("rf_maps",     "scripts\rf_experiments.py", "--maps"),
  @("unet",        "scripts\unet_train.py"),
  @("jepa_plain",  "scripts\jepa_plus_train.py", "--plain"),
  @("jepa_plus",   "scripts\jepa_plus_train.py"),
  @("eval",        "scripts\seg_eval.py")
)
foreach ($s in $steps) {
  $log = "datapack\train_logs\$($s[0]).log"
  "=== $($s[0]) start $(Get-Date -Format HH:mm:ss)"
  $stepArgs = $s[1..($s.Length - 1)]
  & $Py -X utf8 -W ignore @stepArgs *> $log
  $exitCode = $LASTEXITCODE
  "=== $($s[0]) exit $exitCode $(Get-Date -Format HH:mm:ss)"
  Get-Content $log -Tail 3
  if ($exitCode -ne 0) {
    throw "Training step $($s[0]) failed. See $log"
  }
}
"ALL_DONE"
