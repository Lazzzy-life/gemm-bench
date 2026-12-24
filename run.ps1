param(
  [string]$Label = 'check',
  [double]$Warmup = 2,
  [int]$Iters = 50,
  [string]$Sizes = '4096,8192'
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

& $py '-W' 'ignore' (Join-Path $root 'gemm_bench.py') `
  '--label' $Label `
  '--warmup-seconds' $Warmup `
  '--iters' $Iters `
  '--sizes' $Sizes
exit $LASTEXITCODE
