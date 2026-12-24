$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

# Check that the Python dependencies are available.
$checkOutput = & $py '-c' 'import torch, pynvml' 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Python dependencies are missing or cannot be imported."
    Write-Host "Install PyTorch (CUDA build) and nvidia-ml-py first; see README.md."
    Write-Host $checkOutput
    exit 1
}

# Detect whether this boot went through the unlock loader.
$label = 'check'
try {
    $boot = (Get-WinEvent -FilterHashtable @{LogName = 'System'; Id = 12} -MaxEvents 1 -ErrorAction Stop).TimeCreated
    $log = Get-Item 'F:\loader.log' -ErrorAction Stop
    $currentBoot = $log.LastWriteTime -gt $boot.AddSeconds(-60)
    $completed = Select-String -Path $log.FullName -Pattern 'SELECTOR RESULT: transaction complete' -Quiet
    if ($currentBoot -and $completed) { $label = 'unlocked' } else { $label = 'locked' }
} catch {
    $label = 'check'
}

Write-Host "============================================================"
Write-Host " FP16 GEMM Benchmark"
Write-Host " Detected boot state: $label"
Write-Host "============================================================"
Write-Host ""

& $py '-W' 'ignore' (Join-Path $root 'gemm_bench.py') `
    '--label' $label `
    '--warmup-seconds' '2' `
    '--iters' '50'
$code = $LASTEXITCODE

Write-Host ""
if ($code -ne 0) {
    Write-Host "Benchmark failed with exit code $code."
} else {
    Write-Host "Result saved: results\$label.json"
}
Write-Host "Reference (N=4096, fp16_fp32_accum): about 40 TFLOPS = locked, about 76 TFLOPS = unlocked."
exit $code
