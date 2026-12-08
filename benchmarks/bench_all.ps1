# bench_all.ps1 - one harness for the key XENO/XPv4 benches (TOP10.md aspect 4).
#
# Runs each bench in a fixed order, with the HF upload pinned to Idle so it
# cannot skew timings, and prints one summary line per bench. The scripts
# themselves take medians of repetitions; this harness only standardizes the
# window and the record. Deterministic checks (ratios, argmax, roundtrips) are
# the trustworthy outputs; timings swing 1.3-2x with machine state.
#
# Usage: powershell -File bench_all.ps1 [-Quick]
#   -Quick runs only the fast (< ~30 s) benches.

param([switch]$Quick)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:PYTHONPATH = Split-Path $PSScriptRoot -Parent

# pin the HF upload to Idle for the whole run, restore afterwards
$upload = Get-Process python -ErrorAction SilentlyContinue |
    Where-Object { $_.StartTime -lt (Get-Date).AddMinutes(-10) } | Select-Object -First 1
if ($upload) { try { $upload.PriorityClass = 'Idle' } catch {} }

$benches = @(
    @{ name = "codec race (XENO vs zstd/zlib/lzma)"; cmd = "python bench_codecs.py"; quick = $true },
    @{ name = "SPEAR refit frontier";             cmd = "python bench_spear_refit.py"; quick = $true },
    @{ name = "fused SiLU kernel (AVX2)";         cmd = ".\bench_silu_kernel.exe"; quick = $true },
    @{ name = "hierarchical pursuit (C)";         cmd = ".\bench_hier_pursuit.exe"; quick = $false },
    @{ name = "index compression (1M)";           cmd = ".\bench_index_compress.exe 20"; quick = $false },
    @{ name = "XPv4 1M retrieval";                cmd = "python ..\real-kv-validation\test_xpv4_1m.py 20"; quick = $false },
    @{ name = "XPv4 manifold robustness";         cmd = "python ..\real-kv-validation\test_xpv4_manifold.py 20"; quick = $false },
    @{ name = "XPv4 rotation privacy";            cmd = "python ..\real-kv-validation\test_xpv4_rotation.py 20"; quick = $false },
    @{ name = "XPv4 batch amortization";          cmd = "python ..\real-kv-validation\test_xpv4_batch.py 20"; quick = $false },
    @{ name = "symreg residual pursuit";          cmd = "python bench_symreg_omp.py 10"; quick = $true }
)

$results = @()
foreach ($b in $benches) {
    if ($Quick -and -not $b.quick) { continue }
    Write-Host ("=== {0}" -f $b.name) -ForegroundColor Cyan
    $t0 = Get-Date
    $out = Invoke-Expression $b.cmd 2>&1
    $dt = ((Get-Date) - $t0).TotalSeconds
    $ok = $LASTEXITCODE -eq 0 -or $LASTEXITCODE -eq $null
    $out | Select-Object -Last 4 | ForEach-Object { "    $_" }
    $results += [pscustomobject]@{ bench = $b.name; ok = $ok; secs = [math]::Round($dt, 1) }
}

if ($upload) { try { $upload.PriorityClass = 'Normal' } catch {} }

Write-Host "`n--- summary ---" -ForegroundColor Cyan
$results | Format-Table -AutoSize | Out-String | Write-Host
$failed = @($results | Where-Object { -not $_.ok }).Count
Write-Host ("{0}/{1} benches ok" -f ($results.Count - $failed), $results.Count)
exit $failed
