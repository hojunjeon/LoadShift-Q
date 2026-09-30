<#
.SYNOPSIS
    LoadShift-Q local setup for Windows: Isaac Lab 3.0 EA (kit-less, Newton/MJWarp) pinned
    at v3.0.0-EA, this package in editable mode, the ANYmal-C source USD, and checks.

.NOTES
    Safe to re-run. Details and troubleshooting: docs/LOCAL_SETUP.md
#>
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$IsaacLab = Join-Path $Root 'vendor\IsaacLab'
$Python = Join-Path $IsaacLab '.venv\Scripts\python.exe'
$AssetDir = Join-Path $Root 'vendor\assets'
$Tag = 'v3.0.0-EA'
$Commit = 'ae37b028ea415c91ea2bc32609efcd759ed2b974'

function Invoke-Native {
    param([string]$File, [string[]]$Arguments)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $File $($Arguments -join ' ')" }
}

Write-Host '[1/6] prerequisites'
foreach ($cmd in 'git', 'uv', 'nvidia-smi') {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found on PATH" }
}
$longPaths = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem').LongPathsEnabled
if ($longPaths -ne 1) { throw 'Windows long-path support is disabled (see docs/LOCAL_SETUP.md)' }

Write-Host "[2/6] Isaac Lab $Tag"
if (-not (Test-Path $IsaacLab)) {
    Invoke-Native git @('-c', 'advice.detachedHead=false', 'clone', '--depth', '1', '--branch', $Tag,
        'https://github.com/isaac-sim/IsaacLab.git', $IsaacLab)
}
$head = (git -C $IsaacLab rev-parse HEAD).Trim()
if ($head -ne $Commit) { throw "vendor/IsaacLab is at $head, expected $Tag ($Commit)" }

Write-Host '[3/6] Isaac Lab environment (uv.lock, --frozen)'
# The tag's uv.lock lags two workspace-member version strings; external pins are unchanged,
# so --frozen installs the locked set without rewriting the vendored lockfile.
Push-Location $IsaacLab
try { Invoke-Native uv @('sync', '--frozen') } finally { Pop-Location }

Write-Host '[4/6] loadshift-q (editable) + test extra'
Invoke-Native uv @('pip', 'install', '--python', $Python, '-e', "$Root[test]")

# Kit-less OpenUSD 25.05 (usd-exchange 2.3.0) is affected by the multi-collider parsing race
# listed in Isaac Lab's known issues; the documented workaround is a single USD worker thread.
$env:PXR_WORK_THREAD_LIMIT = '1'

Write-Host '[5/6] ANYmal-C source USD and payload composition'
# Single-quoted Python only: Windows PowerShell 5.1 drops embedded double quotes on native args.
$fetch = 'import sys; from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR as N, retrieve_file_path as r; ' +
    'print(r(N + ''/Robots/ANYbotics/ANYmal-C/anymal_c.usd'', download_dir=sys.argv[1]))'
$source = (& $Python -c $fetch $AssetDir | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $source)) { throw "ANYmal-C USD download failed: $source" }
Push-Location $Root
try { Invoke-Native $Python @('scripts\build_asset.py', '--source', $source) } finally { Pop-Location }

Write-Host '[6/6] preflight + CPU core tests'
Push-Location $Root
try {
    Invoke-Native $Python @('scripts\preflight.py')
    Invoke-Native $Python @('-m', 'pytest', '-q')
} finally { Pop-Location }

Write-Host "`nDone. Activate with:  . .\scripts\env.ps1"
