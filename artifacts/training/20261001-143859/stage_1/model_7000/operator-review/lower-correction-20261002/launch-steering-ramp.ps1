# Diagnostic preparation only; parent owns the sequential GPU launch decision.
param(
    [Parameter(Mandatory=$true)][ValidateSet('baseline','ramp')][string]$Mode,
    [Parameter(Mandatory=$true)][string]$CodeLabel,
    [string]$ExecutionId = '',
    [string]$ReferenceRun = '',
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
if (-not $ExecutionId) { $ExecutionId = 'steering-' + $Mode + '-' + (Get-Date -Format 'yyyyMMdd-HHmmss') }
if ($ExecutionId -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$' -or $ExecutionId.Contains('..')) {
    throw 'ExecutionId must be a simple directory name without traversal'
}
if ($Mode -eq 'ramp' -and -not $ReferenceRun) { throw 'Ramp requires the completed whole READY baseline ReferenceRun' }
$RepoPath = 'C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q'
$WorkspacePath = 'C:\Users\SSAFY\Documents\Codex\2026-10-02\task-3'
$GpuPython = Join-Path $RepoPath 'vendor\IsaacLab\.venv\Scripts\python.exe'
$RunnerPath = Join-Path $WorkspacePath 'diagnostic_steering_ramp.py'
$DiagnosticPath = Join-Path $RepoPath ('runs\delivery\20261001-143859\diagnostics\' + $ExecutionId)
$ProgramArgs = @('-B', $RunnerPath, '--repo', $RepoPath,
                 '--checkpoint', (Join-Path $RepoPath 'runs\delivery\20261001-143859\stage_1\model_7000\model_7000.pt'),
                 '--source-evidence', (Join-Path $RepoPath 'runs\delivery\20261001-143859\stage_1\model_7000\full-sweep'),
                 '--run', $DiagnosticPath,
                 '--balance-helper', (Join-Path $WorkspacePath 'diagnostic_balance.py'),
                 '--protected-contract', (Join-Path $WorkspacePath 'steering-ramp-protected-contract.json'),
                 '--mode', $Mode, '--code-label', $CodeLabel)
if ($ReferenceRun) { $ProgramArgs += @('--reference-run', $ReferenceRun) }
if ($PlanOnly) {
    & 'C:\Users\SSAFY\miniforge3\python.exe' @ProgramArgs '--plan'
    if ($LASTEXITCODE -ne 0) { throw 'Read-only steering diagnostic planning failed' }
    return
}
$LogPath = Join-Path $RepoPath ('logs\learning\20261001-143859\' + $ExecutionId)
New-Item -ItemType Directory -Path $LogPath -Force | Out-Null
& (Join-Path $RepoPath 'scripts\gui_learning.ps1') -Mode Detach -Program $GpuPython `
    -ProgramArguments $ProgramArgs -WorkingDirectory $RepoPath `
    -StdoutLog (Join-Path $LogPath 'stdout.log') -StderrLog (Join-Path $LogPath 'stderr.log') `
    -StartupSeconds 10
if ($LASTEXITCODE -ne 0) { throw ('Native steering diagnostic launcher failed; inspect preserved logs: ' + $LogPath) }
Write-Output ('Diagnostic: ' + $DiagnosticPath)
Write-Output ('Status: ' + (Join-Path $DiagnosticPath 'status.json'))
