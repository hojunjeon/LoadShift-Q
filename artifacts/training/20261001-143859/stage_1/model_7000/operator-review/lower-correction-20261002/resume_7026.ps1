param([switch]$PreflightOnly)
$ErrorActionPreference='Stop'
$RepoPath='C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q'
$WorkPath='C:\Users\SSAFY\Documents\Codex\2026-10-02\task-3'
$GpuPython=Join-Path $RepoPath 'vendor\IsaacLab\.venv\Scripts\python.exe'
& $GpuPython -B (Join-Path $WorkPath 'prepare_resume_7026.py')
if($LASTEXITCODE -ne 0){throw 'Current-state resume preflight failed; no launch occurred'}
if($PreflightOnly){return}
$SourceRun=Join-Path $RepoPath 'runs\delivery\20261001-143859\runtime\continue-s1-u6993-1790919537675772500'
$LogPath=Join-Path $RepoPath ('logs\learning\20261001-143859\lower-only-resume-'+(Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $LogPath -Force | Out-Null
$ProgramArgs=@('-B',(Join-Path $RepoPath 'scripts\delivery_workflow.py'),'continue','--run',$SourceRun,'--gui')
& (Join-Path $RepoPath 'scripts\gui_learning.ps1') -Mode Detach -Program $GpuPython -ProgramArguments $ProgramArgs -WorkingDirectory $RepoPath -StdoutLog (Join-Path $LogPath 'stdout.log') -StderrLog (Join-Path $LogPath 'stderr.log') -StartupSeconds 10
if($LASTEXITCODE -ne 0){throw ('Native continuation launch failed; inspect '+$LogPath)}
Write-Output ('Continuation logs: '+$LogPath)
