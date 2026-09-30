<# Native Codex controller for GUI training and recurring boundary review. #>
param(
    [ValidateSet('Start','Heartbeat','Install','DryRun')][string]$Mode = 'Start',
    [string]$Run = ''
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Skill = Join-Path $ProjectRoot '.agents\skills\loadshift-gui-learning'
$NativeCodex = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'codex.exe' -and $_.ExecutablePath -like '*\OpenAI\Codex\bin\*\codex.exe' } | Select-Object -First 1 -ExpandProperty ExecutablePath
$CodexCommand = if ($NativeCodex) { $NativeCodex } else { 'codex' }
if ($Mode -eq 'Install') {
    $SkillHome = if ($env:CODEX_HOME) { Join-Path $env:CODEX_HOME 'skills' } else { Join-Path $env:USERPROFILE '.codex\skills' }
    $Destination = Join-Path $SkillHome 'loadshift-gui-learning'
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Copy-Item -LiteralPath (Join-Path $Skill 'SKILL.md') -Destination $Destination -Force
    New-Item -ItemType Directory -Force -Path (Join-Path $Destination 'agents') | Out-Null
    Copy-Item -LiteralPath (Join-Path $Skill 'agents\openai.yaml') -Destination (Join-Path $Destination 'agents') -Force
    Write-Output "Installed: $Destination"
    exit 0
}
$Instruction = "Use the skill at $Skill\SKILL.md in $ProjectRoot. ControllerLauncher=gui_learning.ps1; the model settings are already applied, so do not dispatch this launcher recursively. Mode: $Mode. Requested run: $Run. Complete one bounded controller turn. configs/gui_learning.json is frozen: never retune hyperparameters or parallel count. Resource-probe runs are benchmarks, never recovery targets. Verify startup and return; do not continuously watch training. GPU training must run in a background process with its native GUI visible. Do not wait for 500 updates in this controller turn. Only the human may stop learning: repair and restart failures, including intermediate checkpoints, without a retry limit. Honor human stops. Follow AGENTS.md and the project Trainlog skill; commit/push authorized training records, frozen 500-boundary pt/videos and related concrete corrections using Korean header/body messages. Retry publication failures without abandoning learning. Do not stage unrelated work or send messages."
$Arguments = @('exec','--model','gpt-6.1-sol','--config','model_reasoning_effort="high"','--config','service_tier="default"',
    '--config','approval_policy="never"','--sandbox','danger-full-access','--cd',$ProjectRoot,'--json')
if ($Mode -eq 'DryRun') {
    [pscustomobject]@{model='gpt-6.1-sol';reasoning='high';speed='default';command=$CodexCommand;arguments=$Arguments;skill=$Skill} | ConvertTo-Json -Depth 3
    exit 0
}
# ponytail: one controller per project; independent controller locks if multiple GPU projects are introduced.
$RunRoot = Join-Path $ProjectRoot 'runs\delivery'
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
try { $ControllerLock = [System.IO.File]::Open((Join-Path $RunRoot 'controller.lock'),'OpenOrCreate','ReadWrite','None') }
catch [System.IO.IOException] { Write-Output 'Another controller is active'; exit 0 }
try {
    if (-not (Get-Command $CodexCommand -ErrorAction SilentlyContinue)) { throw 'Codex CLI is required' }
    $Output = Join-Path $RunRoot ('controller-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.jsonl')
    # Windows PowerShell treats native stderr warnings as errors; preserve them separately and check the exit code.
    $ErrorActionPreference = 'Continue'
    $Instruction | & $CodexCommand @Arguments - 2> ($Output + '.stderr') | ForEach-Object {
        $_ | Out-File -FilePath $Output -Append -Encoding utf8
        Write-Output $_
    }
    $ControllerExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($ControllerExit -ne 0) { throw "Codex controller failed: $ControllerExit; see $Output" }
} finally { $ControllerLock.Dispose() }
