# Dot-source from the repository root:  . .\scripts\env.ps1
$Root = Split-Path -Parent $PSScriptRoot
. (Join-Path $Root 'vendor\IsaacLab\.venv\Scripts\Activate.ps1')
# Kit-less OpenUSD 25.05 multi-collider parsing race (Isaac Lab known issue); see docs/LOCAL_SETUP.md.
$env:PXR_WORK_THREAD_LIMIT = '1'
