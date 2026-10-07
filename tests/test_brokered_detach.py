"""Real CPU launch: caller exits, child lives, launch owner is Windows WMI."""
import base64
import json
import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.skipif(os.name != 'nt', reason='Windows launch ownership')
def test_detach_outlives_caller_with_windows_owner(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shell = str(Path(os.environ['WINDIR']) / 'System32/WindowsPowerShell/v1.0/powershell.exe')
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"
    script = (f"& {quote(root / 'scripts/gui_learning.ps1')} -Mode Detach -Program {quote(shell)} "
              "-ProgramArguments @('-NoProfile','-Command','Start-Sleep -Seconds 15') "
              f"-StdoutLog {quote(tmp_path / 'child.out')} -StderrLog {quote(tmp_path / 'child.err')} -StartupSeconds 1")
    result = subprocess.run([shell, '-NoProfile', '-EncodedCommand', base64.b64encode(script.encode('utf-16le')).decode()],
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45)
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    try:
        assert record['status'] == 'running' and record['breakaway_from_job']
        assert record['broker_parent_name'].lower() == 'wmiprvse.exe'
        check = subprocess.run([shell, '-NoProfile', '-Command', f"if (-not (Get-Process -Id {record['pid']} -ErrorAction SilentlyContinue)) {{ exit 1 }}"],
                               capture_output=True, timeout=10)
        assert check.returncode == 0, 'Detached CPU child died with its caller'
    finally:
        subprocess.run([shell, '-NoProfile', '-Command', f"Stop-Process -Id {record['pid']} -ErrorAction SilentlyContinue"], capture_output=True, timeout=10)
