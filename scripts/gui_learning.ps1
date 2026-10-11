<# Native Codex controller for GUI training and recurring boundary review. One bounded controller turn; GPU jobs start detached (-Mode Detach). #>
param(
    [ValidateSet('Start','Heartbeat','Artifact','Install','DryRun','Detach','Check','ExitWatch')][string]$Mode = 'Start',
    [int]$WatchPid = 0,
    [string]$StartedAt = '',
    [string]$Run = '',
    [switch]$ResumeUserStop,
    [string]$ReviewThread = '',
    [string]$EventPath = '',
    [int]$TurnGraceSeconds = 30,
    # -Mode Detach: start a background process that inherits nothing from the caller (GPU jobs); returns after a bounded startup check.
    [string]$Program = '',
    [string[]]$ProgramArguments = @(),
    [string]$WorkingDirectory = '',
    [string]$StdoutLog = '',
    [string]$StderrLog = '',
    [int]$StartupSeconds = 10,
    [switch]$BrokerChild,
    [string]$BrokerResultPath = ''
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Skill = Join-Path $ProjectRoot '.agents\skills\loadshift-gui-learning'

# Why native: PowerShell pipelines and Start-Process create children with bInheritHandles=TRUE and no handle list, so a GPU job started inside the
# controller keeps the controller's stdout/stderr pipes open. The launcher then waits for EOF until the GPU job ends (2026-10-01: turn.completed 07:17,
# lock held until ~08:10). Here stdio are files, inheritance is limited to exactly those handles, and waits use the process handle, never pipe EOF.
# After the turn event the launcher stops waiting at most -TurnGraceSeconds later and never terminates anything.
$NativeSource = @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

public sealed class NativeProcess { public int Pid; public IntPtr Handle; public bool Breakaway; }

public static class NativeProc
{
    const uint GENERIC_READ = 0x80000000, GENERIC_WRITE = 0x40000000, FILE_SHARE_ALL = 7, CREATE_ALWAYS = 2, OPEN_EXISTING = 3, FILE_ATTRIBUTE_NORMAL = 0x80;
    const uint CREATE_NEW_PROCESS_GROUP = 0x200, CREATE_UNICODE_ENVIRONMENT = 0x400, EXTENDED_STARTUPINFO_PRESENT = 0x80000,
               CREATE_BREAKAWAY_FROM_JOB = 0x01000000, CREATE_NO_WINDOW = 0x08000000;
    const int STARTF_USESTDHANDLES = 0x100, ERROR_ACCESS_DENIED = 5;
    static readonly IntPtr PROC_THREAD_ATTRIBUTE_HANDLE_LIST = new IntPtr(0x20002);

    [StructLayout(LayoutKind.Sequential)]
    struct SECURITY_ATTRIBUTES { public int nLength; public IntPtr lpSecurityDescriptor; public int bInheritHandle; }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct STARTUPINFO
    {
        public int cb; public string lpReserved; public string lpDesktop; public string lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2; public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct STARTUPINFOEX { public STARTUPINFO StartupInfo; public IntPtr lpAttributeList; }

    [StructLayout(LayoutKind.Sequential)]
    struct PROCESS_INFORMATION { public IntPtr hProcess, hThread; public int dwProcessId, dwThreadId; }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr CreateFileW(string name, uint access, uint share, ref SECURITY_ATTRIBUTES sa, uint disposition, uint flags, IntPtr template);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateProcessW(string app, StringBuilder cmd, IntPtr pa, IntPtr ta, bool inherit, uint flags, IntPtr env, string cwd, ref STARTUPINFOEX si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool InitializeProcThreadAttributeList(IntPtr list, int count, int flags, ref IntPtr size);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool UpdateProcThreadAttribute(IntPtr list, uint flags, IntPtr attribute, IntPtr value, IntPtr size, IntPtr previous, IntPtr returnSize);
    [DllImport("kernel32.dll")] static extern void DeleteProcThreadAttributeList(IntPtr list);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll")] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    [DllImport("kernel32.dll")] static extern bool TerminateProcess(IntPtr h, uint code);
    [DllImport("kernel32.dll")] static extern IntPtr OpenProcess(uint rights, bool inherit, uint pid);

    static IntPtr Open(string path, bool write)
    {
        SECURITY_ATTRIBUTES sa = new SECURITY_ATTRIBUTES();
        sa.nLength = Marshal.SizeOf(typeof(SECURITY_ATTRIBUTES));
        sa.bInheritHandle = 1;
        IntPtr h = CreateFileW(path, write ? GENERIC_WRITE : GENERIC_READ, FILE_SHARE_ALL, ref sa, write ? CREATE_ALWAYS : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, IntPtr.Zero);
        if (h == new IntPtr(-1)) throw new Win32Exception(Marshal.GetLastWin32Error(), "open " + path);
        return h;
    }

    // stdin/stdout/stderr are files (stdin null or empty = NUL); only those three handles are inherited. detach: new process group and, when the
    // surrounding job allows it, breakaway from that job so the child outlives the caller.
    public static NativeProcess Start(string app, string commandLine, string cwd, string stdin, string stdout, string stderr, bool detach)
    {
        IntPtr hin = IntPtr.Zero, hout = IntPtr.Zero, herr = IntPtr.Zero, list = IntPtr.Zero, handles = IntPtr.Zero;
        bool listReady = false;
        try
        {
            hin = Open(string.IsNullOrEmpty(stdin) ? "NUL" : stdin, false);
            hout = Open(stdout, true);
            herr = Open(stderr, true);
            IntPtr size = IntPtr.Zero;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref size);
            list = Marshal.AllocHGlobal(size);
            if (!InitializeProcThreadAttributeList(list, 1, 0, ref size)) throw new Win32Exception(Marshal.GetLastWin32Error(), "InitializeProcThreadAttributeList");
            listReady = true;
            handles = Marshal.AllocHGlobal(3 * IntPtr.Size);
            Marshal.WriteIntPtr(handles, 0, hin);
            Marshal.WriteIntPtr(handles, IntPtr.Size, hout);
            Marshal.WriteIntPtr(handles, 2 * IntPtr.Size, herr);
            if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, new IntPtr(3 * IntPtr.Size), IntPtr.Zero, IntPtr.Zero))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "UpdateProcThreadAttribute");
            STARTUPINFOEX si = new STARTUPINFOEX();
            si.StartupInfo.cb = Marshal.SizeOf(typeof(STARTUPINFOEX));
            si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            si.StartupInfo.hStdInput = hin;
            si.StartupInfo.hStdOutput = hout;
            si.StartupInfo.hStdError = herr;
            si.lpAttributeList = list;
            uint flags = CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | (detach ? CREATE_NEW_PROCESS_GROUP : 0);
            PROCESS_INFORMATION pi;
            bool breakaway = detach;
            string dir = string.IsNullOrEmpty(cwd) ? null : cwd;
            bool ok = CreateProcessW(app, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero, true, flags | (detach ? CREATE_BREAKAWAY_FROM_JOB : 0), IntPtr.Zero, dir, ref si, out pi);
            if (!ok && detach && Marshal.GetLastWin32Error() == ERROR_ACCESS_DENIED)
            {
                breakaway = false;
                ok = CreateProcessW(app, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero, true, flags, IntPtr.Zero, dir, ref si, out pi);
            }
            if (!ok) throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateProcess " + app);
            CloseHandle(pi.hThread);
            NativeProcess result = new NativeProcess();
            result.Pid = pi.dwProcessId; result.Handle = pi.hProcess; result.Breakaway = breakaway;
            return result;
        }
        finally
        {
            if (listReady) DeleteProcThreadAttributeList(list);
            if (list != IntPtr.Zero) Marshal.FreeHGlobal(list);
            if (handles != IntPtr.Zero) Marshal.FreeHGlobal(handles);
            if (hin != IntPtr.Zero) CloseHandle(hin);
            if (hout != IntPtr.Zero) CloseHandle(hout);
            if (herr != IntPtr.Zero) CloseHandle(herr);
        }
    }

    public static bool Exited(IntPtr h, int ms) { return WaitForSingleObject(h, (uint)ms) == 0; }
    public static int ExitCode(IntPtr h) { uint c; GetExitCodeProcess(h, out c); return unchecked((int)c); }
    public static IntPtr Observe(int pid) { return OpenProcess(0x00101000, false, (uint)pid); }
    public static void Terminate(IntPtr h) { TerminateProcess(h, 1); }
    public static void Release(IntPtr h) { CloseHandle(h); }
}
'@

# Lifecycle-check double: emits turn JSON, leaves a long-lived child that inherits every inheritable handle (the GPU-job stand-in), then exits or lingers.
$FakeCodexSource = @'
param([int]$ChildSeconds = 25, [string]$ChildPidFile = '', [int]$LingerSeconds = 0, [int]$ActiveSeconds = 0, [string]$Final = 'turn.completed', [int]$ExitCode = 0, [switch]$Payload)
$null = [Console]::In.ReadToEnd()
$stdout = [Console]::OpenStandardOutput()
function Emit([string]$Text) { $bytes = [System.Text.Encoding]::UTF8.GetBytes($Text + "`n"); $stdout.Write($bytes, 0, $bytes.Length); $stdout.Flush() }
Emit '{"type":"thread.started","thread_id":"fake"}'
Emit '{"type":"turn.started"}'
if ($ChildSeconds -gt 0) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = 'powershell.exe'
    $psi.Arguments = '-NoProfile -Command Start-Sleep -Seconds ' + $ChildSeconds
    $psi.UseShellExecute = $false
    $child = [System.Diagnostics.Process]::Start($psi)
    if ($ChildPidFile) { [System.IO.File]::WriteAllText($ChildPidFile, [string]$child.Id) }
}
if ($Payload) { Emit ('x' * 200000); Emit ([string][char]0xD55C + [char]0xAE00) }
if ($ActiveSeconds -gt 0) { Start-Sleep -Seconds $ActiveSeconds }
Emit '{"type":"item.completed","item":{"type":"agent_message","text":"fake final"}}'
if ($Final -ne 'none') { Emit ('{"type":"' + $Final + '"}') }
if ($LingerSeconds -gt 0) { Start-Sleep -Seconds $LingerSeconds }
exit $ExitCode
'@

function Initialize-NativeProcess {
    if ('NativeProc' -as [type]) { return }
    Add-Type -TypeDefinition $NativeSource
}

# CommandLineToArgvW-compatible quoting: backslashes only matter before a quote.
function ConvertTo-CommandLine {
    param([string[]]$Arguments)
    ($Arguments | ForEach-Object {
        if ($_ -eq '') { '""' }
        elseif ($_ -notmatch '[\s"]') { $_ }
        else { '"' + ($_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' }
    }) -join ' '
}

# Advisory state: never let a reader holding the file open fail the controller turn. PowerShell turns $null into "" for string parameters, hence the backup name.
function Save-Json {
    param([string]$Path, $Value)
    $tmp = $Path + '.tmp'
    for ($try = 0; $try -lt 5; $try++) {
        try {
            [System.IO.File]::WriteAllText($tmp, ($Value | ConvertTo-Json -Depth 5), (New-Object System.Text.UTF8Encoding($false)))
            if (Test-Path -LiteralPath $Path) { [System.IO.File]::Replace($tmp, $Path, ($Path + '.prev')) } else { [System.IO.File]::Move($tmp, $Path) }
            return
        } catch { Start-Sleep -Milliseconds 100 }
    }
}

# Complete lines appended since the last call; the unterminated tail is kept until its newline arrives (or $Final).
function Read-NewLines {
    param($Tail, [bool]$Final)
    $lines = New-Object 'System.Collections.Generic.List[string]'
    while (($count = $Tail.Stream.Read($Tail.Buffer, 0, $Tail.Buffer.Length)) -gt 0) {
        $offset = 0
        while ($offset -lt $count) {
            $newline = [Array]::IndexOf($Tail.Buffer, [byte]10, $offset, $count - $offset)
            if ($newline -lt 0) { $Tail.Pending.Write($Tail.Buffer, $offset, $count - $offset); break }
            $Tail.Pending.Write($Tail.Buffer, $offset, $newline - $offset)
            $lines.Add([System.Text.Encoding]::UTF8.GetString($Tail.Pending.ToArray()).TrimEnd("`r"))
            $Tail.Pending.SetLength(0)
            $offset = $newline + 1
        }
    }
    if ($Final -and $Tail.Pending.Length -gt 0) {
        $lines.Add([System.Text.Encoding]::UTF8.GetString($Tail.Pending.ToArray()).TrimEnd("`r"))
        $Tail.Pending.SetLength(0)
    }
    , $lines
}

# One controller turn under controller.lock. The turn ends at turn.completed/turn.failed; the controller process then gets $GraceSeconds to exit by
# itself. If it lingers (for example blocked on a handle a descendant inherited) the launcher stops waiting, releases the lock and records the PID; it
# never kills a finished controller, because descendants (learning) may be tied to it. Before the turn event nothing is reclaimed, however long an
# active controller takes; only an interrupted launcher ends a controller that has not finished its turn. Result goes to $script:TurnResult.
function Invoke-ControllerTurn {
    param([string]$RunRoot, [string]$Exe, [string[]]$ControllerArguments, [string]$Prompt, [string]$Cwd, [int]$GraceSeconds, [hashtable]$Evidence = @{}, [string]$LogRoot = '')
    Initialize-NativeProcess
    New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
    # ponytail: one controller per project; independent controller locks if multiple GPU projects are introduced.
    try { $lock = [System.IO.File]::Open((Join-Path $RunRoot 'controller.lock'), 'OpenOrCreate', 'ReadWrite', 'None') }
    catch [System.IO.IOException] { Write-Output 'Another controller is active'; $script:TurnResult = @{ status = 'busy' }; return }
    if (-not $LogRoot) { $LogRoot = $RunRoot } # isolated lifecycle checks keep their temporary logs
    New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
    $base = Join-Path $LogRoot ('controller-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    $promptFile = $base + '.prompt.txt'; $outputFile = $base + '.jsonl'; $stderrFile = $base + '.jsonl.stderr'
    $statePath = Join-Path $RunRoot 'controller-state.json'
    $commandLine = ConvertTo-CommandLine (@($Exe) + $ControllerArguments)
    $state = [ordered]@{ schema = 'controller-lifecycle-v1'; status = 'starting'; launcher_pid = $PID; started_at = (Get-Date).ToString('o')
        command_line = $commandLine; prompt = $promptFile; output = $outputFile; stderr = $stderrFile; grace_seconds = $GraceSeconds }
    foreach ($key in $Evidence.Keys) { $state[$key] = $Evidence[$key] }
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = $null; $tail = $null; $exited = $false
    try {
        [System.IO.File]::WriteAllText($promptFile, $Prompt, (New-Object System.Text.UTF8Encoding($false)))
        $proc = [NativeProc]::Start($Exe, $commandLine, $Cwd, $promptFile, $outputFile, $stderrFile, $false)
        $state.codex_pid = $proc.Pid; $state.status = 'running'; Save-Json $statePath $state
        if ($Evidence.mode -eq 'Artifact' -and $Evidence.event_path -and (Get-Content -LiteralPath $Evidence.event_path -Raw -Encoding UTF8 | ConvertFrom-Json).kind -eq 'ready-review') {
            & (Join-Path $Cwd 'vendor/IsaacLab/.venv/Scripts/python.exe') -X utf8 (Join-Path $Cwd 'scripts/codex_event_notify.py') --event $Evidence.event_path --phase ready
            if ($LASTEXITCODE -ne 0) { Write-Warning 'READY notification failed; its receipt is preserved and the existing review continues.' }
        }
        $tail = @{ Stream = (New-Object System.IO.FileStream($outputFile, 'Open', 'Read', ([System.IO.FileShare]'ReadWrite,Delete')))
                   Buffer = (New-Object byte[] 65536); Pending = (New-Object System.IO.MemoryStream) }
        $terminal = $null; $deadline = $null; $lingering = $false
        while ($true) {
            $exited = [NativeProc]::Exited($proc.Handle, 250)
            foreach ($line in (Read-NewLines $tail $exited)) {
                Write-Output $line
                if ($line -match '"type"\s*:\s*"thread.started"') {
                    try { $state.actual_thread_id = ($line | ConvertFrom-Json).thread_id; Save-Json $statePath $state } catch {}
                }
                if (-not $terminal -and $line -match '^\s*\{\s*"type"\s*:\s*"turn\.(completed|failed)"') {
                    $terminal = 'turn.' + $Matches[1]
                    $deadline = (Get-Date).AddSeconds($GraceSeconds)
                    $state.turn_event = $terminal; $state.turn_event_at = (Get-Date).ToString('o'); $state.status = 'turn_event'; Save-Json $statePath $state
                }
            }
            if ($exited) { break }
            if ($deadline -and (Get-Date) -ge $deadline) {
                $lingering = $true
                foreach ($line in (Read-NewLines $tail $true)) { Write-Output $line }
                break
            }
        }
        if ($exited) { $state.exited_at = (Get-Date).ToString('o'); $state.exit_code = [NativeProc]::ExitCode($proc.Handle) }
        $state.lingering_after_turn = $lingering; $state.elapsed_seconds = [math]::Round($clock.Elapsed.TotalSeconds, 1)
        $state.status = if ($lingering) { 'lingering_after_turn' } else { 'exited' }
        $script:TurnResult = @{ status = 'ok'; turn_event = $terminal; lingering = $lingering; exit_code = $state.exit_code; output = $outputFile; seconds = $state.elapsed_seconds; codex_pid = $proc.Pid }
        if ($terminal -eq 'turn.failed') { throw "Codex turn failed; see $outputFile" }
        if (-not $terminal -and $state.exit_code -ne 0) { throw "Codex controller failed: $($state.exit_code); see $outputFile" }
    } catch {
        $state.status = 'failed'; $state.error = $_.Exception.Message
        throw
    } finally {
        if ($proc -and -not $exited -and -not $terminal) { [NativeProc]::Terminate($proc.Handle) }   # an interrupted launcher must not leave an unfinished controller running without its lock
        if ($tail) { $tail.Stream.Dispose() }
        if ($proc) { [NativeProc]::Release($proc.Handle) }
        $state.lock_released_at = (Get-Date).ToString('o')
        Save-Json $statePath $state
        $lock.Dispose()
    }
}

# Background start that inherits nothing from the caller. The caller keeps no pipe open, so a finished controller turn (or tool call) is never held up by it.
function Start-Detached {
    param([string]$Exe, [string[]]$ArgumentList, [string]$Cwd, [string]$Stdout, [string]$Stderr)
    Initialize-NativeProcess
    $resolved = (Get-Command $Exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    foreach ($log in @($Stdout, $Stderr)) { New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null }
    [NativeProc]::Start($resolved, (ConvertTo-CommandLine (@($resolved) + $ArgumentList)), $Cwd, $null, $Stdout, $Stderr, $true)
}

function Resolve-Codex {
    $native = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'codex.exe' -and $_.ExecutablePath -like '*\OpenAI\Codex\bin\*\codex.exe' } | Select-Object -First 1 -ExpandProperty ExecutablePath
    if ($native) { return $native }
    $found = Get-Command codex -CommandType Application -ErrorAction SilentlyContinue | Where-Object { $_.Source -like '*.exe' } | Select-Object -First 1
    if ($found) { return $found.Source }
    throw 'Native codex.exe is required (desktop bundled CLI or an exe on PATH)'
}

# Runnable lifecycle check with fake children: no Codex API, no GPU, no project state (temp lock/run root). Exit 1 on any failure.
function Invoke-LifecycleCheck {
    Initialize-NativeProcess
    $ps = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $work = Join-Path ([System.IO.Path]::GetTempPath()) ('loadshift-launcher-check-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $work | Out-Null
    $fake = Join-Path $work 'fake-codex.ps1'
    [System.IO.File]::WriteAllText($fake, $FakeCodexSource, (New-Object System.Text.UTF8Encoding($false)))
    $spawned = New-Object 'System.Collections.Generic.List[int]'
    $results = New-Object 'System.Collections.Generic.List[object]'
    $check = {
        param($name, $ok, $detail)
        $results.Add([pscustomobject]@{ name = $name; ok = [bool]$ok })
        Write-Output ('{0} {1} {2}' -f $(if ($ok) { 'PASS' } else { 'FAIL' }), $name, $detail)
    }
    $scenario = { param($name, $body) try { & $body } catch { & $check "$name crashed" $false $_.Exception.Message } }
    $lockFree = {
        param($root)
        try { [System.IO.File]::Open((Join-Path $root 'controller.lock'), 'OpenOrCreate', 'ReadWrite', 'None').Dispose(); $true } catch { $false }
    }
    $alive = { param($id) [bool](Get-Process -Id $id -ErrorAction SilentlyContinue) }
    $fakeArguments = {
        param($extra)
        @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $fake) + $extra
    }
    try {
        # S1: controller exits right after turn.completed while a descendant keeps inherited handles for 25s (the 07:17 incident shape).
        & $scenario 'S1' {
            $root = Join-Path $work 's1'; $pidFile = Join-Path $work 's1.pid'; $logs = Join-Path $work 'logs\controllers'
            $clock = [System.Diagnostics.Stopwatch]::StartNew()
            $echo = @(Invoke-ControllerTurn -RunRoot $root -LogRoot $logs -Exe $ps -ControllerArguments (& $fakeArguments @('-ChildSeconds', '25', '-ChildPidFile', $pidFile)) -Prompt 'prompt' -Cwd $work -GraceSeconds 3)
            $clock.Stop(); $r = $script:TurnResult; $child = [int](Get-Content -LiteralPath $pidFile); $spawned.Add($child)
            & $check 'S1 returns at turn end although a descendant lives on' ($clock.Elapsed.TotalSeconds -lt 12 -and $r.status -eq 'ok') ('{0:N1}s, descendant lives 25s' -f $clock.Elapsed.TotalSeconds)
            & $check 'S1 controller exited by itself' (-not $r.lingering -and $r.exit_code -eq 0) "exit_code=$($r.exit_code)"
            & $check 'S1 controller.lock released' (& $lockFree $root) ''
            & $check 'S1 descendant (GPU stand-in) still alive' (& $alive $child) "pid $child"
            & $check 'S1 output complete and unmodified' ($echo.Count -eq 4 -and $echo[3] -like '*turn.completed*' -and @(Get-Content -LiteralPath $r.output).Count -eq 4) "$($echo.Count) lines echoed"
            & $check 'S1 logs separated while state stays at run root' ((Split-Path -Parent $r.output) -eq $logs -and (Test-Path -LiteralPath (Join-Path $root 'controller-state.json'))) $r.output
        }

        # S2: controller lingers after turn.completed (blocked on inherited handles): launcher stops waiting after the grace and leaves every process alone.
        & $scenario 'S2' {
            $root = Join-Path $work 's2'; $pidFile = Join-Path $work 's2.pid'
            $clock = [System.Diagnostics.Stopwatch]::StartNew()
            $echo = @(Invoke-ControllerTurn -RunRoot $root -Exe $ps -ControllerArguments (& $fakeArguments @('-ChildSeconds', '25', '-ChildPidFile', $pidFile, '-LingerSeconds', '90')) -Prompt 'prompt' -Cwd $work -GraceSeconds 3)
            $clock.Stop(); $r = $script:TurnResult; $child = [int](Get-Content -LiteralPath $pidFile); $spawned.Add($child); $spawned.Add($r.codex_pid)
            $state = Get-Content -LiteralPath (Join-Path $root 'controller-state.json') -Raw | ConvertFrom-Json
            & $check 'S2 returns after the grace, not after the lingering process' ($clock.Elapsed.TotalSeconds -ge 3 -and $clock.Elapsed.TotalSeconds -lt 20 -and $r.lingering) ('{0:N1}s, grace 3s' -f $clock.Elapsed.TotalSeconds)
            & $check 'S2 nothing is killed: lingering controller and learning stand-in both alive' ((& $alive $r.codex_pid) -and (& $alive $child)) "controller pid $($r.codex_pid), descendant pid $child"
            & $check 'S2 lingering controller is recorded in controller-state.json' ($state.status -eq 'lingering_after_turn' -and $state.lingering_after_turn -eq $true -and $state.codex_pid -eq $r.codex_pid) "status=$($state.status)"
            & $check 'S2 controller.lock released' (& $lockFree $root) ''
            & $check 'S2 final output kept' ($echo.Count -eq 4 -and $echo[3] -like '*turn.completed*') "$($echo.Count) lines echoed"
        }

        # S3: an active controller (no turn event yet) keeps the lock; a second launcher is refused and nothing is reclaimed.
        & $scenario 'S3' {
            $root = Join-Path $work 's3'; New-Item -ItemType Directory -Force -Path $root | Out-Null
            $quote = { param($text) $text.Replace("'", "''") }
            $holderScript = ". '" + (& $quote $PSCommandPath) + "'; Invoke-ControllerTurn -RunRoot '" + (& $quote $root) + "' -Exe '" + (& $quote $ps) + "' -ControllerArguments @('-NoProfile','-ExecutionPolicy','Bypass','-File','" + (& $quote $fake) + "','-ChildSeconds','0','-ActiveSeconds','8') -Prompt 'prompt' -Cwd '" + (& $quote $work) + "' -GraceSeconds 3"
            $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($holderScript))
            $holder = Start-Process -FilePath $ps -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded) -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $work 's3-holder.out') -RedirectStandardError (Join-Path $work 's3-holder.err')
            $spawned.Add($holder.Id); $null = $holder.Handle   # caching the handle keeps ExitCode available in Windows PowerShell 5.1
            $held = $false
            for ($i = 0; $i -lt 60 -and -not $held; $i++) { Start-Sleep -Milliseconds 250; $held = -not (& $lockFree $root) }
            $echoB = @(Invoke-ControllerTurn -RunRoot $root -Exe $ps -ControllerArguments (& $fakeArguments @('-ChildSeconds', '0')) -Prompt 'prompt' -Cwd $work -GraceSeconds 3)
            & $check 'S3 active controller holds controller.lock' $held ''
            & $check 'S3 second launcher is refused, not reclaimed' ($script:TurnResult.status -eq 'busy' -and $echoB -contains 'Another controller is active') ''
            $finished = $holder.WaitForExit(60000)
            $state = Get-Content -LiteralPath (Join-Path $root 'controller-state.json') -Raw | ConvertFrom-Json
            & $check 'S3 holder finished its turn normally' ($finished -and $holder.ExitCode -eq 0 -and $state.turn_event -eq 'turn.completed' -and $state.status -eq 'exited') "finished=$finished exit=$($holder.ExitCode) turn_event=$($state.turn_event) status=$($state.status)"
            & $check 'S3 lock free after the turn' (& $lockFree $root) ''
        }

        # S4: output integrity: a 200 KB single line (spans several reads) and non-ASCII UTF-8 are echoed and stored unchanged.
        & $scenario 'S4' {
            $root = Join-Path $work 's4'
            $echo = @(Invoke-ControllerTurn -RunRoot $root -Exe $ps -ControllerArguments (& $fakeArguments @('-ChildSeconds', '0', '-Payload')) -Prompt 'prompt' -Cwd $work -GraceSeconds 3)
            $stored = [System.IO.File]::ReadAllLines($script:TurnResult.output, (New-Object System.Text.UTF8Encoding($false)))
            & $check 'S4 long and non-ASCII lines survive the tail' ($echo.Count -eq 6 -and $echo[2].Length -eq 200000 -and $echo[3] -eq ([string][char]0xD55C + [char]0xAE00) -and $stored.Count -eq 6 -and $stored[3] -eq $echo[3]) "$($echo.Count) lines, longest $($echo[2].Length)"
        }

        # S5: failures stay failures: turn.failed, or an exit code without any turn event, throws and still releases the lock; a nonzero exit after turn.completed does not fail the turn.
        & $scenario 'S5' {
            $cases = @(
                @{ name = 'turn.failed'; extra = @('-Final', 'turn.failed'); throws = $true; match = 'turn failed' },
                @{ name = 'exit 3 without turn event'; extra = @('-Final', 'none', '-ExitCode', '3'); throws = $true; match = 'failed: 3' },
                @{ name = 'turn.completed then exit 5'; extra = @('-ExitCode', '5'); throws = $false; match = '' })
            foreach ($case in $cases) {
                $root = Join-Path $work ('s5-' + ($case.name -replace '\W', '_')); $threw = $false; $message = ''
                try { $null = @(Invoke-ControllerTurn -RunRoot $root -Exe $ps -ControllerArguments (& $fakeArguments (@('-ChildSeconds', '0') + $case.extra)) -Prompt 'prompt' -Cwd $work -GraceSeconds 3) }
                catch { $threw = $true; $message = $_.Exception.Message }
                $state = Get-Content -LiteralPath (Join-Path $root 'controller-state.json') -Raw | ConvertFrom-Json
                & $check ('S5 ' + $case.name) (($threw -eq $case.throws) -and ($message -match $case.match) -and (& $lockFree $root) -and ($state.status -eq $(if ($case.throws) { 'failed' } else { 'exited' }))) "threw=$threw status=$($state.status) exit_code=$($state.exit_code)"
            }
        }

        # S6: an interrupted launcher (same path as Ctrl+C) ends a controller that has not finished its turn, so no unfinished controller runs without its lock.
        & $scenario 'S6' {
            $root = Join-Path $work 's6'
            $quote = { param($text) $text.Replace("'", "''") }
            $script6 = ". '" + (& $quote $PSCommandPath) + "'; Invoke-ControllerTurn -RunRoot '" + (& $quote $root) + "' -Exe '" + (& $quote $ps) + "' -ControllerArguments @('-NoProfile','-ExecutionPolicy','Bypass','-File','" + (& $quote $fake) + "','-ChildSeconds','0','-ActiveSeconds','60') -Prompt 'prompt' -Cwd '" + (& $quote $work) + "' -GraceSeconds 3"
            $pipeline = [powershell]::Create()
            try {
                $null = $pipeline.AddScript($script6)
                $async = $pipeline.BeginInvoke()
                $codexPid = 0
                for ($i = 0; $i -lt 80 -and -not $codexPid; $i++) {
                    Start-Sleep -Milliseconds 250
                    $file = Join-Path $root 'controller-state.json'
                    if (Test-Path -LiteralPath $file) { try { $codexPid = [int](Get-Content -LiteralPath $file -Raw | ConvertFrom-Json).codex_pid } catch { $codexPid = 0 } }
                }
                $spawned.Add($codexPid)
                $running = & $alive $codexPid
                $pipeline.Stop()
                for ($i = 0; $i -lt 40 -and (& $alive $codexPid); $i++) { Start-Sleep -Milliseconds 250 }
                & $check 'S6 interrupted launcher ends the unfinished controller' ($running -and -not (& $alive $codexPid)) "pid $codexPid"
                & $check 'S6 controller.lock released after the interruption' (& $lockFree $root) ''
            } finally { $pipeline.Dispose() }
        }

        # S7: Start-Detached inherits no caller handle. A pipe end made inheritable here stays open in a leaky start, never in a detached one.
        & $scenario 'S7' {
            $sleeper = @('-NoProfile', '-Command', 'Start-Sleep -Seconds 14')
            $pipe = New-Object System.IO.Pipes.AnonymousPipeServerStream([System.IO.Pipes.PipeDirection]::In, [System.IO.HandleInheritability]::Inheritable)
            try {
                $psi = New-Object System.Diagnostics.ProcessStartInfo
                $psi.FileName = $ps; $psi.Arguments = ConvertTo-CommandLine $sleeper; $psi.UseShellExecute = $false
                $leaky = [System.Diagnostics.Process]::Start($psi); $spawned.Add($leaky.Id)
                $pipe.DisposeLocalCopyOfClientHandle()
                $read = $pipe.ReadAsync((New-Object byte[] 1), 0, 1)
                & $check 'S7 control: an ordinary start leaks the pipe end (detector works)' (-not $read.Wait(2500)) "pid $($leaky.Id)"
            } finally { $pipe.Dispose() }
            $pipe = New-Object System.IO.Pipes.AnonymousPipeServerStream([System.IO.Pipes.PipeDirection]::In, [System.IO.HandleInheritability]::Inheritable)
            try {
                $detached = Start-Detached -Exe $ps -ArgumentList $sleeper -Cwd $work -Stdout (Join-Path $work 's7.out') -Stderr (Join-Path $work 's7.err')
                $spawned.Add($detached.Pid)
                $pipe.DisposeLocalCopyOfClientHandle()
                $read = $pipe.ReadAsync((New-Object byte[] 1), 0, 1)
                & $check 'S7 Start-Detached holds no caller pipe (EOF at once)' ($read.Wait(2500) -and $read.Result -eq 0) "pid $($detached.Pid)"
                & $check 'S7 detached process is alive' (-not [NativeProc]::Exited($detached.Handle, 0)) "breakaway=$($detached.Breakaway)"
            } finally { $pipe.Dispose(); if ($detached) { [NativeProc]::Release($detached.Handle) } }
        }

        # S8: a detached start that dies immediately shows up within the bounded startup wait, with its exit code and stderr log.
        & $scenario 'S8' {
            $early = Start-Detached -Exe $ps -ArgumentList @('-NoProfile', '-Command', '[Console]::Error.WriteLine("boom"); exit 3') -Cwd $work -Stdout (Join-Path $work 's8.out') -Stderr (Join-Path $work 's8.err')
            $died = [NativeProc]::Exited($early.Handle, 15000); $code = [NativeProc]::ExitCode($early.Handle); [NativeProc]::Release($early.Handle)
            & $check 'S8 early failure detected with exit code and stderr log' ($died -and $code -eq 3 -and (Get-Content -LiteralPath (Join-Path $work 's8.err') -Raw) -match 'boom') "exit_code=$code"
        }
    } finally {
        foreach ($id in $spawned) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }   # only the fake processes created above
        Start-Sleep -Milliseconds 500
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
    $failed = @($results | Where-Object { -not $_.ok }).Count
    Write-Output ('Lifecycle check: {0}/{1} passed' -f ($results.Count - $failed), $results.Count)
    $script:CheckPassed = ($failed -eq 0)
}

if ($MyInvocation.InvocationName -eq '.') { return }   # library mode: the lifecycle check starts a second launcher process this way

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
if ($Mode -eq 'Check') { $script:CheckPassed = $false; Invoke-LifecycleCheck; exit $(if ($script:CheckPassed) { 0 } else { 1 }) }
if ($Mode -eq 'ExitWatch') {
    Initialize-NativeProcess
    $handle=[NativeProc]::Observe($WatchPid);$code=0
    if ($handle -ne [IntPtr]::Zero) {
        try { while (-not [NativeProc]::Exited($handle,60000)) {}; $code=[NativeProc]::ExitCode($handle) }
        finally { [NativeProc]::Release($handle) }
    }
    # OS process-exit wait, no reads/polling of training and no model invocation while it runs.
    & (Join-Path $ProjectRoot 'vendor/IsaacLab/.venv/Scripts/python.exe') -m loadshift_q.review_events --process-exit $Run --started-at $StartedAt --exit-code $code
    & (Join-Path $ProjectRoot 'vendor/IsaacLab/.venv/Scripts/python.exe') -X utf8 (Join-Path $ProjectRoot '.agents/skills/opus-counter/scripts/review_mode.py') --project $ProjectRoot end-on-user-stop --run $Run
    exit $LASTEXITCODE
}
if ($Mode -eq 'Detach') {
    if (-not $Program -or -not $StdoutLog -or -not $StderrLog) { throw '-Program, -StdoutLog and -StderrLog are required' }
    $Cwd = if ($WorkingDirectory) { $WorkingDirectory } else { $ProjectRoot }
    if (-not $BrokerChild) {
        # Native breakaway keeps app ancestry. WMI owns this launcher outside Codex's process tree.
        $StdoutLog = [System.IO.Path]::GetFullPath($StdoutLog)
        $StderrLog = [System.IO.Path]::GetFullPath($StderrLog)
        $resultPath = $StdoutLog + '.broker-' + [guid]::NewGuid().ToString('N') + '.json'
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $resultPath) | Out-Null
        $literal = { param($value) "'" + ([string]$value).Replace("'", "''") + "'" }
        $array = '@(' + (($ProgramArguments | ForEach-Object { & $literal $_ }) -join ',') + ')'
        $environment = '$env:PYTHONUTF8=''1''; '
        foreach ($name in @('PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'LOADSHIFT_POWER_MODE', 'LOADSHIFT_TILE_WORKERS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')) {
            $value = [System.Environment]::GetEnvironmentVariable($name)
            if ($null -ne $value) { $environment += '${env:' + $name + '}=' + (& $literal $value) + '; ' }
        }
        $command = $environment + '& ' + (& $literal $PSCommandPath) + ' -Mode Detach -BrokerChild -Program ' + (& $literal $Program) +
            ' -ProgramArguments ' + $array + ' -WorkingDirectory ' + (& $literal $Cwd) +
            ' -StdoutLog ' + (& $literal $StdoutLog) + ' -StderrLog ' + (& $literal $StderrLog) +
            ' -StartupSeconds ' + $StartupSeconds + ' -BrokerResultPath ' + (& $literal $resultPath)
        $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($command))
        $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
        $broker = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
            CommandLine = (ConvertTo-CommandLine @((Join-Path $env:WINDIR 'System32/WindowsPowerShell/v1.0/powershell.exe'), '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded))
            CurrentDirectory = $Cwd; ProcessStartupInformation = $startup
        }
        if ($broker.ReturnValue -ne 0) { throw "Windows broker launch failed: $($broker.ReturnValue)" }
        $timer = [System.Diagnostics.Stopwatch]::StartNew()
        while (-not (Test-Path -LiteralPath $resultPath) -and $timer.Elapsed.TotalSeconds -lt [Math]::Min(55, $StartupSeconds + 30)) { Start-Sleep -Milliseconds 100 }
        if (-not (Test-Path -LiteralPath $resultPath)) { throw "Windows broker result missing; do not launch a duplicate. PID=$($broker.ProcessId)" }
        $Result = Get-Content -LiteralPath $resultPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $Result | Add-Member -NotePropertyName broker_pid -NotePropertyValue $broker.ProcessId
        $Result | Add-Member -NotePropertyName ownership -NotePropertyValue 'Windows WMI broker; outside Codex process ancestry'
        $Result | ConvertTo-Json -Depth 4
        exit $(if ($Result.status -eq 'running') { 0 } else { 2 })
    }
    $LaunchTime=(Get-Date).ToString('o')
    $Started = Start-Detached -Exe $Program -ArgumentList $ProgramArguments -Cwd $Cwd -Stdout $StdoutLog -Stderr $StderrLog
    if ($ProgramArguments.Count -gt 2 -and $ProgramArguments[0] -match 'delivery_workflow\.py$' -and $ProgramArguments[1] -in @('train','continue','correct','resume') -and $ProgramArguments -notcontains '--smoke-updates') {
        $runIndex=[Array]::IndexOf($ProgramArguments,'--run')
        if ($runIndex -ge 0) {
            $watchLog=Join-Path $ProjectRoot ('logs/controllers/exit-'+$Started.Pid)
            $watch=Start-Detached -Exe (Join-Path $env:WINDIR 'System32/WindowsPowerShell/v1.0/powershell.exe') -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$PSCommandPath,'-Mode','ExitWatch','-WatchPid',[string]$Started.Pid,'-Run',$ProgramArguments[$runIndex+1],'-StartedAt',$LaunchTime) -Cwd $Cwd -Stdout ($watchLog+'.stdout') -Stderr ($watchLog+'.stderr')
            [NativeProc]::Release($watch.Handle)
        }
    }
    # Bounded liveness check only: the caller verifies state/GUI itself, then returns. This never waits for training.
    $Died = [NativeProc]::Exited($Started.Handle, 1000 * $StartupSeconds)
    $Result = [ordered]@{ status = $(if ($Died) { 'exited_early' } else { 'running' }); pid = $Started.Pid; started_at = (Get-Date).ToString('o'); program = $Program
        arguments = $ProgramArguments; working_directory = $Cwd; stdout = $StdoutLog; stderr = $StderrLog; breakaway_from_job = $Started.Breakaway; startup_seconds = $StartupSeconds }
    if ($BrokerChild) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $PID"
        $Result.broker_parent_pid = $owner.ParentProcessId
        $Result.broker_parent_name = (Get-CimInstance Win32_Process -Filter "ProcessId = $($owner.ParentProcessId)").Name
    }
    if ($Died) {
        $Result.exit_code = [NativeProc]::ExitCode($Started.Handle)
        $Result.stderr_tail = (Get-Content -LiteralPath $StderrLog -Tail 20 -ErrorAction SilentlyContinue) -join "`n"
    }
    [NativeProc]::Release($Started.Handle)
    if ($BrokerResultPath) { Save-Json $BrokerResultPath $Result }
    $Result | ConvertTo-Json -Depth 3
    exit $(if ($Died) { 2 } else { 0 })
}

$CodexExe = Resolve-Codex
if ($Mode -eq 'Heartbeat') { throw 'Periodic heartbeat was replaced by READY artifact events. Use Artifact mode.' }
$ResumeAuthorization = ''
if ($ResumeUserStop) {
    if ($Mode -notin @('Start','DryRun') -or -not $Run) { throw '-ResumeUserStop requires a requested run and Start/DryRun mode' }
    $ResumeAuthorization = 'The human explicitly requested resuming this user-stopped run in this conversation. Use continue --gui --resume-user-stop on the requested logical run through -Mode Detach, preserving its latest policy/optimizer/count/seed/episode. Keep the configured quiet runtime mode. This is authorization for this requested run only; verify first completed update/native frame and return without archive-wide rechecks or boundary waiting.'
}
$Instruction = @"
Use the skill at $Skill\SKILL.md in $ProjectRoot, and follow AGENTS.md and docs/legacy/BELLY_DOCKING_WORKFLOW.md. ControllerLauncher=gui_learning.ps1; Mode: $Mode; requested run: $Run. The model settings are already applied: never run this launcher with -Mode Start or -Mode Artifact again.
$ResumeAuthorization
Complete one bounded controller turn and return. Never watch training or wait for a boundary. The pipeline continues independently, counts completed PPO updates per stage only, and at every500 freezes model_N.pt and generates one full-sweep: stages1..current twice, every mission a fresh seed/map/cargo and full5..8m corner-to-goal. These include the two current-stage missions, so no duplicate current-stage exams. The pipeline never judges or promotes. Review the latest COMPLETE500 full-sweep with video and full timeseries: maintain, repair or promote. Verify READY/freeze/checkpoint hashes; never read or copy writing files. Repeated or critical failures require concrete reward/strategy/control/policy correction, not repeated failure reports. Keep the10cm/8cm and supported-stop/speed/cargo contract. Repair saves the current policy then restarts; do not reset a learned crouch to a cold walking policy.
Promotion: only review/promote a complete500 full-sweep that passes stage-gate-v2 (AGENTS.md), below stage9. Follow awaiting_stage_change and resume --gui on the returned resume_run once, with a new stage-local counter0. Stage9 passing evidence means curriculum complete, maintain and report, never stop. Interrupted/smoke/0m practice are not promotion evidence. Completed772/852 manual exams are not revived.
One logical run is runs/delivery/<session_id>/. Its stage_<S>/model_<N>/ contains model_<N>.pt, freeze.json and full-sweep/. Restarts only create sibling metadata directories runtime/<execution-id>/ inside that logical run, never inside another execution. Resolve logical run.json.active_execution, active-run.json and artifact-paths.json through src/loadshift_q/run_paths.py; resolve migrated old paths with runs/delivery/path-redirects.json rather than recreating them. Follow the AGENTS.md output path rules: diagnostics under the tested policy folder (stage_S/<model_N|manual-exam_N>/diagnostics/<id>/), PPO logs in logs/learning/<session_id>/<execution-id>/, Detach stdout/stderr in logs/learning/<session_id>/launches/<yyyymmdd-hhmmss>-<label>/, operator files in logs/operator/ and controller logs in logs/controllers/. Preserve source_run/session_id, actual count/policy rollback/seed/episode/mass and immutable evidence bytes. Publication remains artifacts/training/<session_id>/stage_<S>/model_<N>/. The current session is20261001-143859. No worktrees, extra reviewers or delegation.
Start every GPU job through this launcher with -Mode Detach (no inherited pipes), verify startup within its bounded wait and the first update/native frame, then return. configs/gui_learning.json is frozen: never retune hyperparameters or parallel count. Resource-probe runs are benchmarks, never recovery targets.
Only the human may stop learning: repair and restart failures, including intermediate checkpoints, without a retry limit, and honor human stops until an explicit resume. A crash recovery keeps the actual known stage count and records an older durable policy as a rollback; never present old weights as current. Publish every completed boundary under AGENTS.md (pt first as pending, then videos and reviews), preserve failures, and retry failed publication without abandoning learning. Trainlog only for applied training changes. Use Korean header, blank line and body commit messages, check the branch before each Git change, and stage only related files. Do not send messages or delegate.
"@
$Arguments = @('exec', '--model', 'gpt-6.1-sol', '--config', 'model_reasoning_effort="high"', '--config', 'service_tier="default"',
    '--config', 'approval_policy="never"', '--sandbox', 'danger-full-access', '--cd', $ProjectRoot, '--json', '-')
$RequiredReviewMode='codex-solo'
if ($Mode -eq 'Artifact') {
    if (-not $ReviewThread -or -not $EventPath) { throw 'Artifact mode requires ReviewThread and EventPath' }
    $event = Get-Content -LiteralPath $EventPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($event.kind -notin @('transport-probe','ready-review','recovery-handoff') -or $event.thread_id -ne $ReviewThread) { throw 'Event kind/thread mismatch' }
    if ($event.kind -ne 'transport-probe') {
        $dispatch = Get-Content -LiteralPath (Join-Path $ProjectRoot 'runs/delivery/review-dispatch.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($dispatch.transport -eq 'desktop-session') { throw '500n/recovery management belongs to the desktop session; background Codex Artifact is disabled.' }
        if ($dispatch.operation_hold.status -eq 'active') {
            throw 'Artifact dispatch held by the current human-authorized hardware operation; queue remains pending'
        }
    }
    # The desktop owns its conversation writer even while idle. Use the existing single controller,
    # ephemeral (no second saved chat), with durable project/event state instead of stealing that writer.
    $Arguments = $Arguments[0..($Arguments.Count-2)] + @('--ephemeral', '-')
    if ($event.kind -eq 'transport-probe') {
        $Instruction = "Read-only artifact-dispatch transport probe authorized by the human. This is the project's single ephemeral Codex controller, not a reviewer or another saved chat. Read $EventPath and return exactly EVENT_REVIEW_TRANSPORT_OK followed by its nonce. Do not start training, edit files, send messages, create agents or continue another task."
    } elseif ($event.kind -eq 'recovery-handoff') {
        $Instruction = @"
ControllerLauncher=gui_learning.ps1; Mode=Artifact. The human authorized continuous learning and event-triggered management. This is a terminal failure artifact, NOT a500 exam or promotion. Read $EventPath, AGENTS.md, .agents/skills/loadshift-gui-learning/SKILL.md and docs/legacy/BELLY_DOCKING_WORKFLOW.md. No heartbeat, monitoring, extra agent, saved chat, delegation or recursive controller. Verify exact state_sha256, terminal awaiting_correction, source policy/optimizer/count/seed/episode/8kg, current active pointer and free GPU lock. Respect a newer human stop and never revive a superseded execution. Identify and repair the actual failure, run affected checks, continue the current learned policy with --gui via Detach, verify first completed update/native frame and return. Preserve stage-local count; no cold reset, no failure ceiling or approval wait. Record applied changes/implementation and publish related records following the project rules. Write the event result_path JSON with event_id, state_sha256, decision (correct or maintain), reason, evidence. This event conveys no promotion authority.
"@
    } else {
        $Instruction = @"
This is the human-authorized READY event for the project's single training-manager controller. This ephemeral controller is the existing operator, not an extra saved chat. ControllerLauncher=gui_learning.ps1; Mode=Artifact. Read $EventPath and the current AGENTS.md, .agents/skills/loadshift-gui-learning/SKILL.md, docs/legacy/BELLY_DOCKING_WORKFLOW.md. Do not invoke Start/Artifact recursively. Follow the required review mode below; only its explicitly authorized Opus counter agent is permitted. Otherwise do not create reviewers or delegate. The pipeline has completed one stage-local500 full-sweep and continues independently.
MANDATORY CRITERION CALIBRATION (human rule 2026-10-06; overrides every adjudication, visual-review and pending_visual paragraph below): numeric pass + wrong motion on video means the numeric criterion is too loose; video pass + numeric fail means it is too strict. Before any decision run scripts/gate_calibration.py sheets on this evidence, look at every sheet, write operator-review/visual-trials.json with one pass/fail, observation and defect per trial (never pending), then run vendor/IsaacLab/.venv/Scripts/python.exe scripts/gate_calibration.py calibrate. Its required_action and stage_gate are your evidence, not orders; you are the manager and decide, recording any override reason. Actions: promote (stage-gate-v2 passed; lenient means the user 25 % leniency), criterion_change (apply the demote/tighten through gate_calibration.py apply; no reward/strategy/control/observation change), recheck_video, user_decision (ask the human with the measured margins), or train (both evaluations failed). Promotion uses stage-gate-v2 in AGENTS.md, not every mission passing. Judge a correction after >=1000 updates unless safety or collapse. Act on promotion_candidates and needs_visual for earlier sweeps of this stage. Follow the AGENTS.md section of 2026-10-06.
LATEST HUMAN EVALUATION POLICY: read docs/GATE_ADJUDICATION.md and evaluation_policy_override in review-dispatch.json before the final judgment. Numeric and visual gates are not fixed AND or automatic OR. Preserve both raw outcomes. If they disagree, inspect the failing/pending evaluator's measurement, criterion and interpretation, and whether the passing evaluator missed a real failure. Record independent numeric_analysis and visual_analysis, cause, condition, verified correction/evidence, actual_goal_met, confirmed_actual_failures and final conclusion in the exact-policy visual-review.json adjudication. Do not just keep training until both raw flags pass; do not waive actual failure because one flag passes. gate_assessment reports disagreement/pending_adjudication separately from task failure. Keep policy/bytes/READY/all-stage twice integrity and exact authorized Opus synthesis. For any active human operation_hold, finish read-only review/publication but leave GPU restarts/source/training changes to the foreground manager.

Verify this exact event's READY/freeze/checkpoint/files SHA and corner-5to8-v1 mission contract. Inspect all-stage twice complete clips and full timeseries. Distinguish sampled frames from continuous playback. Decide maintain/correct/promote and act within the existing learning authority. Never certify from selected pictures or0m practice. Repair saves and releases GPU before code changes; preserve learned policy/optimizer/count/seed/episode/8kg. Promotion uses returned resume_run and resume --gui through Detach exactly once. Stage9 pass means maintain/report, not stop. Respect any new human stop.
Publish every completed500 under the stable session archive, preserving original bytes/SHA; record applied changes in Trainlog and implementations in devlog; related files only, branch check before Git mutations, push/remote SHA. Then write the result JSON to the event's result_path with event_id, ready_sha256, decision (maintain/correct/promote), reason and evidence, and return. If video could not be fully checked, preserve its concrete pending_visual limitation separately; do not automatically choose maintain. After the authorized counter completes, confirmed actual failures still require evidence-backed correction even when a browser/playback tool is unavailable. Never fabricate a visual pass or promote without justified actual-goal adjudication. No training polling or boundary waiting. The next READY event executes this controller again with the durable project state.
"@
        $modeTool=Join-Path $ProjectRoot '.agents/skills/opus-counter/scripts/review_mode.py'
        $selection=& (Join-Path $ProjectRoot 'vendor/IsaacLab/.venv/Scripts/python.exe') -X utf8 $modeTool --project $ProjectRoot select --event $EventPath
        if ($LASTEXITCODE -ne 0) { throw 'Could not resolve authorized review mode' }
        $RequiredReviewMode=($selection | ConvertFrom-Json).review_mode
        $RequiredCounterEffort=($selection | ConvertFrom-Json).counter_effort
        if ($RequiredReviewMode -eq 'opus-counter') {
            $Instruction += @"

REQUIRED REVIEW MODE: opus-counter. The human explicitly authorized EVERY future500n promotion review until their stop, and now permits Opus5.5 max learning advice. Read .agents/skills/opus-counter/SKILL.md. Record Codex's independent initial assessment before creating exactly one read-only Claude Opus5.5 $RequiredCounterEffort counter agent with that skill's scripts/run_counter.py --project $ProjectRoot --evidence <this exact event evidence> --effort $RequiredCounterEffort. Existing Claude login, pinned claude-opus-5-5, no substitute/fallback and no additional agents. This effort is pinned to the READY event: legacy events retain high; new authorized events use max. Opus actively proposes elimination of verified failure mechanisms and tests the previous correction's effects against its actual strategy/application count; never drop failures or weaken the terrain/mission/8kg/success contract. Validate actual modelUsage and completed Opus output, compare both opinions, record accept/modify/reject reasons and one-change/falsifier/evaluation-budget in synthesis.json, then make and implement the final maintain/correct/promote decision. Review actual visual evidence and its limits. Numeric/visual disagreement or a tool-capability failure is not an automatic task failure: inspect the opposing evaluator/criterion and make evidence-backed adjudication under the latest human policy. Never invent observation or approve unresolved evidence. Preserve policy/optimizer/count and all project invariants. Apply hardware changes only from measured phase throughput/memory under explicit human authorization; never tune LR/clip/entropy just to fill memory.
The final event result JSON MUST include review_mode="opus-counter", opus_execution_path, opus_review_path and synthesis_path, all under this frozen policy's operator-review/opus-counter/. Both execution and synthesis must carry the exact event ready_sha256; synthesis.decision must match the final decision. Publish these records with byte/SHA verification. Missing/unavailable/wrong-model Opus output means pending_opus, no solo fallback or promotion, and this event remains pending for a complete review. The standing authorization survives repairs and stage promotions; it ends only on the human's explicit counter/solo/learning stop. No periodic model monitoring.
"@
        }
    }
}
if ($Mode -eq 'DryRun') {
    [pscustomobject]@{model = 'gpt-6.1-sol'; reasoning = 'high'; speed = 'default'; human_resume_authorized = [bool]$ResumeUserStop; command = $CodexExe; arguments = $Arguments; command_line = (ConvertTo-CommandLine (@($CodexExe) + $Arguments))
        stdio = 'files (stdin prompt file, stdout/stderr logs); no pipes'; turn_grace_seconds = $TurnGraceSeconds; skill = $Skill} | ConvertTo-Json -Depth 3
    exit 0
}
if ($Mode -eq 'Artifact' -and $event.kind -ne 'transport-probe') {
    $Instruction += @"

LATEST HUMAN OPERATING INSTRUCTION (2026-10-04): learning runs in the background without a visible realtime GUI. Train/continue/correct/resume through Detach WITHOUT --gui. This supersedes older GUI startup wording above. Keep the exact500n two-round full-sweep videos, captured on the actual GPU in a hidden renderer, and use completed video/metric/integrity artifacts for judgment. Preserve the versioned learning_strategy in checkpoints; phase-bridge-v1 retains25%goal0m,12.5% seeded near-transition practice and62.5%full missions. Practice never counts as formal5..8m success. Refer to the joint Opus5.5 max design document and learning_diagnostics on each500 event. No heartbeat or periodic model polling.

VISUAL REVIEW REMEDIATION: Do not routinely end a review at sampled screenshots/pending_visual. Use scripts/video_review.py prepare on this exact complete evidence into its policy's operator-review/video-audit/<event_id>/; use zoom for every-frame robot detail. This CPU tool preserves all source bytes, records every frame/hash and creates chronological pages with no stride. Open its localhost recorded-video player through available browser tools, play every raw/labeled clip start-to-end, retry dropped-frame clips at slower playback, and inspect every chronological frame page with source-wide context and all synchronized timeseries. Record actual viewed page IDs, observations and playback receipts separately. Playback completion or complete decoding alone is not visual approval. Never claim continuous visual observation from sampled images, a timer or invented receipts. Conclude an evidence-backed visual pass/fail when review is complete; use pending only for a concrete unavailable capability or unresolved content and state the exact blocker. A raw numeric failure requires review of the measurement/criterion/interpretation under docs/GATE_ADJUDICATION.md; confirmed actual task failure forbids promotion. A missing playback tool alone does not forbid correction of verified repeated/critical failures after the approved counter completes. Keep completed earlier reviews and all failures immutable; no duplicate GPU exams or Opus reviews of an already completed same READY.
"@
    $Instruction += @"

LATEST DIRECT HUMAN MANAGER ASSIGNMENT (2026-10-07): Codex is the sole manager. The user requested autonomous operation and notifications on every completed500n. Read docs/operations/CODEX_MANAGER_HANDOFF_20261007.md and the current review-dispatch.json; preserve ended Opus authorization and the selected power mode. Finish this event through actual verification and necessary corrections. Do not repeat a completed same-READY/same-contract review. Reconcile existing exact receipts first. Before a new correction, check the previous correction's registered safety/rollback conditions with matched episode kinds, denominators, contract, application count and any intermediate changes. At least1000 actual completed updates of exposure are needed for normal effect judgment; safety deterioration or learning collapse requires immediate action. A 500 exam's isolated failure is not a reward-change justification. Numeric/visual disagreement requires two-sided measurement and actual-motion analysis; it is not automatically a criterion defect. Never force an obscured motion to pass or fail. Inspect all stages' two rounds across the whole route, not just current-stage footage or the final seconds. A missed continuous-player capability alone does not prevent an evidence-backed verdict from complete chronological frames. Preserve the original review and any actual content limitation. Promotion must satisfy stage-gate-v2 under the selected policy's own lineage, current criteria, integrity and safety. Historical passes cannot automatically promote the present policy. The existing stage-3 baseline is maintain because 2000/46824 full missions have safety failure (4.2713 percent >3 percent); the reboot lost266 policy updates and this is distinct from displayed count.

Write the exact final result receipt after verified review/action/publication, including stage/update, safety/success rates with denominators, actual action/verification, unresolved issue and next check. The launcher delivers this receipt to the user's desktop chat ($ReviewThread) through scripts/codex_event_notify.py and the installed Codex app MCP server. Do not send a second message yourself or create notification polling. The receiver reports this completed result only, with no duplicate review, new controller or training operation. CLI completion is not notification delivery. Do not message other chats or reactivate Opus without fresh direct human authorization.
"@
}
$RunRoot = Join-Path $ProjectRoot 'runs\delivery'
$Evidence = @{ mode = $Mode; requested_run = $Run; model = 'gpt-6.1-sol'; reasoning = 'high'; service_tier = 'default'; sandbox = 'danger-full-access' }
if ($Mode -eq 'Artifact') { $Evidence.review_thread=$ReviewThread; $Evidence.event_path=$EventPath; $Evidence.required_review_mode=$RequiredReviewMode; $Evidence.required_counter_effort=$RequiredCounterEffort }
$script:TurnResult = $null
Invoke-ControllerTurn -RunRoot $RunRoot -LogRoot (Join-Path $ProjectRoot 'logs\controllers') -Exe $CodexExe -ControllerArguments $Arguments -Prompt $Instruction -Cwd $ProjectRoot -GraceSeconds $TurnGraceSeconds -Evidence $Evidence
if ($Mode -eq 'Artifact' -and $event.kind -eq 'ready-review' -and $RequiredReviewMode -eq 'opus-counter') {
    & (Join-Path $ProjectRoot 'vendor/IsaacLab/.venv/Scripts/python.exe') -X utf8 (Join-Path $ProjectRoot '.agents/skills/opus-counter/scripts/review_mode.py') --project $ProjectRoot verify --event $EventPath --required-mode $RequiredReviewMode --required-effort $RequiredCounterEffort
    if ($LASTEXITCODE -ne 0) { throw 'Required Opus counter receipt is incomplete; event must stay queued' }
}
if ($Mode -eq 'Artifact' -and $event.kind -ne 'transport-probe' -and $script:TurnResult.turn_event -eq 'turn.completed') {
    & (Join-Path $ProjectRoot 'vendor/IsaacLab/.venv/Scripts/python.exe') -X utf8 (Join-Path $ProjectRoot 'scripts/codex_event_notify.py') --event $EventPath
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Review and notification are separate: notification failed; preserve its receipt without repeating the review.' }
}
