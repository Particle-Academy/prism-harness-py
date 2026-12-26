"""Which start of THIS machine a lock owner belongs to, by its own system records.

- ``current``: the running system start. The owner's PID can be probed.
- ``earlier``: a start this machine itself recorded and has since ended. On
  Linux the PID must be probed as well: a container that shares this PID
  namespace can carry a boot_id of its own.
- ``unknown``: the records do not show it. It may be another machine's, and its
  owner may be alive.
"""

from __future__ import annotations

import ntpath
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from prism_harness.stores._file_lock_identity import LockIdentity

OwnerBoot = Literal["current", "earlier", "unknown"]
BootHistory = Callable[[str], OwnerBoot]


def _unknown(boot_id: str) -> OwnerBoot:
    return "unknown"


#: Beyond this the lookup is given up and the lock stays held.
_QUERY_SECONDS = 10
_OUTPUT_LIMIT = 4194304
_RETRY_SECONDS = 60.0
_history: BootHistory = _unknown
_sampled_at: float | None = None
_sampling = False
_gate = threading.Lock()

#: The PID namespace a machine starts with. Its number is fixed by the kernel, so
#: it is the same after a restart. Only there does a boot_id name a machine
#: start: a container can carry a boot_id of its own, which ends with nothing.
_INITIAL_REALM = {"linux": "pid:[4026531836]", "win32": "win32:kernel"}


def _reset_after_fork() -> None:
    global _history, _sampled_at, _sampling, _gate
    _history, _sampled_at, _sampling, _gate = _unknown, None, False, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def owner_boot(owner: LockIdentity, local: LockIdentity) -> OwnerBoot:
    """Which start the owner belongs to.

    Never consulted for an owner whose whole identity equals the local one, so
    ordinary contention runs no query. One thread at a time asks the system and
    may exceed its own wait by the query's time; others meanwhile get
    ``unknown`` and go on waiting for as long as they asked to.
    """
    global _history, _sampled_at, _sampling
    # An identity without an established realm proves nothing, on either side.
    if (
        owner["platform"] != local["platform"]
        or owner["pid_namespace"] is None
        or local["pid_namespace"] is None
    ):
        return "unknown"
    boot_id = owner["boot_id"]
    if boot_id == local["boot_id"]:
        return "current"
    initial = _INITIAL_REALM.get(local["platform"])
    if initial is None or not owner["pid_namespace"] == local["pid_namespace"] == initial:
        return "unknown"
    windows = local["platform"] == "win32"
    if (_windows_ticks(boot_id) if windows else _UUID.fullmatch(boot_id)) is None:
        return "unknown"
    with _gate:
        known = _history(boot_id)
        # A clock correction after the last sample adds a value, so a miss is
        # asked again, at most once a minute.
        if (
            known != "unknown"
            or _sampling
            or (_sampled_at is not None and time.monotonic() - _sampled_at < _RETRY_SECONDS)
        ):
            return known
        _sampling = True
    sampled: BootHistory | None = None
    try:
        sampled = _windows_history() if windows else _linux_history(local["boot_id"])
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    finally:
        with _gate:
            _history = sampled or _history
            _sampled_at, _sampling = time.monotonic(), False
    return _history(boot_id)


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def shows_kernel_boot_id(mountinfo: str) -> bool:
    """Whether /proc shows the kernel's own boot_id.

    systemd-nspawn and LXC mount a random one over it, and a journal then lists
    containers that still run.
    """
    proc = False
    for line in mountinfo.split("\n"):
        if line == "":
            continue
        parts = line.split(" - ")
        fields = parts[0].split(" ")
        if len(parts) != 2 or len(fields) < 6 or not parts[1].split(" ")[0]:
            return False
        root, point = fields[3], fields[4]
        if point == "/proc":
            if parts[1].split(" ")[0] != "proc" or root != "/":
                return False
            proc = True
        elif re.fullmatch(r"/proc/sys(?:/kernel(?:/random(?:/boot_id.*)?)?)?", point):
            return False
    return proc


def _read_mountinfo() -> str:
    return Path("/proc/self/mountinfo").read_bytes().decode("utf-8", "replace")


def parse_linux_boots(stdout: str, current_boot_id: str) -> BootHistory | None:
    """``journalctl --list-boots``: the boots in this machine's own journal."""
    lines = stdout.split("\n")
    if len(stdout) > _OUTPUT_LIMIT or lines.pop() != "":
        return None
    boots: set[str] = set()
    for line in lines:
        if re.fullmatch(r" *IDX +BOOT ID +FIRST ENTRY +LAST ENTRY *", line):
            continue
        match = re.fullmatch(r" *-?[0-9]+ ([0-9a-f]{32}) [^\x00-\x1f\x7f\ufffd]+", line)
        if match is None:
            return None
        boots.add(match[1])
    current = current_boot_id.replace("-", "")
    # A journal without the running boot is not evidence about this machine.
    if current not in boots:
        return None

    def classify(boot_id: str) -> OwnerBoot:
        value = boot_id.replace("-", "")
        if value == current:
            return "current"
        return "earlier" if value in boots else "unknown"

    return classify


def _linux_history(current_boot_id: str) -> BootHistory | None:
    if not shows_kernel_boot_id(_read_mountinfo()):
        return None
    child = subprocess.run(
        ["/usr/bin/journalctl", "--list-boots", "--no-pager", "--quiet"],
        env={"LC_ALL": "C"},
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=_QUERY_SECONDS,
        check=True,
    )
    # Bytes, decoded here: text mode would turn a lone CR into a line end.
    return parse_linux_boots(child.stdout.decode("utf-8"), current_boot_id)


def _windows_ticks(boot_id: str) -> int | None:
    match = re.fullmatch(r"cim-utc-ticks:([1-9][0-9]{0,18})", boot_id)
    return None if match is None else int(match[1])


#: CIM reports microseconds, the event log 100 ns: 1 ms covers the rounding and nothing else.
_ROUNDING = 10000


def _event_ticks(value: str) -> int | None:
    match = re.fullmatch(
        r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.([0-9]{1,9}))?Z", value
    )
    if match is None:
        return None
    try:
        since = datetime.strptime(match[1], "%Y-%m-%dT%H:%M:%S") - datetime(1, 1, 1)
    except ValueError:
        return None
    fraction = int((match[2] or "").ljust(7, "0")[:7])
    return (since.days * 86400 + since.seconds) * 10_000_000 + fraction


_VALUE_LIMIT = 200000


def parse_windows_boots(stdout: str) -> BootHistory | None:
    """Every LastBootUpTime each logged boot ever reported.

    Windows moves LastBootUpTime with every clock correction, without limit, so
    two processes of one boot record different values and no tolerance is right.
    Every correction is logged, though: a boot's start plus its corrections so
    far gives each value that boot ever reported.

    Only a start logged as a cold one (boot type 0) ends the start before it.
    Any other, as after hibernation or Fast Startup, may be the same kernel going
    on, so its values join that start's and the PID decides.

    Whether the step after a sleep (reasons 2 and 3) moves the value is not
    documented; both readings are kept. A wrong one matches nothing.
    """
    lines = stdout.replace("\r\n", "\n").split("\n")
    if len(stdout) > _OUTPUT_LIMIT or lines.pop() != "" or not lines:
        return None
    first = re.fullmatch(r"now ([0-9]+)", lines.pop(0))
    now = None if first is None else _windows_ticks("cim-utc-ticks:" + first[1])
    starts: list[_Start] = []
    for line in lines:
        if boot := re.fullmatch(r"boot ([0-9TZ:.-]+)", line):
            ticks = _event_ticks(boot[1])
            if ticks is None:
                return None
            starts.append(_Start(ticks))
        elif kind := re.fullmatch(r"type ([0-9]*)", line):
            if starts and starts[-1].type is None:
                starts[-1].type = kind[1]
        elif step := re.fullmatch(r"step ([0-9]*) ([0-9TZ:.-]+) ([0-9TZ:.-]+)", line):
            before, after = _event_ticks(step[2]), _event_ticks(step[3])
            if before is None or after is None:
                return None
            if starts:  # Otherwise its boot is older than the log.
                starts[-1].steps.append((step[1] in ("2", "3"), after - before))
        else:
            return None

    kernels: list[list[int]] = []
    running: list[list[int]] = []
    count = 0
    for start in starts:
        if start.type == "0" or not kernels:
            kernels.append([])
            running = []
        running.append([start.ticks, start.ticks])
        kernels[-1].append(start.ticks)
        for sleep, by in start.steps:
            count += len(running)
            if count > _VALUE_LIMIT:
                return None
            for value in running:
                value[0] += by
                if not sleep:
                    value[1] += by
                kernels[-1] += value

    def holds(values: list[int], ticks: int) -> bool:
        return any(abs(value - ticks) <= _ROUNDING for value in values)

    # The records must explain the running boot before they may speak for another.
    if now is None or not kernels or not holds(kernels[-1], now):
        return None
    current = kernels.pop()

    def classify(boot_id: str) -> OwnerBoot:
        ticks = _windows_ticks(boot_id)
        if ticks is None:
            return "unknown"
        # First: a value that both starts reported may be a live owner's.
        if holds(current, ticks):
            return "current"
        return "earlier" if any(holds(kernel, ticks) for kernel in kernels) else "unknown"

    return classify


@dataclass
class _Start:
    ticks: int
    type: str | None = None
    steps: list[tuple[bool, int]] = field(default_factory=list)


# Fixed first-party metadata only, under the same boundary as the identity
# query: absolute binary, constant script, no caller input, read only. Kept
# byte-identical to TS.
_COMMAND = r"""
$ErrorActionPreference = 'Stop'
$PSModuleAutoloadingPreference = 'None'
try {
  Import-Module -Name ($PSHOME + '\Modules\Microsoft.PowerShell.Utility\Microsoft.PowerShell.Utility.psd1') -ErrorAction Stop
  Import-Module -Name ($PSHOME + '\Modules\CimCmdlets\CimCmdlets.psd1') -ErrorAction Stop
  $boot = (CimCmdlets\Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop).LastBootUpTime
  if ($null -eq $boot) { throw 'Missing boot identity' }
  [Console]::Out.WriteLine('now ' + $boot.ToUniversalTime().Ticks.ToString([Globalization.CultureInfo]::InvariantCulture))
  $filter = "*[System[(Provider[@Name='Microsoft-Windows-Kernel-General'] and (EventID=1 or EventID=12)) or (Provider[@Name='Microsoft-Windows-Kernel-Boot'] and EventID=27)]]"
  $query = New-Object System.Diagnostics.Eventing.Reader.EventLogQuery('System', [System.Diagnostics.Eventing.Reader.PathType]::LogName, $filter)
  $reader = New-Object System.Diagnostics.Eventing.Reader.EventLogReader($query)
  try {
    while ($null -ne ($record = $reader.ReadEvent())) {
      try {
        $data = @{}
        foreach ($item in ([xml]$record.ToXml()).Event.EventData.Data) { $data[$item.Name] = $item.'#text' }
        if ($record.Id -eq 12) { [Console]::Out.WriteLine('boot ' + $data['StartTime']) }
        elseif ($record.Id -eq 27) { [Console]::Out.WriteLine('type ' + $data['BootType']) }
        else { [Console]::Out.WriteLine('step ' + $data['Reason'] + ' ' + $data['OldTime'] + ' ' + $data['NewTime']) }
      } finally { $record.Dispose() }
    }
  } finally { $reader.Dispose() }
} catch { exit 1 }
"""


def _windows_history() -> BootHistory | None:
    if sys.platform != "win32":
        return None
    root = os.environ.get("SystemRoot")
    if not root or re.match(r"[a-zA-Z]:[\\/]", root) is None or not ntpath.isabs(root):
        return None
    env = {"SystemRoot": root, "windir": root}
    for key in ("TEMP", "TMP"):
        if value := os.environ.get(key):
            env[key] = value
    child = subprocess.run(
        [
            ntpath.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"),
            "-NoProfile",
            "-NonInteractive",
            "-NoLogo",
            "-Command",
            _COMMAND,
        ],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=_QUERY_SECONDS,
        check=True,
        creationflags=0x08000000,
        shell=False,
    )
    return parse_windows_boots(child.stdout.decode("utf-8")) if child.stderr == b"" else None
