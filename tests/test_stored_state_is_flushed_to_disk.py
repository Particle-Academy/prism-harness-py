"""What the file store is given is on disk before ``put`` returns, as far as the system
can do it, and so before an approved call runs.

The calls to the system are noted or replaced, so their order is read on every system.
No test here cuts the power.
"""

from __future__ import annotations

import ctypes
import errno
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool
from test_the_start_of_an_approved_call import (
    approved,
    conversation,
    decisions,
    holds_a_start,
    results,
    starts,
)

from prism_harness import AgentRuntime, FileSessionStore, LlmResponse, ToolRegistry
from prism_harness.stores import _file_state_io as state_io
from prism_harness.stores._file_lock_read import _windows_api

WRITE_ACCESS = 0x40000000
FOLDER = 987_654_321  # What the stand-in for os.open gives for the store's folder.
POSIX = ["the file", "renamed", "the folder"]
WINDOWS = ["the file", "renamed", "the renamed file", "the folder"]


class Store(FileSessionStore):
    """Notes that a start is about to be written."""

    def __init__(self, directory: Path, steps: list[str]) -> None:
        super().__init__(directory)
        self._steps = steps

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if holds_a_start(payload):
            self._steps.append("start")
        super().put(key, payload, ttl_seconds)


class OrdinaryFiles:
    """The Windows calls the store makes, for a system that does not have them."""

    def CreateFileW(self, path: str, access: int, *_: Any) -> Any:
        return os.open(path, os.O_WRONLY if access == WRITE_ACCESS else os.O_RDONLY)

    def ReadFile(self, handle: Any, buffer: Any, size: int, length: Any, _: Any) -> int:
        data = os.read(handle, size)
        ctypes.memmove(buffer, data, len(data))
        length._obj.value = len(data)
        return 1

    def FlushFileBuffers(self, handle: Any) -> int:
        return 1

    def CloseHandle(self, handle: Any) -> int:
        os.close(handle)
        return 1


class Disk:
    """Notes each flush and rename of a state file, in order. The one ``refused`` names
    fails from the first start on: every time, or only once when it is not ``lasting``."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, folder: Path, steps: list[str], as_windows: bool
    ) -> None:
        self.refused, self.lasting = "", True
        self.failure = OSError(errno.EIO, "not flushed")
        self.open: set[Any] = set()
        #: Called once, while the renamed file is open.
        self.while_open: Callable[[], None] | None = None
        self._folder, self._steps, self._flushed = folder, steps, -1
        self._windows: Any = _windows_api() if sys.platform == "win32" else OrdinaryFiles()
        self._os_open, self._os_close = os.open, os.close
        self._os_fsync, self._os_replace = os.fsync, os.replace
        monkeypatch.setattr(os, "open", self._open)
        monkeypatch.setattr(os, "close", self._close)
        monkeypatch.setattr(os, "fsync", self._fsync)
        monkeypatch.setattr(os, "replace", self._replace)
        monkeypatch.setattr(state_io, "_windows_api", lambda: self)
        if as_windows:
            monkeypatch.setattr(state_io, "sys", SimpleNamespace(platform="win32"))

    def _fails(self, name: str) -> bool:
        if name != self.refused or "start" not in self._steps:
            return False
        if not self.lasting and f"no {name}" in self._steps:
            return False
        self._steps.append(f"no {name}")
        return True

    def _open(self, path: Any, *rest: Any, **named: Any) -> int:
        if str(path) != str(self._folder):
            return self._os_open(path, *rest, **named)
        if self._fails("opening the folder"):
            raise self.failure
        self.open.add(FOLDER)
        return FOLDER

    def _close(self, handle: int) -> None:
        if handle == FOLDER:
            self.open.discard(FOLDER)
        else:
            self._os_close(handle)

    def _fsync(self, handle: int) -> None:
        name = "the folder" if handle == FOLDER else "the file"
        if self._fails(name):
            raise self.failure
        if handle != FOLDER:
            self._os_fsync(handle)
            self._flushed = os.fstat(handle).st_size
        self._steps.append(name)

    def _replace(self, source: Any, target: Any) -> None:
        if Path(target).parent != self._folder:
            self._os_replace(source, target)  # A lock's own record.
            return
        whole = os.stat(source).st_size == self._flushed
        self._os_replace(source, target)
        self._flushed = -1
        self._steps.append("renamed" if whole else "renamed, not all of it flushed")

    def CreateFileW(self, path: str, access: int, *rest: Any) -> Any:
        if access != WRITE_ACCESS:
            return self._windows.CreateFileW(path, access, *rest)
        if self._fails("opening the renamed file"):
            return ctypes.c_void_p(-1).value
        handle = self._windows.CreateFileW(path, access, *rest)
        self.open.add(handle)
        return handle

    def ReadFile(self, *given: Any) -> Any:
        return self._windows.ReadFile(*given)

    def FlushFileBuffers(self, handle: Any) -> Any:
        if self._fails("the renamed file"):
            return 0
        done = self._windows.FlushFileBuffers(handle)
        self._steps.append("the renamed file" if done else "the renamed file, not flushed")
        meanwhile, self.while_open = self.while_open, None
        if meanwhile is not None:
            meanwhile()
        return done

    def CloseHandle(self, handle: Any) -> Any:
        self.open.discard(handle)
        return self._windows.CloseHandle(handle)


class Paying:
    name = "echo"

    def __init__(self, steps: list[str]) -> None:
        self._steps = steps

    def handle(self, args: dict[str, Any]) -> Any:
        self._steps.append("the tool")
        return "paid"


def a_runtime(steps: list[str]) -> AgentRuntime:
    tools = ToolRegistry().register(Paying(steps)).register(CountingTool("shout", {}))
    return AgentRuntime(
        client=lambda _: LlmResponse(text="Finished.", finish_reason="stop"),
        modes=GUARDED,
        tools=tools,
    )


@pytest.mark.parametrize("as_windows", [False, True], ids=["this-system", "as-on-windows"])
def test_a_start_is_on_disk_before_the_tool_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, as_windows: bool
) -> None:
    approved(tmp_path)
    steps: list[str] = []
    session = conversation(Store(tmp_path, steps))
    disk = Disk(monkeypatch, tmp_path, steps, as_windows)
    a_runtime(steps).send(session, "next")

    one_put = WINDOWS if as_windows or sys.platform == "win32" else POSIX
    before = steps[: steps.index("the tool")]
    # The start, and behind it the lease of the turn, renewed before each tool.
    assert before[before.index("start") :] == ["start", *one_put, *one_put]
    # And so is everything else this turn stored before it.
    written = [step for step in before if step != "start"]
    assert written == one_put * (len(written) // len(one_put))
    assert steps.count("the tool") == 1
    assert disk.open == set()


@pytest.mark.parametrize("lasting", [False, True], ids=["once", "from-then-on"])
def test_a_start_that_cannot_be_flushed_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lasting: bool
) -> None:
    approved(tmp_path)
    steps: list[str] = []
    session = conversation(Store(tmp_path, steps))
    disk = Disk(monkeypatch, tmp_path, steps, as_windows=False)
    disk.refused, disk.lasting = "the file", lasting
    with pytest.raises(OSError) as raised:
        a_runtime(steps).send(session, "next")
    disk.refused = ""

    assert raised.value is disk.failure
    assert "the tool" not in steps
    assert (starts(tmp_path), decisions(tmp_path), results(tmp_path)) == (0, [True], [])
    assert list(tmp_path.glob("*.tmp")) == []

    # The approval still stands, and a later turn acts on it.
    a_runtime(steps).send(session, "next")
    a_runtime(steps).send(session, "more")
    assert steps.count("the tool") == 1
    assert (starts(tmp_path), results(tmp_path)) == (1, ["paid"])


@pytest.mark.parametrize(
    "refused",
    ["opening the folder", "the folder", "opening the renamed file", "the renamed file"],
)
def test_a_flush_that_fails_after_the_rename_is_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: str
) -> None:
    approved(tmp_path)
    steps: list[str] = []
    session = conversation(Store(tmp_path, steps))
    disk = Disk(monkeypatch, tmp_path, steps, as_windows=True)
    disk.refused = refused
    a_runtime(steps).send(session, "next")
    a_runtime(steps).send(session, "more")

    assert steps.index(f"no {refused}") < steps.index("the tool")
    assert steps.count("the tool") == 1
    assert disk.open == set()
    assert (starts(tmp_path), results(tmp_path)) == (1, ["paid"])


@pytest.mark.parametrize("what", ["put", "get", "forget"])
def test_another_worker_meets_no_error_while_the_renamed_file_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """Only on Windows can an open file stop the other worker; elsewhere this shows nothing."""
    store, other = FileSessionStore(tmp_path), FileSessionStore(tmp_path)
    disk = Disk(monkeypatch, tmp_path, [], as_windows=True)
    work: dict[str, Callable[[], Any]] = {
        "put": lambda: other.put("k", {"n": 2}),
        "get": lambda: other.get("k"),
        "forget": lambda: other.forget("k"),
    }
    left: dict[str, Any] = {"put": {"n": 2}, "get": {"n": 1}, "forget": None}
    begun: list[Future[Any]] = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def meanwhile() -> None:
            begun.append(pool.submit(work[what]))
            if what == "put":
                time.sleep(0.1)  # Its rename may have to wait until the file is closed.
            else:
                begun[0].result(timeout=5)

        disk.while_open = meanwhile
        store.put("k", {"n": 1})
        [one] = begun
        assert one.result(timeout=5) == ({"n": 1} if what == "get" else None)
    assert store.get("k") == left[what]
    assert disk.open == set()
