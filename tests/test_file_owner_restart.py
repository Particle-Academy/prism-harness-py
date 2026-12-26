"""One save after a crash, a restart or another machine's lock, through FileSessionStore.

Only the operating system's answers are stood in for: restarts live in the
records, processes are real.
"""

from __future__ import annotations

import errno
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from prism_harness import FileSessionStore, HarnessError
from prism_harness.stores import _file_lock_identity as identities

try:
    from prism_harness.stores import _file_lock_boot_history as history
except ImportError:  # A version without the boot history.
    history = None  # type: ignore[assignment]

VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "file-lock-boot-history.json").read_text(encoding="utf-8")
)
WINDOWS, DARWIN = sys.platform == "win32", sys.platform == "darwin"
ROWS = [r for r in VECTORS["owners"]["rows"] if sys.platform in r.get("platforms", [sys.platform])]
CRASHED = next(row for row in ROWS if row["id"] == "crash-then-restart")
EARLIER = "cab3b08a-42c0-4a51-a321-22505df42487"
needs_records = pytest.mark.skipif(DARWIN, reason="macOS keeps no record of earlier starts")


def by_id(case_id: str) -> str:
    return next(str(c["boot_id"]) for c in VECTORS["windows"]["cases"] if c["id"] == case_id)


@pytest.fixture(scope="module")
def pids() -> Iterator[dict[str, int]]:
    live = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait(20)
    try:
        yield {"live": live.pid, "dead": gone.pid}
        assert live.poll() is None
    finally:
        live.kill()
        live.wait(20)


@pytest.fixture
def system(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The running boot and the machine's records, as a new process finds them."""
    native = identities.native_identity()
    assert native is not None and native["pid_namespace"] is not None
    local = dict(native)
    if sys.platform == "linux":
        local["pid_namespace"] = "pid:[4026531836]"
    if WINDOWS:
        local["boot_id"] = "cim-utc-ticks:639328402952126680"
        stdout = "".join(line + "\n" for line in VECTORS["windows"]["stdout_lines"])
    else:
        running = str(local["boot_id"]).replace("-", "")
        stdout = f" -1 {EARLIER.replace('-', '')} Mon 2026-12-21\n  0 {running} Tue 2026-12-22\n"
    answers = SimpleNamespace(
        local=local, stdout=stdout, stderr="", calls=0, bounds=[], answered=None, passed=0.0
    )
    answers.mounts = mounts("plain-host")
    monkeypatch.setattr(identities, "_established", local)
    if history is not None:

        def run(*args: Any, **options: Any) -> SimpleNamespace:
            answers.calls += 1
            answers.bounds.append(options["timeout"])
            if answers.answered is not None:
                assert answers.answered.wait(20)
            if answers.stdout is None:
                raise subprocess.CalledProcessError(1, "refused")
            out, err = answers.stdout.encode(), answers.stderr.encode()
            if options.get("text") or options.get("encoding"):  # How 35b413c asked.
                return SimpleNamespace(stdout=out.decode(), stderr=err.decode())
            return SimpleNamespace(stdout=out, stderr=err)

        def read_mountinfo() -> str:
            if answers.mounts is None:
                raise PermissionError("refused")
            return str(answers.mounts)

        history._reset_after_fork()
        monkeypatch.setattr(history, "_read_mountinfo", read_mountinfo, raising=False)
        monkeypatch.setattr(
            history, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + answers.passed)
        )
        monkeypatch.setattr(
            history,
            "subprocess",
            SimpleNamespace(
                run=run,
                DEVNULL=subprocess.DEVNULL,
                SubprocessError=subprocess.SubprocessError,
            ),
        )
    return answers


def mounts(case_id: str) -> str:
    lines = next(c["lines"] for c in VECTORS["linux"]["mounts"] if c["id"] == case_id)
    return "".join(line + "\n" for line in lines)


def arrive(system: SimpleNamespace, row: dict[str, Any]) -> None:
    asker = row.get("asker")
    if asker == "other-namespace":
        system.local["pid_namespace"] = "pid:[4026533731]"
    elif asker == "fake-boot-id":
        system.mounts = mounts("systemd-nspawn")
    elif asker == "mounts-unreadable":
        system.mounts = None
    if "log" in row:
        logs = VECTORS["windows"]["other_logs"]
        lines = next(log["stdout_lines"] for log in logs if log["id"] == row["log"])
        system.stdout = "".join(line + "\n" for line in lines)


def boot_of(kind: str, local: dict[str, Any]) -> str:
    if kind == "running":
        return str(local["boot_id"])
    if kind == "corrected":
        return by_id("reported-a")
    if kind == "earlier":
        return by_id("previous-boot") if WINDOWS else EARLIER
    if kind == "foreign":
        return by_id("another-machine") if WINDOWS else "5f256ed5-0014-474f-ada2-5052a9b7bf09"
    return "unknown"


def plant(
    lock: Path, row: dict[str, Any], local: dict[str, Any], pids: dict[str, int]
) -> dict[str, bytes]:
    nonce = secrets.token_hex(16)
    realm = local["pid_namespace"]
    owner = {
        "version": 2,
        "pid": pids[row["pid"]],
        "identity": {
            "platform": local["platform"],
            "boot_id": row.get("boot_id") or boot_of(row["boot"], local),
            "pid_namespace": {
                "same": realm,
                "other": realm + ":other",
                "initial": "pid:[4026531836]",
                "none": None,
            }[row["realm"]],
        },
        "nonce": nonce,
        "released": row["released"],
        "expires_at": 1,
    }
    written = {
        "extra-field": {**owner, "host": "this one"},
        "other-nonce": {**owner, "nonce": "a" * 32},
    }.get(row["record"], owner)
    end = "" if row["record"] == "truncated" else "\n"
    files = {f"owner-{nonce}.json": (json.dumps(written) + end).encode()}
    if row["record"] == "doubled":
        files[f"owner-{'b' * 32}.json"] = (json.dumps({**owner, "nonce": "b" * 32}) + "\n").encode()
    lock.mkdir()
    for name, raw in files.items():
        (lock / name).write_bytes(raw)
    return files


def fixture(tmp_path: Path) -> tuple[FileSessionStore, Path]:
    store = FileSessionStore(tmp_path)
    return store, store._path_for("k").with_suffix(".json.lock")


@pytest.mark.parametrize("row", ROWS, ids=lambda row: str(row["id"]))
def test_one_save_after(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int], row: dict[str, Any]
) -> None:
    arrive(system, row)
    store, lock = fixture(tmp_path)
    files = plant(lock, row, system.local, pids)
    expected = row["expected"]
    if DARWIN and expected == "reclaimed" and row["boot"] == "earlier":
        expected = "unproven"  # Nothing on macOS proves an earlier start ended.
    ran: list[int] = []
    if expected == "reclaimed":
        store.with_lock("k", lambda: ran.append(1), 10, 5)
        assert ran == [1]
        assert not lock.exists()
        return
    with pytest.raises(HarnessError) as caught:
        store.with_lock("k", lambda: ran.append(1), 10, 0.1)
    assert caught.value.code == "session_locked"
    assert caught.value.lock_owner == expected
    assert ran == []
    assert {path.name: path.read_bytes() for path in lock.iterdir()} == files
    for secret in (str(lock), str(pids["live"]), *files, "[k]"):
        assert secret not in str(caught.value) + repr(caught.value)


@needs_records
def test_holds_an_earlier_owner_when_the_records_cannot_be_read_and_asks_once(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int]
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, CRASHED, system.local, pids)
    system.stdout = None
    for wait in (0.3, 0):
        with pytest.raises(HarnessError) as caught:
            store.with_lock("k", lambda: None, 10, wait)
        assert caught.value.lock_owner == "unproven"
    assert system.calls == 1


@needs_records
def test_asks_again_after_a_minute_within_a_bounded_query(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int]
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, CRASHED, system.local, pids)
    records, system.stdout = system.stdout, None
    with pytest.raises(HarnessError):
        store.with_lock("k", lambda: None, 10, 0)
    system.stdout, system.passed = records, 59.0
    with pytest.raises(HarnessError) as caught:
        store.with_lock("k", lambda: None, 10, 0)
    assert caught.value.lock_owner == "unproven"
    system.passed = 61.0
    assert store.with_lock("k", lambda: 7, 10, 5) == 7
    assert system.bounds == [10, 10]


@pytest.mark.skipif(not WINDOWS, reason="the Windows query")
def test_holds_an_earlier_owner_when_the_query_also_reports_an_error(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int]
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, CRASHED, system.local, pids)
    system.stderr = "the log could not be read to its end"
    with pytest.raises(HarnessError) as caught:
        store.with_lock("k", lambda: None, 10, 0.1)
    assert caught.value.lock_owner == "unproven"


@pytest.mark.parametrize("boot", ["running"] if DARWIN else ["running", "earlier"])
def test_enters_without_waiting_once_it_removed_a_dead_owner(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int], boot: str
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, {**CRASHED, "boot": boot}, system.local, pids)
    assert store.with_lock("k", lambda: 7, 10, 0) == 7


@needs_records
def test_keeps_to_the_wait_of_a_save_that_finds_another_one_asking(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int]
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, CRASHED, system.local, pids)
    system.answered = threading.Event()
    entered: list[int] = []
    asking = threading.Thread(
        target=lambda: store.with_lock("k", lambda: entered.append(1), 10, 5), daemon=True
    )
    asking.start()
    deadline = time.monotonic() + 10
    while system.calls == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    refused: list[str | None] = []

    def second() -> None:
        try:
            store.with_lock("k", lambda: None, 10, 0)
        except HarnessError as error:
            refused.append(error.lock_owner)

    other = threading.Thread(target=second, daemon=True)
    other.start()
    other.join(5)
    assert (system.calls, refused, entered) == (1, ["unproven"], [])
    system.answered.set()
    asking.join(20)
    assert entered == [1]


@pytest.mark.skipif(WINDOWS, reason="os.kill is the POSIX probe")
@pytest.mark.parametrize("boot", ["running", "earlier"] if sys.platform == "linux" else ["running"])
def test_holds_an_owner_whose_pid_it_may_not_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system: SimpleNamespace,
    pids: dict[str, int],
    boot: str,
) -> None:
    store, lock = fixture(tmp_path)
    # The recorded PID is free, so only the refusal can keep the lock.
    files = plant(lock, {**CRASHED, "boot": boot}, system.local, pids)
    probed: list[tuple[int, int]] = []

    def refuse(pid: int, signal: int) -> None:
        probed.append((pid, signal))
        raise PermissionError(errno.EPERM, "not permitted")

    entered: list[int] = []
    with monkeypatch.context() as patch:
        patch.setattr(os, "kill", refuse)
        with pytest.raises(HarnessError) as caught:
            store.with_lock("k", lambda: entered.append(1), 10, 0.1)
    assert (caught.value.code, caught.value.lock_owner) == ("session_locked", "running")
    assert set(probed) == {(pids["dead"], 0)}
    assert entered == []
    assert {path.name: path.read_bytes() for path in lock.iterdir()} == files


def test_asks_for_no_system_record_under_ordinary_contention(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int]
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, {**CRASHED, "boot": "running", "pid": "live"}, system.local, pids)
    with pytest.raises(HarnessError) as caught:
        store.with_lock("k", lambda: None, 10, 0.1)
    assert caught.value.lock_owner == "running"
    assert system.calls == 0


@needs_records
def test_workers_that_find_the_same_dead_owner_enter_one_at_a_time(
    tmp_path: Path, system: SimpleNamespace, pids: dict[str, int]
) -> None:
    store, lock = fixture(tmp_path)
    plant(lock, CRASHED, system.local, pids)
    guard = threading.Lock()
    overlaps: list[int] = []
    entered: list[int] = []

    def save() -> None:
        if not guard.acquire(blocking=False):
            overlaps.append(1)
            return
        time.sleep(0.005)
        entered.append(1)
        guard.release()

    workers = [
        threading.Thread(target=lambda: store.with_lock("k", save, 10, 10)) for _ in range(6)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(20)
    assert (len(entered), overlaps) == (6, [])
