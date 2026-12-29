"""The harness records that an approved call is starting only while that call
is open and approved, judged on the rows it writes the record after.

Entered at the public seam, on file stores; the model is scripted. The checks
read the stored rows and the file the tool itself writes.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest
from test_runtime import GUARDED, CountingTool, once

import prism_harness.session as session_module
from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)

T = TypeVar("T")
ROUNDS = 5


class Paying:
    """Writes one line per run, as a tool acting outside the store does."""

    def __init__(self, paid: Path) -> None:
        self._paid = paid

    @property
    def name(self) -> str:
        return "echo"

    def handle(self, args: dict[str, Any]) -> Any:
        with self._paid.open("a", encoding="utf-8") as file:
            file.write("paid\n")
        time.sleep(0.3)
        return "paid"


def holds_a_start(payload: dict[str, Any]) -> bool:
    messages = payload.get("messages") or []
    return bool(messages) and "harness_started" in messages[-1]["message"]


class LapsingStore(FileSessionStore):
    """A session lock whose lease has run out: it keeps nobody out. The
    conversation's own lock keeps working, and reading takes a while."""

    def __init__(self, directory: str) -> None:
        super().__init__(directory)
        self._read_open = directory

    def get(self, key: str) -> dict[str, Any] | None:
        found = super().get(key)
        if key.endswith(":thread"):
            if found is not None and not any(
                "harness_started" in entry["message"] for entry in found["messages"]
            ):
                # This process read the call before any start was stored.
                Path(self._read_open, f"read-open-{os.getpid()}.txt").touch()
            time.sleep(0.05)
        return found

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        if not key.endswith(":thread"):
            return callback()
        return super().with_lock(key, callback, ttl_seconds, 30)


class EndingStore(FileSessionStore):
    """Its process ends at the moment the start would be stored."""

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if holds_a_start(payload):
            os._exit(9)
        super().put(key, payload, ttl_seconds)


class RefusingStore(FileSessionStore):
    """Refuses the conversation's lock the ``refuse``-th time it is asked for
    it, and notes which of them stored a start."""

    refuse = 0

    def __init__(self, directory: str) -> None:
        super().__init__(directory)
        self.asked = 0
        self.starts: list[int] = []

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        if key.endswith(":thread"):
            self.asked += 1
            if self.asked == self.refuse:
                raise HarnessError.session_locked(key, wait_seconds)
        return super().with_lock(key, callback, ttl_seconds, wait_seconds)

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if holds_a_start(payload):
            self.starts.append(self.asked)
        super().put(key, payload, ttl_seconds)


class PlainLocks(FileSessionStore):
    """A lock asked for again by its own holder is an error, never a wait."""

    def __init__(self, directory: str) -> None:
        super().__init__(directory)
        self.held: set[str] = set()
        self.asked: list[str] = []

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        self.asked.append(key)
        assert key not in self.held, f"{key} is asked for by its own holder"
        self.held.add(key)
        try:
            return super().with_lock(key, callback, ttl_seconds, wait_seconds)
        finally:
            self.held.discard(key)


def conversation(store: FileSessionStore) -> Session:
    harness = PrismHarness(
        drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
    )
    session = harness.for_(Participant("User", 1)).session("support")
    return (
        session.using_mode("guarded").using_provider("anthropic").using_model("claude-sonnet-5-5")
    )


def runtime(directory: Path, *calls: LlmToolCall) -> AgentRuntime:
    """The model asks for ``calls`` in its first answer, and for nothing after."""

    def client(_: LlmRequest) -> LlmResponse:
        return LlmResponse(text="Finished.", finish_reason="stop")

    return AgentRuntime(
        client=once(list(calls)) if calls else client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(Paying(directory / "paid.txt"))
        .register(CountingTool("shout", {})),
    )


def approved(directory: Path) -> Session:
    """A conversation whose one waiting call has a person's yes."""
    session = conversation(FileSessionStore(str(directory)))
    asking = runtime(directory, LlmToolCall("p", "echo", {"value": "P"}))
    waiting = asking.send(session, "go").pending_approvals
    record_approval(session, waiting[0].id, True)
    return session


def paid(directory: Path) -> int:
    file = directory / "paid.txt"
    return len(file.read_text(encoding="utf-8").splitlines()) if file.exists() else 0


def rows(directory: Path) -> list[dict[str, Any]]:
    entries = conversation(FileSessionStore(str(directory))).thread().messages()
    return [entry.message for entry in entries]


def starts(directory: Path) -> int:
    return sum("harness_started" in row for row in rows(directory))


def decisions(directory: Path) -> list[bool]:
    return [
        answer["approved"]
        for row in rows(directory)
        for answer in row.get("tool_approval_responses") or []
    ]


def results(directory: Path) -> list[Any]:
    return [entry["result"] for row in rows(directory) for entry in row.get("tool_results") or []]


#: How the process of a turn ends that no longer holds the lock on its session.
LOCK_LOST = 7


def _continue(directory: str, kind: type[FileSessionStore], ready: Any) -> None:
    session = conversation(kind(directory))
    client = runtime(Path(directory))
    if ready is not None:
        ready.wait(60)
    try:
        client.send(session, "next")
    except HarnessError as error:
        if error.code != "session_lock_lost":
            raise
        sys.exit(LOCK_LOST)


def worker(directory: Path, kind: type[FileSessionStore], ready: Any = None) -> Any:
    process = multiprocessing.get_context("spawn").Process(
        target=_continue, args=(str(directory), kind, ready)
    )
    process.start()
    return process


def test_two_turns_that_resume_one_approval(tmp_path: Path) -> None:
    read_open: list[int] = []
    for number in range(ROUNDS):
        directory = tmp_path / str(number)
        directory.mkdir()
        approved(directory)
        ready = multiprocessing.get_context("spawn").Barrier(2)
        both = [worker(directory, LapsingStore, ready) for _ in range(2)]
        for process in both:
            process.join(90)

        # The lock keeps nobody out here, so one of them can find that it lost it.
        assert sorted(process.exitcode or 0 for process in both) in ([0, 0], [0, LOCK_LOST])
        assert (starts(directory), paid(directory)) == (1, 1)
        read_open.append(len(list(directory.glob("read-open-*.txt"))))
    # Both turns read the call while it was open, in at least one round.
    assert max(read_open) == 2


def test_a_start_that_cannot_be_stored_leaves_the_approval_for_the_next_turn(
    tmp_path: Path,
) -> None:
    (tmp_path / "a").mkdir()
    approved(tmp_path / "a")
    watched = RefusingStore(str(tmp_path / "a"))
    runtime(tmp_path / "a").send(conversation(watched), "next")
    [when] = watched.starts

    directory = tmp_path / "b"
    directory.mkdir()
    approved(directory)
    refusing = RefusingStore(str(directory))
    refusing.refuse = when
    with pytest.raises(HarnessError) as refused:
        runtime(directory).send(conversation(refusing), "next")

    assert refused.value.code == "session_locked"
    assert (starts(directory), paid(directory)) == (0, 0)
    # After the refusal it may ask again, to store results of calls that already ran.
    assert refusing.asked >= when
    assert decisions(directory) == [True]

    runtime(directory).send(conversation(FileSessionStore(str(directory))), "next")
    runtime(directory).send(conversation(FileSessionStore(str(directory))), "next")

    assert (starts(directory), paid(directory), results(directory)) == (1, 1, ["paid"])


def test_a_turn_that_ends_before_the_start_is_stored_leaves_the_approval_for_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approved(tmp_path)
    ending = worker(tmp_path, EndingStore)
    ending.join(90)

    assert ending.exitcode == 9
    assert (starts(tmp_path), paid(tmp_path), decisions(tmp_path)) == (0, 0, [True])

    # The turn that ended there gave nothing back: its lease runs out.
    session = conversation(FileSessionStore(str(tmp_path)))
    later = session_module.lease_now() + runtime(tmp_path).lock_ttl(session) + 1
    monkeypatch.setattr(session_module, "lease_now", lambda: later)
    runtime(tmp_path).send(conversation(FileSessionStore(str(tmp_path))), "next")
    runtime(tmp_path).send(conversation(FileSessionStore(str(tmp_path))), "next")

    assert (starts(tmp_path), paid(tmp_path), results(tmp_path)) == (1, 1, ["paid"])


def test_an_approved_call_runs_on_a_store_whose_locks_do_not_nest(tmp_path: Path) -> None:
    approved(tmp_path)
    store = PlainLocks(str(tmp_path))
    runtime(tmp_path).send(conversation(store), "next")

    assert (starts(tmp_path), paid(tmp_path), store.held) == (1, 1, set())
    # Both locks were asked for: the session's and the conversation's.
    assert {key.endswith(":thread") for key in store.asked} == {True, False}
