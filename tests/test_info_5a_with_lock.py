"""G-387 round-16 final review (PHP reference: sandbox/g387/info5a-READY.txt).

Info 5a: in PHP, core runs ``concurrent()`` tools in CHILD PROCESSES, which
hold none of the runtime's hooks, so their journal row is written by the
parent. Python has no such path: every ungated call runs in THIS process and
thread, one after another, after ONE write of all their started rows. A tool
that says it is concurrent (a PHP habit) changes nothing. Proved at the public
seam (``AgentRuntime.send``), and by a scan that fails the day ``src`` imports
a process or thread pool to run tool calls.

The store lock contract (README "Store lock contract"): ``with_lock`` is not
reentrant on one key, is released when the callback raises, and re-raises the
callback's exception unchanged.

No network; every store is in memory or a temporary directory.
"""

from __future__ import annotations

import os
import re
import socket
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import prism_harness
from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
)
from prism_harness.thread_rows import STARTED


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


MODES = ModeRegistry(
    {
        "default": "work",
        "modes": {
            "work": {"system_prompt": "Work.", "tools": ["free", "together"], "max_steps": 4}
        },
    }
)


class Probe:
    """A tool that records where, and after what, it ran."""

    def __init__(
        self,
        name: str,
        seen: list[dict[str, Any]],
        session: list[Session],
        concurrent: bool = False,
    ) -> None:
        self.name = name
        # What a PHP tool would say; Python ignores it.
        self.concurrent = concurrent
        self._seen = seen
        self._session = session

    def handle(self, args: dict[str, Any]) -> Any:
        started = [
            row[STARTED]["tool_call_id"]
            for row in self._session[0].thread().rows()
            if row.get("type") == "tool_result" and isinstance(row.get(STARTED), dict)
        ]
        self._seen.append(
            {
                "name": self.name,
                "pid": os.getpid(),
                "thread": threading.get_ident(),
                "started_before_run": sorted(started),
            }
        )
        return f"{self.name}:{args.get('n')}"


def test_every_ungated_call_runs_in_this_process_and_thread_after_its_started_row() -> None:
    seen: list[dict[str, Any]] = []
    holder: list[Session] = []
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[
                LlmToolCall("t1", "together", {"n": 1}),
                LlmToolCall("f1", "free", {"n": 2}),
                LlmToolCall("t2", "together", {"n": 3}),
            ],
        ),
        LlmResponse(text="Done.", finish_reason="stop"),
    ]

    def client(_request: LlmRequest) -> LlmResponse:
        return responses.pop(0) if len(responses) > 1 else responses[0]

    tools = (
        ToolRegistry()
        .register(Probe("free", seen, holder))
        .register(Probe("together", seen, holder, concurrent=True))
    )
    runtime = AgentRuntime(client=client, modes=MODES, tools=tools)
    directory = tempfile.mkdtemp(prefix="prism-harness-info5a-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode("work").using_provider("anthropic").using_model("claude-sonnet-5-5")
    holder.append(session)

    response = runtime.send(session, "Go")

    assert response.finish_reason != "awaiting_approval"
    assert [s["name"] for s in seen] == ["together", "free", "together"]
    for s in seen:
        assert s["pid"] == os.getpid()
        assert s["thread"] == threading.get_ident()
        # Write-ahead: every call of the batch is journaled before the first runs.
        assert s["started_before_run"] == ["f1", "t1", "t2"]


def test_src_runs_no_tool_call_in_another_process_or_thread() -> None:
    """There is no out-of-process path to journal. The file store's identity
    query (a fixed system command, no tool call) is the only allowed hit."""
    pattern = re.compile(
        r"\b(multiprocessing|concurrent\.futures|ProcessPoolExecutor|ThreadPoolExecutor|os\.fork|asyncio\.gather)\b"
        r"|^\s*(import|from)\s+subprocess\b",
        re.MULTILINE,
    )
    src = Path(prism_harness.__file__).parent
    offending = sorted(
        str(path.relative_to(src)).replace("\\", "/")
        for path in src.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    )
    assert [path for path in offending if not path.startswith("stores/_file_lock")] == []


@pytest.mark.parametrize("kind", ["memory", "file"])
def test_with_lock_is_not_reentrant_and_different_keys_nest(kind: str) -> None:
    store = (
        MemorySessionStore()
        if kind == "memory"
        else FileSessionStore(tempfile.mkdtemp(prefix="prism-harness-lock-"))
    )
    inner: list[bool] = []

    def nested() -> str:
        try:
            store.with_lock("s:1", lambda: inner.append(True), 10, 0.2)
        except HarnessError as error:
            return str(error.code)
        return "ran"

    assert store.with_lock("s:1", nested, 10, 1) == "session_locked"
    assert inner == []
    assert (
        store.with_lock("s:1", lambda: store.with_lock("s:2", lambda: "both", 10, 0.2), 10, 1)
        == "both"
    )


@pytest.mark.parametrize("kind", ["memory", "file"])
def test_with_lock_releases_on_raise_and_reraises_unchanged(kind: str) -> None:
    store = (
        MemorySessionStore()
        if kind == "memory"
        else FileSessionStore(tempfile.mkdtemp(prefix="prism-harness-lock-"))
    )
    mine = RuntimeError("mine")

    def boom() -> None:
        raise mine

    with pytest.raises(RuntimeError) as caught:
        store.with_lock("s:1", boom, 10, 1)
    assert caught.value is mine
    assert store.with_lock("s:1", lambda: "again", 10, 0.2) == "again"
