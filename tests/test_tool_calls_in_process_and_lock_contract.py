"""Tool calls run in this process, and the store lock contract.

In PHP, core runs ``concurrent()`` tools in CHILD PROCESSES, which
hold none of the runtime's hooks, so their journal row is written by the
parent. Python has no such path: every ungated call runs in THIS process and
thread, one after another, after ONE write of all their started rows. A tool
that says it is concurrent (a PHP habit) changes nothing. Proved at the public
seam (``AgentRuntime.send``), and by a scan of the code in ``src`` (comments
and strings left out) that fails the day it names ``multiprocessing``,
``concurrent.futures``, ``ProcessPoolExecutor``, ``ThreadPoolExecutor``,
``to_thread``, ``run_in_executor``, ``threading.Thread(``, ``os.fork`` or
``asyncio.gather``, or has a line beginning ``from concurrent``, or a line
beginning ``import subprocess`` or ``from subprocess`` outside the file store's
two identity-query files.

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
import tokenize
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
    directory = tempfile.mkdtemp(prefix="prism-harness-in-process-")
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


# Every way src could hand work to another process or thread. Matched against
# code only: comments and strings are blanked first, so prose that names one
# (a docstring pointing a host at ``asyncio.to_thread``) is not a hit.
_OFF_THREAD = re.compile(
    r"\b(multiprocessing|concurrent\.futures|ProcessPoolExecutor|ThreadPoolExecutor"
    r"|os\.fork|asyncio\.gather|to_thread|run_in_executor)\b"
    r"|^\s*from\s+concurrent\b"
    r"|\bthreading\.Thread\s*\("
    r"|^\s*(import|from)\s+subprocess\b",
    re.MULTILINE,
)
_SUBPROCESS = re.compile(r"^\s*(import|from)\s+subprocess\b", re.MULTILINE)
# The file store's identity query runs one fixed system command, never a tool
# call. These two files, by exact name, may import subprocess; nothing else,
# and nothing else in them is exempt.
_IDENTITY_FILES = frozenset(
    {"stores/_file_lock_identity.py", "stores/_file_lock_windows_identity.py"}
)


def _code_only(path: Path) -> str:
    """``path``'s source with every comment and string blanked to spaces."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    drop = {tokenize.COMMENT, tokenize.STRING}
    drop |= {getattr(tokenize, name) for name in ("FSTRING_MIDDLE",) if hasattr(tokenize, name)}
    with path.open("rb") as stream:
        tokens = [token for token in tokenize.tokenize(stream.readline) if token.type in drop]
    for token in reversed(tokens):
        (start_row, start_col), (end_row, end_col) = token.start, token.end
        for row in range(start_row, end_row + 1):
            line = lines[row - 1]
            begin = start_col if row == start_row else 0
            end = end_col if row == end_row else len(line.rstrip("\r\n"))
            lines[row - 1] = line[:begin] + " " * (end - begin) + line[end:]
    return "".join(lines)


def off_thread_hits(src: Path) -> list[str]:
    """Each ``src`` file whose code hands work to another process or thread."""
    hits = []
    for path in sorted(src.rglob("*.py")):
        name = str(path.relative_to(src)).replace("\\", "/")
        code = _code_only(path)
        if name in _IDENTITY_FILES:
            code = _SUBPROCESS.sub("", code)
        if _OFF_THREAD.search(code):
            hits.append(name)
    return hits


def test_src_runs_no_tool_call_in_another_process_or_thread() -> None:
    """There is no out-of-process path to journal. The file store's identity
    query (a fixed system command, no tool call) may import subprocess, in
    exactly its two files; nothing in src may name a process or thread pool,
    an executor, ``to_thread``, ``run_in_executor``, a new
    ``threading.Thread(``, ``os.fork`` or ``asyncio.gather``."""
    assert off_thread_hits(Path(prism_harness.__file__).parent) == []


def test_the_scan_sees_code_and_not_prose(tmp_path: Path) -> None:
    (tmp_path / "prose.py").write_text(
        '"""Wrap it in asyncio.to_thread."""\n# threading.Thread(target=x)\n', encoding="utf-8"
    )
    (tmp_path / "stores").mkdir()
    (tmp_path / "stores" / "_file_lock_identity.py").write_text(
        "import subprocess\n", encoding="utf-8"
    )
    assert off_thread_hits(tmp_path) == []
    for body in (
        "from concurrent import futures\n",
        "import asyncio\nasyncio.to_thread(print)\n",
        "loop.run_in_executor(None, print)\n",
        "import threading\nthreading.Thread(target=print).start()\n",
    ):
        (tmp_path / "code.py").write_text(body, encoding="utf-8")
        assert off_thread_hits(tmp_path) == ["code.py"], body
    (tmp_path / "code.py").unlink()
    (tmp_path / "stores" / "_file_lock_identity.py").write_text(
        "import subprocess\nimport threading\nthreading.Thread(target=print)\n",
        encoding="utf-8",
    )
    (tmp_path / "stores" / "_file_lock_read.py").write_text("import subprocess\n", encoding="utf-8")
    assert off_thread_hits(tmp_path) == [
        "stores/_file_lock_identity.py",
        "stores/_file_lock_read.py",
    ]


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
