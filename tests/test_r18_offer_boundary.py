"""What a parked step records about its offer is decided on plain data, by
the runtime the harness was given, under the write's own lock.

- The offer a park records is asked of the runtime REGISTERED with the
  harness; a runtime that merely sends on the session never replaces it, so
  a call its tool was not offered for never runs, however the session is
  resumed.
- The offer is read under the same lock as the write that stores it.
- The record names the calls of the step AS READ: an exact copy of an
  earlier call, dropped by every reader, is never recorded, so a supplied
  call beside it still runs.
- Every host-supplied row and decision is copied to the plain data a store
  keeps, once, at the entry point, and every check runs on that copy: a
  value that is not plain data is refused and nothing is written.

Entered at the real seams: ``AgentRuntime.send``, ``thread().record`` and
``record_approval``. Approving a call the park recorded unsupplied is
refused when it is recorded (``offer_probe_required``), so a test of the
resume asserts that refusal and writes the approval past it
(:mod:`decision_written`): the resume is judged on its own.
"""

from __future__ import annotations

import copy
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest
from decision_written import approval_past_the_offer
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    Durability,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)

NOT_OFFERED = "Tool call was not run because its tool is not offered"
UNOFFERED = "Not run: tool not available."
MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {
            "m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["x", "echo", "later"]}
        },
    }
)


class _HeldInMemory(MemorySessionStore):
    """A memory store declared durable: rows stay the objects written."""

    def durability(self) -> Durability:
        return Durability.DURABLE


def _runtime(counts: dict[str, int], replies: list[LlmResponse], *names: str) -> AgentRuntime:
    tools = ToolRegistry()
    for name in names:
        tools.register(CountingTool(name, counts))

    def client(request: LlmRequest) -> LlmResponse:
        return replies.pop(0) if replies else LlmResponse(text="ok", finish_reason="stop")

    return AgentRuntime(client=client, modes=MODES, tools=tools)


def _harness(kind: str, runtime: AgentRuntime | None) -> PrismHarness:
    if kind == "file":
        directory = tempfile.mkdtemp(prefix="prism-boundary-")
        drivers: dict[str, Any] = {"s": lambda: FileSessionStore(directory)}
    else:
        held = _HeldInMemory()
        drivers = {"s": lambda: held}
    return PrismHarness(drivers=drivers, stores={"ephemeral": "s", "durable": "s"}, runtime=runtime)


def _session(harness: PrismHarness) -> Any:
    return (
        harness.for_(Participant("User", 1))
        .session("p")
        .using_mode("m")
        .using_provider("openai")
        .using_model("x")
    )


def _outcomes(session: Any) -> dict[Any, list[str]]:
    found: dict[Any, list[str]] = {}
    for row in session.thread().rows():
        if row.get("type") == "tool_result":
            for entry in row.get("tool_results", []):
                found.setdefault(entry["tool_call_id"], []).append(entry["result"])
    return found


def _records(session: Any) -> list[Any]:
    thread = session.thread()
    document = thread._store.get(thread._key) or {}
    return [
        entry["message"].get("harness_unsupplied", "<absent>")
        for entry in document.get("messages", [])
        if entry["message"].get("type") == "assistant"
    ]


def _calls_x() -> list[LlmResponse]:
    return [
        LlmResponse(text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "x", {})])
    ]


@pytest.mark.parametrize("resume_with", ["registered", "sender", "fresh-offering", "fresh-not"])
def test_a_sending_runtime_never_replaces_the_registered_one_for_the_park(
    resume_with: str,
) -> None:
    """The harness registers a runtime that does not offer ``x``; another
    runtime that does sends on the session and parks a call to ``x``. The
    record is the registered runtime's view, and ``x`` never runs, whoever
    resumes."""
    counts: dict[str, int] = {}
    registered = _runtime(counts, [], "free")
    harness = _harness("file", registered)
    sender = _runtime(counts, _calls_x(), "free", "x")
    parked = sender.send(_session(harness), "go")
    assert parked.finish_reason == "awaiting_approval"
    assert [r for r in _records(_session(harness)) if r != "<absent>"] == [
        [{"tool_call_id": "c1", "approval_id": parked.pending_approvals[0].id}]
    ]
    approval_past_the_offer(_session(harness), parked.pending_approvals[0].id)

    resumer = {
        "registered": registered,
        "sender": sender,
        "fresh-offering": _runtime(counts, [], "free", "x"),
        "fresh-not": _runtime(counts, [], "free"),
    }[resume_with]
    resumer.send(_session(harness), "")

    assert counts.get("x", 0) == 0
    assert _outcomes(_session(harness))["c1"] == [NOT_OFFERED]


def test_with_no_runtime_registered_the_serving_runtime_answers_for_the_park() -> None:
    """The serving runtime does not supply ``x``: the step parks its call to
    ``echo``, and the call to ``x`` beside it is answered at once and
    recorded on the step as one its offer did not hold. Resumed by a runtime
    that supplies ``x``, the approved call runs and ``x`` never does."""
    counts: dict[str, int] = {}
    harness = _harness("file", None)
    calls = [LlmToolCall("e1", "echo", {}), LlmToolCall("c1", "x", {})]
    sender = _runtime(
        counts,
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)],
        "free",
        "echo",
    )
    parked = sender.send(_session(harness), "go")
    assert parked.finish_reason == "awaiting_approval"
    assert [pending.tool for pending in parked.pending_approvals] == ["echo"]
    assert [r for r in _records(_session(harness)) if r != "<absent>"] == [
        [{"tool_call_id": "c1", "approval_id": None}]
    ]
    # With no runtime registered, the runtime deciding serves the session.
    sender.decide(_session(harness), parked.pending_approvals[0].id, True)

    _runtime(counts, [], "free", "echo", "x").send(_session(harness), "")

    assert counts.get("x", 0) == 0
    assert counts.get("echo") == 1
    assert _outcomes(_session(harness))["c1"] == [UNOFFERED]


def test_the_offer_is_read_under_the_writes_lock() -> None:
    """``x`` is withdrawn as the write takes its lock: the record says it was
    not supplied, and it never runs once supplied again and approved."""
    counts: dict[str, int] = {}
    tools = (
        ToolRegistry().register(CountingTool("free", counts)).register(CountingTool("x", counts))
    )

    def client(request: LlmRequest) -> LlmResponse:
        return LlmResponse(text="ok", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=MODES, tools=tools)
    harness = _harness("file", runtime)
    runtime.send(_session(harness), "hi")
    session = _session(harness)
    store = session.thread()._store
    real_lock = store.with_lock
    withdrawn: list[bool] = []

    def with_lock(key: str, callback: Any, *args: Any, **kwargs: Any) -> Any:
        if key.endswith(":thread") and not withdrawn:
            withdrawn.append(True)
            tools._tools.pop("x", None)
        return real_lock(key, callback, *args, **kwargs)

    store.with_lock = with_lock
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "x", "arguments": {}}],
                "tool_approval_requests": [
                    {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1}
                ],
            }
        ]
    )
    store.with_lock = real_lock
    assert withdrawn
    assert _records(_session(harness))[-1] == [{"tool_call_id": "c1", "approval_id": "a1"}]

    tools.register(CountingTool("x", counts))
    approval_past_the_offer(_session(harness), "a1")
    runtime.send(_session(harness), "")

    assert counts.get("x", 0) == 0
    assert _outcomes(_session(harness))["c1"] == [NOT_OFFERED]


def test_a_copy_of_an_unsupplied_call_beside_a_supplied_one_records_only_the_step_as_read() -> None:
    """A host step carries an exact copy of an earlier call whose tool is not
    supplied, beside a new call whose tool is: the copy is dropped by every
    reader, so it is not recorded; the supplied call runs once once approved
    and the copy never runs."""
    counts: dict[str, int] = {}
    runtime = _runtime(
        counts,
        [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c0", "echo", {"v": 0})],
            )
        ],
        "free",
        "later",
    )
    harness = _harness("file", runtime)
    runtime.send(_session(harness), "go")
    _session(harness).thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c0", "name": "echo", "arguments": {"v": 0}},
                    {"id": "c1", "name": "later", "arguments": {}},
                ],
                "tool_approval_requests": [
                    {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1}
                ],
            }
        ]
    )
    assert _records(_session(harness))[-1] == []
    record_approval(_session(harness), "a1", True)

    runtime.send(_session(harness), "")

    assert counts.get("later", 0) == 1
    assert counts.get("echo", 0) == 0


class _Calls:
    """A host value that is not plain data: it iterates as a list of calls
    and offers a ``to_dict``, but no store keeps it as either."""

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self._calls = calls

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._calls)

    def __len__(self) -> int:
        return len(self._calls)

    def to_dict(self) -> list[dict[str, Any]]:
        return self._calls


@pytest.mark.parametrize("kind", ["file", "memory"])
@pytest.mark.parametrize("where", ["calls", "requests", "row"])
def test_a_row_that_is_not_plain_data_is_refused_and_nothing_is_written(
    kind: str, where: str
) -> None:
    counts: dict[str, int] = {}
    runtime = _runtime(counts, [], "free")
    harness = _harness(kind, runtime)
    runtime.send(_session(harness), "hi")
    before = len(_session(harness).thread().messages())
    calls = [{"id": "c1", "name": "x", "arguments": {}}]
    requests = [{"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1}]
    row: Any = {
        "type": "assistant",
        "content": "",
        "tool_calls": _Calls(calls) if where == "calls" else calls,
        "tool_approval_requests": _Calls(requests) if where == "requests" else requests,
    }
    if where == "row":
        row = {**row, "extra": object()}

    with pytest.raises(TypeError):
        _session(harness).thread().record([row])

    assert len(_session(harness).thread().messages()) == before


class _Flip:
    """A decision value whose truth changes each time it is read."""

    def __init__(self) -> None:
        self.reads = 0

    def __bool__(self) -> bool:
        self.reads += 1
        return self.reads % 2 == 0


@pytest.mark.parametrize("kind", ["file", "memory"])
@pytest.mark.parametrize("value", ["flip", "one", "text"])
def test_a_decision_that_is_not_a_plain_bool_is_refused_and_nothing_is_written(
    kind: str, value: str
) -> None:
    counts: dict[str, int] = {}
    runtime = _runtime(counts, _calls_x(), "free", "x")
    harness = _harness(kind, runtime)
    parked = runtime.send(_session(harness), "go")
    approval = parked.pending_approvals[0].id
    before = copy.deepcopy([e.message for e in _session(harness).thread().messages()])
    approved: Any = {"flip": _Flip(), "one": 1, "text": "yes"}[value]

    with pytest.raises(TypeError):
        record_approval(_session(harness), approval, approved)

    assert [e.message for e in _session(harness).thread().messages()] == before
    runtime.send(_session(harness), "")
    assert counts.get("x", 0) == 0


@pytest.mark.parametrize("approve", [True, False])
def test_junk_beside_a_hosts_requests_lets_no_call_run_without_a_person(approve: bool) -> None:
    """A host step whose requests carry an entry that is not an object reads
    its stored offer as absent: the requested tools stay offered and gated by
    a person. Only the call a person approved runs; an unasked gated call
    and an unapproved one never do."""
    counts: dict[str, int] = {}
    runtime = _runtime(counts, [], "free", "x", "echo")
    harness = _harness("file", runtime)
    runtime.send(_session(harness), "hi")
    _session(harness).thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "x", "arguments": {}},
                    {"id": "c2", "name": "echo", "arguments": {}},
                ],
                "tool_approval_requests": [
                    "junk",
                    {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1},
                    7,
                ],
            }
        ]
    )
    if approve:
        record_approval(_session(harness), "a1", True)

    runtime.send(_session(harness), "")

    assert counts.get("echo", 0) == 0
    assert counts.get("x", 0) == (1 if approve else 0)
