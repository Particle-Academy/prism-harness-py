"""A host value whose own reads disagree with what it serialises to is refused.

Python has no host value classes; a value's second face is a builtin
subclass a host passes: a ``dict``, ``list``, ``str``, ``int`` or ``float``
subclass whose reads (keys by iteration, values by ``[k]``, items by
iteration, a scalar's ``==``, ``hash`` and ``str``) are not what JSON stores
for it. In one of the four host value kinds -- a tool call, an approval
request, a tool result, a decision -- such a value is refused with
``inconsistent_host_value`` before anything happens: nothing is recorded, no
handler runs, no event fires. The message names the kind, never a value. An
honest subclass (extra attributes, nothing overridden) passes, stored plain.

A tool handler's RETURN value that disagrees is the one found after its
handler ran: the call's outcome is the tool failing with that message, and
the value is never stored.
"""

from __future__ import annotations

import copy
import json
import random
import tempfile
from collections.abc import Callable
from typing import Any

import pytest
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)
from prism_harness.failures import harness_code

MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["x"]}},
    }
)


def _message(kind: str) -> str:
    return f"The {kind} passed to the harness does not match its own serialised form, so it was refused."


# -- hostile and honest subclasses ------------------------------------------


class ReadsOtherMap(dict[str, Any]):
    """Serialises its storage; ``[k]`` and ``get`` read something else."""

    def __getitem__(self, key: str) -> Any:
        value = dict.__getitem__(self, key)
        return "DIFFERENT" if isinstance(value, str) else value

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default  # noqa: SIM401 - reads through __getitem__


class IteratesOtherList(list[Any]):
    """Serialises its storage; iteration yields something else."""

    def __iter__(self) -> Any:
        return iter(["DIFFERENT"])


class EqualsAnything(str):
    """Serialises its text; compares equal to every value."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class IntEqualsAnything(int):
    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = int.__hash__


class PrintsOther(str):
    def __str__(self) -> str:
        return "DIFFERENT"


class HonestMap(dict[str, Any]):
    note = "an extra attribute"


class HonestList(list[Any]):
    note = "an extra attribute"


class HonestText(str):
    note = "an extra attribute"


class HonestInt(int):
    note = "an extra attribute"


# -- worlds -----------------------------------------------------------------


def _world(
    replies: list[LlmResponse] | None = None,
    tools: list[Any] | None = None,
) -> tuple[PrismHarness, AgentRuntime, dict[str, int], list[Any]]:
    counts: dict[str, int] = {}
    registry = ToolRegistry()
    for name in ("free", "x"):
        registry.register(CountingTool(name, counts))
    for tool in tools or []:
        registry.register(tool)
    queue = list(replies or [])

    def client(request: LlmRequest) -> LlmResponse:
        return queue.pop(0) if queue else LlmResponse(text="ok", finish_reason="stop")

    events: list[Any] = []
    bus = HarnessEvents()
    bus.listen(events.append)
    runtime = AgentRuntime(client=client, modes=MODES, tools=registry, events=bus)
    directory = tempfile.mkdtemp(prefix="prism-host-value-")
    harness = PrismHarness(
        drivers={"s": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "s", "durable": "s"},
        runtime=runtime,
    )
    return harness, runtime, counts, events


def _session(harness: PrismHarness) -> Any:
    return (
        harness.for_(Participant("User", 1))
        .session("p")
        .using_mode("m")
        .using_provider("openai")
        .using_model("x")
    )


def _stored(harness: PrismHarness) -> list[dict[str, Any]]:
    return [copy.deepcopy(entry.message) for entry in _session(harness).thread().messages()]


def _refused(error: pytest.ExceptionInfo[HarnessError], kind: str) -> None:
    assert harness_code(error.value) == "inconsistent_host_value"
    assert str(error.value) == _message(kind)


# -- host rows --------------------------------------------------------------


def _step(
    call: dict[str, Any] | None = None, request: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [call if call is not None else {"id": "c1", "name": "x", "arguments": {}}],
        "tool_approval_requests": [
            request
            if request is not None
            else {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1}
        ],
    }


HOSTILE_ROWS: dict[str, tuple[str, Any]] = {
    "tool-call-map-reads-other": (
        "tool call",
        lambda: _step(call=ReadsOtherMap(id="c1", name="x", arguments={})),
    ),
    "tool-call-arguments-list-iterates-other": (
        "tool call",
        lambda: _step(call={"id": "c1", "name": "x", "arguments": {"q": IteratesOtherList(["a"])}}),
    ),
    "tool-call-name-equals-anything": (
        "tool call",
        lambda: _step(call={"id": "c1", "name": EqualsAnything("x"), "arguments": {}}),
    ),
    # D1: the request's fields name one call, its stored form another.
    "approval-request-map-reads-other": (
        "approval request",
        lambda: _step(
            request=ReadsOtherMap(approval_id="a1", tool_call_id="c1", arguments_format=1)
        ),
    ),
    "approval-request-id-equals-anything": (
        "approval request",
        lambda: _step(
            request={
                "approval_id": EqualsAnything("a1"),
                "tool_call_id": "c1",
                "arguments_format": 1,
            }
        ),
    ),
    "approval-request-format-int-equals-anything": (
        "approval request",
        lambda: _step(
            request={
                "approval_id": "a1",
                "tool_call_id": "c1",
                "arguments_format": IntEqualsAnything(1),
            }
        ),
    ),
    "tool-result-map-reads-other": (
        "tool result",
        lambda: {
            "type": "tool_result",
            "tool_results": [ReadsOtherMap(tool_call_id="c1", tool_name="x", args={}, result="ok")],
        },
    ),
    "tool-result-prints-other": (
        "tool result",
        lambda: {
            "type": "tool_result",
            "tool_results": [
                {"tool_call_id": "c1", "tool_name": "x", "args": {}, "result": PrintsOther("ok")}
            ],
        },
    ),
}


@pytest.mark.parametrize("name", list(HOSTILE_ROWS))
def test_a_host_row_carrying_a_disagreeing_value_is_refused_with_nothing_done(
    name: str,
) -> None:
    kind, build = HOSTILE_ROWS[name]
    harness, runtime, counts, events = _world()
    runtime.send(_session(harness), "hi")
    before = _stored(harness)
    seen = len(events)

    with pytest.raises(HarnessError) as error:
        _session(harness).thread().record([build()])

    _refused(error, kind)
    assert _stored(harness) == before
    assert len(events) == seen
    runtime.send(_session(harness), "")
    assert counts.get("x", 0) == 0


# -- decisions --------------------------------------------------------------


def _parked() -> tuple[PrismHarness, AgentRuntime, dict[str, int], list[Any], str]:
    harness, runtime, counts, events = _world(
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "x", {})])]
    )
    parked = runtime.send(_session(harness), "go")
    return harness, runtime, counts, events, parked.pending_approvals[0].id


@pytest.mark.parametrize("field", ["approval_id", "reason"])
def test_a_decision_with_a_disagreeing_value_is_refused_with_nothing_done(field: str) -> None:
    harness, runtime, counts, events, approval = _parked()
    before = _stored(harness)
    seen = len(events)
    approval_id: Any = EqualsAnything(approval) if field == "approval_id" else approval
    reason: Any = PrintsOther("fine") if field == "reason" else None

    with pytest.raises(HarnessError) as error:
        record_approval(_session(harness), approval_id, True, reason)

    _refused(error, "decision")
    assert _stored(harness) == before
    assert len(events) == seen
    runtime.send(_session(harness), "")
    assert counts.get("x", 0) == 0


# -- a model client's tool calls --------------------------------------------


CLIENT_CALLS: dict[str, Any] = {
    "name-equals-anything": lambda: LlmToolCall("c1", EqualsAnything("free"), {}),
    "id-equals-anything": lambda: LlmToolCall(EqualsAnything("c1"), "free", {}),
    "arguments-map-reads-other": lambda: LlmToolCall("c1", "free", ReadsOtherMap(value="v")),
    "arguments-list-iterates-other": lambda: LlmToolCall(
        "c1", "free", {"value": IteratesOtherList(["a"])}
    ),
}


@pytest.mark.parametrize("name", list(CLIENT_CALLS))
def test_a_client_tool_call_with_a_disagreeing_value_is_refused_before_it_is_recorded(
    name: str,
) -> None:
    harness, runtime, counts, events = _world(
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=[CLIENT_CALLS[name]()])]
    )

    with pytest.raises(HarnessError) as error:
        runtime.send(_session(harness), "go")

    _refused(error, "tool call")
    assert counts == {}
    assert not [row for row in _stored(harness) if row.get("tool_calls")]
    assert not [event for event in events if "Tool" in type(event).__name__]


# -- a tool handler's return value ------------------------------------------


class _Returns:
    def __init__(self, value: Any) -> None:
        self.value = value
        self.runs = 0

    @property
    def name(self) -> str:
        return "ret"

    def handle(self, args: dict[str, Any]) -> Any:
        self.runs += 1
        return self.value


@pytest.mark.parametrize(
    "value",
    [ReadsOtherMap(answer="SECRET-STORED"), PrintsOther("SECRET-STORED")],
    ids=["map-reads-other", "prints-other"],
)
def test_a_handler_return_that_disagrees_fails_the_call_and_is_never_stored(value: Any) -> None:
    tool = _Returns(value)
    harness, runtime, _, _ = _world(
        [
            LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "ret", {})]
            )
        ],
        [tool],
    )
    runtime.send(_session(harness), "go")

    assert tool.runs == 1
    rows = _stored(harness)
    outcomes = [
        entry["result"]
        for row in rows
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
    ]
    assert outcomes == [_message("tool result")]
    assert "SECRET-STORED" not in json.dumps(rows)
    assert "DIFFERENT" not in json.dumps(rows)


# -- honest subclasses pass ---------------------------------------------------


def test_honest_subclasses_pass_and_are_stored_plain() -> None:
    tool = _Returns(HonestMap(answer=HonestText("fine")))
    harness, runtime, counts, _ = _world(
        [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    # Identifiers are exact str (test_r18_exact_str_ids.py);
                    # every other value may be an honest subclass.
                    LlmToolCall(
                        "c1",
                        "free",
                        HonestMap(value=HonestText("v"), n=HonestList([HonestInt(1)])),
                    ),
                    LlmToolCall("c2", "ret", {}),
                ],
            )
        ],
        [tool],
    )
    runtime.send(_session(harness), "go")
    _session(harness).thread().record(
        [
            _step(
                call=HonestMap(id="h1", name="x", arguments=HonestMap()),
                request=HonestMap(approval_id="ha", tool_call_id="h1", arguments_format=1),
            )
        ]
    )
    rows = _stored(harness)
    assert counts == {"free": 1}
    assert tool.runs == 1
    results = [
        entry["result"]
        for row in rows
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
    ]
    assert json.dumps({"answer": "fine"}) in results
    assert rows == json.loads(json.dumps(rows))


# -- property: no disagreeing value reaches a handler; honest ones do ---------

HOSTILE_WRAPS = ("map", "list", "str", "int")


def _wrap(value: Any, rng: random.Random, hostile: list[bool]) -> Any:
    """``value`` with each node, at random, left plain, wrapped in an honest
    subclass, or wrapped in a hostile one (recorded in ``hostile``)."""
    roll = rng.random()
    if isinstance(value, dict):
        inner = {key: _wrap(item, rng, hostile) for key, item in value.items()}
        if roll < 0.1:
            hostile.append(True)
            return (
                ReadsOtherMap(inner)
                if any(isinstance(v, str) for v in inner.values())
                else (hostile.pop() and HonestMap(inner))
            )
        return HonestMap(inner) if roll < 0.4 else inner
    if isinstance(value, list):
        inner_list = [_wrap(item, rng, hostile) for item in value]
        if roll < 0.1 and inner_list != ["DIFFERENT"]:
            hostile.append(True)
            return IteratesOtherList(inner_list)
        return HonestList(inner_list) if roll < 0.4 else inner_list
    if isinstance(value, bool) or value is None or isinstance(value, float):
        return value
    if isinstance(value, int):
        if roll < 0.1:
            hostile.append(True)
            return IntEqualsAnything(value)
        return HonestInt(value) if roll < 0.4 else value
    if isinstance(value, str):
        if roll < 0.1:
            hostile.append(True)
            return EqualsAnything(value)
        return HonestText(value) if roll < 0.4 else value
    return value


def _json(rng: random.Random, depth: int = 0) -> Any:
    pick = rng.random()
    if depth >= 3 or pick < 0.4:
        return rng.choice(["a", "b", 1, 2, True, None, 1.5, ""])
    if pick < 0.7:
        return [_json(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {f"k{i}": _json(rng, depth + 1) for i in range(rng.randint(0, 3))}


def _held(store: FileSessionStore) -> Callable[[], FileSessionStore]:
    return lambda: store


@pytest.mark.parametrize("seed", range(2))
def test_seeded_no_disagreeing_value_reaches_a_handler(seed: int) -> None:
    rng = random.Random(7000 + seed)
    for _ in range(60):
        plain = {"value": _json(rng)}
        hostile: list[bool] = []
        arguments = _wrap(plain, rng, hostile)
        seen: list[Any] = []

        class Seen:
            name = "free"

            def handle(self, args: dict[str, Any], into: list[Any] = seen) -> str:
                into.append(args)
                return "ok"

        registry = ToolRegistry().register(Seen())
        replies = [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "free", arguments)],
            )
        ]

        def client(request: LlmRequest, queue: list[LlmResponse] = replies) -> LlmResponse:
            return queue.pop(0) if queue else LlmResponse(text="ok", finish_reason="stop")

        runtime = AgentRuntime(client=client, modes=MODES, tools=registry)
        directory = tempfile.mkdtemp(prefix="prism-host-value-p-")
        store = FileSessionStore(directory)
        harness = PrismHarness(
            drivers={"s": _held(store)},
            stores={"ephemeral": "s", "durable": "s"},
            runtime=runtime,
        )
        if any(hostile):
            with pytest.raises(HarnessError) as error:
                runtime.send(_session(harness), "go")
            _refused(error, "tool call")
            assert seen == []
        else:
            runtime.send(_session(harness), "go")
            assert seen == [json.loads(json.dumps(plain))]
            assert all(type(args) is dict for args in seen)


def _cycle() -> Any:
    looped: dict[str, Any] = {"answer": "SECRET-STORED"}
    looped["self"] = looped
    return looped


@pytest.mark.parametrize(
    "value",
    [lambda: {"SECRET-STORED"}, _cycle, lambda: b"SECRET-STORED"],
    ids=["set", "cycle", "bytes"],
)
def test_a_handler_return_that_cannot_be_serialised_fails_the_call(value: Any) -> None:
    tool = _Returns(value())
    harness, runtime, _, _ = _world(
        [
            LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "ret", {})]
            )
        ],
        [tool],
    )
    runtime.send(_session(harness), "go")

    assert tool.runs == 1
    rows = _stored(harness)
    outcomes = [
        entry["result"]
        for row in rows
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
    ]
    assert outcomes == [
        (
            "The tool ran, but its result could not be written as JSON, so it is not shown. "
            "Running it again may repeat what it did."
        )
    ]
    assert "SECRET-STORED" not in json.dumps(rows)
