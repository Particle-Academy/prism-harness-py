"""What core drops from a request it is about to send reaches the host as one
event per report: core's marks as core gives them, with the run, and never the
tool output they were in. Entered where a host enters (``runtime.send`` and
``runtime.send_structured``), with a model client that stands in for one built
on prism-ai-core: it hands ``request.on_cache_marks_dropped`` to core's
``with_on_cache_marks_dropped()``, so it calls the hook exactly as core does,
once per request that dropped anything, before the request is sent, and never
with an empty list. Mirrors prism-harness's ProviderCacheMarksDroppedTest.
"""

from __future__ import annotations

import json
import socket
import tempfile
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    FileSessionStore,
    HarnessEvent,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    ProviderCacheMarksDropped,
    RunBudget,
    RunContext,
    Session,
    ToolRegistry,
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}

MARKED_OUTPUT: dict[str, Any] = {
    "rows": [{"note": "SECRET-OUTPUT", "cache_control": {"type": "ephemeral"}}]
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


@dataclass(frozen=True)
class StandInToolOutputMark:
    """Stands in for prism-ai-core's ``StrippedToolOutputMark``: the harness
    reads only ``step`` and ``to_dict()``."""

    type: str
    id: str
    step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": "tool_output",
            "reason": "tool_output",
            "type": self.type,
            "id": self.id,
            "step": self.step,
        }


class Tick:
    def __init__(self, output: Any) -> None:
        self._output = output

    @property
    def name(self) -> str:
        return "tick"

    def handle(self, args: dict[str, Any]) -> Any:
        return self._output


class Rig:
    """One tool call, then an answer: the second request holds the tool result."""

    def __init__(self, output: Any) -> None:
        self.sent: list[LlmRequest] = []
        #: When set, reported as it is on the first request, in place of
        #: what the tool output holds.
        self.report: Any = None
        self.events = HarnessEvents()
        self.heard: list[HarnessEvent] = []
        self.events.listen(self.heard.append)
        #: How many drop events had been heard when each hook call returned,
        #: inside the client's call and before the request went out.
        self.heard_at_send: list[int] = []
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": "You are the support persona.",
                        "tools": ["tick"],
                        "max_steps": 4,
                    }
                },
            }
        )
        self.runtime = AgentRuntime(
            client=self._core,
            modes=modes,
            tools=ToolRegistry().register(Tick(output)),
            events=self.events,
        )
        directory = tempfile.mkdtemp(prefix="prism-harness-dropped-")
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def _core(self, request: LlmRequest) -> LlmResponse:
        # What core takes out of tool output, one mark per tool result.
        marks = [
            StandInToolOutputMark("tool_result", str(result["tool_call_id"]))
            for message in request.messages
            if message.get("type") == "tool_result"
            for result in message.get("tool_results", [])
            if "cache_control" in json.dumps(result.get("result"))
        ]
        hook = request.on_cache_marks_dropped
        # Core calls the hook before the request is sent; one that raises
        # stops the request.
        if self.report is not None:
            if not self.sent and hook is not None:
                hook(self.report)
                self.heard_at_send.append(len(self.dropped()))
        elif marks and hook is not None:
            hook(marks)
        self.sent.append(request)
        if len(self.sent) == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("toolu_1", "tick", {})],
            )
        if request.schema is not None:
            return LlmResponse(
                text='{"answer": "found it"}',
                finish_reason="stop",
                structured={"answer": "found it"},
            )
        return LlmResponse(text="found it", finish_reason="stop")

    def session(self, scope: str) -> Session:
        session = self._harness.for_(Participant("Dropped", 1)).session(scope)
        session.using_mode("chat").using_provider("anthropic").using_model("budget-model")
        return session

    def dropped(self) -> list[ProviderCacheMarksDropped]:
        return [event for event in self.heard if isinstance(event, ProviderCacheMarksDropped)]


def _run(rig: Rig, shape: str, session: Session, capped: bool) -> AgentResponse:
    context = RunContext.root("dropped", RunBudget(10, None, None, 10)) if capped else None
    if shape == "structured":
        return rig.runtime.send_structured(session, "look it up", SCHEMA, context=context)
    return rig.runtime.send(session, "look it up", context=context)


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("shape", ["send", "structured"])
def test_passes_on_what_core_drops_once_with_the_run_and_without_the_tool_output(
    shape: str, capped: bool
) -> None:
    rig = Rig(MARKED_OUTPUT)
    session = rig.session(f"dropped-{shape}{'-capped' if capped else ''}")

    response = _run(rig, shape, session, capped)

    assert response.text in ("found it", '{"answer": "found it"}')
    assert len(rig.sent) == 2
    assert [request.max_output_tokens for request in rig.sent] == (
        [10, 10] if capped else [None, None]
    )
    events = rig.dropped()
    assert len(events) == 1
    assert HarnessEvents.to_dict(events[0]) == {
        "type": "provider.cache_marks_dropped",
        "run_id": response.run_id,
        "session_key": session.key(),
        "provider": "anthropic",
        "model": "budget-model",
        "step": 0,
        "marks": [
            {
                "origin": "tool_output",
                "reason": "tool_output",
                "type": "tool_result",
                "id": "toolu_1",
                "step": 0,
            }
        ],
    }
    assert events[0].harness_agent is None
    assert response.run_id != ""
    assert "SECRET-OUTPUT" not in json.dumps(HarnessEvents.to_dict(events[0]))
    assert "SECRET-OUTPUT" not in repr(events[0])


@pytest.mark.parametrize("shape", ["send", "structured"])
def test_sends_no_event_when_core_drops_nothing(shape: str) -> None:
    rig = Rig("done")
    session = rig.session(f"dropped-none-{shape}")
    # An empty report, from a client that passes on whatever it hears.
    rig.report = []

    _run(rig, shape, session, False)

    assert len(rig.sent) == 2
    assert rig.dropped() == []


@pytest.mark.parametrize("shape", ["send", "structured"])
def test_still_sends_the_request_when_a_listener_raises(shape: str) -> None:
    rig = Rig(MARKED_OUTPUT)
    session = rig.session(f"dropped-raises-{shape}")
    raised: list[HarnessEvent] = []

    def listener(event: HarnessEvent) -> None:
        if not isinstance(event, ProviderCacheMarksDropped):
            return
        raised.append(event)
        raise RuntimeError("listener failed")

    rig.events.listen(listener)

    with pytest.warns(UserWarning, match=r"\[provider\.cache_marks_dropped\]: RuntimeError"):
        response = _run(rig, shape, session, False)

    assert len(raised) == 1
    assert len(rig.sent) == 2
    assert response.finish_reason == "stop"
    assert len(rig.dropped()) == 1


@dataclass(frozen=True)
class OverSharingMark(StandInToolOutputMark):
    """A mark whose ``to_dict()`` carries a key core's shape does not have."""

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "text": "PROMPT-SECRET"}


def test_passes_on_only_cores_keys_never_an_extra_one() -> None:
    rig = Rig("done")
    session = rig.session("dropped-extra-key")
    rig.report = [OverSharingMark("tool_result", "toolu_1")]

    rig.runtime.send(session, "look it up")

    # Heard inside the client's call, before the request was sent.
    assert rig.heard_at_send == [1]
    events = rig.dropped()
    assert len(events) == 1
    assert events[0].marks == [
        {
            "origin": "tool_output",
            "reason": "tool_output",
            "type": "tool_result",
            "id": "toolu_1",
            "step": 0,
        }
    ]
    assert "PROMPT-SECRET" not in json.dumps(HarnessEvents.to_dict(events[0]))


def test_each_kind_keeps_its_own_keys_never_the_other_kinds() -> None:
    # The key set is chosen by origin: a mark from tool output never carries a
    # location, and a breakpoint never carries a type or an id, whatever the
    # client hands over.
    rig = Rig("done")
    session = rig.session("dropped-other-kind")
    rig.report = [
        GivenMark(_tool_mark(location="PROMPT-SECRET")),
        GivenMark(
            {
                "origin": "derived",
                "location": "messages.1",
                "reason": "breakpoint_limit",
                "type": "PROMPT-SECRET",
                "id": "PROMPT-SECRET",
                "step": 0,
            }
        ),
    ]

    rig.runtime.send(session, "look it up")

    assert rig.heard_at_send == [1]
    events = rig.dropped()
    assert len(events) == 1
    assert [list(mark) for mark in events[0].marks] == [
        ["origin", "reason", "type", "id", "step"],
        ["origin", "location", "reason", "step"],
    ]
    assert "PROMPT-SECRET" not in json.dumps(HarnessEvents.to_dict(events[0]))


def test_a_request_built_without_the_hook_has_none() -> None:
    request = LlmRequest(system_prompt="", messages=[], tools=[], provider="anthropic", model="m")

    assert request.on_cache_marks_dropped is None


def test_the_event_type_is_the_one_every_language_uses() -> None:
    assert ProviderCacheMarksDropped().type == "provider.cache_marks_dropped"


class GivenMark:
    """A mark whose ``to_dict()`` returns whatever it was given."""

    def __init__(self, given: Any, step: Any = 0) -> None:
        self._given = given
        self.step = step

    def to_dict(self) -> Any:
        return self._given


class RaisingMark:
    step = 0

    def to_dict(self) -> dict[str, Any]:
        raise RuntimeError("to_dict failed")


class RaisingStepMark:
    """A mark whose ``step`` raises when read, and whose ``to_dict()`` gives one
    that is not a whole number."""

    @property
    def step(self) -> int:
        raise RuntimeError("step failed")

    def to_dict(self) -> dict[str, Any]:
        return _tool_mark(step="x")


def _tool_mark(**changes: Any) -> dict[str, Any]:
    return {
        "origin": "tool_output",
        "reason": "tool_output",
        "type": "tool_result",
        "id": "toolu_1",
        "step": 0,
        **changes,
    }


NOT_CORES_SHAPE: dict[str, Any] = {
    "a dict": _tool_mark(),
    "an object": object(),
    "None": None,
    "a to_dict that raises": RaisingMark(),
    "a step that raises": RaisingStepMark(),
    "to_dict not a mapping": GivenMark(["origin", "tool_output"]),
    "step -1": GivenMark(_tool_mark(step=-1)),
    "step a string": GivenMark(_tool_mark(step="1"), "1"),
    "step x": GivenMark(_tool_mark(step="x"), "x"),
    "step a bool": GivenMark(_tool_mark(step=True), True),
    "step a float": GivenMark(_tool_mark(step=0.0)),
    "origin not a string": GivenMark(_tool_mark(origin=None)),
    "origin not a code": GivenMark(_tool_mark(origin="tool output")),
    "reason missing": GivenMark({k: v for k, v in _tool_mark().items() if k != "reason"}),
    "reason not a code": GivenMark(_tool_mark(reason="not a code: PROMPT-SECRET")),
    "reason with a newline": GivenMark(_tool_mark(reason="tool_output\n")),
    "reason of 129": GivenMark(_tool_mark(reason="r" * 129)),
}


@pytest.mark.parametrize("shape", ["send", "structured"])
@pytest.mark.parametrize("mark", NOT_CORES_SHAPE.values(), ids=list(NOT_CORES_SHAPE))
def test_a_mark_that_is_not_cores_shape_is_left_out_and_the_request_is_sent(
    mark: Any, shape: str
) -> None:
    rig = Rig("done")
    session = rig.session(f"dropped-odd-{shape}")
    rig.report = [mark]

    response = _run(rig, shape, session, False)

    assert len(rig.sent) == 2
    assert response.finish_reason == "stop"
    assert rig.dropped() == []


def test_a_report_that_is_not_a_list_of_marks_sends_the_request_and_no_event() -> None:
    rig = Rig("done")
    session = rig.session("dropped-odd-report")
    rig.report = "not a list"

    response = rig.runtime.send(session, "look it up")

    assert len(rig.sent) == 2 and response.finish_reason == "stop"
    assert rig.dropped() == []


def test_a_value_that_is_not_a_code_never_reaches_a_listener() -> None:
    # type, id and location come from a replayed row, so anything that is not
    # a code (letters, digits, `_ . : -`, 1 to 128 of them) is None, as the
    # reference does; the mark itself is still passed on.
    long = "a" * (10 * 1024)
    rig = Rig("done")
    session = rig.session("dropped-codes")
    rig.report = [
        GivenMark(_tool_mark(id="toolu_1\nPROMPT-SECRET")),
        GivenMark(_tool_mark(type="tool result", id=long)),
        GivenMark(_tool_mark(id="a" * 128)),
        GivenMark(_tool_mark(id="a" * 129)),
        GivenMark(_tool_mark(id=5)),
        GivenMark({k: v for k, v in _tool_mark().items() if k != "type"}),
        GivenMark(
            {"origin": "derived", "location": "messages.3\nPROMPT-SECRET", "reason": "r", "step": 0}
        ),
        GivenMark({"origin": "derived", "location": "", "reason": "r", "step": 0}),
        GivenMark({"origin": "derived", "location": 2, "reason": "r", "step": 0}),
        GivenMark({"origin": "derived", "reason": "r", "step": 0}),
    ]

    rig.runtime.send(session, "look it up")

    events = rig.dropped()
    assert len(events) == 1
    assert events[0].marks == [
        _tool_mark(id=None),
        _tool_mark(type=None, id=None),
        _tool_mark(id="a" * 128),
        _tool_mark(id=None),
        _tool_mark(id=None),
        _tool_mark(type=None),
        {"origin": "derived", "location": None, "reason": "r", "step": 0},
        {"origin": "derived", "location": None, "reason": "r", "step": 0},
        {"origin": "derived", "location": None, "reason": "r", "step": 0},
        {"origin": "derived", "location": None, "reason": "r", "step": 0},
    ]
    text = json.dumps(HarnessEvents.to_dict(events[0]))
    assert "PROMPT-SECRET" not in text and long not in text


def test_the_event_step_is_the_lowest_step_of_its_marks() -> None:
    # One report can hold marks from several requests of a tool loop; the
    # event names the first of them, whatever order core lists them in.
    rig = Rig("done")
    session = rig.session("dropped-min-step")
    rig.report = [
        GivenMark(_tool_mark(step=2), 2),
        GivenMark({"origin": "derived", "location": "messages.1", "reason": "r", "step": 0}),
        GivenMark(_tool_mark(id="toolu_9", step=-1), -1),
    ]

    rig.runtime.send(session, "look it up")

    events = rig.dropped()
    assert len(events) == 1
    assert events[0].step == 0
    assert [mark["step"] for mark in events[0].marks] == [2, 0]


def test_the_step_is_read_from_the_marks_that_are_passed_on() -> None:
    rig = Rig("done")
    session = rig.session("dropped-step")
    rig.report = [
        GivenMark(_tool_mark(reason="not a code", step=0), 0),
        GivenMark(_tool_mark(id="toolu_2", step=1), 1),
    ]

    rig.runtime.send(session, "look it up")

    events = rig.dropped()
    assert len(events) == 1
    assert events[0].step == 1
    assert events[0].marks == [_tool_mark(id="toolu_2", step=1)]


def test_a_breakpoint_keeps_cores_keys_in_cores_order_and_a_missing_step_is_0() -> None:
    rig = Rig("done")
    session = rig.session("dropped-breakpoint")
    rig.report = [
        GivenMark(
            {"reason": "breakpoint_limit", "location": "tools.2", "origin": "derived", "x": "y"}
        )
    ]

    rig.runtime.send(session, "look it up")

    events = rig.dropped()
    assert len(events) == 1 and events[0].step == 0
    assert [list(mark.items()) for mark in events[0].marks] == [
        [
            ("origin", "derived"),
            ("location", "tools.2"),
            ("reason", "breakpoint_limit"),
            ("step", 0),
        ]
    ]


@pytest.mark.parametrize("shape", ["send", "structured"])
def test_the_hook_hears_nothing_once_the_model_call_has_returned(shape: str) -> None:
    rig = Rig("done")
    session = rig.session(f"dropped-late-{shape}")

    _run(rig, shape, session, False)
    for request in rig.sent:
        hook = request.on_cache_marks_dropped
        assert hook is not None
        hook([StandInToolOutputMark("tool_result", "toolu_1")])

    assert rig.dropped() == []


@pytest.mark.parametrize("shape", ["send", "structured"])
def test_a_raising_listener_under_warnings_as_errors_still_lets_the_request_go(
    shape: str,
) -> None:
    rig = Rig(MARKED_OUTPUT)
    session = rig.session(f"dropped-strict-{shape}")
    raised: list[HarnessEvent] = []

    def listener(event: HarnessEvent) -> None:
        if not isinstance(event, ProviderCacheMarksDropped):
            return
        raised.append(event)
        raise RuntimeError("listener failed")

    rig.events.listen(listener)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = _run(rig, shape, session, False)

    assert len(raised) == 1
    assert len(rig.sent) == 2
    assert response.finish_reason == "stop"


def test_a_raising_to_dict_under_warnings_as_errors_still_lets_the_request_go() -> None:
    rig = Rig("done")
    session = rig.session("dropped-strict-to-dict")
    rig.report = [RaisingMark()]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = rig.runtime.send(session, "look it up")

    assert len(rig.sent) == 2 and response.finish_reason == "stop"
    assert rig.dropped() == []
