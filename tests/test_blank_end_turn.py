"""A blank end_turn.

A provider can end a step cleanly with nothing in it (no text a person can
see, no tool call, no document), most often straight after tool results.
Before this the run completed as ``stop`` with an empty answer: silent
success. Every test here enters at the public runtime API (``send``,
``send_structured``) with a fake client; no request leaves the process.
Mirrors prism-harness's tests/BlankEndTurnTest.php.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    HarnessEvent,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    ToolRegistry,
    run_outcome,
)
from prism_harness.blank_turns import (
    DEFAULT_LIMIT,
    DEFAULT_TEXT,
    INVISIBLE,
    MAX,
    PLACEHOLDER,
    REASON,
    ROW_BLANK,
    ROW_ORIGIN,
    ROW_REASON,
    visibly_empty,
)
from prism_harness.events import RunContinued, RunFinished
from prism_harness.run_outcome import provider_stop_reason

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}


class LookupTool:
    def __init__(self) -> None:
        self.ran = 0

    @property
    def name(self) -> str:
        return "lookup"

    def handle(self, args: dict[str, Any]) -> Any:
        self.ran += 1
        return "Paris is 18C and sunny."


def modes(**chat: Any) -> ModeRegistry:
    return ModeRegistry(
        {
            "default": "chat",
            "modes": {
                "chat": {"system_prompt": "Be brief.", "tools": ["lookup"], "max_steps": 8, **chat},
                "guarded": {
                    "system_prompt": "Careful.",
                    "tools": ["lookup"],
                    "max_steps": 8,
                    "requires_approval": ["lookup"],
                },
            },
        }
    )


def a_session(mode: str = "chat") -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-blank-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("Ada", 1)).session("support")
    session.using_mode(mode).using_provider("anthropic").using_model("claude-sonnet-5-5")
    return session


class Queue:
    """Hands back queued replies in order and keeps every request."""

    def __init__(
        self,
        replies: list[LlmResponse],
        on_request: Callable[[int], None] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.requests: list[LlmRequest] = []
        self.on_request = on_request

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if self.on_request is not None:
            self.on_request(len(self.requests))
        if not self.replies:
            raise RuntimeError(f"No reply queued for request {len(self.requests)}")
        return self.replies.pop(0)


def tool_step() -> LlmResponse:
    return LlmResponse(
        text="",
        finish_reason="tool_calls",
        tool_calls=[LlmToolCall("toolu_1", "lookup", {"q": "paris"})],
    )


def text_step(text: str = "It is 18C in Paris.") -> LlmResponse:
    return LlmResponse(text=text, finish_reason="stop")


def blank_step() -> LlmResponse:
    return LlmResponse(text="", finish_reason="stop")


def thinking_only() -> LlmResponse:
    return LlmResponse(
        text="",
        finish_reason="stop",
        additional_content={"thinking": "", "thinking_signature": "sig-blank-1"},
    )


class World:
    def __init__(
        self,
        replies: list[LlmResponse],
        on_request: Callable[[int], None] | None = None,
        mode_config: dict[str, Any] | None = None,
    ) -> None:
        self.client = Queue(replies, on_request)
        self.tool = LookupTool()
        self.events: list[HarnessEvent] = []
        bus = HarnessEvents()
        bus.listen(self.events.append)
        self.bus = bus
        self.runtime = AgentRuntime(
            client=self.client,
            modes=modes(**(mode_config or {})),
            tools=ToolRegistry().register(self.tool),
            events=bus,
        )

    def of(self, kind: type[Any]) -> list[Any]:
        return [event for event in self.events if isinstance(event, kind)]

    def finished(self) -> RunFinished:
        found = self.of(RunFinished)
        assert len(found) == 1
        return found[0]  # type: ignore[no-any-return]


def transcript(session: Session) -> tuple[list[dict[str, Any]], list[bool]]:
    """The thread's rows and whether the harness wrote each, without the
    write-ahead started rows this port records before a call runs."""
    rows = session.thread().rows()
    entries = session.thread().messages()
    kept = [index for index, row in enumerate(rows) if "harness_started" not in row]
    return [rows[index] for index in kept], [entries[index].written_by_harness for index in kept]


# -- recovery after tool results ------------------------------------------


def test_asks_again_after_a_blank_end_turn_that_follows_tool_results() -> None:
    world = World([tool_step(), blank_step(), text_step()])
    session = a_session()

    response = world.runtime.send(session, "Weather in Paris?")

    assert response.text == "It is 18C in Paris."
    assert response.outcome == "completed"
    assert response.is_empty is False
    assert response.is_error is False
    assert response.stop_reason == "end_turn"
    # The client contract carries no raw provider response.
    assert response.provider_stop_reason is None
    assert response.blank_continuations == 1
    assert response.finish_reason == "stop"
    assert world.tool.ran == 1
    assert len(world.client.requests) == 3

    rows, written = transcript(session)
    assert [row["type"] for row in rows] == [
        "user",
        "assistant",
        "tool_result",
        "assistant",
        "user",
        "assistant",
    ]
    # The blank turn is KEPT, flagged for audit; the continuation is the
    # harness's, never the person's words, and written by the runtime.
    assert rows[3].get(ROW_BLANK) is True
    assert rows[3]["content"] == ""
    assert rows[4]["content"] == "Please continue."
    assert rows[4].get(ROW_ORIGIN) == "harness"
    assert rows[4].get(ROW_REASON) == "blank_end_turn"
    assert written[4] is True
    # Beside the message content, never inside it.
    assert "harness" not in rows[4]["content"]
    # Nothing else is marked: the person's prompt and the answer are not.
    assert ROW_ORIGIN not in rows[0]
    assert ROW_BLANK not in rows[5]
    assert ROW_BLANK not in rows[1]

    names = [
        event.type for event in world.events if event.type in ("run.continued", "run.finished")
    ]
    assert names == ["run.continued", "run.finished"]
    (continued,) = world.of(RunContinued)
    assert continued.reason == "blank_end_turn"
    assert continued.attempt == 1
    assert continued.max == 1
    assert continued.run_id == response.run_id
    assert continued.session_key == session.key()
    # It carries no text, the model's or the continuation's.
    serialised = json.dumps(HarnessEvents.to_dict(continued))
    assert "Please continue" not in serialised
    assert "Paris" not in serialised
    finished = world.finished()
    assert finished.outcome == "completed"
    assert finished.finish_reason == "stop"
    assert finished.stop_reason == "end_turn"
    assert finished.provider_stop_reason is None
    assert finished.blank_continuations == 1


@pytest.mark.parametrize("limit", [1, 3])
def test_ends_empty_when_every_attempt_is_blank_after_exactly_one_plus_limit_requests(
    limit: int,
) -> None:
    world = World(
        [blank_step() for _ in range(limit + 2)], mode_config={"blank_continuations": limit}
    )
    session = a_session()

    response = world.runtime.send(session, "Hello?")

    assert len(world.client.requests) == limit + 1
    assert response.outcome == "empty"
    assert response.is_empty is True
    assert response.is_error is False
    assert response.stop_reason == "end_turn"
    assert response.blank_continuations == limit
    # The legacy finish reason never reads as a clean stop.
    assert response.finish_reason == "empty"
    finished = world.finished()
    assert finished.finish_reason == "empty"
    assert finished.outcome == "empty"
    assert finished.stop_reason == "end_turn"
    assert finished.blank_continuations == limit
    assert len(world.of(RunContinued)) == limit
    assert [event.attempt for event in world.of(RunContinued)] == list(range(1, limit + 1))
    assert all(event.max == limit for event in world.of(RunContinued))
    run = session.run()
    assert run is not None
    assert run.get("status") != "failed"
    assert run.get("finish_reason") == "empty"
    # Every blank turn is kept, flagged; one continuation per attempt.
    rows = session.thread().rows()
    assert sum(1 for row in rows if row.get(ROW_BLANK) is True) == limit + 1
    assert sum(1 for row in rows if row.get(ROW_ORIGIN) == "harness") == limit


def test_the_default_limit_is_one() -> None:
    assert DEFAULT_LIMIT == 1
    assert MAX == 3
    assert REASON == "blank_end_turn"
    assert DEFAULT_TEXT == "Please continue."
    world = World([blank_step(), blank_step(), blank_step()])

    response = world.runtime.send(a_session(), "Hello?")

    assert len(world.client.requests) == 2
    assert response.blank_continuations == 1
    assert response.is_empty is True


def test_limit_zero_turns_continuation_off() -> None:
    world = World([blank_step(), text_step()], mode_config={"blank_continuations": 0})

    response = world.runtime.send(a_session(), "Hello?")

    assert len(world.client.requests) == 1
    assert response.is_empty is True
    assert response.blank_continuations == 0
    assert world.of(RunContinued) == []


# -- limits -----------------------------------------------------------------


def test_a_run_may_lower_the_mode_limit_and_is_refused_raising_it_before_any_request() -> None:
    world = World(
        [blank_step(), blank_step(), blank_step()], mode_config={"blank_continuations": 1}
    )

    with pytest.raises(
        ValueError,
        match=r"^A run may lower blank_continuations, never raise it: "
        r"it asked for 2 and its mode allows 1\.$",
    ):
        world.runtime.send(a_session().using_blank_continuations(2), "Hello?")
    assert world.client.requests == []
    assert world.events == []

    session = a_session().using_blank_continuations(0)
    assert session.blank_continuations() == 0
    response = world.runtime.send(session, "Hello?")
    assert len(world.client.requests) == 1
    assert response.is_empty is True


@pytest.mark.parametrize("limit", [4, -1, "1", 1.0, True, False, [1]])
def test_refuses_a_mode_limit_that_is_not_a_whole_number_from_0_to_3(limit: Any) -> None:
    world = World([text_step()], mode_config={"blank_continuations": limit})

    with pytest.raises(HarnessError) as raised:
        world.runtime.send(a_session(), "Hello?")
    assert str(raised.value) == (
        "Harness mode [chat] declares a malformed blank_continuations: "
        "expected a whole number from 0 to 3."
    )
    assert world.client.requests == []


@pytest.mark.parametrize("limit", [-1, 4, True, False, 1.0, "1", 2**63])
def test_refuses_a_session_limit_outside_0_to_3(limit: Any) -> None:
    with pytest.raises(
        ValueError, match=r"^blank_continuations must be a whole number from 0 to 3\.$"
    ):
        a_session().using_blank_continuations(limit)


@pytest.mark.parametrize("stored", [-1, 4, True, "1", 1.0, None])
def test_a_session_limit_stored_out_of_range_reads_as_not_asked(stored: Any) -> None:
    session = a_session()
    session._write("blank_continuations", stored)  # a forged/garbled state value
    assert session.blank_continuations() is None
    world = World(
        [blank_step(), blank_step(), blank_step()], mode_config={"blank_continuations": 1}
    )

    response = world.runtime.send(session, "Hello?")

    # The mode's own limit: garbage never raises it, and never lowers it either.
    assert len(world.client.requests) == 2
    assert response.blank_continuations == 1


@pytest.mark.parametrize("text", ["", " \t\n", "\u200b\ufeff\u00a0", 42, ["Go on."]])
def test_refuses_a_continuation_text_with_nothing_visible_in_it(text: Any) -> None:
    world = World([text_step()], mode_config={"continuation_text": text})

    with pytest.raises(HarnessError) as raised:
        world.runtime.send(a_session(), "Hello?")
    assert str(raised.value) == (
        "Harness mode [chat] declares a malformed continuation_text: "
        "expected a string with visible text."
    )
    assert world.client.requests == []


def test_sends_the_configured_continuation_text_never_anything_from_the_turn() -> None:
    world = World(
        [tool_step(), blank_step(), text_step()], mode_config={"continuation_text": "Carry on."}
    )
    session = a_session()

    world.runtime.send(session, "Weather in Paris?")

    rows, _ = transcript(session)
    assert rows[4]["content"] == "Carry on."
    last = world.client.requests[2].messages[-1]
    assert last["type"] == "user"
    assert last["content"] == "Carry on."


def test_takes_no_continuation_the_step_budget_has_no_room_for() -> None:
    world = World([blank_step(), text_step()], mode_config={"max_steps": 1})

    response = world.runtime.send(a_session(), "Hello?")

    assert len(world.client.requests) == 1
    assert response.is_empty is True
    assert response.blank_continuations == 0
    assert world.of(RunContinued) == []


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_a_cancel_that_lands_during_the_blank_step_wins_no_continuation_is_sent(
    limit: int,
) -> None:
    """The cancel is checked FIRST, before the blank_continuations bound (the
    same order as the step-input continue step): with a limit left it sends no
    continuation, and with none left (0) the run still ends on the cancel,
    never as a plain ``empty``."""
    context = RunContext.root("cancel-blank", RunBudget(8))

    def cancel_on_first(request: int) -> None:
        if request == 1:
            # Another holder of the run's tree cancels while the blank step
            # is in flight.
            context.ledger.cancel("the operator stopped it")

    world = World(
        [blank_step(), text_step()],
        on_request=cancel_on_first,
        mode_config={"blank_continuations": limit},
    )
    session = a_session()

    response = world.runtime.send(session, "Hello?", context=context)

    assert len(world.client.requests) == 1
    assert world.of(RunContinued) == []
    # The run's end reads the cancel exactly as it does for any step.
    assert response.stopped_code == "cancelled"
    assert response.finish_reason == "budget_exhausted"
    assert response.blank_continuations == 0
    assert response.is_empty is False
    assert response.outcome == "cancelled"
    assert response.stop_reason == "cancelled"
    assert response.is_error is False
    assert world.finished().finish_reason != "empty"
    assert world.finished().outcome == "cancelled"
    assert world.finished().stop_reason == "cancelled"
    rows = session.thread().rows()
    # The blank turn is still kept, flagged; no continuation row was written.
    assert rows[-1].get(ROW_BLANK) is True
    assert not any(row.get(ROW_ORIGIN) == "harness" for row in rows)


# The durable cross-process cancel is not on this branch's base: there is
# no Session.cancel() here, and the loop's pre-step gate ends a cancelled run
# as budget_exhausted / stopped_code "cancelled" (the test above). Once that cancel
# merges, a person's cancel makes that same gate raise run_cancelled, and the
# blank gate's cancel check reads the durable flag through
# ledger.exhaustion_code(); this test then runs unchanged.
@pytest.mark.skip(
    reason="Waits on the durable cancel: Session.cancel() and run_cancelled are not here yet."
)
def test_a_person_s_cancel_from_another_session_during_the_blank_step_ends_run_cancelled() -> None:
    directory = tempfile.mkdtemp(prefix="prism-harness-blank-cancel-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    worker = harness.for_(Participant("Ada", 1)).session("support")
    worker.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")

    def cancel_from_web(request: int) -> None:
        if request == 1:
            web: Any = harness.for_(Participant("Ada", 1)).session("support")
            run = web.run()
            web.cancel(run["id"] if isinstance(run, dict) else "")

    world = World([blank_step(), text_step()], on_request=cancel_from_web)

    with pytest.raises(HarnessError) as raised:
        world.runtime.send(worker, "Hello?")

    assert raised.value.code == "run_cancelled"
    assert len(world.client.requests) == 1
    assert world.of(RunContinued) == []
    assert world.of(RunFinished) == []


def test_a_listener_that_raises_on_run_continued_never_stops_the_run() -> None:
    world = World([tool_step(), blank_step(), text_step()])

    def explode(event: HarnessEvent) -> None:
        if isinstance(event, RunContinued):
            raise TypeError("listener broke")

    world.bus.listen(explode)

    with pytest.warns(UserWarning, match=r"\[run\.continued\]: TypeError"):
        response = world.runtime.send(a_session(), "Weather in Paris?")

    assert len(world.client.requests) == 3
    assert response.outcome == "completed"


def test_a_row_another_writer_records_before_the_continuation_is_never_followed_by_it() -> None:
    world = World([blank_step(), text_step("Answered the host.")])
    session = a_session()

    def host_writes(event: HarnessEvent) -> None:
        if isinstance(event, RunContinued):
            session.thread().record([{"type": "user", "content": "A host note."}])

    world.bus.listen(host_writes)

    response = world.runtime.send(session, "Hello?")

    rows, _ = transcript(session)
    # No harness text after another writer's row: the next step is asked
    # with the thread as it stands.
    assert not any(row.get(ROW_ORIGIN) == "harness" for row in rows)
    assert [row["type"] for row in rows] == ["user", "assistant", "user", "assistant"]
    assert world.client.requests[1].messages[-1]["content"] == "A host note."
    assert response.text == "Answered the host."


def test_a_step_another_writer_parks_before_the_continuation_is_never_denied_by_it() -> None:
    world = World([blank_step(), text_step()])
    session = a_session()

    def host_parks(event: HarnessEvent) -> None:
        if isinstance(event, RunContinued):
            session.thread().record(
                [
                    {
                        "type": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "host_1", "name": "lookup", "arguments": {"q": "x"}}],
                        "additional_content": {},
                        "tool_approval_requests": [
                            {"approval_id": "apr_host", "tool_call_id": "host_1"}
                        ],
                    }
                ]
            )

    world.bus.listen(host_parks)

    with pytest.raises(HarnessError) as raised:
        world.runtime.send(session, "Hello?")

    assert raised.value.code == "run_not_permitted"
    assert "(parked_elsewhere)" in str(raised.value)
    assert len(world.client.requests) == 1
    rows = session.thread().rows()
    assert not any(row.get(ROW_ORIGIN) == "harness" for row in rows)
    # The host's step still waits on its person: nothing denied it.
    assert rows[-1]["type"] == "assistant"
    assert not any(row.get("type") == "tool_result" for row in rows)


# -- what counts as blank ---------------------------------------------------


@pytest.mark.parametrize(
    "first",
    [
        thinking_only(),
        text_step("\u200b\u200c\u200d\u2060\ufeff\u00a0 \t\r\n\x0b\x0c"),
        LlmResponse(text="", finish_reason="stop", additional_content={"provider_tool_calls": []}),
    ],
    ids=["thinking only", "zero-width and no-break spaces", "empty provider tool calls"],
)
def test_reads_a_step_holding_only_thinking_or_invisible_codepoints_as_blank(
    first: LlmResponse,
) -> None:
    world = World([first, text_step()])
    session = a_session()

    response = world.runtime.send(session, "Hello?")

    assert len(world.client.requests) == 2
    assert response.blank_continuations == 1
    assert response.outcome == "completed"
    assert session.thread().rows()[1].get(ROW_BLANK) is True


@pytest.mark.parametrize(
    ("first", "outcome", "stop_reason"),
    [
        (LlmResponse(text="", finish_reason="length"), "max_tokens", "max_tokens"),
        (LlmResponse(text="", finish_reason="refusal"), "refusal", "refusal"),
        (LlmResponse(text="", finish_reason="content_filter"), "refusal", "refusal"),
        (LlmResponse(text="", finish_reason="content-filter"), "refusal", "refusal"),
        (LlmResponse(text="", finish_reason="pause"), "max_steps", "max_turn_requests"),
        (LlmResponse(text="", finish_reason="other"), "completed", None),
        # Not in the set, so content: never each language's own strip().
        (text_step("\u3000"), "completed", "end_turn"),
        (text_step("\u180e"), "completed", "end_turn"),
        (text_step("\x00"), "completed", "end_turn"),
        (text_step("\u2028"), "completed", "end_turn"),
        (
            LlmResponse(
                text="",
                finish_reason="stop",
                additional_content={"provider_tool_calls": [{"id": "srv_1"}]},
            ),
            "completed",
            "end_turn",
        ),
        (
            LlmResponse(
                text="",
                finish_reason="stop",
                additional_content={"provider_tool_results": [{"id": "srv_1"}]},
            ),
            "completed",
            "end_turn",
        ),
    ],
    ids=[
        "length",
        "refusal",
        "content_filter",
        "content-filter",
        "pause",
        "other",
        "ideographic space",
        "mongolian vowel separator",
        "nul",
        "line separator",
        "provider tool call",
        "provider tool result",
    ],
)
def test_reads_a_length_stop_a_refusal_and_visible_but_unusual_text_as_not_blank(
    first: LlmResponse, outcome: str, stop_reason: str | None
) -> None:
    world = World([first, text_step()])
    session = a_session()

    response = world.runtime.send(session, "Hello?")

    assert len(world.client.requests) == 1
    assert response.blank_continuations == 0
    assert response.is_empty is False
    assert response.outcome == outcome
    assert response.stop_reason == stop_reason
    assert world.finished().outcome == outcome
    assert not any(ROW_BLANK in row for row in session.thread().rows())


def test_spells_the_invisible_set_exactly_and_reads_unusual_codepoints_as_content() -> None:
    assert INVISIBLE == (
        0x09,
        0x0A,
        0x0B,
        0x0C,
        0x0D,
        0x20,
        0xA0,
        0x200B,
        0x200C,
        0x200D,
        0x2060,
        0xFEFF,
    )
    assert visibly_empty("") is True
    assert visibly_empty("".join(chr(point) for point in INVISIBLE)) is True
    for content in ("\x00", "\x85", "\u2028", "\u3000", "\u180e", "a", " a "):
        assert visibly_empty(content) is False, repr(content)
    # A lone surrogate is not well-formed text, so it is content: never
    # empty. Bytes that failed to decode with surrogateescape land here as one.
    assert visibly_empty("\ud800") is False
    assert visibly_empty(b"\xff".decode("utf-8", "surrogateescape")) is False
    assert visibly_empty(" \ud800 ") is False


# -- outcome reporting ------------------------------------------------------


def test_a_run_parked_on_a_person_reads_awaiting_approval_and_end_turn() -> None:
    world = World([tool_step()])

    response = world.runtime.send(a_session("guarded"), "Weather in Paris?")

    assert response.finish_reason == "awaiting_approval"
    assert response.outcome == "awaiting_approval"
    assert response.stop_reason == "end_turn"
    assert response.blank_continuations == 0


def test_a_host_cancel_between_steps_reads_cancelled_never_max_steps() -> None:
    """A host that cancels the run through its own ledger is told the run was
    CANCELLED: never ``max_steps`` (a budget it did not spend) and never a
    clean stop. The legacy finish string and ``stopped_code`` are unchanged."""
    context = RunContext.root("cancel-host", RunBudget(8))

    def cancel_on_first(request: int) -> None:
        if request == 1:
            context.ledger.cancel("the operator stopped it")

    world = World([tool_step(), text_step()], on_request=cancel_on_first)

    response = world.runtime.send(a_session(), "Weather in Paris?", context=context)

    assert len(world.client.requests) == 1
    assert response.finish_reason == "budget_exhausted"
    assert response.stopped_code == "cancelled"
    assert response.outcome == "cancelled"
    assert response.stop_reason == "cancelled"
    finished = world.finished()
    assert finished.outcome == "cancelled"
    assert finished.stop_reason == "cancelled"


def test_the_cancelled_outcome_is_spelled_once() -> None:
    assert run_outcome.CANCELLED == "cancelled"
    # Only a cancel reads cancelled: every other budget stop is max_steps.
    for code in ("steps", "time", "cost", "cost_unenforceable", None):
        assert run_outcome.report("budget_exhausted", False, code) == (
            "max_steps",
            "max_turn_requests",
        )
    assert run_outcome.report("budget_exhausted", False, "cancelled") == ("cancelled", "cancelled")
    # A cancel wins over an empty end.
    assert run_outcome.report("budget_exhausted", True, "cancelled") == ("cancelled", "cancelled")


def test_a_spent_step_budget_reads_max_steps_and_max_turn_requests() -> None:
    world = World([tool_step(), tool_step()], mode_config={"max_steps": 1})

    response = world.runtime.send(a_session(), "Weather in Paris?")

    assert response.finish_reason == "budget_exhausted"
    assert response.outcome == "max_steps"
    assert response.stop_reason == "max_turn_requests"
    finished = world.finished()
    assert finished.outcome == "max_steps"
    assert finished.stop_reason == "max_turn_requests"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"stop_reason": "end_turn"}, "end_turn"),
        ({"stop_reason": "https://proxy.example/v1?key=abc"}, None),
        ({"stop_reason": "a reason with spaces"}, None),
        ({"stop_reason": "a" * 65}, None),
        ({"stop_reason": "a" * 64}, "a" * 64),
        ({"stop_reason": "end_turn\n"}, None),
        ({"stop_reason": "\nend_turn"}, None),
        ({"stop_reason": 42}, None),
        ({"stop_reason": True}, None),
        ({"stop_reason": ""}, None),
        ({"choices": [{"finish_reason": "stop"}]}, "stop"),
        ({"candidates": [{"finishReason": "STOP"}]}, "STOP"),
        ({"incomplete_details": {"reason": "max_output_tokens"}}, "max_output_tokens"),
        ({"status": "completed"}, "completed"),
        # The first that is a token, not merely the first present.
        ({"stop_reason": "has spaces", "status": "completed"}, "completed"),
        ({"choices": "stop"}, None),
        ({"choices": []}, None),
        (None, None),
        ("end_turn", None),
        (["end_turn"], None),
    ],
)
def test_passes_on_only_a_short_token_as_the_provider_stop_reason(
    raw: Any, expected: str | None
) -> None:
    assert provider_stop_reason(raw) == expected


# -- runtime-only marks -----------------------------------------------------


def test_marks_a_host_records_itself_read_as_absent_to_every_reader() -> None:
    session = a_session()
    session.thread().record(
        [
            {"type": "user", "content": "hi", ROW_ORIGIN: "harness", ROW_REASON: REASON},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [],
                "additional_content": {},
                "tool_approval_requests": [],
                ROW_BLANK: True,
                ROW_ORIGIN: "harness",
            },
            {
                "type": "tool_result",
                "tool_results": [],
                ROW_BLANK: True,
                ROW_ORIGIN: "harness",
                ROW_REASON: REASON,
            },
        ]
    )
    marks = (ROW_BLANK, ROW_ORIGIN, ROW_REASON)

    rows = session.thread().rows()
    snapshot, _ = session.thread().snapshot()
    for read in (rows, snapshot):
        assert len(read) == 3
        for row in read:
            assert not any(mark in row for mark in marks), row

    # And a run built on that thread never sends them on.
    world = World([text_step()])
    world.runtime.send(session, "Hello?")
    for message in world.client.requests[0].messages:
        assert not any(mark in message for mark in marks), message


@pytest.mark.parametrize("key", ["blank_continuations", "continuation_text"])
def test_an_explicit_null_reads_as_the_default_as_the_reference_reads_it(key: str) -> None:
    world = World([blank_step(), text_step()], mode_config={key: None})
    session = a_session()

    response = world.runtime.send(session, "Hello?")

    assert response.blank_continuations == 1
    assert session.thread().rows()[2]["content"] == "Please continue."


def test_the_runtime_s_own_marks_survive_a_reread() -> None:
    world = World([blank_step(), text_step()])
    session = a_session()
    world.runtime.send(session, "Hello?")

    rows = session.thread().rows()
    assert rows[1].get(ROW_BLANK) is True
    assert rows[2].get(ROW_ORIGIN) == "harness"
    assert rows[2].get(ROW_REASON) == REASON


# -- structured ---------------------------------------------------------------


def test_a_blank_structured_step_is_continued_and_never_checked_against_the_schema() -> None:
    world = World(
        [
            LlmResponse(text="", finish_reason="stop", structured=None),
            LlmResponse(text='{"ok":true}', finish_reason="stop", structured={"ok": True}),
        ]
    )
    session = a_session()

    response = world.runtime.send_structured(session, "Is it ok?", SCHEMA)

    assert len(world.client.requests) == 2
    assert response.structured == {"ok": True}
    assert response.outcome == "completed"
    assert response.blank_continuations == 1
    assert session.thread().rows()[1].get(ROW_BLANK) is True


@pytest.mark.parametrize("document", [None, {}])
def test_an_always_blank_structured_run_ends_empty_with_no_document_never_completed(
    document: Any,
) -> None:
    world = World([LlmResponse(text="", finish_reason="stop", structured=document)] * 3)
    session = a_session()

    response = world.runtime.send_structured(session, "Is it ok?", SCHEMA)

    assert len(world.client.requests) == 2
    assert response.structured is None
    assert response.outcome == "empty"
    assert response.is_empty is True
    assert response.finish_reason == "empty"
    assert world.finished().finish_reason == "empty"


def test_a_structured_step_with_a_document_but_no_text_is_not_blank() -> None:
    world = World([LlmResponse(text="", finish_reason="stop", structured={"ok": False})])

    response = world.runtime.send_structured(a_session(), "Is it ok?", SCHEMA)

    assert len(world.client.requests) == 1
    assert response.structured == {"ok": False}
    assert response.blank_continuations == 0


# -- THE PREVENTION GUARD ------------------------------------------------------


def _empty_on_wire(message: dict[str, Any]) -> bool:
    """An assistant message a provider map drops: no text, no tool call, and
    no thinking or other content block."""
    if message.get("content") != "" or message.get("tool_calls"):
        return False
    extra = message.get("additional_content")
    extra = extra if isinstance(extra, dict) else {}
    for key in (
        "content_blocks",
        "thinking_blocks",
        "citations",
        "provider_tool_calls",
        "provider_tool_results",
    ):
        if isinstance(extra.get(key), list) and extra[key]:
            return False
    return not ("thinking" in extra and "thinking_signature" in extra)


# The seam: no request the harness builds carries its own text right after
# tool_result blocks (Anthropic's documented first cause of a blank end_turn;
# consecutive user turns are merged). A blank turn with nothing to replay
# would be dropped on the wire, landing the continuation right after the tool
# results; the measured placeholder (section 10) sits between them.
def test_never_sends_harness_text_right_after_tool_result_blocks() -> None:
    world = World([tool_step(), blank_step(), text_step()])

    world.runtime.send(a_session(), "Weather in Paris?")

    for request in world.client.requests:
        previous: dict[str, Any] | None = None
        for message in request.messages:
            if message.get("type") == "assistant" and _empty_on_wire(message):
                continue
            if (
                previous is not None
                and previous.get("type") == "tool_result"
                and message.get("type") == "user"
                and message.get("content") == "Please continue."
            ):
                pytest.fail("the continuation follows tool results")
            previous = message


# -- the projection (measured 2026-12-16) ----------------------------------------
#
# A blank turn is SENT as one fixed harness assistant turn, "(no reply)", and
# STORED as what it was: empty, flagged. Live and replay send the same bytes.

#: Exactly what a blank turn is sent as: the placeholder and nothing else.
SENT_BLANK: dict[str, Any] = {
    "type": "assistant",
    "content": "(no reply)",
    "tool_calls": [],
    "additional_content": {},
    "tool_approval_requests": [],
}

MARKS = (ROW_BLANK, ROW_ORIGIN, ROW_REASON)


def test_the_placeholder_is_the_measured_constant() -> None:
    assert PLACEHOLDER == "(no reply)"


def test_sends_a_blank_turn_as_the_fixed_placeholder_between_the_tool_results_and_the_continuation() -> (
    None
):
    world = World([tool_step(), blank_step(), text_step()])
    session = a_session()

    world.runtime.send(session, "Weather in Paris?")

    sent = world.client.requests[2].messages
    assert [message["type"] for message in sent] == [
        "user",
        "assistant",
        "tool_result",
        "assistant",
        "user",
    ]
    assert sent[3] == SENT_BLANK
    assert sent[4] == {"type": "user", "content": "Please continue."}
    # Row marks are never handed to the client.
    for request in world.client.requests:
        for message in request.messages:
            assert not any(mark in message for mark in MARKS), message
    # Stored as what it was: the placeholder is never written to the thread.
    rows, _ = transcript(session)
    assert rows[3]["content"] == ""
    assert rows[3].get(ROW_BLANK) is True
    assert "(no reply)" not in json.dumps([entry.message for entry in session.thread().messages()])


def test_drops_a_blank_turn_s_thinking_from_the_wire() -> None:
    world = World([tool_step(), thinking_only(), text_step()])

    world.runtime.send(a_session(), "Weather in Paris?")

    sent = world.client.requests[2].messages
    assert sent[3] == SENT_BLANK
    assert "sig-blank-1" not in json.dumps(sent)


def test_drops_a_blank_structured_turn_s_empty_document_from_the_wire() -> None:
    world = World(
        [
            LlmResponse(text="", finish_reason="stop", structured={}),
            LlmResponse(text='{"ok":true}', finish_reason="stop", structured={"ok": True}),
        ]
    )

    world.runtime.send_structured(a_session(), "Is it ok?", SCHEMA)

    assert world.client.requests[1].messages[1] == SENT_BLANK


def test_replays_the_blank_turn_as_the_same_bytes_it_sent_live() -> None:
    world = World([tool_step(), blank_step(), text_step(), text_step("You are welcome.")])
    session = a_session()

    world.runtime.send(session, "Weather in Paris?")
    world.runtime.send(session, "Thanks")

    live = world.client.requests[2].messages
    replayed = world.client.requests[3].messages[: len(live)]
    assert json.dumps(replayed) == json.dumps(live)


def test_replays_the_blank_last_turn_of_an_empty_run_as_the_placeholder() -> None:
    world = World([tool_step(), blank_step(), text_step()], mode_config={"blank_continuations": 0})
    session = a_session()

    assert world.runtime.send(session, "Weather in Paris?").is_empty is True
    world.runtime.send(session, "Hello?")

    sent = world.client.requests[2].messages
    # Never two user turns in a row after the tool results.
    assert [message["type"] for message in sent] == [
        "user",
        "assistant",
        "tool_result",
        "assistant",
        "user",
    ]
    assert sent[3] == SENT_BLANK
    assert sent[4]["content"] == "Hello?"


def test_never_projects_a_row_the_runtime_did_not_write_whatever_marks_it_carries() -> None:
    session = a_session()
    session.thread().record(
        [
            {"type": "user", "content": "Hi"},
            {
                "type": "assistant",
                "content": "my real words",
                "tool_calls": [],
                "additional_content": {},
                "tool_approval_requests": [],
                ROW_BLANK: True,
                ROW_ORIGIN: "harness",
                ROW_REASON: REASON,
            },
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [],
                "additional_content": {},
                "tool_approval_requests": [],
                ROW_BLANK: True,
            },
        ]
    )
    world = World([text_step()])

    world.runtime.send(session, "Again?")

    sent = world.client.requests[0].messages
    # The host's marked row is sent as its own words; the host's empty row
    # is no row to send (a host row with no call and no text is not sent),
    # and neither is ever the placeholder.
    assert [(m["type"], m["content"]) for m in sent] == [
        ("user", "Hi"),
        ("assistant", "my real words"),
        ("user", "Again?"),
    ]
    assert "(no reply)" not in json.dumps(sent)
