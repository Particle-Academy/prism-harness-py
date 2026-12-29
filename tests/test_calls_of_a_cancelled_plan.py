"""A call a plan's step asked for does not start once that plan was cancelled.

Whatever was decided about it, and whenever: the yes can come before the cancel or
after it, the question can be stored after it, and a subagent the step started can
have asked it. A plan that is done stops none of its approved calls, and neither a
call of an ordinary turn nor one of another plan is stopped. What ran is read first.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_plan_budget import DurableMemoryStore, Rig, paused_child, pending

from prism_harness import (
    HarnessError,
    LlmRequest,
    LlmResponse,
    Participant,
    RunBudget,
    RunContext,
    Session,
    SubagentRunner,
    record_approval,
)

CANCELLED = "Not run: the plan this call was proposed under was cancelled."
GONE = "Not run: the plan this call was proposed under is no longer active."

BOTH_ASK = {"requires_approval": ["weather", "lookup"]}


class Broken(DurableMemoryStore):
    """A durable store whose reads or writes of some keys fail for a while."""

    #: How many reads of a plan still succeed; None for all of them.
    reads_left: int | None = None
    failed = 0
    writes_fail = False

    def get(self, key: str) -> dict[str, Any] | None:
        if key.endswith(":plan") and Broken.reads_left is not None:
            if Broken.reads_left == 0:
                Broken.failed += 1
                raise OSError("store down")
            Broken.reads_left -= 1
        return super().get(key)

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if key.endswith(":thread") and Broken.writes_fail:
            raise OSError("store down")
        super().put(key, payload, ttl_seconds)


@pytest.fixture(autouse=True)
def whole_store() -> None:
    Broken.reads_left, Broken.failed, Broken.writes_fail = None, 0, False


class Trip(Rig):
    """A harness whose model can also do something before it answers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.on_request: Callable[[], None] | None = None
        super().__init__(*args, **kwargs)

    def _client(self, request: LlmRequest) -> LlmResponse:
        if self.on_request is not None:
            self.on_request()
        return super()._client(request)

    def cancel(self) -> None:
        self.runtime.plan(self.session).cancel(actor="user:7")

    def asks(self, count: int = 1) -> str:
        """A plan whose step asked about the weather; the approval's id."""
        self.active(count)
        self.calls(("weather", {"city": "Paris"}))
        self.advance()
        [approval] = pending(self)
        return approval

    def store_plan(self, change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> None:
        store = self.harness.durable_store()
        key = f"{self.session.key()}:plan"
        plan = change(dict((store.get(key) or {})["plan"]))
        if plan is None:
            store.forget(key)
        else:
            store.put(key, {"plan": plan})

    def goes_on(self, session: Session | None = None, prompt: str = "") -> list[str]:
        """What the model reads of its calls in the next turn, newest last."""
        self.text("Done.")
        self.runtime.send(session or self.session, prompt)
        self.queue.clear()
        return [
            entry["result"]
            for row in self.requests[-1].messages
            for entry in row.get("tool_results") or []
        ]


def refused(decide: Callable[[], None]) -> str:
    with pytest.raises(HarnessError) as caught:
        decide()
    code: str = caught.value.code
    return code


def outcomes(session: Session, tool: str = "weather") -> list[str]:
    """Each stored outcome of the calls to ``tool``."""
    return [
        entry["result"]
        for row in session.thread().messages()
        for entry in row.message.get("tool_results") or []
        if entry["tool_name"] == tool
    ]


@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["no-message", "message"])
def test_a_yes_given_before_the_cancel_starts_nothing(prompt: str) -> None:
    trip = Trip()
    trip.runtime.decide(trip.session, trip.asks(), True)

    trip.cancel()

    # It is ended at once: nothing waits for a person any more.
    assert pending(trip) == []
    assert outcomes(trip.session) == [CANCELLED]
    for _ in range(2):
        read = trip.goes_on(prompt=prompt)
        assert trip.ran == []
        assert read[-1] == CANCELLED
    assert outcomes(trip.session) == [CANCELLED]


@pytest.mark.parametrize("given_before", [False, True], ids=["first-yes", "yes-again"])
@pytest.mark.parametrize("how", ["decide", "record_approval"])
def test_a_yes_after_the_cancel_is_refused(how: str, given_before: bool) -> None:
    trip = Trip()
    approval = trip.asks()

    def yes() -> None:
        if how == "decide":
            trip.runtime.decide(trip.session, approval, True)
        else:
            record_approval(trip.session, approval, True)

    if given_before:
        yes()
    trip.cancel()
    rows = len(trip.session.thread().messages())

    code = refused(yes)

    assert len(trip.session.thread().messages()) == rows
    assert trip.goes_on()[-1] == CANCELLED
    assert trip.ran == []
    assert code == "approval_not_pending"


def test_a_cancel_while_one_of_two_approved_calls_runs_stops_the_other() -> None:
    trip = Trip(mode=BOTH_ASK)
    trip.active(1)
    trip.calls(("lookup", {"q": "a"}), ("weather", {"city": "Paris"}))
    trip.advance()
    for approval in pending(trip):
        trip.runtime.decide(trip.session, approval, True)
    trip.on_lookup = trip.cancel

    read = trip.goes_on()

    assert trip.ran == ["lookup"]
    assert read[-2:] == ["Found", CANCELLED]
    trip.goes_on()
    assert trip.ran == ["lookup"]


def test_a_no_given_before_the_cancel_is_what_the_model_reads() -> None:
    trip = Trip()
    record_approval(trip.session, trip.asks(), False, "too far")

    trip.cancel()

    assert trip.goes_on()[-1] == "too far"
    assert trip.ran == []


def test_a_question_stored_after_the_cancel_starts_nothing() -> None:
    trip = Trip()
    trip.active(1)
    trip.calls(("weather", {"city": "Paris"}))
    trip.on_request = trip.cancel
    trip.advance()
    trip.on_request = None

    [approval] = pending(trip)
    code = refused(lambda: record_approval(trip.session, approval, True))

    assert trip.goes_on()[-1] == CANCELLED
    assert trip.ran == []
    assert code == "approval_not_pending"


def test_the_turn_that_runs_goes_on_with_calls_that_need_nobody() -> None:
    trip = Trip()
    trip.active(1)
    trip.calls(("lookup", {"q": "a"}), ("lookup", {"q": "b"}))
    trip.text("Done.")

    def once() -> None:
        trip.on_lookup = None
        trip.cancel()

    trip.on_lookup = once
    trip.advance()

    assert trip.ran == ["lookup", "lookup"]


STATES: dict[str, tuple[Callable[[dict[str, Any]], dict[str, Any] | None], str]] = {
    "cancelled": (lambda plan: {**plan, "status": "cancelled"}, CANCELLED),
    "rejected": (lambda plan: {**plan, "status": "rejected"}, GONE),
    "of-no-known-state": (lambda plan: {**plan, "status": "?"}, GONE),
    "replaced": (lambda plan: {**plan, "id": "another", "status": "active"}, GONE),
    "replaced-by-a-cancelled-one": (
        lambda plan: {**plan, "id": "another", "status": "cancelled"},
        GONE,
    ),
    "gone": (lambda _: None, GONE),
}


@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["no-message", "message"])
@pytest.mark.parametrize(("change", "said"), STATES.values(), ids=STATES)
def test_only_the_plan_that_asked_lets_the_call_start(
    change: Callable[[dict[str, Any]], dict[str, Any] | None], said: str, prompt: str
) -> None:
    trip = Trip()
    approval = trip.asks()
    record_approval(trip.session, approval, True)
    trip.store_plan(change)

    read = trip.goes_on(prompt=prompt)

    assert trip.ran == []
    assert read[-1] == said
    assert refused(lambda: record_approval(trip.session, approval, True)) == "approval_not_pending"


def test_a_plan_that_is_live_or_done_lets_it_start_once() -> None:
    for status in ("active", "waiting", "blocked", "done"):
        trip = Trip()
        record_approval(trip.session, trip.asks(), True)
        trip.store_plan(lambda plan, status=status: {**plan, "status": status})  # type: ignore[misc]

        assert trip.goes_on()[-1] == "Sunny"
        trip.goes_on()
        assert trip.ran == ["weather"]


def test_a_call_asked_for_beside_the_last_steps_report_runs_when_the_plan_is_done() -> None:
    trip = Trip()
    trip.active(1)
    trip.calls(("weather", {"city": "Paris"}), ("plan_complete_step", {"summary": "Asked."}))
    trip.advance()
    [approval] = pending(trip)
    trip.runtime.decide(trip.session, approval, True)
    assert trip.advance().status == "done"
    assert trip.ran == []

    trip.goes_on()
    trip.goes_on()

    assert trip.ran == ["weather"]


# -- a subagent the step started ----------------------------------------------


@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["no-message", "message"])
def test_a_yes_to_a_subagents_question_starts_nothing_after_the_cancel(prompt: str) -> None:
    trip = Trip(subagents=True)
    child, approval = paused_child(trip)
    record_approval(child, approval, True)

    trip.cancel()
    code = refused(lambda: record_approval(child, approval, True))
    read = trip.goes_on(child, prompt)

    assert trip.ran == []
    assert read[-1] == CANCELLED
    assert outcomes(child) == [CANCELLED]
    assert code == "approval_not_pending"


def test_a_subagents_question_open_when_the_plan_is_done_can_be_approved() -> None:
    trip = Trip(subagents=True)
    child, approval = paused_child(trip)
    assert trip.advance().status == "done"

    record_approval(child, approval, True)
    trip.goes_on(child)
    trip.goes_on(child)

    assert trip.ran == ["weather"]


def test_what_a_subagent_asks_in_a_later_turn_belongs_to_the_live_plan_too() -> None:
    trip = Trip(subagents=True)
    child, _ = paused_child(trip)
    trip.calls(("weather", {"city": "Rome"}))
    trip.runtime.send(child, "And in Rome?")
    [approval] = pending(trip, child)
    record_approval(child, approval, True)

    trip.cancel()

    assert trip.goes_on(child)[-1] == CANCELLED
    assert trip.ran == []


@pytest.mark.parametrize("ended", ["cancelled", "done"])
def test_what_a_subagent_asks_once_the_plan_is_over_is_a_call_of_its_own(ended: str) -> None:
    trip = Trip(subagents=True)
    child, _ = paused_child(trip)
    if ended == "done":
        assert trip.advance().status == "done"
    else:
        trip.cancel()
    trip.calls(("weather", {"city": "Rome"}))
    trip.runtime.send(child, "And in Rome?")
    [approval] = pending(trip, child)
    record_approval(child, approval, True)

    assert trip.goes_on(child)[-1] == "Sunny"
    assert trip.ran == ["weather"]


def test_a_subagent_an_approved_call_starts_beside_a_message_asks_for_the_plan() -> None:
    trip = Trip(mode={"requires_approval": ["weather", "research"]}, subagents=True)
    trip.active(1)
    trip.calls(("research", {"task": "Find the weather."}))
    trip.advance()
    [approval] = pending(trip)
    record_approval(trip.session, approval, True)
    trip.calls(("weather", {"city": "Paris"}))
    trip.text("Done.")
    trip.runtime.send(trip.session, "Something else.")
    child = trip.harness.for_(Participant("User", "ada")).session("chat::sub::research")
    [asked] = pending(trip, child)
    record_approval(child, asked, True)

    trip.cancel()

    assert trip.goes_on(child)[-1] == CANCELLED
    assert trip.ran == []


def test_a_subagent_whose_question_a_cancel_ended_can_be_started_again() -> None:
    trip = Trip(subagents=True)
    child, approval = paused_child(trip)
    record_approval(child, approval, True)
    trip.cancel()

    subagent = trip.runtime.mode_for(trip.session).subagents["research"]
    trip.text("Child answer.")
    result = SubagentRunner(trip.harness, trip.runtime).run(
        subagent, trip.session, RunContext.root("host", RunBudget(8)), "host", "New task."
    )

    assert trip.ran == []
    assert (result.outcome, result.text) == ("completed", "Child answer.")


# -- what is not stopped --------------------------------------------------------


@pytest.mark.parametrize("asked", ["beside-the-plan", "after-the-cancel", "in-the-next-turn"])
def test_a_call_of_an_ordinary_turn_runs(asked: str) -> None:
    trip = Trip()
    if asked == "beside-the-plan":
        trip.active(1)
        trip.calls(("weather", {"city": "Rome"}))
        trip.runtime.send(trip.session, "How is Rome?")
        trip.cancel()
    else:
        trip.asks()
        trip.cancel()
        # A turn that begins now knows of the cancel, with a message or without one.
        trip.calls(("weather", {"city": "Rome"}))
        trip.runtime.send(trip.session, "How is Rome?" if asked == "after-the-cancel" else "")
    assert trip.ran == []
    [approval] = pending(trip)
    record_approval(trip.session, approval, True)

    assert trip.goes_on()[-1] == "Sunny"
    assert trip.ran == ["weather"]
    # The call of the cancelled plan has the outcome it had, and only that one.
    ended = [] if asked == "beside-the-plan" else [CANCELLED]
    assert [text for text in outcomes(trip.session) if text != "Sunny"] == ended


def test_a_call_of_the_next_plan_runs() -> None:
    trip = Trip()
    first = trip.asks()
    record_approval(trip.session, first, True)
    trip.cancel()

    second = trip.asks()
    assert trip.ran == []
    record_approval(trip.session, second, True)

    assert trip.goes_on()[-1] == "Sunny"
    assert trip.ran == ["weather"]


def test_a_row_of_the_application_that_names_a_plan_is_not_read_as_one() -> None:
    trip = Trip()
    step = {"session": trip.session.key(), "plan": "gone", "step": "s1"}
    trip.session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "weather", "arguments": {"city": "Rome"}}],
                "tool_approval_requests": [{"approval_id": "apr_1", "tool_call_id": "c1"}],
                "harness_asked_for_plan": [step],
            },
        ]
    )
    record_approval(trip.session, "apr_1", True)

    assert trip.goes_on()[-1] == "Sunny"
    assert trip.ran == ["weather"]


# -- a store that fails -----------------------------------------------------------


@pytest.mark.parametrize("reads", range(12))
def test_a_plan_that_cannot_be_read_starts_nothing_and_keeps_the_yes(reads: int) -> None:
    trip = Trip(durable=Broken)
    record_approval(trip.session, trip.asks(), True)
    before = outcomes(trip.session)

    Broken.reads_left = reads
    trip.text("Done.")
    try:
        trip.runtime.send(trip.session, "")
        ended = None
    except OSError as error:
        ended = error
    Broken.reads_left = None

    if ended is not None:
        # Nothing ran, and nothing is stored that would end the call.
        assert trip.ran == []
        assert outcomes(trip.session) == before
    trip.queue.clear()
    trip.goes_on()
    assert trip.ran == ["weather"]


def test_the_rows_above_reach_a_failing_read() -> None:
    trip = Trip(durable=Broken)
    record_approval(trip.session, trip.asks(), True)
    Broken.reads_left = 0
    trip.text("Done.")

    with pytest.raises(OSError, match="store down"):
        trip.runtime.send(trip.session, "")

    assert trip.ran == []
    assert Broken.failed > 0


def test_a_yes_is_not_stored_while_its_plan_cannot_be_read() -> None:
    trip = Trip(durable=Broken)
    approval = trip.asks()
    Broken.reads_left = 0

    with pytest.raises(OSError, match="store down"):
        record_approval(trip.session, approval, True)

    Broken.reads_left = None
    assert pending(trip) == [approval]


def test_a_cancel_that_cannot_write_to_the_thread_still_stops_the_call() -> None:
    trip = Trip(durable=Broken)
    record_approval(trip.session, trip.asks(), True)
    Broken.writes_fail = True
    trip.cancel()
    Broken.writes_fail = False
    assert outcomes(trip.session) == []

    assert trip.goes_on()[-1] == CANCELLED
    assert trip.ran == []


def test_the_question_names_the_plan_and_the_step_that_asked() -> None:
    trip = Trip()
    trip.asks()

    [row] = [
        entry.message
        for entry in trip.session.thread().messages()
        if any(call["name"] == "weather" for call in entry.message.get("tool_calls") or [])
    ]
    plan = trip.plan()
    assert row["harness_asked_for_plan"] == [
        {"session": trip.session.key(), "plan": plan["id"], "step": plan["steps"][0]["id"]}
    ]
