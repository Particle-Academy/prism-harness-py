"""G-430: a per-step deadline, from the caller, else the run's remaining
max_seconds.

Every test enters at ``send()`` / ``send_structured()`` and reads what reached
the CLIENT seam: the LlmRequest a recording client was handed. The step is
timed by ``prism_harness.step_deadline.clock``, which these tests replace with
a clock the client advances, so no test sleeps.
"""

from __future__ import annotations

import math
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
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    SubagentRunner,
    ToolRegistry,
)
from prism_harness import step_deadline as step_deadline_module
from prism_harness.step_deadline import step_deadline_for

DONE = LlmResponse(text="done", finish_reason="stop")


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(step_deadline_module, "clock", fake)
    return fake


def modes(**chat: Any) -> ModeRegistry:
    return ModeRegistry(
        {
            "default": "chat",
            "modes": {"chat": {"system_prompt": "Be brief.", "tools": [], "max_steps": 4, **chat}},
        }
    )


def a_session() -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-deadline-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("deadline")
    session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return session


def a_runtime(
    client: Callable[[LlmRequest], LlmResponse],
    chat: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    events: HarnessEvents | None = None,
) -> AgentRuntime:
    return AgentRuntime(
        client=client,
        modes=modes(**(chat or {})),
        tools=ToolRegistry(),
        config=config,  # type: ignore[arg-type]
        events=events,
    )


def recording(
    seen: list[LlmRequest], answer: Callable[[LlmRequest], LlmResponse] = lambda _r: DONE
) -> Callable[[LlmRequest], LlmResponse]:
    def client(request: LlmRequest) -> LlmResponse:
        seen.append(request)
        return answer(request)

    return client


class StreamStopped(Exception):
    """What a streaming client raises when it honoured the deadline."""

    def __init__(self, partial_text: str) -> None:
        super().__init__("stopped")
        self.partial_text = partial_text


def streams_until_deadline(clock: FakeClock, received: str) -> Callable[[LlmRequest], LlmResponse]:
    """A client that honours ``request.step_deadline``: it runs to it, then
    gives up with what it had received."""

    def client(request: LlmRequest) -> LlmResponse:
        assert request.step_deadline is not None
        clock.now += request.step_deadline
        raise StreamStopped(received)

    return client


def assistant_rows(session: Session) -> list[Any]:
    return [m for m in session.thread().messages() if m.message["type"] == "assistant"]


def collect(bus: HarnessEvents) -> list[HarnessEvent]:
    events: list[HarnessEvent] = []
    bus.listen(events.append)
    return events


def kind(event: HarnessEvent) -> str:
    return type(event).__name__


# -- the deadline reaches the client -------------------------------------------


def test_passes_a_modes_step_deadline_on_send() -> None:
    seen: list[LlmRequest] = []
    a_runtime(recording(seen), chat={"step_deadline": 840}).send(a_session(), "go")
    assert [r.step_deadline for r in seen] == [840.0]


def test_passes_the_runtime_config_key_on_its_own_on_send_structured() -> None:
    seen: list[LlmRequest] = []
    answer = LlmResponse(text="{}", finish_reason="stop", structured={})
    a_runtime(recording(seen, lambda _r: answer), config={"step_deadline": 840.5}).send_structured(
        a_session(), "go", {"type": "object"}
    )
    assert [r.step_deadline for r in seen] == [840.5]


def test_the_call_outranks_the_mode_and_the_mode_outranks_the_config() -> None:
    seen: list[LlmRequest] = []
    runtime = a_runtime(recording(seen), chat={"step_deadline": 600}, config={"step_deadline": 30})
    runtime.send(a_session().with_step_deadline(840), "go")
    runtime.send(a_session(), "go")
    assert [r.step_deadline for r in seen] == [840.0, 600.0]


def test_a_per_call_deadline_stays_on_that_session_object() -> None:
    seen: list[LlmRequest] = []
    session = a_session().with_step_deadline(840)
    assert session.step_deadline() == 840.0
    a_runtime(recording(seen)).send(a_session(), "go")
    assert seen[0].step_deadline is None


def test_cuts_the_deadline_to_the_runs_remaining_max_seconds() -> None:
    seen: list[LlmRequest] = []
    context = RunContext.root("time-root", RunBudget(10, None, 60))
    a_runtime(recording(seen)).send(a_session().with_step_deadline(840), "go", context=context)
    assert seen[0].step_deadline is not None
    assert 59 < seen[0].step_deadline <= 60


def test_falls_back_to_the_remaining_max_seconds_and_caps_at_a_day() -> None:
    seen: list[LlmRequest] = []
    runtime = a_runtime(recording(seen))
    runtime.send(a_session(), "go", context=RunContext.root("a", RunBudget(10, None, 840)))
    runtime.send(a_session(), "go", context=RunContext.root("b", RunBudget(10, None, 10_000_000)))
    assert seen[0].step_deadline is not None and 839 < seen[0].step_deadline <= 840
    assert seen[1].step_deadline == 86400.0


def test_sets_nothing_when_neither_a_deadline_nor_max_seconds_applies() -> None:
    seen: list[LlmRequest] = []
    a_runtime(recording(seen)).send(a_session(), "go")
    assert seen[0].step_deadline is None
    assert "_step_deadline" not in vars(seen[0])


class Echo:
    @property
    def name(self) -> str:
        return "echo"

    def handle(self, args: dict[str, Any]) -> Any:
        return "echoed"


def test_sends_the_deadline_on_every_step_of_a_multi_step_run() -> None:
    from prism_harness import LlmToolCall

    seen: list[LlmRequest] = []
    answers = iter(
        [
            LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "echo", {})]
            ),
            DONE,
        ]
    )
    runtime = AgentRuntime(
        client=recording(seen, lambda _r: next(answers)),
        modes=ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {"system_prompt": "Be brief.", "tools": ["echo"], "max_steps": 4}
                },
            }
        ),
        tools=ToolRegistry().register(Echo()),
    )
    context = RunContext.root("multi", RunBudget(10, None, 600))
    response = runtime.send(a_session().with_step_deadline(30), "go", context=context)
    assert response.text == "done"
    assert [r.step_deadline for r in seen] == [30.0, 30.0]


def test_labels_which_limit_bound_the_deadline() -> None:
    huge = step_deadline_for(None, RunContext.root("cap", RunBudget(10, None, 10_000_000)))
    short = step_deadline_for(840, RunContext.root("short", RunBudget(10, None, 60)))
    own = step_deadline_for(30, RunContext.root("own", RunBudget(10, None, 60)))
    assert huge is not None and (huge.seconds, huge.bound) == (86400.0, "step")
    assert short is not None and short.bound == "run"
    assert own is not None and (own.seconds, own.bound) == (30.0, "step")
    assert step_deadline_for(None, RunContext.root("none", RunBudget(10))) is None


# -- hostile values ------------------------------------------------------------

HOSTILE: list[object] = [0, -0.0, -1, 0.0005, 86400.5, 1e9, math.nan, math.inf, -math.inf]
NOT_NUMBERS: list[object] = ["840", "", True, False, [840], {"seconds": 840}]


@pytest.mark.parametrize("value", HOSTILE)
def test_refuses_an_out_of_range_per_call_deadline(value: object) -> None:
    with pytest.raises(ValueError, match="step_deadline"):
        a_session().with_step_deadline(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", NOT_NUMBERS)
def test_refuses_a_per_call_deadline_that_is_not_a_number(value: object) -> None:
    with pytest.raises(TypeError, match="step_deadline"):
        a_session().with_step_deadline(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [*HOSTILE, *NOT_NUMBERS])
def test_refuses_a_malformed_mode_deadline_before_any_step(value: object) -> None:
    seen: list[LlmRequest] = []
    with pytest.raises(HarnessError) as refused:
        a_runtime(recording(seen), chat={"step_deadline": value}).send(a_session(), "go")
    assert refused.value.code == "mode_malformed"
    assert "step_deadline" in str(refused.value)
    assert seen == []


@pytest.mark.parametrize("value", [*HOSTILE, *NOT_NUMBERS])
def test_refuses_a_malformed_runtime_or_agent_deadline_at_construction(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="step_deadline"):
        a_runtime(recording([]), config={"step_deadline": value})
    with pytest.raises((TypeError, ValueError), match="step_deadline"):
        AgentRuntime(
            client=recording([]),
            modes=modes(),
            tools=ToolRegistry(),
            agents={"writer": {"step_deadline": value}},  # type: ignore[typeddict-item]
        )


def test_accepts_the_bounds_themselves() -> None:
    assert a_session().with_step_deadline(0.001).step_deadline() == 0.001
    assert a_session().with_step_deadline(86400).step_deadline() == 86400.0
    assert a_session().with_step_deadline(840).with_step_deadline(None).step_deadline() is None


# -- when the deadline passes --------------------------------------------------


def test_ends_a_run_whose_remaining_max_seconds_ran_out_mid_step_as_a_spent_time_budget(
    clock: FakeClock,
) -> None:
    bus = HarnessEvents()
    events = collect(bus)
    session = a_session().with_step_deadline(840)
    seen: list[LlmRequest] = []
    context = RunContext.root("time-root", RunBudget(10, None, 60))

    response = a_runtime(
        recording(seen, streams_until_deadline(clock, "The answer so far")), events=bus
    ).send(session, "go", context=context)

    assert len(seen) == 1
    assert seen[0].step_deadline is not None and seen[0].step_deadline < 840
    assert response.finish_reason == "budget_exhausted"
    assert (response.stopped_because or "").startswith("time budget exhausted (")
    assert response.stopped_code == "time"
    assert response.partial_text == "The answer so far"
    # Ran until stopped: counted, and charged as unmetered so a cost cap fails closed.
    assert context.ledger.steps == 1
    assert context.ledger.unmetered_runs == 1
    assert [kind(e) for e in events].count("RunFinished") == 1
    assert "RunFailed" not in [kind(e) for e in events]
    # Never recorded as an answer that would replay as finished.
    assert assistant_rows(session) == []


def test_names_the_time_stop_not_the_step_cap_on_the_last_allowed_step(clock: FakeClock) -> None:
    response = a_runtime(streams_until_deadline(clock, "so far")).send(
        a_session().with_step_deadline(840),
        "go",
        context=RunContext.root("last", RunBudget(1, None, 60)),
    )
    assert response.finish_reason == "budget_exhausted"
    assert (response.stopped_because or "").startswith("time budget exhausted (")
    assert response.stopped_code == "time"


def test_keeps_the_time_stop_and_the_partial_text_through_send_structured(clock: FakeClock) -> None:
    response = a_runtime(streams_until_deadline(clock, '{"half":')).send_structured(
        a_session().with_step_deadline(840),
        "go",
        {"type": "object"},
        context=RunContext.root("shaped", RunBudget(10, None, 60)),
    )
    assert response.finish_reason == "budget_exhausted"
    assert response.structured is None
    assert response.stopped_code == "time"
    assert response.partial_text == '{"half":'


def test_matches_the_between_steps_time_check() -> None:
    bus = HarnessEvents()
    events = collect(bus)
    seen: list[LlmRequest] = []
    response = a_runtime(recording(seen), events=bus).send(
        a_session(), "go", context=RunContext.root("spent-root", RunBudget(10, None, 0))
    )
    assert seen == []
    assert response.finish_reason == "budget_exhausted"
    assert (response.stopped_because or "").startswith("time budget exhausted (")
    assert response.stopped_code == "time"
    assert response.partial_text is None
    assert [kind(e) for e in events].count("RunFinished") == 1


def test_ends_a_step_whose_own_deadline_ran_out_with_step_deadline_exceeded(
    clock: FakeClock,
) -> None:
    session = a_session().with_step_deadline(30)
    context = RunContext.root("own-root", RunBudget(10, None, 3600))

    with pytest.raises(HarnessError) as stopped:
        a_runtime(streams_until_deadline(clock, "partial text")).send(
            session, "go", context=context
        )

    assert stopped.value.code == "step_deadline_exceeded"
    assert stopped.value.partial_text == "partial text"
    assert isinstance(stopped.value.__cause__, StreamStopped)
    assert "30-second step deadline" in str(stopped.value)
    assert "partial text" not in str(stopped.value)
    assert context.ledger.unmetered_runs == 1
    assert assistant_rows(session) == []


def test_refuses_a_result_that_came_back_after_the_deadline_and_charges_it(
    clock: FakeClock,
) -> None:
    session = a_session().with_step_deadline(30)
    context = RunContext.root("late-root", RunBudget(10, 5.0, 3600))

    def late(_request: LlmRequest) -> LlmResponse:
        clock.now += 31
        return LlmResponse(text="a full answer, too late", finish_reason="stop", cost_usd=0.25)

    with pytest.raises(HarnessError) as stopped:
        a_runtime(late).send(session, "go", context=context)

    assert stopped.value.code == "step_deadline_exceeded"
    assert stopped.value.partial_text is None
    assert context.ledger.cost_usd == 0.25
    assert assistant_rows(session) == []


def test_leaves_a_client_failure_before_the_deadline_as_it_was(clock: FakeClock) -> None:
    def early(_request: LlmRequest) -> LlmResponse:
        clock.now += 1
        raise StreamStopped("not a deadline")

    with pytest.raises(StreamStopped):
        a_runtime(early).send(
            a_session().with_step_deadline(30),
            "go",
            context=RunContext.root("e", RunBudget(10, None, 3600)),
        )


def test_a_result_inside_the_deadline_is_recorded_as_usual(clock: FakeClock) -> None:
    session = a_session().with_step_deadline(30)

    def quick(_request: LlmRequest) -> LlmResponse:
        clock.now += 29
        return DONE

    response = a_runtime(quick).send(session, "go")
    assert response.text == "done"
    assert response.partial_text is None
    assert len(assistant_rows(session)) == 1


# -- only a deadline is relabelled (G-430 review) ------------------------------


class AuthFailure(Exception):
    """A client failure that is not the deadline, whenever it arrives."""


def fails_late(clock: FakeClock, error: Exception) -> Callable[[LlmRequest], LlmResponse]:
    def client(request: LlmRequest) -> LlmResponse:
        assert request.step_deadline is not None
        clock.now += request.step_deadline + 1
        raise error

    return client


@pytest.mark.parametrize("requested", [840, 30], ids=["run-bound", "step-bound"])
def test_a_late_failure_that_is_not_the_deadline_still_fails_the_run(
    clock: FakeClock, requested: float
) -> None:
    bus = HarnessEvents()
    events = collect(bus)
    session = a_session().with_step_deadline(requested)

    with pytest.raises(AuthFailure):
        a_runtime(fails_late(clock, AuthFailure("401 invalid key")), events=bus).send(
            session, "go", context=RunContext.root("late-401", RunBudget(10, None, 60))
        )

    assert "RunFailed" in [kind(e) for e in events]
    assert "RunFinished" not in [kind(e) for e in events]
    run = session.run()
    assert run is not None and run["status"] == "failed"
    assert "AuthFailure" in run["failure"]
    assert "deadline_failure" not in run


def test_recognises_a_timeout_error_and_one_chained_from_it(clock: FakeClock) -> None:
    class Wrapped(Exception):
        pass

    try:
        raise Wrapped("the provider call failed") from TimeoutError("timed out")
    except Wrapped as chained:
        wrapped = chained

    for error in (TimeoutError("Prism request timed out."), wrapped):
        with pytest.raises(HarnessError) as stopped:
            a_runtime(fails_late(clock, error)).send(
                a_session().with_step_deadline(30),
                "go",
                context=RunContext.root("t", RunBudget(10, None, 3600)),
            )
        assert stopped.value.code == "step_deadline_exceeded"


def test_records_the_replaced_errors_class_never_its_message(
    clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "provider body with a key sk-123"
    run_bound = a_session().with_step_deadline(840)
    a_runtime(fails_late(clock, TimeoutError(secret))).send(
        run_bound, "go", context=RunContext.root("rb", RunBudget(10, None, 60))
    )
    step_bound = a_session().with_step_deadline(30)
    with pytest.raises(HarnessError):
        a_runtime(fails_late(clock, TimeoutError(secret))).send(
            step_bound, "go", context=RunContext.root("sb", RunBudget(10, None, 3600))
        )

    for session, status in ((run_bound, "completed"), (step_bound, "failed")):
        run = session.run()
        assert run is not None and run["status"] == status
        assert run["deadline_failure"] == "TimeoutError"
        assert secret not in str(run)
    assert "TimeoutError" in caplog.text
    assert secret not in caplog.text


def test_refuses_an_int_past_a_floats_range_as_malformed() -> None:
    with pytest.raises(ValueError, match="step_deadline"):
        a_session().with_step_deadline(10**400)
    with pytest.raises(ValueError, match="step_deadline"):
        a_runtime(recording([]), config={"step_deadline": 10**400})
    seen: list[LlmRequest] = []
    with pytest.raises(HarnessError) as refused:
        a_runtime(recording(seen), chat={"step_deadline": 10**400}).send(a_session(), "go")
    assert refused.value.code == "mode_malformed"
    assert seen == []


# -- a late result's reported cost is charged (cross-language ruling) ----------


def test_a_late_result_charges_its_reported_cost_and_one_without_is_unmetered(
    clock: FakeClock,
) -> None:
    # A cost that is not a finite number is no cost at all: unmetered, never 0.
    for cost, metered in (
        (0.25, True),
        (None, False),
        (math.nan, False),
        (math.inf, False),
        (-math.inf, False),
        (10**400, False),
    ):
        context = RunContext.root("late", RunBudget(10, 5.0, 3600))

        def late(_request: LlmRequest, cost: float | None = cost) -> LlmResponse:
            clock.now += 31
            return LlmResponse(text="too late", finish_reason="stop", cost_usd=cost)

        with pytest.raises(HarnessError):
            a_runtime(late).send(a_session().with_step_deadline(30), "go", context=context)
        assert context.ledger.unmetered_runs == (0 if metered else 1)
        assert context.ledger.cost_usd == (0.25 if metered else 0.0)


# -- end to end: a subagent child stopped by its deadline ----------------------

DELEGATING = ModeRegistry(
    {
        "default": "parent",
        "modes": {
            "parent": {
                "system_prompt": "You delegate.",
                "tools": ["researcher"],
                "max_steps": 8,
                "subagents": {"researcher": {"mode": "child", "max_steps": 2}},
            },
            "child": {"system_prompt": "You research.", "tools": [], "max_steps": 2},
        },
    }
)


@pytest.mark.parametrize("child_deadline", [30, 840], ids=["step-bound", "run-bound"])
def test_a_child_stopped_by_its_deadline_leaks_no_partial_text_and_the_cost_cap_fails_closed(
    clock: FakeClock, child_deadline: float
) -> None:
    from prism_harness import LlmToolCall

    directory = tempfile.mkdtemp(prefix="prism-harness-deadline-sub-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    parent = harness.for_(Participant("User", 1)).session("support")
    parent.using_mode("parent").using_provider("anthropic").using_model("m")
    secret = "PARTIAL-CHILD-TEXT"
    parent_requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        if request.system_prompt.startswith("You research."):
            assert request.step_deadline is not None
            clock.now += request.step_deadline
            raise StreamStopped(secret)
        parent_requests.append(request)
        return LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall(f"c{len(parent_requests)}", "researcher", {"task": "dig"})],
            cost_usd=0.01,
        )

    tools = ToolRegistry()
    runtime = AgentRuntime(
        client=client,
        modes=DELEGATING,
        tools=tools,
        config={"step_deadline": child_deadline},
    )
    # The run's own time (60 s) binds the child's 840 s ask; 30 s is the child's own.
    context = RunContext.root("tree", RunBudget(8, 1.0, 60))
    runner = SubagentRunner(harness, runtime)
    subagent = DELEGATING.resolve("parent").subagents["researcher"]
    tools.register_factory("researcher", lambda s: runner.tool(subagent, s, context, "tree"))
    response = runtime.send(parent, "go", context=context)

    # The child's stop never reaches the parent's model as text.
    results = [m for m in parent.thread().messages() if m.message["type"] == "tool_result"]
    assert results, "the parent must have received the child's tool result"
    assert secret not in str([m.message for m in parent.thread().messages()])
    assert all(secret not in str(r.messages) for r in parent_requests)
    # The child's stopped step is unmetered, so the parent's next step is refused.
    assert context.ledger.unmetered_runs >= 1
    assert response.finish_reason == "budget_exhausted"
    assert response.stopped_code == "cost_unenforceable"
    assert len(parent_requests) == 1


# -- review round 3: a hostile or cyclic cause chain ---------------------------


class HostileCause(AuthFailure):
    @property
    def __cause__(self) -> BaseException | None:
        raise RuntimeError("hostile getter")

    @__cause__.setter
    def __cause__(self, _value: BaseException | None) -> None:
        pass


def test_a_late_failure_whose_cause_getter_raises_stays_the_clients_own(clock: FakeClock) -> None:
    hostile = HostileCause("401")
    with pytest.raises(HostileCause) as raised:
        a_runtime(fails_late(clock, hostile)).send(
            a_session().with_step_deadline(30),
            "go",
            context=RunContext.root("hostile", RunBudget(10, None, 3600)),
        )
    assert raised.value is hostile


def test_the_cause_walk_ends_on_a_cycle(clock: FakeClock) -> None:
    a, b = AuthFailure("a"), AuthFailure("b")
    a.__cause__, b.__cause__ = b, a
    with pytest.raises(AuthFailure) as raised:
        a_runtime(fails_late(clock, a)).send(
            a_session().with_step_deadline(30),
            "go",
            context=RunContext.root("cycle", RunBudget(10, None, 3600)),
        )
    assert raised.value is a

    c, timeout = AuthFailure("c"), TimeoutError("t")
    c.__cause__, timeout.__cause__ = timeout, c
    with pytest.raises(HarnessError) as stopped:
        a_runtime(fails_late(clock, c)).send(
            a_session().with_step_deadline(30),
            "go",
            context=RunContext.root("cycle-t", RunBudget(10, None, 3600)),
        )
    assert stopped.value.code == "step_deadline_exceeded"


def test_a_refused_late_answer_never_rides_on_the_error(clock: FakeClock) -> None:
    import traceback

    def late(_request: LlmRequest) -> LlmResponse:
        clock.now += 31
        return LlmResponse(text="LATE-SECRET-TEXT", finish_reason="stop", cost_usd=0.25)

    with pytest.raises(HarnessError) as stopped:
        a_runtime(late).send(
            a_session().with_step_deadline(30),
            "go",
            context=RunContext.root("late-leak", RunBudget(10, 5.0, 3600)),
        )
    shown = "".join(traceback.format_exception(stopped.value)) + repr(vars(stopped.value))
    assert "LATE-SECRET-TEXT" not in shown
    assert stopped.value.__cause__ is None


# -- review round 4: nothing a client builds can steer the classification -----


class LyingClass(AuthFailure):
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        raise RuntimeError("hostile __class__")


def test_a_late_failure_with_a_hostile_class_property_stays_the_clients_own(
    clock: FakeClock,
) -> None:
    hostile = LyingClass("401")
    with pytest.raises(LyingClass) as raised:
        a_runtime(fails_late(clock, hostile)).send(
            a_session().with_step_deadline(30),
            "go",
            context=RunContext.root("lying", RunBudget(10, None, 3600)),
        )
    assert raised.value is hostile


def test_a_forged_step_deadline_error_puts_no_label_on_the_run_row() -> None:
    forged = HarnessError.step_deadline_exceeded(30, None, "FORGED<label>")
    forged.deadline_failure = "FORGED<label>"

    def client(_request: LlmRequest) -> LlmResponse:
        raise forged

    session = a_session()
    with pytest.raises(HarnessError):
        a_runtime(client).send(session, "go")
    run = session.run()
    assert run is not None and run["status"] == "failed"
    assert "deadline_failure" not in run
    assert "FORGED" not in str(run)


# -- review round 5 -------------------------------------------------------------


class EvilStr(str):
    """A ``str`` whose own comparisons and truth test raise."""

    __hash__ = str.__hash__

    def __ne__(self, other: object) -> bool:
        raise RuntimeError("Boom")

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("Boom")

    def __bool__(self) -> bool:
        raise RuntimeError("Boom")


class EvilStopped(AuthFailure):
    def __init__(self) -> None:
        super().__init__("stopped")
        self.partial_text = EvilStr("partial")


class EvilTimeout(TimeoutError):
    def __init__(self) -> None:
        super().__init__("timed out")
        self.partial_text = EvilStr("partial")


@pytest.mark.parametrize("requested", [840, 30], ids=["run-bound", "step-bound"])
def test_a_str_subclass_partial_text_is_no_deadline_marker_and_never_raises(
    clock: FakeClock, requested: float
) -> None:
    session = a_session().with_step_deadline(requested)
    with pytest.raises(EvilStopped):
        a_runtime(fails_late(clock, EvilStopped())).send(
            session,
            "go",
            context=RunContext.root("evil-" + str(requested), RunBudget(10, None, 60)),
        )
    run = session.run()
    assert run is not None and run["status"] == "failed"
    assert "EvilStopped" in run["failure"]
    assert "deadline_failure" not in run


@pytest.mark.parametrize("requested", [840, 30], ids=["run-bound", "step-bound"])
def test_a_timeout_carrying_a_str_subclass_is_the_deadline_with_no_partial_text(
    clock: FakeClock, requested: float
) -> None:
    session = a_session().with_step_deadline(requested)
    context = RunContext.root("evil-timeout-" + str(requested), RunBudget(10, None, 60))
    runtime = a_runtime(fails_late(clock, EvilTimeout()))
    if requested == 30:
        with pytest.raises(HarnessError) as raised:
            runtime.send(session, "go", context=context)
        assert raised.value.code == "step_deadline_exceeded"
        assert raised.value.partial_text is None
    else:
        response = runtime.send(session, "go", context=context)
        assert response.finish_reason == "budget_exhausted"
        assert getattr(response, "_partial_text", None) is None
    run = session.run()
    assert run is not None and run.get("deadline_failure") == "EvilTimeout"
    assert assistant_rows(session) == []


def test_labels_only_the_row_of_the_run_that_stopped(clock: FakeClock) -> None:
    first = a_session().with_step_deadline(30)
    with pytest.raises(HarnessError) as raised:
        a_runtime(fails_late(clock, TimeoutError("timed out"))).send(first, "go")
    stopped = raised.value
    first_run = first.run()
    assert first_run is not None and first_run.get("deadline_failure") == "TimeoutError"

    # A second run, with no deadline at all, whose client re-raises that same error.
    def rethrows(_request: LlmRequest) -> LlmResponse:
        raise stopped

    second = a_session()
    with pytest.raises(HarnessError) as again:
        a_runtime(rethrows).send(second, "go")
    assert again.value is stopped
    second_run = second.run()
    assert second_run is not None and second_run["status"] == "failed"
    assert "deadline_failure" not in second_run


def test_a_late_answer_with_a_cost_past_a_floats_range_still_ends_the_run_on_time(
    clock: FakeClock,
) -> None:
    def late(_request: LlmRequest) -> LlmResponse:
        clock.now += 61
        return LlmResponse(text="too late", finish_reason="stop", cost_usd=10**400)

    session = a_session().with_step_deadline(840)
    context = RunContext.root("late-huge", RunBudget(10, None, 60))
    response = a_runtime(late).send(session, "go", context=context)

    assert response.finish_reason == "budget_exhausted"
    assert context.ledger.unmetered_runs == 1
    run = session.run()
    assert run is not None and run.get("deadline_failure") == "late answer"
    assert assistant_rows(session) == []


@pytest.mark.parametrize(
    "cost",
    [10**400, math.nan, math.inf, -math.inf, True, "0.1"],
    ids=["past-float-range", "nan", "inf", "-inf", "bool", "str"],
)
def test_an_on_time_answer_whose_cost_is_not_a_finite_number_is_charged_as_unmetered(
    cost: object,
) -> None:
    def answer(_request: LlmRequest) -> LlmResponse:
        return LlmResponse(text="done", finish_reason="stop", cost_usd=cost)  # type: ignore[arg-type]

    context = RunContext.root("on-time-cost", RunBudget(10, 1.0, None))
    response = a_runtime(answer).send(a_session(), "go", context=context)

    assert response.text == "done"
    assert context.ledger.unmetered_runs == 1
    assert context.ledger.cost_usd == 0.0
    assert math.isfinite(context.ledger.cost_usd)


def test_an_on_time_answer_with_a_finite_cost_is_charged_it() -> None:
    context = RunContext.root("on-time-cost-ok", RunBudget(10, 1.0, None))
    a_runtime(lambda _r: LlmResponse(text="done", finish_reason="stop", cost_usd=0.25)).send(
        a_session(), "go", context=context
    )

    assert context.ledger.unmetered_runs == 0
    assert context.ledger.cost_usd == 0.25


# -- the boundary itself, on exactly representable values ------------------------
#
# src (runtime.py _loop): a failure is the deadline when clock() >= started +
# deadline.seconds (one instant, computed once), and a result is late on the
# same test; at exactly that instant the step HAS passed its deadline. D = 0.5 and the fake
# clock's 1000.0 are exact in binary, so these hit the boundary with no
# rounding at all.


@pytest.mark.parametrize(
    ("spent", "relabelled"),
    [(0.5, True), (0.25, False)],
    ids=["exactly-at-the-deadline", "before-it"],
)
def test_a_stopped_step_at_exactly_its_deadline_is_the_deadline(
    clock: FakeClock, spent: float, relabelled: bool
) -> None:
    def client(_request: LlmRequest) -> LlmResponse:
        clock.now += spent
        raise StreamStopped("partial")

    session = a_session().with_step_deadline(0.5)
    with pytest.raises((HarnessError, StreamStopped)) as raised:
        a_runtime(client).send(session, "go")

    if relabelled:
        assert type(raised.value) is HarnessError
        assert raised.value.code == "step_deadline_exceeded"
    else:
        assert type(raised.value) is StreamStopped


@pytest.mark.parametrize(
    ("spent", "refused"),
    [(0.5, True), (0.25, False)],
    ids=["exactly-at-the-deadline", "before-it"],
)
def test_a_result_at_exactly_its_deadline_is_late(
    clock: FakeClock, spent: float, refused: bool
) -> None:
    def client(_request: LlmRequest) -> LlmResponse:
        clock.now += spent
        return DONE

    session = a_session().with_step_deadline(0.5)
    if refused:
        with pytest.raises(HarnessError) as raised:
            a_runtime(client).send(session, "go")
        assert raised.value.code == "step_deadline_exceeded"
        assert assistant_rows(session) == []
    else:
        assert a_runtime(client).send(session, "go").text == "done"


# A client stops at the instant its deadline falls: started + D on the same
# clock. For a D that binary cannot represent, (started + D) - started can come
# out below D (1000.0 + 0.3 - 1000.0 < 0.3), so a deadline decided by
# subtraction let such a stop escape raw and took such a result as on time.
# The runtime decides against the instant itself, which is exact.
@pytest.mark.parametrize("seconds", [0.3, 2.3], ids=["0.3", "2.3"])
def test_a_client_stopping_at_its_deadline_instant_is_the_deadline(
    clock: FakeClock, seconds: float
) -> None:
    assert (clock.now + seconds) - clock.now < seconds

    def client(request: LlmRequest) -> LlmResponse:
        assert request.step_deadline == seconds
        clock.now += request.step_deadline
        raise StreamStopped("partial")

    session = a_session().with_step_deadline(seconds)
    with pytest.raises(HarnessError) as raised:
        a_runtime(client).send(session, "go")
    assert raised.value.code == "step_deadline_exceeded"
    assert isinstance(raised.value.__cause__, StreamStopped)


@pytest.mark.parametrize("seconds", [0.3, 2.3], ids=["0.3", "2.3"])
def test_a_result_at_its_deadline_instant_is_late(clock: FakeClock, seconds: float) -> None:
    def client(request: LlmRequest) -> LlmResponse:
        clock.now += seconds
        return DONE

    session = a_session().with_step_deadline(seconds)
    with pytest.raises(HarnessError) as raised:
        a_runtime(client).send(session, "go")
    assert raised.value.code == "step_deadline_exceeded"
    assert assistant_rows(session) == []


def test_an_early_stop_fails_the_run_through_the_normal_failure_path(clock: FakeClock) -> None:
    # Not the deadline (it came before it), so not relabelled: the run still
    # ends as failed, run.failed is emitted once, and the session's run lock
    # and lease are released, so the next send on it runs.
    bus = HarnessEvents()
    seen = collect(bus)
    calls = {"n": 0}

    def early_then_done(_request: LlmRequest) -> LlmResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            clock.now += 0.25
            raise StreamStopped("not a deadline")
        return DONE

    session = a_session().with_step_deadline(0.5)
    runtime = a_runtime(early_then_done, events=bus)
    with pytest.raises(StreamStopped):
        runtime.send(session, "go")

    run = session.run()
    assert run is not None
    assert run["status"] == "failed"
    assert "deadline_failure" not in run
    assert [event.type for event in seen].count("run.failed") == 1
    assert "run.finished" not in [event.type for event in seen]

    assert runtime.send(session, "again").text == "done"
    after = session.run()
    assert after is not None
    assert after["status"] != "running"
