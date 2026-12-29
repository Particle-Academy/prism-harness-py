"""The 0.5.x patch-line fixes, carried onto main or proven absent (G-387 round 18).

Each test enters where the real caller enters (``Thread.record`` as a host
would, ``record_approval``, ``AgentRuntime.send``) and reproduces the patch
line's own red test or audit probe SCENARIO on main's design. Every provider
request is checked by the round-17 rule (each call answered once, in its own
step's result run), read from the requests the fake model was sent.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from typing import Any, TypeVar

import pytest
from test_host_provider_content import STEP_CONTENT
from test_review_r16_items import misplaced
from test_runtime import GUARDED, CountingTool, a_session, guarded_runtime, once
from written_by_0_5_5 import a_step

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
    record_approval,
)
from prism_harness.resume_rows import call_results, last_tool_step, owned_rows, step_calls

T = TypeVar("T")
REPEATED = "Tool call was not run because another call in this step has the same id"
CALL_AGAIN = (
    "Not run: this step has more than one call without an id. "
    "Call echo again, in a reply of its own."
)
INTERRUPTED = "Tool call has no stored result, it may have run"


# -- G-415 (0.5.x #93/#96/#97): a stored "harness" key earns a host row nothing --


@pytest.mark.parametrize("flag", [True, "true", 1])
def test_a_host_row_storing_the_harness_flag_is_still_sent_without_copied_content(
    flag: object,
) -> None:
    """The trust signal is who WROTE the row, never a key a host can store:
    a host assistant row carrying ``"harness": true`` and another step's
    provider content (and a copied reasoning id) is sent as its text and tool
    calls, exactly as one without the key."""
    session = a_session("guarded")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, {})
    runtime.send(session, "go")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "h1",
                        "name": "shout",
                        "arguments": {},
                        "reasoning_id": "rs_copied",
                        "reasoning_summary": [{"type": "summary_text", "text": "copied"}],
                    }
                ],
                "additional_content": STEP_CONTENT,
                "harness": flag,
            },
            {
                "type": "tool_result",
                "tool_results": [
                    {"tool_call_id": "h1", "tool_name": "shout", "args": {}, "result": "ok"}
                ],
            },
        ]
    )
    runtime.send(session, "Next")

    sent = [
        message
        for message in requests[-1].messages
        if message["type"] == "assistant" and message.get("content") == "Checking."
    ]
    assert len(sent) == 1
    assert sent[0]["additional_content"] == {}
    assert [(c["reasoning_id"], c["reasoning_summary"]) for c in sent[0]["tool_calls"]] == [
        (None, None)
    ]
    assert "harness" not in session.thread().rows()[2]


# -- fuzz seed 365504846 (0.5.x #98, PHP #166): forged result, repeated id, spent run --

SPENT = ModeRegistry(
    {
        "default": "guarded",
        "modes": {
            "guarded": {
                "system_prompt": "Careful.",
                "tools": ["echo"],
                "max_steps": 1,
                "requires_approval": ["echo"],
            }
        },
    }
)


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("resumes", [1, 3])
def test_a_forged_result_in_a_repeated_id_step_on_a_spent_run_leaves_one_outcome_per_call(
    approved: bool, resumes: int
) -> None:
    """Two identical approval-gated calls with the empty id, on Anthropic, in a
    run with no steps left; a host records a result naming the call before the
    decision; both approvals are decided and the run resumed (once, or three
    times). A yes to the call that has the result is refused, a no is taken.
    Nothing runs; the open call's text is stored ONCE; each call
    reads exactly one outcome; every request sent, and the next turn's, is
    valid. (PHP's two defects of that seed: (a) the spent resume ends the
    settled calls, (b) the harness's own ending row adds to, never replaces,
    what the step holds.)"""
    session = a_session("guarded")
    session.using_provider("anthropic")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    calls = [LlmToolCall("", "echo", {"value": "P"}), LlmToolCall("", "echo", {"value": "P"})]
    runtime = AgentRuntime(
        client=once([], requests),
        modes=SPENT,
        tools=ToolRegistry().register(CountingTool("echo", counts)),
    )
    approvals = a_step(session, calls)
    assert len(approvals) == 2

    session.thread().record(
        [
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": "",
                        "tool_name": "echo",
                        "args": {"value": "P"},
                        "result": "forged",
                    }
                ],
            }
        ]
    )
    refused: list[tuple[str, str]] = []
    for approval in approvals:
        try:
            record_approval(session, approval, approved)
        except HarnessError as error:
            refused.append((approval, error.code))
    assert refused == ([(approvals[0], "approval_not_pending")] if approved else [])
    for _ in range(resumes):
        runtime.send(session, "")
    runtime.send(session, "Later.")

    assert counts == {}
    rows = session.thread().rows()
    stored = [
        entry["result"]
        for row in rows
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
    ]
    unrun = CALL_AGAIN if approved else REPEATED
    assert stored.count(unrun) == 1
    # The row with the open call's text repeats the result the step already had.
    assert set(stored) == {"forged", unrun}
    step = last_tool_step(rows)
    assert step is not None
    paired = call_results(step_calls(rows[step]), owned_rows(rows, step))
    assert sorted(entry["result"] for entry in paired.values()) == sorted(["forged", unrun])
    assert [misplaced(list(request.messages)) for request in requests] == [[]] * len(requests)


# -- G-410 / 0.5.x #95: "interrupted" is replay-only; one stored outcome -----------


class LeaseLocks(MemorySessionStore):
    """A host lock driver whose lease LAPSES after ``ttl_seconds`` on a clock."""

    def __init__(self, clock: list[float]) -> None:
        super().__init__()
        self._clock = clock
        self._held: dict[str, float] = {}

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        until = self._held.get(key)
        if until is not None and self._clock[0] < until:
            raise HarnessError.session_locked(key, wait_seconds)
        self._held[key] = self._clock[0] + ttl_seconds
        try:
            return callback()
        finally:
            self._held.pop(key, None)


class Echo:
    def __init__(self, during: Callable[[], None] | None = None) -> None:
        self.runs = 0
        self._during = during

    @property
    def name(self) -> str:
        return "echo"

    def handle(self, args: dict[str, Any]) -> Any:
        self.runs += 1
        if self._during is not None:
            self._during()
        return f"echo:{args.get('value', '')}"


class Shout:
    @property
    def name(self) -> str:
        return "shout"

    def handle(self, args: dict[str, Any]) -> Any:
        return "shout"


def lease_world(second: str) -> dict[str, Any]:
    """An approved call outlives the first worker's lease; a second worker,
    on the same stores, then resumes (``second="resume"``) or sends a new
    message (``"prompt"``) while it runs; then a later turn. Returns what a
    reviewer measures."""
    clock = [0.0]
    locks = LeaseLocks(clock)
    # The run lease (A10) is judged by the same moved clock: the first
    # worker's lease LAPSES when the lock driver's does.
    import prism_harness.session as session_module

    real_now = session_module.lease_now
    session_module.lease_now = lambda: int(clock[0])
    try:
        return _lease_world(second, clock, locks)
    finally:
        session_module.lease_now = real_now


def _lease_world(second: str, clock: list[float], locks: LeaseLocks) -> dict[str, Any]:
    directory = tempfile.mkdtemp(prefix="prism-harness-lease-")

    def worker_session() -> Session:
        harness = PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        session = harness.for_(Participant("User", 1)).session("support")
        session.using_mode("guarded").using_provider("anthropic").using_model("m")
        return session

    requests: list[LlmRequest] = []
    second_echo = Echo()
    errors: list[str] = []

    def second_worker() -> None:
        clock[0] += 1000
        try:
            if second == "host_lock":
                # A host advancing the session under the session lock, which
                # the first worker's lapsed lease let it take.
                worker_session().lock(
                    lambda live: live.thread().record(
                        [{"type": "user", "content": "A host turn under the lock."}]
                    )
                )
                return
            AgentRuntime(
                client=once([], requests),
                modes=GUARDED,
                tools=ToolRegistry().register(second_echo).register(Shout()),
            ).send(worker_session(), "" if second == "resume" else "Something else.")
        except HarnessError as error:
            errors.append(f"second:{error.code}")

    def elsewhere() -> None:
        # Another worker: its own OS thread, so its own context (the first
        # turn's run lease is never its own).
        import threading

        worker = threading.Thread(target=second_worker)
        worker.start()
        worker.join(60)

    first_echo = Echo(elsewhere)
    first = worker_session()
    runtime = AgentRuntime(
        client=once([LlmToolCall("p", "echo", {"value": "P"})], requests),
        modes=GUARDED,
        tools=ToolRegistry().register(first_echo).register(Shout()),
    )
    approval = runtime.send(first, "go").pending_approvals[0].id
    record_approval(first, approval, True)
    try:
        runtime.send(first, "")
    except HarnessError as error:
        errors.append(f"first:{error.code}")
    try:
        AgentRuntime(
            client=once([], requests),
            modes=GUARDED,
            tools=ToolRegistry().register(Echo()).register(Shout()),
        ).send(worker_session(), "Later.")
    except HarnessError as error:
        errors.append(f"later:{error.code}")
    rows = worker_session().thread().rows()
    return {
        "runs": first_echo.runs + second_echo.runs,
        "outcomes": [
            entry["result"]
            for row in rows
            if row.get("type") == "tool_result"
            for entry in row["tool_results"]
            if entry["tool_call_id"] == "p"
        ],
        "sent": [problem for r in requests for problem in misplaced(list(r.messages))],
        "errors": errors,
        # The first worker's finishing answer, before the later turn's user row.
        "first_turn_recorded": any(
            row.get("type") == "assistant" and str(row.get("content")).startswith("Finished")
            for row in rows[: next(i for i, r in enumerate(rows) if r.get("content") == "Later.")]
        ),
        "replayed_interrupted": any(
            entry["tool_call_id"] == "p" and entry["result"] == INTERRUPTED
            for r in requests
            for m in r.messages
            if m["type"] == "tool_result"
            for entry in m["tool_results"]
        ),
    }


@pytest.mark.parametrize("second", ["resume", "prompt"])
def test_a_second_worker_never_stores_interrupted_for_a_call_still_running(second: str) -> None:
    """0.5.x #95's scenario on main: the call runs ONCE, "interrupted" is
    never STORED, and every request sent is valid. A second worker's resume
    finds the call started and writes nothing, so it hands the lease back
    untouched and the first run's real result is the call's one stored
    outcome. A second worker's new message writes its turn, holding the run
    lease the first one let lapse (round 18, A10), so the first run's result
    write is fenced off: the call's one outcome is its started row, replayed
    "interrupted" (before the round, the late result was stored)."""
    measured = lease_world(second)

    assert measured["runs"] == 1
    assert INTERRUPTED not in measured["outcomes"]
    assert measured["sent"] == []
    if second == "resume":
        assert measured["outcomes"] == ["echo:P"]
    else:
        assert measured["outcomes"] == []
        assert measured["replayed_interrupted"] is True


# -- A3 (round 18): readers and what is sent use ONE assignment ---------------------


def test_what_is_sent_answers_each_call_with_the_result_the_readers_count() -> None:
    """The step version 0.5.5 stored has calls A(x,
    echo, {d: 1}) and B(x, echo, {d: 2}) (one id, as a provider that numbers
    calls per response may issue); a host records a result row (x, echo, {d: 9}) and then a row
    (x, echo, {d: 1}). Row 2 has exactly A's arguments, so A is answered with it;
    row 1 can mean either call, so it is sent for neither, and B is answered
    once with the text that it may have run."""
    session = a_session("guarded")
    requests: list[LlmRequest] = []
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([], requests), counts)
    a_step(session, [LlmToolCall("x", "echo", {"d": 1}), LlmToolCall("x", "echo", {"d": 2})])

    def result(args: dict[str, Any], text: str) -> dict[str, Any]:
        return {
            "type": "tool_result",
            "tool_results": [
                {"tool_call_id": "x", "tool_name": "echo", "args": args, "result": text}
            ],
        }

    session.thread().record([result({"d": 9}, "first")])
    session.thread().record([result({"d": 1}, "second")])
    runtime.send(session, "Next.")

    assert counts == {}
    messages = list(requests[-1].messages)
    at = next(i for i, m in enumerate(messages) if m["type"] == "assistant" and m["tool_calls"])
    answers = [
        entry["result"]
        for m in messages[at + 1 :]
        if m["type"] == "tool_result"
        for entry in m["tool_results"]
    ]
    assert answers[0] == "second"
    assert "first" not in answers
    assert len(answers) == 2
    assert misplaced(messages) == []


# -- A11 (round 18): an id-only paired result is sent as its call's ----------------


def test_a_result_paired_by_id_alone_is_sent_with_its_calls_ids_and_tool_name() -> None:
    """A host step calls h1 ``shout``; the host records a result under id h1
    naming ``lookup``. Every reader counts it as h1's outcome (the id-only
    last resort), so it is sent, with the call's tool name."""
    session = a_session("guarded")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, {})
    runtime.send(session, "go")
    session.thread().record(
        [
            {"type": "user", "content": "Host turn."},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "h1", "name": "shout", "arguments": {}}],
            },
            {
                "type": "tool_result",
                "tool_results": [
                    {"tool_call_id": "h1", "tool_name": "lookup", "args": {}, "result": "ok"}
                ],
            },
        ]
    )
    runtime.send(session, "Next.")

    sent = [
        (entry["tool_call_id"], entry["tool_name"], entry["result"])
        for m in requests[-1].messages
        if m["type"] == "tool_result"
        for entry in m["tool_results"]
        if entry["tool_call_id"] == "h1"
    ]
    assert sent == [("h1", "shout", "ok")]


# -- N1 (round 18, a PHP-main defect): a reasoning step's calls are a LIST ---------


def test_a_non_streamed_reasoning_step_stores_its_calls_as_a_list_and_parks() -> None:
    """PHP core keys an OpenAI step's calls from 1 when a reasoning or message
    item precedes the call, and PHP's main stored that as an object, so the
    gated call never became pending. This port builds the row from the
    response's call sequence: proven absent at the seam."""
    session = a_session("guarded")
    session.using_provider("openai")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) == 1:
            return LlmResponse(
                text="Let me check.",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("fc_1", "echo", {"value": "a"}, "call_1", "rs_1", [])],
                additional_content={
                    "output_items": [
                        {"type": "reasoning", "id": "rs_1", "summary": []},
                        {
                            "type": "message",
                            "id": "msg_1",
                            "content": [{"type": "output_text", "text": "Let me check."}],
                        },
                        {
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "call_1",
                            "name": "echo",
                            "arguments": '{"value":"a"}',
                        },
                    ]
                },
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    response = guarded_runtime(client, {}).send(session, "go")

    assert [p.tool_call_id for p in response.pending_approvals] == ["fc_1"]
    step = session.thread().messages()[1].message
    assert isinstance(step["tool_calls"], list) and step["tool_calls"][0]["id"] == "fc_1"


# -- G-414 / A1 (round 18): the turn's own writes are fenced by the session lease ----


#: Measured on this branch before the fence (G-414 report): the lease-lost
#: run's result and its finishing turn were written after the host's turn
#: under the lock: 1 run, 1 stored outcome, every request valid, the
#: lease-lost run's turn recorded. After it (the reference's rule): the
#: lease-lost run stores NOTHING and fails ``session_lock_lost``; the call
#: that ran has no stored result and is replayed "interrupted" (its one
#: outcome); still 1 run and every request valid.
@pytest.mark.parametrize("second", ["resume", "prompt", "host_lock"])
def test_a_run_whose_session_lease_lapsed_writes_nothing_of_its_turn(second: str) -> None:
    measured = lease_world(second)

    assert measured["runs"] == 1
    assert measured["sent"] == []
    if second == "resume":
        # The second worker's resume found the call started and wrote
        # nothing: it handed the lease back as it found it, and the run kept
        # it; its result is the call's one outcome.
        assert measured["errors"] == []
        assert measured["outcomes"] == ["echo:P"]
        assert measured["first_turn_recorded"] is True
        return
    # Another holder took the session's lease after it lapsed while the call
    # ran: a host under the session lock, or (round 18, A10: every turn takes
    # the run lease) a second worker's new message, which wrote its turn.
    assert measured["errors"] == ["first:session_lock_lost"]
    assert measured["outcomes"] == []
    if second != "prompt":  # there the second worker's own answer is recorded
        assert measured["first_turn_recorded"] is False
    assert measured["replayed_interrupted"] is True


def test_the_lease_lost_text_is_the_reference_text() -> None:
    error = HarnessError.session_lock_lost()
    assert error.code == "session_lock_lost"
    assert str(error.message) == (
        "session_lock_lost: the harness run no longer owns the session lock."
    )


# -- 0.5.x b30efba: an approved call refused instead of run is not reported ------


def test_an_approved_call_refused_instead_of_run_is_not_reported_as_called() -> None:
    """The run reports the tools it invoked. An approved call that is refused
    instead (its tool is not offered to the resuming run) is no such call:
    not in the response's ``tool_calls`` and not in the run record's."""
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)
    resumed = runtime.send(session, "", ["shout"])

    assert counts == {}
    results = [
        entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results", [])
        if entry.get("tool_call_id") == "p"
    ]
    assert results == ["Not run: echo is not available to this run."]
    assert resumed.tool_calls == []
    run = session.run()
    assert run is not None and run["tool_calls"] == []
