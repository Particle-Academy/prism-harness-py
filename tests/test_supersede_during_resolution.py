"""A superseding write while a step is being resolved.

A resume resolves the paused step under the session lock and runs its
approved calls there. A row that supersedes the step (a host's user row, or a
new message) written while an approved call runs must not give that call a
second outcome, and the call runs once. Every case is deterministic: the
superseding write is made by the tool itself, during its own execution.
Entered at the public seam; the model is scripted.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import pytest
from test_runtime import a_session, once, refuses_approval, refuses_decision

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING, Thread

REPLACED = "Tool call was not run because a later step replaced it"
MAY_HAVE_RUN = "Tool call has no stored result, it may have run"

MODES = ModeRegistry(
    {
        "default": "guarded",
        "modes": {
            "guarded": {
                "system_prompt": "Careful.",
                "tools": ["echo"],
                "max_steps": 8,
                "requires_approval": ["echo"],
            }
        },
    }
)


class WritingTool:
    """Echo, which makes a superseding write while it runs."""

    def __init__(self, during: Callable[[], object]) -> None:
        self.runs = 0
        self._during = during

    @property
    def name(self) -> str:
        return "echo"

    def handle(self, args: dict[str, Any]) -> Any:
        self.runs += 1
        if self.runs == 1:
            self._during()
        return f"echo:{args.get('value', '')}"


def outcomes(session: Session, value: str = "P") -> list[str]:
    return [
        entry["result"]
        for message in session.thread().messages()
        if message.message["type"] == "tool_result"
        for entry in message.message["tool_results"]
        if entry["args"].get("value") == value
    ]


def a_runtime(tool: WritingTool, *more: str) -> AgentRuntime:
    calls = [LlmToolCall(value.lower(), "echo", {"value": value}) for value in ("P", *more)]
    return AgentRuntime(
        client=once(calls),
        modes=MODES,
        tools=ToolRegistry().register(tool),
        # The superseding send made from inside the tool must not wait.
        config={"lock_wait": 0},
    )


ROWS: dict[str, dict[str, Any]] = {
    "user": {"type": "user", "content": "Stop, do not do the second one."},
    "assistant": {"type": "assistant", "content": "Working on it."},
}


@pytest.mark.parametrize("kind", ["user", "assistant", "no", "nothing"])
def test_what_is_recorded_while_the_first_of_two_approved_calls_runs(kind: str) -> None:
    session = a_session("guarded")
    approvals: list[str] = []

    def during() -> None:
        if kind == "no":
            record_approval(session, approvals[1], False, "not this one")
        elif kind != "nothing":
            session.thread().record([ROWS[kind]])

    tool = WritingTool(during)
    runtime = a_runtime(tool, "Q")
    approvals += [each.id for each in runtime.send(session, "go").pending_approvals]
    for approval in approvals:
        record_approval(session, approval, True)
    for _ in range(3):
        runtime.send(session, "")

    second = {"no": "not this one", "nothing": "echo:Q"}.get(kind, REPLACED)
    assert tool.runs == (2 if kind == "nothing" else 1)
    assert (outcomes(session), outcomes(session, "Q")) == (["echo:P"], [second])


@pytest.mark.parametrize("kind", ["user", "assistant"])
def test_a_host_row_recorded_just_before_the_approved_call_starts_stops_it(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = a_session("guarded")
    tool = WritingTool(lambda: None)
    runtime = a_runtime(tool)
    record_approval(session, runtime.send(session, "go").pending_approvals[0].id, True)
    start = Thread._record_start

    def late(self: Thread, *rest: Any) -> bool:
        session.thread().record([ROWS[kind]])
        return start(self, *rest)

    monkeypatch.setattr(Thread, "_record_start", late)
    for _ in range(3):
        runtime.send(session, "")

    assert tool.runs == 0
    assert outcomes(session) == [REPLACED]


@pytest.mark.parametrize("kind", ["user", "assistant"])
def test_a_host_row_recorded_while_the_approved_call_runs_leaves_it_one_outcome(
    kind: str,
) -> None:
    session = a_session("guarded")
    row = (
        {"type": "user", "content": "Hurry."}
        if kind == "user"
        else {"type": "assistant", "content": "Working on it."}
    )
    tool = WritingTool(lambda: session.thread().record([row]))
    runtime = a_runtime(tool)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)
    for _ in range(3):
        runtime.send(session, "")

    assert tool.runs == 1
    assert set(outcomes(session)) == {"echo:P"}
    assert REPLACED not in outcomes(session)


def test_a_new_message_sent_while_the_approved_call_runs_is_refused_and_runs_once() -> None:
    session = a_session("guarded")
    refused: list[str] = []
    runtime_box: list[AgentRuntime] = []

    def new_message() -> None:
        try:
            runtime_box[0].send(session, "Another thing")
        except HarnessError as error:
            refused.append(error.code)

    tool = WritingTool(new_message)
    runtime = a_runtime(tool)
    runtime_box.append(runtime)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)
    for _ in range(3):
        runtime.send(session, "")

    assert refused == ["session_locked"]
    assert tool.runs == 1
    assert set(outcomes(session)) == {"echo:P"}
    assert REPLACED not in outcomes(session)


@pytest.mark.parametrize("second_write", ["hook", "fails"])
def test_a_decision_around_a_new_messages_writes_runs_nothing(
    second_write: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A new message resolves the paused step FIRST, under the session lock
    # (an undecided call is refused), and only then records the user row.
    # A decision recorded between those two writes, or after the user row's
    # write failed, finds the call answered, and an approval is refused.
    session = a_session("guarded")
    tool = WritingTool(lambda: None)
    runtime = a_runtime(tool)
    approval = runtime.send(session, "go").pending_approvals[0].id

    native = Thread.record
    reached: list[str] = []

    def record(
        self: Thread, messages: Any, run_id: str | None = None, origin: object = None
    ) -> Any:
        if any(m.get("type") == "user" and m.get("content") == "Another" for m in messages):
            reached.append(second_write)
            if second_write == "fails":
                raise RuntimeError("the store refused the write")
            refuses_approval(session, approval)
        return native(self, messages, run_id, origin)

    monkeypatch.setattr(Thread, "record", record)
    with pytest.raises(RuntimeError) if second_write == "fails" else nullcontext():
        runtime.send(session, "Another")
    monkeypatch.setattr(Thread, "record", native)
    assert reached == [second_write]
    if second_write == "fails":
        refuses_approval(session, approval)
    for _ in range(3):
        runtime.send(session, "")

    assert tool.runs == 0
    assert outcomes(session) == ["No approval response provided"]


#: A later step with tool calls, as an application records it.
LATER_STEP: dict[str, Any] = {
    "type": "assistant",
    "content": "",
    "tool_calls": [{"id": "later", "name": "shout", "arguments": {"value": "L"}}],
    "tool_approval_requests": [],
}


@pytest.mark.parametrize("by", ["harness", "application"])
@pytest.mark.parametrize("second", ["yes", "no-before-it", "no-after-it", "no-later-step"])
def test_a_later_step_recorded_while_the_first_of_two_approved_calls_runs(
    second: str, by: str
) -> None:
    session = a_session("guarded")
    seen: list[LlmRequest] = []
    calls = [LlmToolCall(value.lower(), "echo", {"value": value}) for value in ("P", "Q")]
    approvals = ["apr_p", "apr_q"]

    def client(request: LlmRequest) -> LlmResponse:
        seen.append(request)
        if by == "harness" and len(seen) == 1:
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)
        return LlmResponse(text="Done.", finish_reason="stop")

    def during() -> None:
        if second == "no-before-it":
            record_approval(session, approvals[1], False, "not this one")
        if second != "no-later-step":
            session.thread().record([LATER_STEP])
        if second == "no-after-it":
            record_approval(session, approvals[1], False, "not this one")

    tool = WritingTool(during)
    runtime = AgentRuntime(client=client, modes=MODES, tools=ToolRegistry().register(tool))
    if by == "harness":
        approvals = [each.id for each in runtime.send(session, "go").pending_approvals]
    else:
        step: dict[str, Any] = {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in calls],
            "tool_approval_requests": [
                {"approval_id": approval, "tool_call_id": call.id, "arguments_format": 1}
                for approval, call in zip(approvals, calls, strict=True)
            ],
            "harness_tool_names": ["echo"],
        }
        session.thread().record([{"type": "user", "content": "go"}, step])
    for approval in approvals:
        record_approval(session, approval, True)
    before = len(seen)
    for _ in range(3):
        runtime.send(session, "")

    text = {
        "yes": REPLACED if by == "harness" else MAY_HAVE_RUN,
        "no-later-step": "echo:Q",
    }.get(second, "not this one")
    assert tool.runs == (2 if second == "no-later-step" else 1)
    assert (outcomes(session), outcomes(session, "Q")) == (["echo:P"], [text])
    read = [
        [
            entry["result"]
            for message in request.messages
            for entry in message.get("tool_results") or []
            if entry["tool_call_id"] == "q"
        ]
        for request in seen[before:]
    ]
    assert read == [[text]] * 3


@pytest.mark.parametrize("named", [{}, {"tool_name": "shout"}], ids=["no-tool", "another-tool"])
def test_a_result_that_does_not_name_the_tool_leaves_each_step_its_own_results(
    named: dict[str, Any],
) -> None:
    session = a_session("guarded")
    seen: list[LlmRequest] = []
    calls = [LlmToolCall(value.lower(), "echo", {"value": value}) for value in ("P", "Q")]
    # Its call has the id and the tool of the call that runs while it is recorded.
    later: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "q", "name": "echo", "arguments": {"value": "R"}}],
        "tool_approval_requests": [
            {"approval_id": "apr_r", "tool_call_id": "q", "arguments_format": 1}
        ],
        "harness_tool_names": ["echo"],
    }
    tool = WritingTool(lambda: session.thread().record([later]))
    runtime = AgentRuntime(
        client=once(calls, seen), modes=MODES, tools=ToolRegistry().register(tool)
    )
    [_, approval] = [each.id for each in runtime.send(session, "go").pending_approvals]
    result = {"tool_call_id": "p", **named, "args": {"value": "P"}, "result": "stored:P"}
    session.thread().record([{"type": "tool_result", "tool_results": [result]}])

    record_approval(session, approval, True)
    runtime.send(session, "")
    assert tool.runs == 1
    # The run stored the results of the first step behind the later one, so the later step
    # counts as its own too: the answer it ended with did not replace that step.
    record_approval(session, "apr_r", True)
    for _ in range(2):
        runtime.send(session, "")

    assert tool.runs == 2
    stored = [outcomes(session, value) for value in ("P", "Q", "R")]
    assert stored == [["stored:P"], ["echo:Q"], ["echo:R"]]
    starts = [
        entry.message["harness_started"]["approval_id"]
        for entry in session.thread().messages()
        if "harness_started" in entry.message
    ]
    assert starts == [approval, "apr_r"]
    read = [
        [
            [entry["result"] for entry in after["tool_results"]]
            for message, after in zip(request.messages, request.messages[1:], strict=False)
            if message.get("tool_calls")
        ]
        for request in seen[1:]
    ]
    first = ["stored:P", "echo:Q"]
    assert read == [[first, [MAY_HAVE_RUN]], [first, ["echo:R"]], [first, ["echo:R"]]]


NOBODY_ANSWERED = "No approval response provided"


def up_to(steps: int) -> ModeRegistry:
    """The same mode with another step limit."""
    mode: dict[str, Any] = {
        "system_prompt": "Careful.",
        "tools": ["echo"],
        "max_steps": steps,
        "requires_approval": ["echo"],
    }
    return ModeRegistry({"default": "guarded", "modes": {"guarded": mode}})


def asks_about_r(approval: str) -> dict[str, Any]:
    """A later step as an application records it. Its one call waits for a person."""
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "r", "name": "echo", "arguments": {"value": "R"}}],
        "tool_approval_requests": [
            {"approval_id": approval, "tool_call_id": "r", "arguments_format": 1}
        ],
        "harness_tool_names": ["echo"],
    }


def a_decision(approval: str, approved: bool, reason: str | None = None) -> dict[str, Any]:
    given = {"approval_id": approval, "approved": approved, "reason": reason}
    return {"type": "tool_result", "tool_results": [], "tool_approval_responses": [given]}


def started(session: Session) -> list[str]:
    """The approvals of the calls that started, in order."""
    return [
        entry.message["harness_started"]["approval_id"]
        for entry in session.thread().messages()
        if "harness_started" in entry.message
    ]


def last_read(seen: list[LlmRequest]) -> dict[str, str]:
    """What the last request says of each call, by its id."""
    return {
        entry["tool_call_id"]: entry["result"]
        for message in seen[-1].messages
        for entry in message.get("tool_results") or []
    }


def after_an_early_approval(
    steps: int,
) -> tuple[Session, AgentRuntime, WritingTool, list[LlmRequest], str]:
    """P ran on its own approval. The approval of R was stored before that, and the step
    with R and its question while P ran."""
    session = a_session("guarded")
    seen: list[LlmRequest] = []
    tool = WritingTool(lambda: session.thread().record([asks_about_r("apr_r")]))
    calls = [LlmToolCall("p", "echo", {"value": "P"})]
    runtime = AgentRuntime(
        client=once(calls, seen), modes=up_to(steps), tools=ToolRegistry().register(tool)
    )
    [approval] = [each.id for each in runtime.send(session, "go").pending_approvals]
    session.thread().record([a_decision("apr_r", True)])
    record_approval(session, approval, True)
    runtime.send(session, "")
    assert tool.runs == 1
    return session, runtime, tool, seen, approval


#: The run that resumes ends at its step limit, or with an answer.
ENDS = pytest.mark.parametrize("steps", [1, 8], ids=["step-limit", "answer"])


@ENDS
def test_an_approval_stored_before_its_question_does_not_start_the_call(steps: int) -> None:
    session, runtime, tool, seen, approval = after_an_early_approval(steps)
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        assert (tool.runs, last_read(seen)) == (1, {"p": "echo:P", "r": NOBODY_ANSWERED})

    assert started(session) == [approval]
    assert outcomes(session, "R") == [NOBODY_ANSWERED]


@ENDS
def test_an_approval_given_after_the_question_starts_the_call(steps: int) -> None:
    session, runtime, tool, seen, approval = after_an_early_approval(steps)
    before = session.thread().count()
    record_approval(session, "apr_r", True)
    assert session.thread().count() == before + 1
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        assert (tool.runs, last_read(seen)) == (2, {"p": "echo:P", "r": "echo:R"})

    assert started(session) == [approval, "apr_r"]


def test_a_denial_stored_before_its_question_still_stops_the_call() -> None:
    session = a_session("guarded")
    seen: list[LlmRequest] = []
    later: list[dict[str, Any]] = []
    tool = WritingTool(lambda: session.thread().record(later))
    calls = [LlmToolCall(value.lower(), "echo", {"value": value}) for value in ("P", "Q")]
    runtime = AgentRuntime(
        client=once(calls, seen), modes=up_to(1), tools=ToolRegistry().register(tool)
    )
    [first, second] = [each.id for each in runtime.send(session, "go").pending_approvals]
    # With a space behind it, the id counts for the question about P: P stops, Q does not.
    early = f"{first} "
    later.append(asks_about_r(early))
    session.thread().record([a_decision(early, False, "Not now.")])
    for approval in (first, second):
        record_approval(session, approval, True)
    runtime.send(session, "")
    refuses_approval(session, early)
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        read = {"p": "Not now.", "q": "echo:Q", "r": "Not now."}
        assert (tool.runs, last_read(seen)) == (1, read)

    assert started(session) == [second]


#: A stored message, the run it was stored in, and whether the harness stored it.
StoredEntry = tuple[dict[str, Any], str | None, bool]


def a_start(call_id: str, step: int) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_responses": [],
        "harness_started": {
            "tool_call_id": call_id,
            "tool_name": "echo",
            "approval_id": f"apr_{call_id}",
        },
        "harness_answers_step": {"position": step},
    }


def rows_with_a_repeated_approval(named: str = "echo", marked: bool = True) -> list[StoredEntry]:
    """Rows as a thread can hold them. The application stored a result for P, Q ran, and the
    row for their step holds every decision stored by then, also the one about R. With a
    result in it that does not name the tool, its mark does not hold."""

    def result(call_id: str, tool: str, text: str) -> dict[str, Any]:
        return {
            "tool_call_id": call_id,
            "tool_name": tool,
            "args": {"value": call_id.upper()},
            "result": text,
            "tool_call_result_id": None,
            "artifacts": [],
        }

    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "name": "echo",
                "arguments": {"value": call_id.upper()},
                "result_id": None,
                "reasoning_id": None,
                "reasoning_summary": None,
            }
            for call_id in ("p", "q")
        ],
        "additional_content": {},
        "tool_approval_requests": [
            {"approval_id": f"apr_{call_id}", "tool_call_id": call_id, "arguments_format": 1}
            for call_id in ("p", "q")
        ],
        "harness_tool_names": ["echo"],
    }
    by_application = {
        "type": "tool_result",
        "tool_results": [result("p", named, "stored:P")],
        "tool_approval_responses": [],
    }
    for_the_first_step: dict[str, Any] = {
        "type": "tool_result",
        "tool_results": [result("p", named, "stored:P"), result("q", "echo", "echo:Q")],
        "tool_approval_responses": [
            {"approval_id": "apr_r", "approved": True, "reason": None},
            {"approval_id": "apr_q", "approved": True, "reason": None},
        ],
        "harness_answers_step": {"position": 2},
    }
    if not marked:
        del for_the_first_step["harness_answers_step"]
    return [
        ({"type": "user", "content": "go"}, "run-1", True),
        (step, "run-1", True),
        (by_application, None, False),
        (a_decision("apr_r", True), None, False),
        (a_decision("apr_q", True), "run-1", False),
        (a_start("q", 2), "run-2", True),
        (asks_about_r("apr_r"), None, False),
        (for_the_first_step, "run-2", True),
    ]


def a_session_that_holds(rows: list[StoredEntry]) -> Session:
    session = a_session("guarded")
    thread = session.thread()
    entries = [
        {
            "position": at,
            "message": message,
            "run_id": run_id,
            "recorded_at": "",
            **({"harness": True} if harness else {}),
        }
        for at, (message, run_id, harness) in enumerate(rows, 1)
    ]
    thread._store.put(thread._key, {"messages": entries})
    return session


def fails_after(writes: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round in which a step is resolved ends with a write. Rounds that would go on
    without end fail the test here, and it does not hang."""
    native = Thread._append
    made: list[object] = []

    def counted(self: Thread, *rest: Any) -> Any:
        made.append(self)
        if len(made) > writes:
            pytest.fail(f"more than {writes} writes: the same step is resolved again and again")
        return native(self, *rest)

    monkeypatch.setattr(Thread, "_append", counted)


@pytest.mark.parametrize("answered", [False, True], ids=["nobody-answers", "then-approved"])
@pytest.mark.parametrize(
    ("named", "marked"),
    [("echo", True), ("", True), ("", False)],
    ids=["mark-holds", "mark-lost", "no-mark"],
)
def test_an_approval_repeated_in_the_row_of_another_step_does_not_start_the_call(
    named: str, marked: bool, answered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = rows_with_a_repeated_approval(named, marked)
    session = a_session_that_holds(rows)
    fails_after(40, monkeypatch)
    seen: list[LlmRequest] = []
    tool = WritingTool(lambda: None)
    runtime = AgentRuntime(client=once([], seen), modes=MODES, tools=ToolRegistry().register(tool))

    # The approval of the step the row was written for still stands: it is not stored again.
    record_approval(session, "apr_q", True)
    assert session.thread().count() == len(rows)
    if answered:
        record_approval(session, "apr_r", True)
        assert session.thread().count() == len(rows) + 1
    read = {
        "p": "stored:P",
        "q": "echo:Q" if named else MAY_HAVE_RUN,
        "r": "echo:R" if answered else NOBODY_ANSWERED,
    }
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        assert (tool.runs, last_read(seen)) == (int(answered), read)

    assert outcomes(session, "R") == [read["r"]]
    assert started(session) == (["apr_q", "apr_r"] if answered else ["apr_q"])


@pytest.mark.parametrize("began", [True, False], ids=["started", "not-started"])
def test_a_denial_is_refused_once_the_call_has_started(began: bool) -> None:
    rows = rows_with_a_repeated_approval()
    if began:
        rows.append((a_start("r", 7), "run-3", True))
    session = a_session_that_holds(rows)
    seen: list[LlmRequest] = []
    tool = WritingTool(lambda: None)
    runtime = AgentRuntime(client=once([], seen), modes=MODES, tools=ToolRegistry().register(tool))

    if began:
        refuses_decision(session, "apr_r", False)
    else:
        record_approval(session, "apr_r", False, "Not now.")
        assert session.thread().count() == len(rows) + 1
    read = {"p": "stored:P", "q": "echo:Q", "r": MAY_HAVE_RUN if began else "Not now."}
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        assert (tool.runs, last_read(seen)) == (0, read)

    assert started(session) == (["apr_q", "apr_r"] if began else ["apr_q"])


@pytest.mark.parametrize("beside", [False, True], ids=["no-result", "beside-a-result"])
def test_an_approval_in_a_harness_row_without_a_mark_counts_only_without_a_result(
    beside: bool,
) -> None:
    """The TypeScript harness stores a person's decision as a row of its own, without a
    mark and without a result. One with a result is taken for a step's repeated row."""
    session = a_session("guarded")
    seen: list[LlmRequest] = []
    calls = [LlmToolCall(value.lower(), "echo", {"value": value}) for value in ("P", "Q")]
    tool = WritingTool(lambda: None)
    runtime = AgentRuntime(
        client=once(calls, seen), modes=MODES, tools=ToolRegistry().register(tool)
    )
    [approval, _] = [each.id for each in runtime.send(session, "go").pending_approvals]
    row = a_decision(approval, True)
    if beside:
        row["tool_results"] = [
            {
                "tool_call_id": "q",
                "tool_name": "echo",
                "args": {"value": "Q"},
                "result": "stored:Q",
                "tool_call_result_id": None,
                "artifacts": [],
            }
        ]
    session.thread().record([row], None, _HARNESS_RECORDING)
    read = {
        "p": NOBODY_ANSWERED if beside else "echo:P",
        "q": "stored:Q" if beside else NOBODY_ANSWERED,
    }
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        assert (tool.runs, last_read(seen)) == (int(not beside), read)

    assert started(session) == ([] if beside else [approval])


def test_the_call_that_ran_keeps_its_approval_and_its_result_and_does_not_start_again() -> None:
    session, runtime, tool, seen, approval = after_an_early_approval(1)
    [row] = [
        entry.message
        for entry in session.thread().messages()
        if "harness_answers_step" in entry.message and entry.message["tool_results"]
    ]
    own = {"approval_id": approval, "approved": True, "reason": None}
    assert [entry["result"] for entry in row["tool_results"]] == ["echo:P"]
    assert row["tool_approval_responses"] == [own]

    before = session.thread().count()
    record_approval(session, approval, True)
    assert session.thread().count() == before
    for prompt in ("next", "more"):
        runtime.send(session, prompt)
        assert (tool.runs, last_read(seen)["p"]) == (1, "echo:P")

    assert started(session) == [approval]


#: A question in a row of its own. Its approval id is the id of the call it is about.
OWN_ROW: dict[str, Any] = {"type": "tool_approval_request", "approvals": [{"id": "r"}]}

#: That question, and the approval of R in a run or as the application records one.
ASKED: StoredEntry = (OWN_ROW, None, False)
APPROVED: StoredEntry = (a_decision("r", True), "run-1", False)
APPROVED_BY_THE_APPLICATION: StoredEntry = (a_decision("r", True), None, False)


def a_step_without_its_question(*after: StoredEntry, by_harness: bool = True) -> Session:
    """The step with R as the harness stores it, or as the application does. No question,
    start or result of R is in it."""
    step = asks_about_r("r")
    del step["tool_approval_requests"], step["harness_tool_names"]
    go: dict[str, Any] = {"type": "user", "content": "go"}
    stored: StoredEntry = (step, "run-1" if by_harness else None, by_harness)
    return a_session_that_holds([(go, "run-1", True), stored, *after])


def after_two_turns(session: Session) -> tuple[int, dict[str, str]]:
    """How often the tool ran, and what the model then reads of each call."""
    seen: list[LlmRequest] = []
    tool = WritingTool(lambda: None)
    runtime = AgentRuntime(client=once([], seen), modes=MODES, tools=ToolRegistry().register(tool))
    for prompt in ("", "next"):
        runtime.send(session, prompt)
    return tool.runs, last_read(seen)


def test_an_approval_stored_before_the_row_with_its_question_does_not_start_the_call() -> None:
    session = a_step_without_its_question(APPROVED, ASKED)
    assert after_two_turns(session) == (0, {"r": MAY_HAVE_RUN})
    assert started(session) == []


def test_an_approval_given_after_the_row_with_its_question_starts_the_call() -> None:
    session = a_step_without_its_question(ASKED, by_harness=False)
    record_approval(session, "r", True)
    assert after_two_turns(session) == (1, {"r": "echo:R"})
    assert started(session) == ["r"]


@pytest.mark.parametrize(
    "answer", [[], [APPROVED_BY_THE_APPLICATION]], ids=["nobody-answers", "approved"]
)
def test_a_question_in_a_row_of_its_own_starts_nothing_in_a_step_the_harness_stored(
    answer: list[StoredEntry],
) -> None:
    session = a_step_without_its_question(ASKED, *answer)
    refuses_approval(session, "r")
    assert after_two_turns(session) == (0, {"r": MAY_HAVE_RUN})
    assert started(session) == []


def test_a_denial_given_after_the_row_with_its_question_is_what_the_model_reads() -> None:
    session = a_step_without_its_question(ASKED)
    record_approval(session, "r", False, "Not now.")
    assert after_two_turns(session) == (0, {"r": "Not now."})
    assert started(session) == []


def test_another_approval_after_the_row_with_its_question_is_refused() -> None:
    session = a_step_without_its_question(APPROVED, ASKED)
    refuses_approval(session, "r")
    assert after_two_turns(session) == (0, {"r": MAY_HAVE_RUN})
    assert started(session) == []
