"""An approval belongs to the step that FIRST asked for it.

A host may record the paused step again with its approval requests. A later row
that repeats an approval id asks for nothing, so a decision for that approval
never runs a call of the later row.

The same call once more, with its id, tool and arguments, is a copy and no row.
The paused step still waits, and its own yes runs its call once. A NEW call under
the old call's id is another step: it replaces the paused one, which then runs
nothing, and the new call has no question of its own. Entered at the public seam;
the model is scripted.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from test_runtime import CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread_rows import replay_view

NEW = {"id": "c1", "name": "echo", "arguments": {"value": "NEW"}}
COPIES: dict[str, Any] = {
    "mixed": lambda calls: ["x", NEW],
    "junk-then-new": lambda calls: [1, None, NEW],
    "new-only": lambda calls: [NEW],
    "exact": lambda calls: calls,
    "old-and-new": lambda calls: [*calls, NEW],
}


def a_runtime(
    ran: list[str],
    max_steps: int,
    model_fails: bool,
    requests: list[LlmRequest] | None = None,
) -> AgentRuntime:
    modes = ModeRegistry(
        {
            "default": "guarded",
            "modes": {
                "guarded": {
                    "system_prompt": "Careful.",
                    "tools": ["echo", "shout"],
                    "max_steps": max_steps,
                    "requires_approval": ["echo"],
                }
            },
        }
    )
    state = {"requests": 0}

    def client(request: LlmRequest) -> LlmResponse:
        state["requests"] += 1
        if requests is not None:
            requests.append(request)
        if state["requests"] == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "echo", {"value": "OLD"})],
            )
        if model_fails:
            raise RuntimeError("the provider is down")
        return LlmResponse(text="Done.", finish_reason="stop")

    class Echo(CountingTool):
        def handle(self, args: dict[str, Any]) -> Any:
            ran.append(str(args.get("value")))
            return f"ran:{args.get('value')}"

    counts: dict[str, int] = {}
    return AgentRuntime(
        client=client,
        modes=modes,
        tools=ToolRegistry().register(Echo("echo", counts)).register(CountingTool("shout", counts)),
    )


def resume(session: Session, runtime: AgentRuntime, times: int) -> None:
    for _ in range(times):
        try:
            runtime.send(session, "")
        except RuntimeError:
            pass  # the provider failing after the step was resolved


@pytest.mark.parametrize("shape", sorted(COPIES))
@pytest.mark.parametrize("when", ["before-approval", "after-approval", "after-result"])
@pytest.mark.parametrize("resend", [False, True], ids=["once", "decision-resent"])
@pytest.mark.parametrize(
    ("max_steps", "model_fails"),
    [(1, False), (6, False), (6, True)],
    ids=["steps-spent", "steps-left", "model-fails-after"],
)
def test_only_the_paused_step_runs_on_its_approval_and_only_while_no_new_call_replaced_it(
    shape: str, when: str, resend: bool, max_steps: int, model_fails: bool
) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    runtime = a_runtime(ran, max_steps, model_fails)

    approval = runtime.send(session, "go").pending_approvals[0].id
    if when in ("after-approval", "after-result"):
        record_approval(session, approval, True)
    if when == "after-result":
        resume(session, runtime, 1)  # the paused call runs, once
    parked = next(
        m.message
        for m in session.thread().messages()
        if m.message["type"] == "assistant" and m.message.get("tool_calls")
    )
    duplicate = copy.deepcopy(parked)
    duplicate["tool_calls"] = COPIES[shape](copy.deepcopy(parked["tool_calls"]))
    session.thread().record([duplicate])
    if when == "before-approval" or resend:
        record_approval(session, approval, True)
    resume(session, runtime, 3)

    # The approval is the paused step's. Behind an exact copy that step still waits, so
    # its own yes runs its call. In every other shape a new call replaced it, and only a
    # call that ran before has run. Each runs once.
    runs = when == "after-result" or shape == "exact"
    assert ran == (["OLD"] if runs else [])
    results = [
        e["result"]
        for m in session.thread().messages()
        if m.message["type"] == "tool_result"
        for e in m.message["tool_results"]
    ]
    assert [t for t in results if t.startswith("ran:")] == (["ran:OLD"] if runs else [])


@pytest.mark.parametrize("answer", [True, False, None], ids=["yes", "no", "no-answer"])
def test_a_call_only_the_copy_holds_may_have_run_once_the_conversation_went_on(
    answer: bool | None,
) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    runtime = a_runtime(ran, 6, False)
    approval = runtime.send(session, "go").pending_approvals[0].id
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    session.thread().record([{**copy.deepcopy(parked), "tool_calls": [NEW]}])
    if answer is not None:
        record_approval(session, approval, answer)
    resume(session, runtime, 3)

    assert ran == []
    assert {
        e["args"]["value"]: e["result"]
        for m in session.thread().messages()
        for e in m.message.get("tool_results") or []
    } == {
        # A person was asked about it, and it never started.
        "OLD": "Tool call was not run because a later step replaced it",
        # Nobody was asked about it, and the application may have run it.
        "NEW": "Tool call has no stored result, it may have run",
    }


_REPLACED = "Tool call was not run because a later step replaced it"
_MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


def outcomes(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (entry["args"].get("value", ""), entry["result"])
        for message in messages
        for entry in message.get("tool_results") or []
    ]


@pytest.mark.parametrize("order", ["yes-then-copy", "copy-then-yes"])
@pytest.mark.parametrize("keeps_request", [True, False], ids=["with-request", "without"])
@pytest.mark.parametrize(
    ("max_steps", "model_fails"), [(1, False), (6, True)], ids=["steps-spent", "model-fails"]
)
@pytest.mark.parametrize(
    "calls",
    [lambda own: own, lambda own: ["x", *own, None, 1]],
    ids=["the-copy-alone", "the-copy-beside-entries-that-are-no-call"],
)
def test_behind_a_copy_of_a_waiting_call_its_own_yes_runs_it_once_and_it_has_one_outcome(
    calls: Any, max_steps: int, model_fails: bool, keeps_request: bool, order: str
) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    runtime = a_runtime(ran, max_steps, model_fails)
    approval = runtime.send(session, "go").pending_approvals[0].id
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    duplicate = {**copy.deepcopy(parked), "tool_calls": calls(copy.deepcopy(parked["tool_calls"]))}
    if not keeps_request:
        duplicate["tool_approval_requests"] = []
    if order == "yes-then-copy":
        record_approval(session, approval, True)
    session.thread().record([duplicate])
    if order == "copy-then-yes":
        record_approval(session, approval, True)
    resume(session, runtime, 3)

    assert ran == ["OLD"]
    stored = [m.message for m in session.thread().messages()]
    assert outcomes(stored) == [("OLD", "ran:OLD")]
    assert outcomes(replay_view(session.thread()._entries())) == outcomes(stored)


def test_such_a_copy_that_a_message_followed_has_no_outcome_of_its_own() -> None:
    session = a_session("guarded")
    ran: list[str] = []
    runtime = a_runtime(ran, 6, False)
    runtime.send(session, "go")
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    session.thread().record([copy.deepcopy(parked), {"type": "user", "content": "Something else."}])
    resume(session, runtime, 2)

    assert ran == []
    stored = [m.message for m in session.thread().messages()]
    assert outcomes(stored) == [("OLD", _REPLACED)]


@pytest.mark.parametrize("keeps_request", [True, False], ids=["with-request", "without"])
@pytest.mark.parametrize("arguments", [{"value": "NEW"}, {"value": "OLD", "more": 1}])
def test_control_a_changed_call_beside_the_copied_one_may_have_run(
    arguments: dict[str, Any], keeps_request: bool
) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    runtime = a_runtime(ran, 1, False)
    runtime.send(session, "go")
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    changed = {**copy.deepcopy(parked["tool_calls"][0]), "arguments": arguments}
    duplicate = {**copy.deepcopy(parked), "tool_calls": [changed]}
    if not keeps_request:
        duplicate["tool_approval_requests"] = []
    session.thread().record([duplicate])
    resume(session, runtime, 3)

    assert ran == []
    stored = [m.message for m in session.thread().messages()]
    assert outcomes(stored) == [("OLD", _REPLACED), (arguments["value"], _MAY_HAVE_RUN)]
    assert outcomes(replay_view(session.thread().messages())) == outcomes(stored)


@pytest.mark.parametrize("keeps_request", [True, False], ids=["with-request", "without"])
@pytest.mark.parametrize("arguments", [{"value": "NEW"}, {}], ids=["arguments", "none"])
def test_a_result_recorded_after_the_outcome_of_a_changed_copy_is_the_one_read(
    arguments: dict[str, str], keeps_request: bool
) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    requests: list[LlmRequest] = []
    runtime = a_runtime(ran, 6, True, requests)
    runtime.send(session, "go")
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    duplicate = {**copy.deepcopy(parked), "tool_calls": [NEW]}
    if not keeps_request:
        duplicate["tool_approval_requests"] = []
    session.thread().record([duplicate])
    resume(session, runtime, 1)
    before = [("OLD", _REPLACED), ("NEW", _MAY_HAVE_RUN)]
    assert outcomes([m.message for m in session.thread().messages()]) == before

    result = {"tool_call_id": "c1", "tool_name": "echo", "args": arguments, "result": "paid NEW"}
    session.thread().record([{"type": "tool_result", "tool_results": [result]}])
    asked = len(requests)
    resume(session, runtime, 2)

    assert ran == []
    stored = [m.message for m in session.thread().messages()]
    assert outcomes(stored) == [*before, (arguments.get("value", ""), "paid NEW")]
    assert len(requests) == asked + 2
    for request in requests[asked:]:
        calls = [c for m in request.messages for c in m.get("tool_calls") or []]
        entries = [e for m in request.messages for e in m.get("tool_results") or []]
        assert [call["arguments"]["value"] for call in calls] == ["OLD", "NEW"]
        assert [(e["tool_call_id"], e["result"]) for e in entries] == [
            (calls[0]["id"], _REPLACED),
            (calls[1]["id"], "paid NEW"),
        ]


def test_control_a_copy_of_a_call_that_ran_is_not_sent() -> None:
    session = a_session("guarded")
    ran: list[str] = []
    runtime = a_runtime(ran, 6, False)
    record_approval(session, runtime.send(session, "go").pending_approvals[0].id, True)
    resume(session, runtime, 1)
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    session.thread().record([copy.deepcopy(parked)])
    resume(session, runtime, 1)

    assert ran == ["OLD"]
    stored = [m.message for m in session.thread().messages()]
    assert outcomes(stored) == [("OLD", "ran:OLD")]
    assert outcomes(replay_view(session.thread()._entries())) == [("OLD", "ran:OLD")]


@pytest.mark.parametrize("arguments", [{"value": "NEW"}, {}], ids=["arguments", "none"])
def test_a_result_recorded_later_for_a_call_only_the_copy_holds_is_the_one_read(
    arguments: dict[str, str],
) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    requests: list[LlmRequest] = []
    runtime = a_runtime(ran, 6, False, requests)
    runtime.send(session, "go")
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    session.thread().record([{**copy.deepcopy(parked), "tool_calls": [NEW]}])
    resume(session, runtime, 3)
    stored = [
        e["result"]
        for m in session.thread().messages()
        for e in m.message.get("tool_results") or []
        if e["args"] == {"value": "NEW"}
    ]
    assert stored == ["Tool call has no stored result, it may have run"]

    result = {"tool_call_id": "c1", "tool_name": "echo", "args": arguments, "result": "paid NEW"}
    session.thread().record([{"type": "tool_result", "tool_results": [result]}])
    asked = len(requests)
    runtime.send(session, "next")
    runtime.send(session, "more")

    assert ran == []
    assert len(requests) == asked + 2
    for request in requests[asked:]:
        calls = [c for m in request.messages for c in m.get("tool_calls") or []]
        entries = [e for m in request.messages for e in m.get("tool_results") or []]
        assert [call["arguments"]["value"] for call in calls] == ["OLD", "NEW"]
        assert [(e["tool_call_id"], e["result"]) for e in entries] == [
            (calls[0]["id"], "Tool call was not run because a later step replaced it"),
            (calls[1]["id"], "paid NEW"),
        ]


@pytest.mark.parametrize("sends", [0, 1], ids=["before-the-next-send", "after-a-send"])
def test_a_result_with_the_first_steps_arguments_is_read_for_that_steps_call(sends: int) -> None:
    session = a_session("guarded")
    ran: list[str] = []
    requests: list[LlmRequest] = []
    runtime = a_runtime(ran, 6, False, requests)
    runtime.send(session, "go")
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    session.thread().record([{**copy.deepcopy(parked), "tool_calls": [NEW]}])
    resume(session, runtime, sends)

    result = {"tool_call_id": "c1", "tool_name": "echo", "args": {"value": "OLD"}, "result": "paid"}
    session.thread().record([{"type": "tool_result", "tool_results": [result]}])
    asked = len(requests)
    runtime.send(session, "next")
    runtime.send(session, "more")

    assert ran == []
    assert len(requests) == asked + 2
    for request in requests[asked:]:
        read = []
        for at, message in enumerate(request.messages):
            for call in message.get("tool_calls") or []:
                results = request.messages[at + 1]["tool_results"]
                texts = [e["result"] for e in results if e["tool_call_id"] == call["id"]]
                read.append((call["arguments"]["value"], texts))
        assert read == [
            ("OLD", ["paid"]),
            ("NEW", ["Tool call has no stored result, it may have run"]),
        ]


def with_one_id(message: dict[str, Any], value: str = "NEW") -> dict[str, Any]:
    call = {"id": "c1", "name": "echo"}
    calls = [{**call, "arguments": {"value": f"{value}{n}"}} for n in (0, 1)]
    return {**copy.deepcopy(message), "tool_calls": calls}


@pytest.mark.parametrize("args", ["other", "NEW1"], ids=["fits-no-call", "fits-the-second-call"])
def test_a_result_recorded_later_for_calls_of_a_copy_that_share_an_id(args: str) -> None:
    session = a_session("guarded")
    requests: list[LlmRequest] = []
    ran: list[str] = []
    runtime = a_runtime(ran, 6, False, requests)
    runtime.send(session, "go")
    [parked] = [m.message for m in session.thread().messages() if m.message.get("tool_calls")]
    session.thread().record([with_one_id(parked)])
    runtime.send(session, "")
    result = {"tool_call_id": "c1", "tool_name": "echo", "args": {"value": args}, "result": "paid"}
    session.thread().record([{"type": "tool_result", "tool_results": [result]}])
    asked = len(requests)
    runtime.send(session, "next")
    runtime.send(session, "more")

    unknown = "Tool call has no stored result, it may have run"
    texts = {"NEW0": unknown, "NEW1": "paid" if args == "NEW1" else unknown}
    assert ran == []
    assert len(requests) == asked + 2
    for request in requests[asked:]:
        steps = [at for at, m in enumerate(request.messages) if m.get("tool_calls")]
        rows = {at for at, m in enumerate(request.messages) if m.get("tool_results")}
        assert rows == {at + 1 for at in steps}
        entries = request.messages[steps[-1] + 1]["tool_results"]
        assert {e["args"]["value"]: e["result"] for e in entries} == texts
        assert len(entries) == 2


@pytest.mark.parametrize(("value", "paid"), [(True, None), (1.0, 1), (1, 1), (2, 2)])
def test_a_result_is_read_for_the_first_step_only_with_exactly_its_arguments(
    value: Any, paid: int | None
) -> None:
    session = a_session("guarded")
    call = {"id": "c1", "name": "shout"}
    steps = [
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [{**call, "arguments": {"value": n}}],
        }
        for n in (1, 2)
    ]
    entry = {"tool_call_id": "c1", "tool_name": "shout", "args": {"value": value}, "result": "paid"}
    result = {"type": "tool_result", "tool_results": [entry]}
    words = {"type": "user", "content": "In between."}
    session.thread().record([{"type": "user", "content": "go"}, *steps, words, result])
    view = replay_view(session.thread().messages())

    read = {}
    for at, message in enumerate(view):
        for item in message.get("tool_calls") or []:
            texts = [e["result"] for e in view[at + 1]["tool_results"]]
            read[item["arguments"]["value"]] = texts
    unknown = "Tool call has no stored result, it may have run"
    assert read == {n: ["paid" if n == paid else unknown] for n in (1, 2)}


def test_a_long_conversation_with_results_for_many_first_steps_is_sent() -> None:
    session = a_session("guarded")
    count = 1200
    steps = [
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{n}", "name": "shout", "arguments": {"value": value}}],
        }
        for value in ("OLD", "NEW")
        for n in range(count)
    ]
    entries = [
        {"tool_call_id": f"c{n}", "tool_name": "shout", "args": {"value": "OLD"}, "result": "paid"}
        for n in range(count)
    ]
    session.thread().record([{"type": "user", "content": "go"}, *steps])
    session.thread().record([{"type": "tool_result", "tool_results": [e]} for e in entries])
    view = replay_view(session.thread().messages())

    read: dict[str, list[list[str]]] = {"OLD": [], "NEW": []}
    for at, message in enumerate(view):
        for call in message.get("tool_calls") or []:
            texts = [e["result"] for e in view[at + 1]["tool_results"]]
            read[call["arguments"]["value"]].append(texts)
    assert read["OLD"] == [["paid"]] * count
    assert read["NEW"] == [["Tool call has no stored result, it may have run"]] * count
