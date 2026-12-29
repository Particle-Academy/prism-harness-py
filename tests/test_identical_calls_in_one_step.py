"""Two identical gated calls in one stored step each end with exactly one outcome.

Identical means the same call id, tool and arguments: a provider that gives
every call to one function the same id, asked for one tool twice with the same
arguments. Version 0.5.5 stored such a step. It repeats an id, so neither runs; each gets its own denial,
once, and later resumes write nothing more. Under ids of their own each has a question of
its own: a no to one is no answer to the other. Entered at the public seam; the model is
scripted.
"""

from __future__ import annotations

import pytest
from test_runtime import CountingTool, a_session, once
from written_by_0_5_5 import a_step

from prism_harness import (
    AgentRuntime,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolRegistry,
    record_approval,
)

REPEATED = "Tool call was not run because another call in this step has the same id"


def a_runtime(
    counts: dict[str, int], max_steps: int, calls: list[LlmToolCall] | None = None
) -> AgentRuntime:
    modes = ModeRegistry(
        {
            "default": "guarded",
            "modes": {
                "guarded": {
                    "system_prompt": "Careful.",
                    "tools": ["echo"],
                    "max_steps": max_steps,
                    "requires_approval": ["echo"],
                }
            },
        }
    )
    return AgentRuntime(
        client=once(calls or []),
        modes=modes,
        tools=ToolRegistry().register(CountingTool("echo", counts)),
    )


def results(session: Session) -> list[list[str]]:
    """Each tool result row's results, row by row."""
    return [
        [entry["result"] for entry in m.message["tool_results"]]
        for m in session.thread().messages()
        if m.message["type"] == "tool_result" and m.message["tool_results"]
    ]


@pytest.mark.parametrize("max_steps", [1, 4], ids=["steps-spent", "steps-left"])
def test_two_identical_gated_calls_each_get_one_denial_once(max_steps: int) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = a_runtime(counts, max_steps)

    for approval in a_step(session, [LlmToolCall("dup", "echo", {"value": "a"})] * 2):
        record_approval(session, approval, True)
    for _ in range(4):
        runtime.send(session, "")

    assert counts == {}
    assert results(session) == [[REPEATED, REPEATED]]


def a_no_then_a_yes(session: Session, approvals: list[str], in_one_list: bool) -> None:
    """A no to the first question, then a yes to the second: each given by a person, or
    both stored by the application in one list."""
    first, second = approvals
    if not in_one_list:
        record_approval(session, first, False, "Not this one.")
        record_approval(session, second, True)
        return
    given = [
        {"approval_id": first, "approved": False, "reason": "Not this one."},
        {"approval_id": second, "approved": True, "reason": None},
    ]
    session.thread().record(
        [{"type": "tool_result", "tool_results": [], "tool_approval_responses": given}]
    )


@pytest.mark.parametrize("in_one_list", [False, True], ids=["separately", "in-one-list"])
def test_a_yes_after_a_no_to_an_equal_call_under_the_same_id_runs_neither(
    in_one_list: bool,
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = a_runtime(counts, 4)

    approvals = a_step(session, [LlmToolCall("dup", "echo", {"value": "a"})] * 2)
    a_no_then_a_yes(session, approvals, in_one_list)
    for _ in range(4):
        runtime.send(session, "")

    assert counts == {}
    assert results(session) == [[REPEATED, REPEATED]]


@pytest.mark.parametrize("in_one_list", [False, True], ids=["separately", "in-one-list"])
def test_a_yes_after_a_no_to_an_equal_call_under_another_id_runs_its_own_call_once(
    in_one_list: bool,
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    calls = [LlmToolCall(own, "echo", {"value": "a"}) for own in ("one", "two")]
    runtime = a_runtime(counts, 4, calls)

    approvals = [each.id for each in runtime.send(session, "go").pending_approvals]
    a_no_then_a_yes(session, approvals, in_one_list)
    for _ in range(4):
        runtime.send(session, "")

    assert counts == {"echo": 1}
    assert results(session) == [["Not this one.", "echo:a"]]
