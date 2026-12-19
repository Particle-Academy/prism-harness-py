"""The stored step records the call its turn did not offer.

Held apart from :mod:`test_unoffered_tool_call` (the behaviour): the stored
shape follows what the reference stores for the same run. The stored step's
own record (``harness_unsupplied``) names the unoffered call, its approval
null, and never the offered call beside it.
"""

from __future__ import annotations

import pytest
from test_unoffered_tool_call import CASES, _stored_step, _world

from prism_harness import LlmToolCall


@pytest.mark.parametrize("case", list(CASES))
def test_the_stored_step_records_the_call_its_offer_did_not_hold(case: str) -> None:
    """The stored step's own record (``harness_unsupplied``) names the
    unoffered call, its approval null, and never the offered call beside it."""
    mode_tools, turn_tools, target = CASES[case]
    session, runtime, _, _ = _world(
        "openai",
        mode_tools,
        [LlmToolCall("o1", "echo", {"value": "x"}), LlmToolCall("u1", target, {})],
    )

    runtime.send(session, "go", turn_tools)

    unsupplied = _stored_step(session, "u1").get("harness_unsupplied")
    assert unsupplied == [{"tool_call_id": "u1", "approval_id": None}]


@pytest.mark.parametrize(
    "case", ["unknown", "out-of-scope", "gated-not-listed", "wildcard-unknown"]
)
def test_a_step_that_parks_records_its_unoffered_call_without_an_approval(case: str) -> None:
    """On a step that parks an offered call for a person, the unoffered call
    beside it is recorded the same way: its approval null, and the parked
    call, whose tool the turn offered, is not in the record."""
    mode_tools, _, target = CASES[case]
    session, runtime, _, counts = _world(
        "openai",
        mode_tools,
        [LlmToolCall("g1", "gated", {}), LlmToolCall("u1", target, {})],
    )

    runtime.send(session, "go")

    step = _stored_step(session, "u1")
    asked = [request.get("tool_call_id") for request in step.get("tool_approval_requests") or []]
    assert asked == ["g1"]
    assert step.get("harness_unsupplied") == [{"tool_call_id": "u1", "approval_id": None}]
    assert counts.get(target, 0) == 0


def test_a_host_step_that_parks_nobody_never_keeps_a_record_it_was_given() -> None:
    """Only the runtime's own write of its step stores the record on a step
    that parks nobody: a host's step carrying one is stored without it."""
    session, _, _, _ = _world("openai", ["echo", "gated"], [])

    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "h1", "name": "ghost", "arguments": {}}],
                "harness_unsupplied": [{"tool_call_id": "h1", "approval_id": None}],
            },
        ]
    )

    assert "harness_unsupplied" not in _stored_step(session, "h1")
