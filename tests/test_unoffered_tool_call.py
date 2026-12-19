"""A model's call to a tool its turn did not offer is answered, never run.

The turn's offer is the tools the request sent to the model. A call to any
other tool (one no source supplies, one that exists but is outside the
mode, one the mode gates but the turn's own tool list left out, one no
source supplies under a wildcard mode) is:

- answered with the tool result "Not run: tool not available.", a fixed
  text that names no tool;
- never parked for a person and never run;
- not the end of the run: the model gets its next step;
- never told it "may have run", in this turn or when a later turn replays
  the step, through any provider's map.

An offered call in the same step still runs.

Entered at the real seam: ``AgentRuntime.send`` with a scripted model; each
request is also read through the provider maps (``bodies``).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_g418_duplicate_item_ids import PROVIDERS, bodies
from test_runtime import CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    ToolRegistry,
)
from prism_harness.thread_rows import INTERRUPTED_RESULT

UNOFFERED = "Not run: tool not available."

#: Every tool name in play, none of which the fixed text may carry.
NAMES = ("echo", "gated", "outside", "secret", "ghost")

#: case -> (mode tools, the turn's own tool list, the tool the model calls)
CASES: dict[str, tuple[list[str], list[str] | None, str]] = {
    # No source supplies it.
    "unknown": (["echo", "gated"], None, "ghost"),
    # Registered, but the mode does not list it.
    "out-of-scope": (["echo", "gated"], None, "outside"),
    # Registered and gated by the mode, but the mode does not list it.
    "gated-not-listed": (["echo", "gated"], None, "secret"),
    # Listed and gated by the mode, left out of this turn's own tool list.
    "gated-not-in-turn": (["echo", "gated"], ["echo"], "gated"),
    # The mode lists every tool, and no source supplies this one.
    "wildcard-unknown": (["*"], None, "ghost"),
}


def _world(
    provider: str, mode_tools: list[str], calls: list[LlmToolCall]
) -> tuple[Any, AgentRuntime, list[LlmRequest], dict[str, int]]:
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    replies = [
        LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls),
        LlmResponse(text="Done.", finish_reason="stop"),
        LlmResponse(text="Again.", finish_reason="stop"),
    ]

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        assert replies, "Unexpected extra model call"
        return replies.pop(0)

    runtime = AgentRuntime(
        client=client,
        modes=ModeRegistry(
            {
                "default": "m",
                "modes": {
                    "m": {
                        "system_prompt": "Careful.",
                        "tools": mode_tools,
                        "max_steps": 6,
                        "requires_approval": ["gated", "secret"],
                    }
                },
            }
        ),
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("gated", counts))
        .register(CountingTool("outside", counts))
        .register(CountingTool("secret", counts)),
    )
    session = a_session("m", runtime)
    session.using_provider(provider)
    return session, runtime, requests, counts


def _outcomes(session: Any) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for row in session.thread().rows():
        if row.get("type") == "tool_result":
            for entry in row.get("tool_results", []):
                found.setdefault(entry["tool_call_id"], []).append(entry["result"])
    return found


def _stored_step(session: Any, call_id: str) -> dict[str, Any]:
    step: dict[str, Any] = next(
        entry.message
        for entry in session.thread().messages()
        if any(call.get("id") == call_id for call in entry.message.get("tool_calls") or [])
    )
    return step


def _never_told_it_may_have_run(session: Any, requests: list[LlmRequest]) -> None:
    for request in requests:
        assert INTERRUPTED_RESULT not in json.dumps(request.messages)
        assert INTERRUPTED_RESULT not in json.dumps(bodies(request))
    assert INTERRUPTED_RESULT not in json.dumps(session.thread().rows())


def test_the_fixed_text_names_no_tool() -> None:
    for name in NAMES:
        assert name not in UNOFFERED


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("case", list(CASES))
def test_a_call_to_a_tool_the_turn_did_not_offer_is_answered_and_the_run_continues(
    case: str, provider: str
) -> None:
    mode_tools, turn_tools, target = CASES[case]
    session, runtime, requests, counts = _world(
        provider, mode_tools, [LlmToolCall("u1", target, {})]
    )

    response = runtime.send(session, "go", turn_tools)

    # Offered nothing it called: never run, never parked, the run went on.
    assert target not in [tool.name for tool in requests[0].tools]
    assert counts.get(target, 0) == 0
    assert response.finish_reason == "stop"
    assert response.pending_approvals == []
    assert len(requests) == 2
    step = _stored_step(session, "u1")
    assert not step.get("tool_approval_requests")
    # Answered once, with the fixed text, and the model was sent it.
    assert _outcomes(session) == {"u1": [UNOFFERED]}
    sent = [
        entry["result"]
        for message in requests[1].messages
        if message["type"] == "tool_result"
        for entry in message["tool_results"]
        if entry["tool_call_id"] == "u1"
    ]
    assert sent == [UNOFFERED]
    # A later turn replays the step: still never "may have run".
    runtime.send(session, "again", turn_tools)
    assert len(requests) == 3
    assert counts.get(target, 0) == 0
    assert _outcomes(session) == {"u1": [UNOFFERED]}
    _never_told_it_may_have_run(session, requests)


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("case", list(CASES))
def test_an_offered_call_beside_it_in_the_same_step_still_runs(case: str, provider: str) -> None:
    mode_tools, turn_tools, target = CASES[case]
    session, runtime, requests, counts = _world(
        provider,
        mode_tools,
        [LlmToolCall("o1", "echo", {"value": "x"}), LlmToolCall("u1", target, {})],
    )

    response = runtime.send(session, "go", turn_tools)

    assert counts == {"echo": 1}
    assert response.finish_reason == "stop"
    assert response.pending_approvals == []
    assert len(requests) == 2
    assert _outcomes(session) == {"o1": ["echo:x"], "u1": [UNOFFERED]}
    step = _stored_step(session, "u1")
    assert not step.get("tool_approval_requests")
    _never_told_it_may_have_run(session, requests)
