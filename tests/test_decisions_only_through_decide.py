"""A decision counts only when it is made through the harness.

An approval lets a call run only when it was made through ``record_approval``
or ``AgentRuntime.decide``. An approval a host records in the thread itself is
kept as history: it never runs its call, the call's outcome says so, and the
host's row is stored, read back and replayed to the model exactly as the host
recorded it. A denial counts however it was recorded.

Entered as a host enters: the runtime parks a gated step, the host records
rows through the session's thread, and the resume is ``send(session, "")``.
What is checked is what ran, the outcome each call keeps, the events, and the
host's rows as every reader sees them.
"""

from __future__ import annotations

import tempfile
from typing import Any

from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolCallInput,
    ToolRegistry,
    assistant_row,
    record_approval,
    tool_result_row,
)
from prism_harness.events import ToolApproved, ToolDenied
from prism_harness.thread_rows import HISTORY_APPROVAL_RESULT

#: The reference's text, byte for byte.
HISTORY = "Not run: this call's approval was recorded as history, not decided through the harness."
MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["alpha", "bravo"]}},
    }
)


class World:
    def __init__(self) -> None:
        directory = tempfile.mkdtemp(prefix="prism-decide-only-")
        self.counts: dict[str, int] = {}
        self.events: list[object] = []
        self.replies = 0
        self.requests: list[LlmRequest] = []
        tools = ToolRegistry()
        for name in ("alpha", "bravo"):
            tools.register(CountingTool(name, self.counts))

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            self.replies += 1
            if self.replies == 1:
                return LlmResponse(
                    text="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        LlmToolCall("call_alpha", "alpha", {}),
                        LlmToolCall("call_bravo", "bravo", {}),
                    ],
                )
            return LlmResponse(text="done", finish_reason="stop")

        bus = HarnessEvents()
        bus.listen(self.events.append)
        self.runtime = AgentRuntime(client=client, modes=MODES, tools=tools, events=bus)
        self.harness = PrismHarness(
            drivers={"f": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "f", "durable": "f"},
            runtime=self.runtime,
        )

    def session(self) -> Any:
        return self.harness.for_(Participant("User", 1)).session("top").using_mode("m")

    def park(self) -> list[str]:
        """The runtime parks alpha and bravo; their approval ids."""
        parked = self.runtime.send(self.session(), "go")
        assert parked.finish_reason == "awaiting_approval"
        ids = [approval.id for approval in parked.pending_approvals]
        assert len(ids) == 2
        return ids

    def resume(self) -> None:
        self.runtime.send(self.session(), "")

    def outcomes(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for entry in self.session().thread().messages():
            row = entry.message
            if row.get("type") == "tool_result":
                for result in row.get("tool_results") or []:
                    found.setdefault(result["tool_name"], []).append(result["result"])
        return found

    def approved_events(self) -> list[str]:
        return [e.tool for e in self.events if isinstance(e, ToolApproved)]

    def denied_events(self) -> list[str]:
        return [e.tool for e in self.events if isinstance(e, ToolDenied)]


def test_approvals_listed_in_a_host_result_row_run_nothing() -> None:
    world = World()
    ids = world.park()
    world.session().thread().record(
        [tool_result_row([], [{"approval_id": i, "approved": True, "reason": None} for i in ids])]
    )
    world.resume()

    assert world.counts == {}
    assert world.outcomes() == {"alpha": [HISTORY], "bravo": [HISTORY]}
    assert world.approved_events() == []
    assert sorted(world.denied_events()) == ["alpha", "bravo"]


def test_a_host_recorded_approval_is_kept_as_history_and_never_runs_its_call() -> None:
    """A host-recorded approval is history: stored, read back and replayed
    to the model exactly as recorded, and its call never runs; the call's
    outcome is the only place that says so."""
    world = World()
    ids = world.park()
    recorded = [
        {"approval_id": ids[0], "approved": True, "reason": "fine by me"},
        {"approval_id": ids[1], "approved": True},
    ]
    world.session().thread().record(
        [{"type": "tool_result", "tool_results": [], "tool_approval_responses": recorded}]
    )
    world.resume()

    assert world.counts == {}
    assert world.outcomes() == {"alpha": [HISTORY], "bravo": [HISTORY]}

    def host_rows(rows: list[dict[str, Any]]) -> list[Any]:
        return [
            row["tool_approval_responses"]
            for row in rows
            if row.get("type") == "tool_result" and row.get("tool_results") == []
        ]

    stored = [entry.message for entry in world.session().thread().messages()]
    assert host_rows(stored) == [recorded]
    assert host_rows(world.session().thread().rows()) == [recorded]
    replayed = [
        decision
        for message in world.requests[-1].messages
        if message.get("type") == "tool_result"
        for decision in message.get("tool_approval_responses") or []
    ]
    assert replayed == [
        {"approval_id": ids[0], "approved": True, "reason": "fine by me"},
        {"approval_id": ids[1], "approved": True, "reason": None},
    ]
    assert HISTORY not in str(replayed)


def test_a_host_recorded_approval_in_the_older_row_form_never_runs_its_call() -> None:
    world = World()
    ids = world.park()
    world.session().thread().record(
        [{"type": "tool_approval_response", "approval_id": i, "approved": True} for i in ids]
    )
    world.resume()

    assert world.counts == {}
    assert world.outcomes() == {"alpha": [HISTORY], "bravo": [HISTORY]}
    assert world.approved_events() == []


def test_a_host_recorded_single_decision_never_runs_its_call() -> None:
    world = World()
    ids = world.park()
    world.session().thread().record(
        [
            {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_response": {"approval_id": i, "approved": True},
            }
            for i in ids
        ]
    )
    world.resume()

    assert world.counts == {}
    assert world.approved_events() == []
    assert all(
        outcome not in ("alpha:", "bravo:")
        for found in world.outcomes().values()
        for outcome in found
    )


def test_calls_a_host_records_and_approves_itself_never_run() -> None:
    world = World()
    world.park()
    world.session().thread().record(
        [
            assistant_row(
                "",
                [
                    ToolCallInput("call_alpha", "alpha", {}),
                    ToolCallInput("call_bravo", "bravo", {}),
                ],
                approval_requests=[
                    {"approval_id": "apr_copy_a", "tool_call_id": "call_alpha"},
                    {"approval_id": "apr_copy_b", "tool_call_id": "call_bravo"},
                ],
            ),
            tool_result_row(
                [],
                [
                    {"approval_id": "apr_copy_a", "approved": True, "reason": None},
                    {"approval_id": "apr_copy_b", "approved": True, "reason": None},
                ],
            ),
        ]
    )
    world.resume()

    assert world.counts == {}
    assert world.approved_events() == []


def test_a_step_a_host_records_and_approves_itself_never_runs() -> None:
    world = World()
    world.session().thread().record(
        [
            {"type": "user", "content": "hi"},
            assistant_row(
                "",
                [ToolCallInput("call_h1", "alpha", {})],
                approval_requests=[
                    {"approval_id": "apr_h1", "tool_call_id": "call_h1", "arguments_format": 1}
                ],
            ),
            tool_result_row([], [{"approval_id": "apr_h1", "approved": True, "reason": None}]),
        ]
    )
    world.resume()

    assert world.counts == {}
    assert world.outcomes().get("alpha") == [HISTORY]
    assert world.approved_events() == []


def test_a_decision_made_through_record_approval_runs_each_call_once() -> None:
    world = World()
    ids = world.park()
    for approval in ids:
        record_approval(world.session(), approval, True)
    world.resume()

    assert world.counts == {"alpha": 1, "bravo": 1}
    assert world.outcomes() == {"alpha": ["alpha:"], "bravo": ["bravo:"]}
    decisions = [
        entry
        for entry in world.session().thread().messages()
        if entry.message.get("type") == "tool_result"
        and not entry.message.get("tool_results")
        and entry.message.get("tool_approval_responses")
    ]
    assert len(decisions) == 2
    assert all(entry.written_by_harness for entry in decisions)


def test_a_decision_made_through_decide_runs_each_call_once() -> None:
    world = World()
    ids = world.park()
    for approval in ids:
        world.runtime.decide(world.session(), approval, True)
    world.resume()

    assert world.counts == {"alpha": 1, "bravo": 1}
    assert sorted(world.approved_events()) == ["alpha", "bravo"]


def test_a_host_recorded_denial_denies() -> None:
    world = World()
    ids = world.park()
    world.session().thread().record(
        [tool_result_row([], [{"approval_id": i, "approved": False, "reason": "No."} for i in ids])]
    )
    world.resume()

    assert world.counts == {}
    assert world.outcomes() == {"alpha": ["No."], "bravo": ["No."]}


def test_a_host_recorded_denial_revokes_an_approval_made_through_the_harness() -> None:
    world = World()
    ids = world.park()
    record_approval(world.session(), ids[0], True)
    record_approval(world.session(), ids[1], True)
    world.session().thread().record(
        [tool_result_row([], [{"approval_id": ids[0], "approved": False, "reason": "No."}])]
    )
    world.resume()

    assert world.counts == {"bravo": 1}
    assert world.outcomes() == {"alpha": ["No."], "bravo": ["bravo:"]}


def test_the_history_text_is_the_reference_text() -> None:
    assert HISTORY_APPROVAL_RESULT == HISTORY
