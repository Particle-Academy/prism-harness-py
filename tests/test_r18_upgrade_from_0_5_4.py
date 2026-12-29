"""A thread the published 0.5.4 wrote, resumed after the upgrade (G-387 round
18, A21; the Lane C upgrade probe).

0.5.4 wrote NO started row for an UNGATED call. The bytes below are what it
stored, byte for byte, at the moment its ungated ``lookup`` (c2) was running in
the step that also parked the gated ``echo`` (c1): the user row and the step,
nothing else. The worker then died. ``lookup`` DID run (it was running), so
the resume must never tell the model it did not: its one outcome is
that it may have run, the gated call runs once when approved, and
``lookup`` never runs again.

Entered at the real seam: the stored thread a 0.5.4 worker left, a person's
``record_approval``, then ``AgentRuntime.send`` with an empty prompt.
"""

from __future__ import annotations

import json
import tempfile
from typing import Any

from test_review_r16_items import misplaced

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.resume_rows import pending_approval_ids, placed_view
from prism_harness.stores.file import FileSessionStore

INTERRUPTED = "Tool call has no stored result, it may have run"

#: The thread document v0.5.4 stored (lanec-py/upgrade, scenario B), verbatim.
THREAD_V054 = json.loads(
    '{"messages": [{"position": 1, "message": {"type": "user", "content": "Go"}, '
    '"run_id": "096483ac-ae38-4266-a6d0-d18448d6cb01", "recorded_at": '
    '"2026-12-16T19:53:27.418684+00:00", "harness": true}, {"position": 2, "message": '
    '{"type": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "echo", '
    '"arguments": {"n": 1}, "result_id": null, "reasoning_id": null, "reasoning_summary": '
    'null}, {"id": "c2", "name": "lookup", "arguments": {"n": 2}, "result_id": null, '
    '"reasoning_id": null, "reasoning_summary": null}], "additional_content": {}, '
    '"tool_approval_requests": [{"approval_id": "apr_03f3a588d55d4caf8ca6c1a799bc6c06", '
    '"tool_call_id": "c1", "arguments_format": 1}], "harness_tool_names": ["echo", '
    '"lookup"]}, "run_id": "096483ac-ae38-4266-a6d0-d18448d6cb01", "recorded_at": '
    '"2026-12-16T19:53:27.429664+00:00", "harness": true}]}'
)

MODES = {
    "default": "lead",
    "modes": {
        "lead": {
            "system_prompt": "Lead.",
            "tools": ["echo", "lookup"],
            "requires_approval": ["echo"],
            "max_steps": 8,
        }
    },
}


class Tool:
    def __init__(self, name: str, ran: list[tuple[str, dict[str, Any]]]) -> None:
        self.name = name
        self._ran = ran

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append((self.name, dict(args)))
        return f"{self.name}:{args.get('n')}"


def _session(directory: str) -> Session:
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = harness.for_(Participant("User", "ada")).session("support")
    session.using_mode("lead")
    return session


def test_an_ungated_call_0_5_4_was_running_reads_interrupted_never_not_run() -> None:
    directory = tempfile.mkdtemp(prefix="prism-harness-v054-")
    session = _session(directory)
    FileSessionStore(directory).put(session.thread()._key, THREAD_V054)

    ran: list[tuple[str, dict[str, Any]]] = []
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="After resume.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=ModeRegistry(MODES),
        tools=ToolRegistry().register(Tool("echo", ran)).register(Tool("lookup", ran)),
        config={"provider": "openai", "model": "m"},
    )
    [approval] = pending_approval_ids(session.thread().rows())
    record_approval(session, approval, True)
    runtime.send(session, "")

    assert ran == [("echo", {"n": 1})]
    outcomes = {
        entry["tool_call_id"]: entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
    }
    # What may have run has no stored outcome: the model reads it in each request.
    assert outcomes == {"c1": "echo:1"}
    assert requests
    for request in requests:
        assert {
            entry["tool_call_id"]: entry["result"]
            for message in request.messages
            for entry in message.get("tool_results") or []
        } == {"c1": "echo:1", "c2": INTERRUPTED}
        assert misplaced(list(request.messages)) == []
    assert misplaced(placed_view(session.thread().rows())) == []
