"""Two different calls of one reply under one id: each reads its own result, and
the one that needs a person never runs.
"""

from __future__ import annotations

import pytest
from test_runtime import GUARDED, CountingTool, a_session, once

from prism_harness import AgentRuntime, LlmRequest, LlmToolCall, ToolRegistry, record_approval

REPEATED = "Tool call was not run because another call in this step has the same id"


@pytest.mark.parametrize(
    ("other", "ran", "read"),
    [
        ("shout", {"shout": 2}, "shout:b"),
        ("echo", {"shout": 1}, REPEATED),
    ],
    ids=["neither-asks", "one-asks"],
)
def test_each_reads_its_own_result(other: str, ran: dict[str, int], read: str) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    calls = [LlmToolCall("x", "shout", {"value": "a"}), LlmToolCall("x", other, {"value": "b"})]
    tools = ToolRegistry()
    for name in ("echo", "shout"):
        tools.register(CountingTool(name, counts))
    runtime = AgentRuntime(client=once(calls, requests), modes=GUARDED, tools=tools)
    for pending in runtime.send(session, "go").pending_approvals:
        record_approval(session, pending.id, True)
    runtime.send(session, "")
    runtime.send(session, "next")

    results = [entry for row in requests[-1].messages for entry in row.get("tool_results") or []]
    asked = [call for row in requests[-1].messages for call in row.get("tool_calls") or []]
    assert counts == ran
    assert {entry["args"]["value"]: entry["result"] for entry in results} == {
        "a": "shout:a",
        "b": read,
    }
    # Each result stands under the id of its own call, and no other call has that id.
    ids = {call["arguments"]["value"]: call["id"] for call in asked}
    assert len(set(ids.values())) == 2
    assert {entry["args"]["value"]: entry["tool_call_id"] for entry in results} == ids
