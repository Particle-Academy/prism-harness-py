"""Two different calls of a step that version 0.5.5 stored under one id: each reads its
own result, and the one that needs a person never runs.
"""

from __future__ import annotations

import pytest
from test_runtime import GUARDED, CountingTool, a_session, once
from written_by_0_5_5 import a_step

from prism_harness import AgentRuntime, LlmRequest, LlmToolCall, ToolRegistry, record_approval

REPEATED = "Tool call was not run because another call in this step has the same id"


@pytest.mark.parametrize(
    ("other", "read"),
    [
        ("shout", "shout:b"),
        ("echo", REPEATED),
    ],
    ids=["neither-asks", "one-asks"],
)
def test_each_reads_its_own_result(other: str, read: str) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    calls = [LlmToolCall("x", "shout", {"value": "a"}), LlmToolCall("x", other, {"value": "b"})]
    tools = ToolRegistry()
    for name in ("echo", "shout"):
        tools.register(CountingTool(name, counts))
    runtime = AgentRuntime(client=once([], requests), modes=GUARDED, tools=tools)
    for approval in a_step(session, calls):
        record_approval(session, approval, True)
    runtime.send(session, "")
    runtime.send(session, "next")

    results = [entry for row in requests[-1].messages for entry in row.get("tool_results") or []]
    asked = [call for row in requests[-1].messages for call in row.get("tool_calls") or []]
    assert counts == {}
    assert {entry["args"]["value"]: entry["result"] for entry in results} == {
        "a": "shout:a",
        "b": read,
    }
    # Each result stands under the id of its own call, and no other call has that id.
    ids = {call["arguments"]["value"]: call["id"] for call in asked}
    assert len(set(ids.values())) == 2
    assert {entry["args"]["value"]: entry["tool_call_id"] for entry in results} == ids
