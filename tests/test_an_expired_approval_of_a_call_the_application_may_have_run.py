"""An expired approval says that the call did not run only where that is certain.

In a step the application recorded, it may have run a call of a tool that takes
no approval in the current mode. A yes stored without a mark, for a step without
the harness's mark, may have started its call. Such a call does not run here, and
the model reads that it may have run, without being asked to call again.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    ToolRegistry,
    record_approval,
    tool_result_row,
)
from prism_harness.thread import _HARNESS_RECORDING

EXPIRED = (
    "Not run: the approval for {tool} has expired. Call the tool again if it is still "
    "needed, and the person will be asked to approve it again."
)
QUESTION = {"approval_id": "apr_0", "tool_call_id": "srvtoolu_a", "arguments_format": 1}
CALL = {"name": "echo"}
EMPTY = {"id": "", "name": "", "arguments": {}}


@pytest.mark.parametrize(
    ("tool", "by_application", "certain"),
    [
        ("shout", True, False),
        ("shout", False, True),
        ("echo", True, False),
        ("echo", False, True),
    ],
    ids=[
        "no-approval-now-recorded-by-the-application",
        "no-approval-now-recorded-by-the-harness",
        "needs-approval-recorded-by-the-application",
        "needs-approval-recorded-by-the-harness",
    ],
)
def test_the_model_reads_what_is_certain(tool: str, by_application: bool, certain: bool) -> None:
    step: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "srvtoolu_a", "name": tool, "arguments": {"value": 1}}],
        "tool_approval_requests": [QUESTION],
        "harness_tool_names": ["echo", "shout"],
    }
    _the_model_reads(step, tool, not by_application, certain, None)


@pytest.mark.parametrize("marked", [True, False], ids=["marked-step", "step-without-a-mark"])
@pytest.mark.parametrize(
    ("calls", "question"),
    [
        ([{**CALL, "id": "toolu_a", "arguments": {"value": 1}}, EMPTY], {"arguments_format": 1}),
        ([{**CALL, "id": "toolu_a", "arguments": {}}], {}),
    ],
    ids=["before-a-switch", "no-arguments-and-no-format"],
)
def test_after_a_yes_stored_before_the_update(
    calls: list[dict[str, Any]], question: dict[str, Any], marked: bool
) -> None:
    asked = {"approval_id": "apr_0", "tool_call_id": "toolu_a", **question}
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": calls,
        "tool_approval_requests": [asked],
        "harness_tool_names": ["echo", "shout"],
    }
    _the_model_reads(step, "echo", marked, marked, {})
    # The step's mark decides, also for a yes that the application wrote itself.
    _the_model_reads(step, "echo", marked, marked, {"recorded_as": "application"})


def _the_model_reads(
    step: dict[str, Any], tool: str, marked: bool, certain: bool, stored: dict[str, Any] | None
) -> None:
    """``stored`` is what the store holds beside a yes that was not given here."""
    session = a_session("guarded")
    ran: dict[str, int] = {}
    requests: list[LlmRequest] = []
    origin = _HARNESS_RECORDING if marked else None
    session.thread().record([{"type": "user", "content": "go"}, step], "run-1", origin)

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    if stored is None:
        record_approval(session, "apr_0", True)
    else:
        yes = tool_result_row([], [{"approval_id": "apr_0", "approved": True, "reason": None}])
        session.thread()._append(lambda _: [yes], "run-1", stored)
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    runtime.send(session, "")
    runtime.send(session, "next")

    for request in requests:
        [read] = [
            entry["result"]
            for message in request.messages
            for entry in message.get("tool_results") or []
            if entry["tool_name"]
        ]
        if certain:
            assert read == EXPIRED.format(tool=tool)
        else:
            assert read.startswith("Tool call ") and read.endswith(", it may have run")
    assert (len(requests), ran) == (2, {})
