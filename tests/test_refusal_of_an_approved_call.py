"""An approved call reads as not run only when the policy refused it before it started.

An error a tool raises itself is that tool's own, whatever its code. Judged on
the tool's own run count and the text the model reads.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    HarnessTool,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Session,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)
from prism_harness.tools import AuthorizedTool

REFUSED = "Not run: this call to echo is not authorized."


class Raising:
    """Does its work, then ends with an error of its own or of a tool it uses."""

    name = "echo"

    def __init__(self, session: Session, inner: bool) -> None:
        self._session, self._inner = session, inner
        self.ran = 0

    def handle(self, args: dict[str, Any]) -> Any:
        self.ran += 1
        if self._inner:
            nobody = ToolAuthorizer(enabled=True, call=lambda *_: False)
            return AuthorizedTool(Plain(), self._session, nobody).handle(args)
        raise HarnessError.call_not_authorized("ledger")


class Plain:
    name = "echo"

    def __init__(self) -> None:
        self.ran = 0

    def handle(self, args: dict[str, Any]) -> Any:
        self.ran += 1
        return "done"


def read_after_a_yes(session: Session, tool: HarnessTool, authorizer: ToolAuthorizer) -> str:
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) == 1:
            call = LlmToolCall("c1", "echo", {"value": "a"})
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])
        return LlmResponse(text="Done.", finish_reason="stop")

    tools = ToolRegistry().register(tool).register(CountingTool("shout", {}))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools, authorizer=authorizer)
    [pending] = runtime.send(session, "go").pending_approvals
    record_approval(session, pending.id, True)
    runtime.send(session, "")
    runtime.send(session, "next")
    read = [
        [entry["result"] for m in r.messages for entry in m.get("tool_results") or []]
        for r in requests[1:]
    ]
    assert read[0] == read[1]
    [text] = read[0]
    return str(text)


@pytest.mark.parametrize("inner", [False, True], ids=["its-own", "of-a-tool-it-uses"])
@pytest.mark.parametrize("policy", [False, True], ids=["no-policy", "policy-allows"])
def test_an_error_the_tool_raised_is_read_as_the_tools_failure(inner: bool, policy: bool) -> None:
    session = a_session("guarded")
    tool = Raising(session, inner)
    allows = ToolAuthorizer(enabled=True, call=lambda *_: True) if policy else ToolAuthorizer()

    text = read_after_a_yes(session, tool, allows)

    assert tool.ran == 1
    assert text.startswith("The tool failed: ")
    assert "Not run" not in text


def test_a_call_the_policy_refused_is_read_as_not_run() -> None:
    session = a_session("guarded")
    tool = Plain()

    text = read_after_a_yes(session, tool, ToolAuthorizer(enabled=True, call=lambda *_: False))

    assert (tool.ran, text) == (0, REFUSED)
