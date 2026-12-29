"""A tool of the application's calls another guarded tool inside its own handle().
Of the checks, the inner call gets the inner tool's call policy only: not its offer
policy, not the mode, and no person is asked. Judged on who was asked and what ran.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import prism_harness as H
from prism_harness.tools import AuthorizedTool

_ERROR = OSError("the policy store is down")


class _Inner:
    name = "pay"

    def __init__(self, ran: list[str]) -> None:
        self._ran = ran

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._ran.append(self.name)
        return "paid"


class _Outer:
    name = "order"

    def __init__(self, inner: H.HarnessTool, ran: list[str]) -> None:
        self._inner = inner
        self._ran = ran

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._ran.append(self.name)
        return f"ordered, {self._inner.handle({'amount': 5})}"


@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("answer", ["yes", "no", "an-error"])
def test_only_the_call_policy_is_asked_about_the_inner_call(
    tmp_path: Path, answer: str, asks: bool
) -> None:
    ran: list[str] = []
    offered: list[str] = []
    judged: list[tuple[str, dict[str, Any]]] = []

    def offer(_session: H.Session, tool: Any) -> bool:
        # The inner tool would be refused, if anybody asked.
        offered.append(tool.name)
        return bool(tool.name != "pay")

    def call(_session: H.Session, tool: Any, arguments: dict[str, Any]) -> bool:
        judged.append((tool.name, arguments))
        if tool.name == "pay" and answer == "an-error":
            raise _ERROR
        return tool.name != "pay" or answer == "yes"

    memory, files = H.MemorySessionStore(), H.FileSessionStore(str(tmp_path))
    harness = H.PrismHarness(
        drivers={"memory": lambda: memory, "files": lambda: files},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(H.Participant("User", 1)).session("support")
    authorizer = H.ToolAuthorizer(enabled=True, offer=offer, call=call)
    inner = AuthorizedTool(_Inner(ran), session, authorizer)
    replies = [
        H.LlmResponse("", "tool_calls", tool_calls=[H.LlmToolCall("c1", "order", {})]),
        H.LlmResponse("done", "stop"),
    ]
    # The mode has no tool "pay", and asks a person about it.
    mode = {"tools": ["order"], "requires_approval": ["pay", "order"] if asks else ["pay"]}
    runtime = H.AgentRuntime(
        client=lambda _request: replies.pop(0),
        modes=H.ModeRegistry({"default": "build", "modes": {"build": mode}}),
        tools=H.ToolRegistry().register(_Outer(inner, ran)).register(_Inner(ran)),
        authorizer=authorizer,
    )

    def turns() -> list[str]:
        pending = runtime.send(session, "go").pending_approvals
        asked = [request.tool for request in pending]
        if asks:
            H.record_approval(session, pending[0].id, True)
            asked += [request.tool for request in runtime.send(session, "").pending_approvals]
        return asked

    if answer == "no" and not asks:
        with pytest.raises(H.HarnessError) as refused:
            turns()
        assert refused.value.code == "call_not_authorized"
    else:
        assert turns() == (["order"] if asks else [])

    assert judged == [("order", {}), ("pay", {"amount": 5})]
    assert set(offered) == {"order"}
    assert ran == (["order", "pay"] if answer == "yes" else ["order"])
    results = [
        entry["result"]
        for row in session.thread().messages()
        for entry in row.message.get("tool_results") or []
    ]
    if answer == "yes":
        assert results == ["ordered, paid"]
    elif answer == "an-error":
        assert results == [f"The tool failed: {_ERROR}"]
    elif asks:
        [result] = results
        assert result.startswith("The tool failed: ")
