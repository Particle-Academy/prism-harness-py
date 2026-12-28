"""A call policy decides whether a call runs, not with what. The tool gets the arguments the
person approved, or the ones the model gave. Judged on what each policy and the tool received.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H
from prism_harness.tools import AuthorizedTool

_GIVEN: dict[str, Any] = {"amount": 5, "to": {"name": "Ann", "tags": ["a"]}}


def _nothing(_arguments: dict[str, Any]) -> None:
    """Changes nothing."""


def _a_value(arguments: dict[str, Any]) -> None:
    arguments["amount"] = 5000


def _a_nested_value(arguments: dict[str, Any]) -> None:
    arguments["to"]["name"] = "Eve"
    arguments["to"]["tags"].append("b")


def _a_key_less(arguments: dict[str, Any]) -> None:
    del arguments["amount"]


def _all(arguments: dict[str, Any]) -> None:
    arguments.clear()


class _OwnHandle(AuthorizedTool):
    def handle(self, args: dict[str, Any]) -> Any:
        return super().handle(args)


class _Pay:
    name = "pay"

    def __init__(self, got: list[dict[str, Any]]) -> None:
        self._got = got

    def handle(self, arguments: dict[str, Any]) -> str:
        self._got.append(deepcopy(arguments))
        return "paid"


@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("inside", [None, AuthorizedTool, _OwnHandle], ids=["one", "two", "own"])
@pytest.mark.parametrize("change", [_nothing, _a_value, _a_nested_value, _a_key_less, _all])
def test_what_a_policy_changes_reaches_neither_the_tool_nor_the_next_policy(
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    inside: type[AuthorizedTool] | None,
    asks: bool,
) -> None:
    got: list[dict[str, Any]] = []
    seen: list[dict[str, Any]] = []

    def policy(_session: H.Session, _tool: Any, arguments: dict[str, Any]) -> bool:
        seen.append(deepcopy(arguments))
        change(arguments)
        return True

    memory, files = H.MemorySessionStore(), H.FileSessionStore(str(tmp_path))
    harness = H.PrismHarness(
        drivers={"memory": lambda: memory, "files": lambda: files},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(H.Participant("User", 1)).session("support")
    authorizer = H.ToolAuthorizer(enabled=True, call=policy)
    tool: H.HarnessTool = _Pay(got)
    if inside is not None:
        tool = inside(tool, session, authorizer)
    replies = [
        H.LlmResponse("", "tool_calls", tool_calls=[H.LlmToolCall("c1", "pay", deepcopy(_GIVEN))]),
        H.LlmResponse("done", "stop"),
    ]
    mode = {"tools": ["pay"], "requires_approval": ["*"] if asks else []}
    runtime = H.AgentRuntime(
        client=lambda _request: replies.pop(0),
        modes=H.ModeRegistry({"default": "build", "modes": {"build": mode}}),
        tools=H.ToolRegistry().register(tool),
        authorizer=authorizer,
    )
    pending = runtime.send(session, "go").pending_approvals
    if asks:
        [request] = pending
        assert request.arguments == _GIVEN
        H.record_approval(session, request.id, True)
        runtime.send(session, "")

    assert got == [_GIVEN]
    assert seen == [_GIVEN] * (1 if inside is None else 2)
    rows = [entry.message for entry in session.thread().messages()]
    stored = [call["arguments"] for row in rows for call in row.get("tool_calls") or []]
    results = [entry for row in rows for entry in row.get("tool_results") or []]
    assert (stored, [entry["args"] for entry in results]) == ([_GIVEN], [_GIVEN])
    assert [entry["result"] for entry in results] == ["paid"]
