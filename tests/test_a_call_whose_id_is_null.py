"""A client hands back a call whose id is null.

It is taken as a call with an empty id: it runs once when it needs nobody, one
such call asks a person as any other does, and of several in one step those that
need a person do not run. Every row runs with an empty id as well, and both
have to give the same.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
NULL = cast(str, None)

IDS = pytest.mark.parametrize("given", [NULL, ""], ids=["null", "empty"])
WAYS = pytest.mark.parametrize("structured", [False, True], ids=["send", "send_structured"])


def again(tool: str) -> str:
    return (
        "Not run: this step has more than one call without an id. "
        f"Call {tool} again, in a reply of its own."
    )


class Talk:
    """The first reply holds these calls. ``echo`` needs a person, ``shout`` nobody."""

    def __init__(self, structured: bool, *calls: LlmToolCall) -> None:
        self.ran: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.session = a_session("guarded")
        self._structured, self._calls = structured, list(calls)
        tools = ToolRegistry().register(CountingTool("echo", self.ran))
        tools.register(CountingTool("shout", self.ran))
        self._runtime = AgentRuntime(client=self._client, modes=GUARDED, tools=tools)

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(deepcopy(request))
        assert {tool.name for tool in request.tools} == {"echo", "shout"}
        if self._calls:
            calls, self._calls = self._calls, []
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)
        if self._structured:
            document = {"answer": "done"}
            return LlmResponse('{"answer": "done"}', finish_reason="stop", structured=document)
        return LlmResponse(text="done", finish_reason="stop")

    def send(self, prompt: str) -> AgentResponse:
        if self._structured:
            return self._runtime.send_structured(self.session, prompt, SCHEMA)
        return self._runtime.send(self.session, prompt)

    def stored(self) -> tuple[list[Any], list[Any]]:
        """The ids of the stored calls and the texts of the stored results."""
        rows = [entry.message for entry in self.session.thread().messages()]
        calls = [call["id"] for row in rows for call in row.get("tool_calls") or []]
        return calls, [e["result"] for row in rows for e in row.get("tool_results") or []]

    def read(self) -> list[Any]:
        """The results in the last request."""
        rows = self.requests[-1].messages
        return [entry["result"] for row in rows for entry in row.get("tool_results") or []]


@WAYS
@IDS
def test_a_call_that_needs_nobody_runs_once_and_the_turn_goes_on(
    given: str, structured: bool
) -> None:
    talk = Talk(structured, LlmToolCall(given, "shout", {"value": "a"}))
    response = talk.send("go")

    assert talk.ran == {"shout": 1}
    assert "done" in response.text
    assert response.pending_approvals == []
    assert talk.stored() == ([""], ["shout:a"])
    assert talk.read() == ["shout:a"]
    talk.send("next")
    assert talk.ran == {"shout": 1}


@pytest.mark.parametrize(
    ("answer", "ran", "text"),
    [
        ("yes", {"echo": 1}, "echo:a"),
        ("no", {}, "User denied tool execution"),
        ("none", {}, "No approval response provided"),
    ],
)
@WAYS
@IDS
def test_one_call_that_needs_a_person_waits_for_the_answer(
    given: str, structured: bool, answer: str, ran: dict[str, int], text: str
) -> None:
    talk = Talk(structured, LlmToolCall(given, "echo", {"value": "a"}))
    [question] = talk.send("go").pending_approvals
    assert (question.tool, talk.ran) == ("echo", {})
    if answer != "none":
        record_approval(talk.session, question.id, answer == "yes")
    talk.send("")
    talk.send("next")

    assert talk.ran == ran
    assert talk.stored() == ([""], [text])
    assert talk.read() == [text]


@pytest.mark.parametrize(
    "ids", [(NULL, NULL), (NULL, ""), ("", "")], ids=["null", "null-and-empty", "empty"]
)
@WAYS
def test_two_calls_that_need_a_person_ask_nobody_and_do_not_run(
    ids: tuple[str, str], structured: bool
) -> None:
    first, second = ids
    talk = Talk(
        structured,
        LlmToolCall(first, "echo", {"value": "a"}),
        LlmToolCall(second, "echo", {"value": "b"}),
    )
    assert talk.send("go").pending_approvals == []
    talk.send("next")

    assert talk.ran == {}
    assert talk.stored() == (["", ""], [again("echo")] * 2)
    assert talk.read() == [again("echo")] * 2


@pytest.mark.parametrize("asking_first", [True, False], ids=["asking-first", "free-first"])
@WAYS
@IDS
def test_beside_a_call_that_runs_the_one_that_needs_a_person_does_not(
    given: str, structured: bool, asking_first: bool
) -> None:
    calls = [
        LlmToolCall(given, "echo", {"value": "a"}),
        LlmToolCall(given, "shout", {"value": "b"}),
    ]
    texts = [again("echo"), "shout:b"]
    order = 1 if asking_first else -1
    talk = Talk(structured, *calls[::order])
    assert talk.send("go").pending_approvals == []
    talk.send("next")

    assert talk.ran == {"shout": 1}
    assert talk.stored() == (["", ""], texts[::order])
    assert talk.read() == texts[::order]


def test_a_call_whose_name_is_null_is_refused_as_one_without_a_name() -> None:
    talk = Talk(False, LlmToolCall("c1", NULL, {"value": "a"}))
    with pytest.raises(HarnessError) as refused:
        talk.send("go")

    assert refused.value.code == "tool_not_available"
    assert talk.ran == {}
    assert talk.stored() == ([], [])
