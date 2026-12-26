"""A call without id, name and arguments is left out when the reply arrives.

The rest of the reply goes on as if it had never held one: a free call runs, a
call that asks is asked about and runs once after a yes, and the words are the
answer. A call that only lacks its name is refused as before, and nothing of
that reply is stored. The model is scripted. Judged on the run counts, the
stored rows and the requests.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from test_runtime import CountingTool, a_session

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolRegistry,
    record_approval,
)

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}


def empty(**given: Any) -> LlmToolCall:
    return LlmToolCall(**{"id": "", "name": "", "arguments": {}, **given})


class Talk:
    """A conversation whose first reply is ``reply``. ``echo`` asks a person and
    ``shout`` does not, unless every tool asks."""

    def __init__(self, reply: LlmResponse, asks: str = "echo") -> None:
        self.ran: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.session: Session = a_session("guarded")
        self._replies = [reply]
        modes = ModeRegistry(
            {
                "default": "guarded",
                "modes": {"guarded": {"tools": ["echo", "shout"], "requires_approval": [asks]}},
            }
        )
        tools = ToolRegistry().register(CountingTool("echo", self.ran))
        self.runtime = AgentRuntime(
            client=self._client,
            modes=modes,
            tools=tools.register(CountingTool("shout", self.ran)),
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(deepcopy(request))
        if self._replies:
            return self._replies.pop()
        return LlmResponse(text="Done.", finish_reason="stop", structured={"n": 1})

    def send(self, prompt: str) -> AgentResponse:
        return self.runtime.send(self.session, prompt)

    def rows(self) -> list[dict[str, Any]]:
        return deepcopy([entry.message for entry in self.session.thread().messages()])

    def read(self) -> list[tuple[str, str]]:
        """The calls of the last request, each with the one result sent for it."""
        messages = self.requests[-1].messages
        calls = [c for m in messages for c in m.get("tool_calls") or []]
        results = [e for m in messages for e in m.get("tool_results") or []]
        assert [c["id"] for c in calls] == [e["tool_call_id"] for e in results]
        assert "" not in [c["id"] for c in calls]
        return [(c["name"], e["result"]) for c, e in zip(calls, results, strict=True)]


def a_reply(*calls: LlmToolCall, text: str = "") -> LlmResponse:
    return LlmResponse(text=text, finish_reason="tool_calls", tool_calls=list(calls))


@pytest.mark.parametrize("name", ["", chr(0x200B) * 2], ids=["empty", "unseen"])
@pytest.mark.parametrize("asks", [[], ["*"]], ids=["free", "asks"])
@pytest.mark.parametrize("structured", [False, True], ids=["send", "send_structured"])
def test_a_call_without_a_name_is_refused_also_when_a_tool_has_that_name(
    name: str, asks: list[str], structured: bool
) -> None:
    ran: dict[str, int] = {}
    session = a_session("guarded")
    mode = {"tools": [name, "shout"], "requires_approval": asks}
    reply = a_reply(LlmToolCall("c1", "shout", {}), LlmToolCall("c2", name, {"value": "a"}))
    runtime = AgentRuntime(
        client=lambda _request: reply,
        modes=ModeRegistry({"default": "guarded", "modes": {"guarded": mode}}),
        tools=ToolRegistry().register(CountingTool(name, ran)).register(CountingTool("shout", ran)),
    )
    assert {tool["name"] for tool in runtime.effective_tools(session)} == {name, "shout"}

    with pytest.raises(HarnessError) as refused:
        if structured:
            runtime.send_structured(session, "go", SCHEMA)
        else:
            runtime.send(session, "go")

    assert refused.value.code == "tool_not_available"
    # Nothing of the reply is stored, so nobody is asked, and the call beside it does not run.
    assert [entry.message["type"] for entry in session.thread().messages()] == ["user"]
    assert ran == {}


@pytest.mark.parametrize("empties", [1, 2])
@pytest.mark.parametrize("own", ["c1", ""], ids=["with-an-id", "no-id"])
@pytest.mark.parametrize("asks", ["echo", "*"], ids=["one-tool-asks", "every-tool-asks"])
@pytest.mark.parametrize("approved", [True, False], ids=["yes", "no"])
def test_the_call_beside_it_is_asked_about_and_runs_once(
    approved: bool, asks: str, own: str, empties: int
) -> None:
    call = LlmToolCall(own, "echo", {"value": "a"})
    talk = Talk(a_reply(*[empty()] * empties, call), asks)

    [pending] = talk.send("go").pending_approvals
    assert (pending.tool, pending.arguments) == ("echo", {"value": "a"})
    record_approval(talk.session, pending.id, approved, None if approved else "Not today.")
    talk.send("")
    talk.send("next")

    assert talk.ran == ({"echo": 1} if approved else {})
    assert talk.read() == [("echo", "echo:a" if approved else "Not today.")]
    assert [c["name"] for row in talk.rows() for c in row.get("tool_calls") or []] == ["echo"]


@pytest.mark.parametrize("empties", [1, 2])
def test_a_free_call_and_one_that_asks_go_on_beside_it(empties: int) -> None:
    free, gated = (
        LlmToolCall("a", "shout", {"value": "a"}),
        LlmToolCall("b", "echo", {"value": "b"}),
    )
    talk = Talk(a_reply(*[empty()] * empties, free, gated))

    [pending] = talk.send("go").pending_approvals
    assert talk.ran == {"shout": 1}
    record_approval(talk.session, pending.id, True)
    talk.send("")

    assert talk.ran == {"shout": 1, "echo": 1}
    assert talk.read() == [("shout", "shout:a"), ("echo", "echo:b")]


@pytest.mark.parametrize("asks", ["echo", "*"], ids=["one-tool-asks", "every-tool-asks"])
def test_the_words_beside_it_are_the_answer(asks: str) -> None:
    talk = Talk(LlmResponse(text="Hello.", finish_reason="stop", tool_calls=[empty()]), asks)

    answer = talk.send("go")

    assert (answer.text, answer.finish_reason, answer.pending_approvals) == ("Hello.", "stop", [])
    assert [row["type"] for row in talk.rows()] == ["user", "assistant"]
    talk.send("next")
    assert (len(talk.requests), talk.read(), talk.ran) == (2, [], {})


@pytest.mark.parametrize("content", [{}, {"provider_state": "s"}], ids=["alone", "with-state"])
@pytest.mark.parametrize("empties", [1, 2])
def test_a_reply_of_nothing_else_ends_the_run_and_stores_no_step(
    empties: int, content: dict[str, Any]
) -> None:
    nothing = LlmResponse(
        text="", finish_reason="stop", tool_calls=[empty()] * empties, additional_content=content
    )
    talk = Talk(nothing)

    answer = talk.send("go")

    assert (answer.text, answer.finish_reason, len(talk.requests)) == ("", "stop", 1)
    assert [row["type"] for row in talk.rows()] == ["user"]
    assert talk.send("next").text == "Done."


@pytest.mark.parametrize("text", ["", "Hello."], ids=["alone", "beside-words"])
@pytest.mark.parametrize("empties", [1, 2])
def test_the_run_ends_once_when_the_reply_says_that_it_calls_tools(empties: int, text: str) -> None:
    talk = Talk(a_reply(*[empty()] * empties, text=text))

    answer = talk.send("go")

    assert (answer.text, answer.finish_reason, answer.stopped_because) == (text, "tool_calls", None)
    assert (answer.pending_approvals, answer.tool_calls, len(talk.requests)) == ([], [], 1)
    assert [row["type"] for row in talk.rows()] == ["user", "assistant"][: 2 if text else 1]
    assert talk.send("next").text == "Done."
    assert (len(talk.requests), talk.read(), talk.ran) == (2, [], {})


@pytest.mark.parametrize("reason", ["error", "unknown"])
def test_a_failed_reply_of_nothing_else_fails_the_run_and_stores_no_step(reason: str) -> None:
    talk = Talk(LlmResponse(text="", finish_reason=reason, tool_calls=[empty()]))

    with pytest.raises(HarnessError) as failed:
        talk.send("go")

    assert failed.value.code == "model_step_failed"
    assert [row["type"] for row in talk.rows()] == ["user"]
    assert talk.send("next").text == "Done."


def test_a_structured_reply_of_nothing_else_is_unreadable_and_stores_no_step() -> None:
    talk = Talk(LlmResponse(text="", finish_reason="stop", tool_calls=[empty()]))

    with pytest.raises(HarnessError) as refused:
        talk.runtime.send_structured(talk.session, "go", SCHEMA)

    assert refused.value.code == "structured_unreadable"
    assert [row["type"] for row in talk.rows()] == ["user"]
    assert talk.runtime.send_structured(talk.session, "next", SCHEMA).structured == {"n": 1}


@pytest.mark.parametrize(
    "arguments", [None, "", "{}", {}, []], ids=["null", "text", "map-text", "map", "list"]
)
@pytest.mark.parametrize("missing", ["", None], ids=["empty", "null"])
@pytest.mark.parametrize("result_id", ["", None], ids=["empty-result-id", "no-result-id"])
def test_what_counts_as_empty(result_id: Any, missing: Any, arguments: Any) -> None:
    call = LlmToolCall("c1", "shout", {"value": "a"})
    nameless = empty(id=missing, name=missing, arguments=arguments, result_id=result_id)
    talk = Talk(a_reply(nameless, call))

    refused: Exception | None = None
    try:
        talk.send("go")
    except (HarnessError, TypeError) as error:
        refused = error

    assert (refused, talk.ran) == (None, {"shout": 1})
    assert talk.read() == [("shout", "shout:a")]


@pytest.mark.parametrize(
    "given",
    [
        {"id": "c0"},
        {"id": " "},
        {"id": "\u200b"},
        {"name": " "},
        {"name": "\u200b"},
        {"result_id": "r0"},
        {"arguments": {"value": "x"}},
        {"arguments": "0"},
        {"arguments": "[]"},
        {"arguments": "{ }"},
    ],
    ids=[
        "id",
        "blank-id",
        "unseen-id",
        "blank-name",
        "unseen-name",
        "result-id",
        "map",
        "zero",
        "list-text",
        "spaced-map-text",
    ],
)
def test_any_other_call_without_a_name_is_still_refused(given: dict[str, Any]) -> None:
    call = LlmToolCall("c1", "shout", {"value": "a"})
    talk = Talk(a_reply(empty(**given), call))

    with pytest.raises(HarnessError) as refused:
        talk.send("go")

    assert refused.value.code == "tool_not_available"
    assert [row["type"] for row in talk.rows()] == ["user"]
    assert talk.ran == {}
