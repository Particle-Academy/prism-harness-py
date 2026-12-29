"""A tool ran and returned a value that JSON cannot hold, or a text with half a
character in it, such as a file name that is not valid UTF-8.

The run goes on: the model reads that the tool ran and that its result cannot be
shown, and nothing runs again. The value and the error are quoted nowhere. The
model is scripted.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session, once

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)

UNWRITABLE = (
    "The tool ran, but its result could not be written as JSON, so it is not shown. "
    "Running it again may repeat what it did."
)
SECRET = "k-4711"

#: For a result stored before: the row does not say whether the call ran.
UNWRITABLE_STORED = (
    "The stored result of this call cannot be written as JSON, so it is not shown. "
    "The call may have run, and running it again may repeat what it did."
)
BROKEN = f"{SECRET}-{chr(0xDCE9)}.txt"


class Holding:
    def __repr__(self) -> str:
        return SECRET


def around_itself() -> list[Any]:
    value: list[Any] = [SECRET]
    value.append(value)
    return value


VALUES: dict[str, Any] = {
    "an object": Holding(),
    "inside a map": {"key": Holding()},
    "a set": {SECRET},
    "bytes": SECRET.encode(),
    "a key that is no text": {(SECRET, 1): 1},
    "a list that holds itself": around_itself(),
    "a text with half a character": BROKEN,
    "an error with half a character": OSError(BROKEN),
}


#: Only a call a person approved goes on after its tool refused it.
APPROVED = {
    **VALUES,
    "a refusal with half a character": HarnessError.call_not_authorized(BROKEN),
}


class Returning(CountingTool):
    def __init__(self, name: str, counts: dict[str, int], value: Any) -> None:
        super().__init__(name, counts)
        self._value = value

    def handle(self, args: dict[str, Any]) -> Any:
        super().handle(args)
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


class NotCalled(CountingTool):
    """A tool the mode lists and no row calls."""

    def handle(self, args: dict[str, Any]) -> Any:
        pytest.fail(f"{self.name} was called")


def outcome(tool: str, value: Any) -> tuple[dict[str, int], list[str], str]:
    """The run counts, the results the model reads two messages later, and all that is stored."""
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    calls = [LlmToolCall("c1", tool, {"value": "a"}), LlmToolCall("c2", "shout", {"value": "b"})]
    tools = ToolRegistry().register(Returning("echo", counts, value))
    shout = Returning("shout", counts, value) if tool == "shout" else CountingTool("shout", counts)
    runtime = AgentRuntime(client=once(calls, requests), modes=GUARDED, tools=tools.register(shout))

    for pending in runtime.send(session, "go").pending_approvals:
        record_approval(session, pending.id, True)
    runtime.send(session, "")
    runtime.send(session, "next")

    results = {
        entry["tool_call_id"]: entry["result"]
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
    }
    stored = json.dumps([entry.message for entry in session.thread().messages()])
    return counts, [results["c1"], results["c2"]], stored


@pytest.mark.parametrize("name", APPROVED)
def test_an_approved_call_ran_and_the_model_is_told_so(name: str) -> None:
    counts, results, stored = outcome("echo", APPROVED[name])

    assert counts == {"echo": 1, "shout": 1}
    assert results == [UNWRITABLE, "shout:b"]
    assert SECRET not in stored


@pytest.mark.parametrize("name", VALUES)
def test_calls_that_ask_nobody_ran_and_the_model_is_told_so(name: str) -> None:
    counts, results, stored = outcome("shout", VALUES[name])

    assert counts == {"shout": 2}
    assert results == [UNWRITABLE, UNWRITABLE]
    assert SECRET not in stored


def read(session: Session, said: list[str]) -> list[str]:
    """What the model reads for each call in the next request, which can be sent."""
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    tools = ToolRegistry().register(NotCalled("echo", {})).register(NotCalled("shout", {}))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    before = json.dumps([entry.message for entry in session.thread().messages()])
    runtime.send(session, "next")
    after = [entry.message for entry in session.thread().messages()]
    assert json.dumps(after[:-2]) == before
    entries = [e for m in requests[-1].messages for e in m.get("tool_results") or []]
    assert [e["result"] for m in after for e in m.get("tool_results") or []] == said
    return [entry["result"] for entry in entries]


SAID = pytest.mark.parametrize(
    "said", [BROKEN, f"The tool failed: {BROKEN}"], ids=["a-result", "an-error"]
)


@SAID
def test_a_chat_that_holds_such_a_text_goes_on_and_its_row_stays_as_it_is(said: str) -> None:
    session = a_session("guarded")
    calls: list[dict[str, Any]] = [
        {"id": one, "name": "shout", "arguments": {}} for one in ("c1", "c2")
    ]
    results = [
        {"tool_call_id": "c1", "tool_name": "shout", "args": {}, "result": said},
        {"tool_call_id": "c2", "tool_name": "shout", "args": {}, "result": "whole"},
    ]
    session.thread().record(
        [
            {"type": "assistant", "content": "", "tool_calls": calls},
            {"type": "tool_result", "tool_results": results},
        ]
    )

    assert read(session, [said, "whole"]) == [UNWRITABLE_STORED, "whole"]


@pytest.mark.parametrize("before", [False, True], ids=["new", "stored-before"])
@pytest.mark.parametrize("value", [BROKEN, OSError(BROKEN)], ids=["a-result", "an-error"])
def test_the_next_request_after_such_a_text_can_be_sent(value: Any, before: bool) -> None:
    session, requests = a_session("guarded"), list[LlmRequest]()
    tools = ToolRegistry().register(Returning("shout", {}, value))
    tools.register(NotCalled("echo", {}))
    client = once([LlmToolCall("c1", "shout", {})], requests)
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    if before:
        said = value if isinstance(value, str) else f"The tool failed: {value}"
        result = {"tool_call_id": "c1", "tool_name": "shout", "args": {}, "result": said}
        call = {"id": "c1", "name": "shout", "arguments": {}}
        rows = [{"type": "assistant", "content": "", "tool_calls": [call]}]
        session.thread().record([*rows, {"type": "tool_result", "tool_results": [result]}])
        requests.append(LlmRequest("", [], [], "", ""))
    else:
        runtime.send(session, "go")
    runtime.send(session, "next")

    sent = json.dumps(requests[-1].messages, ensure_ascii=False)
    # Half a character has no form in UTF-8, so a body that holds one is never sent.
    assert [char for char in sent if 0xD800 <= ord(char) <= 0xDFFF] == []


def test_a_persons_reason_never_reads_as_the_result_of_a_tool_that_ran() -> None:
    session, counts = a_session("guarded"), dict[str, int]()
    client = once([LlmToolCall("c1", "echo", {"value": "a"})], [])
    tools = ToolRegistry().register(CountingTool("echo", counts))
    tools.register(CountingTool("shout", counts))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    [pending] = runtime.send(session, "go").pending_approvals
    record_approval(session, pending.id, False, BROKEN)
    runtime.send(session, "")

    assert read(session, [BROKEN])[0] not in (UNWRITABLE, UNWRITABLE_STORED)
    assert counts == {}


#: A tool name with half a character. prism-ai-core cannot encode a request that holds it, so
#: these rows judge the request the client is given.
NAME = f"sh{chr(0xDCE9)}ut"
NOT_RUN = {
    "not-available": "Tool call was not run because its tool is not offered",
    "not-authorized": f"Not run: this call to {NAME} is not authorized.",
    "asks-by-now": f"Not run: {NAME} now needs a person's approval. Call the tool again if it is "
    "still needed, and the person will be asked.",
    "denied": "User denied tool execution",
}


@pytest.mark.parametrize("why", NOT_RUN)
def test_a_call_that_did_not_run_never_reads_as_one_that_ran(why: str) -> None:
    session, counts = a_session("free" if why == "asks-by-now" else "asks"), dict[str, int]()

    class Switching(CountingTool):
        def handle(self, args: dict[str, Any]) -> Any:
            session.using_mode("asks")
            return super().handle(args)

    tools = ToolRegistry().register(Switching("echo", counts))
    if why != "not-available":
        tools.register(CountingTool(NAME, counts))
    offered = {"tools": tools.names()}
    modes = {"asks": {**offered, "requires_approval": ["*"]}, "free": offered}
    before = [LlmToolCall("c1", "echo", {})] if why == "asks-by-now" else []
    requests: list[LlmRequest] = []
    runtime = AgentRuntime(
        client=once([*before, LlmToolCall("c2", NAME, {})], requests),
        modes=ModeRegistry({"default": "asks", "modes": modes}),
        tools=tools,
        authorizer=ToolAuthorizer(enabled=True, call=lambda *_: False)
        if why == "not-authorized"
        else None,
    )
    for pending in runtime.send(session, "go").pending_approvals:
        record_approval(session, pending.id, why != "denied")
    runtime.send(session, "next")
    results = [e for m in requests[-1].messages for e in m.get("tool_results") or []]

    said = [entry["result"] for entry in results if entry["tool_call_id"] == "c2"]
    assert (said, counts.get(NAME)) == ([NOT_RUN[why]], None)


@pytest.mark.parametrize(
    ("value", "text"),
    [("plain", "plain"), ({"a": [1, None]}, '{"a": [1, null]}'), (None, "null"), ("", "")],
    ids=["text", "a map", "nothing", "empty text"],
)
def test_a_result_that_can_be_written_reads_as_before(value: Any, text: str) -> None:
    counts, results, _ = outcome("echo", value)

    assert counts == {"echo": 1, "shout": 1}
    assert results == [text, "shout:b"]
