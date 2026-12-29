"""A client may hand over None where a reply has no provider content. Such a reply
counts like one that holds an empty map: it is stored, and its calls run.
"""

from __future__ import annotations

from typing import Any

from test_structured import PLAN_DOCUMENT, PLAN_SCHEMA, a_runtime, a_session, rows, scripted

from prism_harness import LlmRequest, LlmResponse, LlmToolCall

NOTHING: Any = None


def test_an_answer_is_stored() -> None:
    session = a_session()
    answer = LlmResponse(
        text="Hello.",
        finish_reason="stop",
        additional_content=NOTHING,
    )

    assert a_runtime(scripted([answer])).send(session, "go").text == "Hello."
    assert [row["content"] for row in rows(session)] == ["go", "Hello."]


def test_a_document_is_stored() -> None:
    session = a_session()
    answer = LlmResponse(
        text="The plan.",
        finish_reason="stop",
        structured=PLAN_DOCUMENT,
        additional_content=NOTHING,
    )

    response = a_runtime(scripted([answer])).send_structured(session, "go", PLAN_SCHEMA)

    assert response.structured == PLAN_DOCUMENT
    assert rows(session)[1]["additional_content"] == {"structured": PLAN_DOCUMENT}


def test_its_call_runs_once() -> None:
    session = a_session()
    seen: list[LlmRequest] = []
    asks = LlmResponse(
        text="",
        finish_reason="tool_calls",
        tool_calls=[LlmToolCall("c1", "echo", {"value": "x"})],
        additional_content=NOTHING,
    )
    client = scripted([asks, LlmResponse(text="Done.", finish_reason="stop")], seen)

    response = a_runtime(client).send(session, "go")

    results = [entry for row in seen[-1].messages for entry in row.get("tool_results") or []]
    assert (response.text, response.tool_calls, len(seen)) == ("Done.", ["echo"], 2)
    assert [entry["result"] for entry in results] == ["echoed:x"]
    stored = [entry for row in rows(session) for entry in row.get("tool_results") or []]
    assert [entry["result"] for entry in stored] == ["echoed:x"]
    assert rows(session)[1]["additional_content"] == {}
