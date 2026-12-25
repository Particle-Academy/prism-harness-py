"""A call is stored as what ran, and only tool-call items are sealed.

An accepted call's arguments persist as the decoded canonical object, and a
refused (malformed) one as the core marker, flagged: no raw model argument
text is kept for ANY call, in the thread row or in the provider-native items
a row keeps (OpenAI Responses ``output_items``, Anthropic ``content_blocks``,
Chat Completions ``tool_calls[].function``). The items are sealed by TYPE and
IDENTITY (the call's id, its Responses ``call_id``, its result id), from the
parsed response, never by value: a no-argument neighbour's ``{}``, an
unrelated ``{}`` and a free-text custom tool input are stored and sent
exactly as they came.

Entered at the real seam (``AgentRuntime.send``) and at a host's
``thread().record``; every stored byte is scanned.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
)
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD

RAW = '{"city": "SECRET-RAW-TEXT'
ACCEPTED_RAW = '{"city":    "SECRET-OK-TEXT"}'
ACCEPTED_RAW_MARK = '    "SECRET-OK-TEXT'
#: Free text that QUOTES the malformed call's raw text: kept as it came,
#: because it is not a call's arguments (sealing by value would change it).
FREE_TEXT = "A note quoting " + RAW + " and {} literally."
UNRELATED: dict[str, Any] = {"citations": {}, "note": []}


def _content(shape: str) -> dict[str, Any]:
    """One malformed call (``call-1``), one accepted call with spacing in its
    raw text (``call-2``), one no-argument call (``call-3``), plus a free-text
    custom tool input and an unrelated ``{}``: in each provider's shape."""
    if shape == "responses":
        # call_id differs from the item id (identity is the call_id).
        return {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": RAW,
                },
                {
                    "type": "function_call",
                    "id": "fc_2",
                    "call_id": "call-2",
                    "name": "lookup",
                    "arguments": ACCEPTED_RAW,
                },
                {
                    "type": "function_call",
                    "id": "fc_3",
                    "call_id": "call-3",
                    "name": "ping",
                    "arguments": "{}",
                },
                {
                    "type": "custom_tool_call",
                    "id": "ct_1",
                    "call_id": "custom-1",
                    "name": "note",
                    "input": FREE_TEXT,
                },
            ],
            "meta": dict(UNRELATED),
        }
    if shape == "responses_nested":
        # A Responses item carrying ``function: {name, arguments}``.
        return {
            "output_items": [
                {
                    "type": "function_call",
                    "id": f"fc_{n}",
                    "call_id": f"call-{n}",
                    "function": {"name": name, "arguments": arguments},
                }
                for n, name, arguments in (
                    (1, "lookup", RAW),
                    (2, "lookup", ACCEPTED_RAW),
                    (3, "ping", "{}"),
                )
            ]
            + [
                {
                    "type": "custom_tool_call",
                    "id": "ct_1",
                    "call_id": "custom-1",
                    "name": "note",
                    "input": FREE_TEXT,
                },
            ],
            "meta": dict(UNRELATED),
        }
    if shape == "anthropic":
        # A block is tied to its call by id, as the provider ties them.
        return {
            "content_blocks": [
                {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"raw": RAW}},
                {
                    "type": "tool_use",
                    "id": "call-2",
                    "name": "lookup",
                    "input": {"city": "SECRET-OK-TEXT", "raw": ACCEPTED_RAW},
                },
                {"type": "tool_use", "id": "call-3", "name": "ping", "input": {}},
                {"type": "text", "text": FREE_TEXT, "input": FREE_TEXT},
            ],
            "meta": dict(UNRELATED),
        }
    return {
        "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": RAW}},
            {
                "id": "call-2",
                "type": "function",
                "function": {"name": "lookup", "arguments": ACCEPTED_RAW},
            },
            {"id": "call-3", "type": "function", "function": {"name": "ping", "arguments": "{}"}},
        ],
        "custom": {"type": "custom", "input": FREE_TEXT},
        "meta": dict(UNRELATED),
    }


def _result_id(shape: str, n: int) -> str:
    """The call's result id: what a Responses item's ``call_id`` names (its
    item ``id`` differs)."""
    return f"call-{n}"


def _run(shape: str) -> tuple[Any, list[LlmRequest], list[str]]:
    directory = tempfile.mkdtemp(prefix="prism-ran-")
    ephemeral = tempfile.mkdtemp(prefix="prism-ran-eph-")
    harness = PrismHarness(
        drivers={
            "eph": lambda: FileSessionStore(ephemeral),
            "files": lambda: FileSessionStore(directory),
        },
        stores={"ephemeral": "eph", "durable": "files"},
    )
    session = (
        harness.for_(Participant("User", 1))
        .session("ran")
        .using_mode("chat")
        .using_provider("anthropic" if shape == "anthropic" else "openai")
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[
                LlmToolCall("call-1", "lookup", RAW, _result_id(shape, 1)),  # type: ignore[arg-type]
                LlmToolCall("call-2", "lookup", ACCEPTED_RAW, _result_id(shape, 2)),  # type: ignore[arg-type]
                LlmToolCall("call-3", "ping", {}, _result_id(shape, 3)),
            ],
            additional_content=_content(shape),
        ),
        LlmResponse(text="done", finish_reason="stop"),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []
    ran: list[str] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    class Tool:
        def __init__(self, name: str) -> None:
            self.name = name

        def handle(self, args: dict[str, Any]) -> str:
            ran.append(f"{self.name}:{json.dumps(args, sort_keys=True)}")
            return "ok"

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(Tool("lookup")).register(Tool("ping")),
        modes=ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "tools": ["lookup", "ping"],
                        "max_steps": 4,
                        "requires_approval": [],
                    }
                },
            }
        ),
    )
    runtime.send(session, "Look it up.")
    runtime.send(session, "And again.")
    return session, sent, _strings(directory, ephemeral) + ran


def _strings(*roots: str) -> list[str]:
    """Every string in every stored file: decoded where the file is JSON (so
    an escaped copy of the raw text is found too), and the file's text."""
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(key)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for root in roots:
        for path in pathlib.Path(root).rglob("*"):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            try:
                walk(json.loads(text))
            except ValueError:
                found.append(text)
    # The free text is not a call's arguments: it is kept as it came.
    return [value for value in found if value != FREE_TEXT]


def _step(session: Any) -> dict[str, Any]:
    step: dict[str, Any] = next(
        e.message for e in session.thread().messages() if e.message.get("tool_calls")
    )
    return step


def _items(content: dict[str, Any], shape: str) -> list[dict[str, Any]]:
    key = {
        "responses": "output_items",
        "responses_nested": "output_items",
        "anthropic": "content_blocks",
    }.get(shape, "tool_calls")
    return [item for item in content[key] if isinstance(item, dict)]


def _sent_step(request: LlmRequest) -> dict[str, Any]:
    return next(m for m in request.messages if m.get("tool_calls"))


SHAPES = ["responses", "responses_nested", "anthropic", "chat"]


@pytest.mark.parametrize("shape", SHAPES)
def test_no_raw_argument_text_is_in_any_stored_byte(shape: str) -> None:
    session, sent, stored = _run(shape)
    step = _step(session)
    assert step["tool_calls"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert step["tool_calls"][0]["arguments_malformed"] is True
    assert step["tool_calls"][1]["arguments"] == {"city": "SECRET-OK-TEXT"}
    assert [s for s in stored if RAW in s] == []
    assert [s for s in stored if ACCEPTED_RAW_MARK in s] == []
    for request in sent[1:]:
        assert RAW not in repr(request.messages).replace(FREE_TEXT, "")
        assert ACCEPTED_RAW_MARK not in repr(request.messages)


@pytest.mark.parametrize("shape", SHAPES)
def test_each_call_item_is_sealed_to_what_ran(shape: str) -> None:
    session, sent, _ = _run(shape)
    stored = _items(_step(session)["additional_content"], shape)
    sent_items = _items(_sent_step(sent[1])["additional_content"], shape)
    for items in (stored, sent_items):
        if shape == "anthropic":
            assert items[0]["input"] == UNUSABLE_ARGUMENTS_RECORD
            assert items[1]["input"] == {"city": "SECRET-OK-TEXT"}
            assert items[2]["input"] == {}
        elif shape == "responses":
            assert items[0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
            assert items[1]["arguments"] == '{"city":"SECRET-OK-TEXT"}'
            assert items[2]["arguments"] == "{}"
        else:
            # The refused call's item keeps no ``function`` at all.
            assert "function" not in items[0]
            assert items[1]["function"]["arguments"] == '{"city":"SECRET-OK-TEXT"}'
            assert items[2]["function"]["arguments"] == "{}"


@pytest.mark.parametrize("shape", SHAPES)
def test_a_no_argument_neighbour_of_a_malformed_call_keeps_its_empty_arguments(
    shape: str,
) -> None:
    session, sent, stored = _run(shape)
    step = _step(session)
    assert step["tool_calls"][2]["arguments"] == {}
    assert "ping:{}" in stored  # the neighbour ran, with no arguments
    for request in sent[1:]:
        assert _sent_step(request)["tool_calls"][2]["arguments"] == {}


@pytest.mark.parametrize("shape", SHAPES)
def test_an_unrelated_empty_object_and_free_text_input_round_trip_unchanged(shape: str) -> None:
    session, sent, _ = _run(shape)
    expected = _content(shape)
    for content in (
        _step(session)["additional_content"],
        _sent_step(sent[1])["additional_content"],
    ):
        assert content["meta"] == UNRELATED
        if shape in ("responses", "responses_nested"):
            assert content["output_items"][3] == expected["output_items"][3]
        elif shape == "anthropic":
            assert content["content_blocks"][3] == expected["content_blocks"][3]
        else:
            assert content["custom"] == expected["custom"]


def test_a_host_row_is_stored_as_what_ran_too() -> None:
    directory = tempfile.mkdtemp(prefix="prism-ran-host-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("host")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "h-1", "name": "lookup", "arguments": RAW},
                    {"id": "h-2", "name": "lookup", "arguments": ACCEPTED_RAW},
                    {"id": "h-3", "name": "ping", "arguments": "0"},
                ],
                "additional_content": {
                    "output_items": [
                        {
                            "type": "function_call",
                            "id": "fc_h1",
                            "call_id": "h-1",
                            "name": "lookup",
                            "arguments": RAW,
                        },
                        {
                            "type": "custom_tool_call",
                            "id": "ct_h",
                            "call_id": "custom-h",
                            "name": "note",
                            "input": FREE_TEXT,
                        },
                    ],
                    "meta": dict(UNRELATED),
                },
            }
        ]
    )
    row = session.thread().messages()[0].message
    assert row["tool_calls"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert row["tool_calls"][0]["arguments_malformed"] is True
    assert row["tool_calls"][1]["arguments"] == {"city": "SECRET-OK-TEXT"}
    assert row["tool_calls"][2]["arguments"] == {}
    items = row["additional_content"]["output_items"]
    assert items[0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert items[1]["input"] == FREE_TEXT
    assert row["additional_content"]["meta"] == UNRELATED
    assert [s for s in _strings(directory) if RAW in s or ACCEPTED_RAW_MARK in s] == []


@pytest.mark.parametrize("shape", SHAPES)
def test_the_next_request_keeps_each_field_in_the_form_the_provider_carries_it(
    shape: str,
) -> None:
    """A field that held a string (OpenAI ``arguments``, ``function.arguments``)
    is still a string in the next request; an object field (``tool_use.input``)
    still an object for a call that ran."""
    _, sent, _ = _run(shape)
    for request in sent[1:]:
        items = _items(_sent_step(request)["additional_content"], shape)[:3]
        if shape == "anthropic":
            assert all(isinstance(item["input"], dict) for item in items[1:])
            continue
        if shape == "responses":
            fields = [item["arguments"] for item in items]
        else:
            # The refused call's item keeps no ``function``: only those that ran.
            assert "function" not in items[0]
            fields = [
                UNUSABLE_ARGUMENTS_RECORD,
                *(item["function"]["arguments"] for item in items[1:]),
            ]
        assert all(isinstance(field, str) for field in fields)
        assert [json.loads(field) for field in fields[1:]] == [{"city": "SECRET-OK-TEXT"}, {}]


def _host(content: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    directory = tempfile.mkdtemp(prefix="prism-ran-own-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("own")
    session.thread().record(
        [{"type": "assistant", "content": "", "tool_calls": calls, "additional_content": content}]
    )
    row: dict[str, Any] = session.thread().messages()[0].message
    return row


def test_a_call_item_carrying_malformed_arguments_marks_its_call() -> None:
    """The field a provider reads the call from decides it too: a call whose
    item carries arguments that cannot be used is stored marked, however the
    call itself was given (the reference's rule)."""
    row = _host(
        {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "r-1",
                    "name": "lookup",
                    "arguments": RAW,
                }
            ]
        },
        [{"id": "h-1", "name": "lookup", "arguments": {"city": "x"}, "result_id": "r-1"}],
    )
    assert row["tool_calls"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert row["tool_calls"][0]["arguments_malformed"] is True
    assert row["additional_content"]["output_items"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD


def test_an_item_naming_no_call_is_sealed_from_its_own_value() -> None:
    """A Responses item is tied by ``call_id`` to the call's result id, then
    by ``id``; an Anthropic block by ``id`` only. An item that names no call
    is sealed from its own value: what it would run as, or the marker."""
    row = _host(
        {
            "content_blocks": [
                {"type": "tool_use", "id": "other-1", "name": "lookup", "input": {"a": 1}},
                {"type": "tool_use", "id": "other-2", "name": "lookup", "input": RAW},
                {"type": "tool_use", "id": "h-1", "name": "lookup", "input": {"stale": True}},
            ]
        },
        [{"id": "h-1", "name": "lookup", "arguments": '{"city":   "x"}', "result_id": "r-1"}],
    )
    blocks = row["additional_content"]["content_blocks"]
    assert blocks[0]["input"] == {"a": 1}
    assert blocks[1]["input"] == UNUSABLE_ARGUMENTS_RECORD
    assert blocks[2]["input"] == {"city": "x"}
    assert row["tool_calls"][0]["arguments"] == {"city": "x"}


def test_a_null_field_is_left_as_it_is() -> None:
    row = _host(
        {
            "content_blocks": [
                {
                    "type": "tool_use",
                    "id": "h-1",
                    "name": "lookup",
                    "input": {},
                    "partial_json": None,
                }
            ]
        },
        [{"id": "h-1", "name": "lookup", "arguments": {}}],
    )
    assert row["additional_content"]["content_blocks"][0]["partial_json"] is None
