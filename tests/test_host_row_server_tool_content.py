"""A host row's provider content is sent only when every block and item type is known.

A client built on prism-py replays an assistant row's provider-native
``additional_content`` verbatim: Anthropic ``content_blocks`` and OpenAI
``output_items``. A row a host records through ``Thread.record`` keeps them
only when every block's type is exactly one of ``text``, ``thinking``,
``redacted_thinking``, ``tool_use``, ``tool_result``, ``fallback`` and every
item's type exactly one of ``message``, ``reasoning``, ``function_call``,
``function_call_output``. Any other type (a server tool's block or item such
as ``server_tool_use``, ``web_search_tool_result`` or ``mcp_call``, an
unknown type, a missing or non-``str`` type) drops the row's
``content_blocks``, ``output_items`` and thinking together, and the row is
sent as its text and tool calls. Every host row, of any type, is sent as a
fresh plain copy. A row the harness wrote keeps its own content. Entered at
the public seam; every request the model receives is checked, and mapped
through prism-py's own Anthropic and OpenAI maps.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.openai.maps import map_messages as openai_map
from prism.value_objects.messages import SystemMessage, message_from_dict
from test_runtime import a_session, guarded_runtime

from prism_harness import (
    Durability,
    LlmRequest,
    LlmResponse,
    MemorySessionStore,
    Participant,
    PrismHarness,
    Session,
)

#: Text that appears only inside a block or item that must not be sent.
MARKER = "ZQX-server-tool"

CALL: list[dict[str, Any]] = [{"id": "h1", "name": "shout", "arguments": {}}]

TEXT_BLOCK = {"type": "text", "text": "Checking."}
USE_BLOCK = {"type": "tool_use", "id": "h1", "name": "shout", "input": {}}
MESSAGE_ITEM = {"type": "message", "content": [{"type": "output_text", "text": "Checking."}]}
CALL_ITEM = {"type": "function_call", "id": "h1", "name": "shout", "arguments": "{}"}

#: A host row's own provider content: every type known, its text and its call.
OWN: dict[str, Any] = {
    "content_blocks": [TEXT_BLOCK, USE_BLOCK],
    "output_items": [MESSAGE_ITEM, CALL_ITEM],
    "thinking": "",
    "stop_reason": "tool_use",
}


def answered(calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [
            {"tool_call_id": c["id"], "tool_name": c["name"], "args": {}, "result": "ok"}
            for c in calls
        ],
    }


def host_step(extra: dict[str, Any]) -> list[dict[str, Any]]:
    row = {"type": "assistant", "content": "Checking.", "tool_calls": CALL}
    return [{**row, "additional_content": extra}, answered(CALL)]


def requests_after(rows: list[dict[str, Any]], session: Session | None = None) -> list[LlmRequest]:
    session = session or a_session("guarded")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, {})
    runtime.send(session, "go")
    session.thread().record(rows)
    runtime.send(session, "Next")
    runtime.send(session, "")
    return requests[1:]


def payloads(request: LlmRequest) -> tuple[str, str]:
    messages = [message_from_dict(m) for m in request.messages]
    anthropic = anthropic_map([m for m in messages if not isinstance(m, SystemMessage)])
    return json.dumps(anthropic), json.dumps(openai_map(messages))


def sent_host_rows(request: LlmRequest) -> list[dict[str, Any]]:
    return [m for m in request.messages if m.get("content") == "Checking."]


def test_a_host_row_whose_types_are_all_known_keeps_its_provider_content() -> None:
    requests = requests_after(host_step(OWN))

    assert requests
    for request in requests:
        (row,) = sent_host_rows(request)
        assert row["additional_content"] == OWN


#: Each known type, beside the row's own content: the list it sits in may
#: still be dropped by the ownership rules (a result or output in a step's
#: own content), but the OTHER list and every other key are kept by this rule.
KNOWN: dict[str, tuple[str, dict[str, Any]]] = {
    "text": ("content_blocks", {"type": "text", "text": ""}),
    "tool_use": ("content_blocks", {}),
    "tool_result": ("content_blocks", {"type": "tool_result", "tool_use_id": "h1"}),
    "fallback": ("content_blocks", {"type": "fallback"}),
    "message": (
        "output_items",
        {"type": "message", "content": [{"type": "output_text", "text": ""}]},
    ),
    "function_call": ("output_items", {}),
    "function_call_output": (
        "output_items",
        {"type": "function_call_output", "call_id": "h1", "output": "ok"},
    ),
}


@pytest.mark.parametrize("kind", sorted(KNOWN))
def test_each_known_type_keeps_the_rows_other_provider_content(kind: str) -> None:
    key, entry = KNOWN[kind]
    other = "output_items" if key == "content_blocks" else "content_blocks"
    extra = {**OWN, key: [*OWN[key], entry] if entry else OWN[key]}
    requests = requests_after(host_step(extra))

    for request in requests:
        (row,) = sent_host_rows(request)
        sent = row["additional_content"]
        assert sent[other] == OWN[other], kind
        assert sent["thinking"] == "" and sent["stop_reason"] == "tool_use", kind


@pytest.mark.parametrize(
    ("key", "entry"),
    [
        ("content_blocks", {"type": "thinking", "thinking": "", "signature": "sig"}),
        ("content_blocks", {"type": "redacted_thinking", "data": "x"}),
        ("output_items", {"type": "reasoning", "id": "rs_1", "summary": []}),
    ],
)
def test_a_known_reasoning_entry_is_judged_by_the_reasoning_rule(
    key: str, entry: dict[str, Any]
) -> None:
    extra = {**OWN, key: [entry, *OWN[key]]}
    requests = requests_after(host_step(extra))

    for request in requests:
        (row,) = sent_host_rows(request)
        # A host's reasoning is never shown to be its own: every list and
        # thinking key goes, and the row's stop reason stays.
        assert row["additional_content"] == {"stop_reason": "tool_use"}


#: A block or item whose type is not a known one.
UNKNOWN: dict[str, tuple[str, Any]] = {
    "server_tool_use": (
        "content_blocks",
        {"type": "server_tool_use", "id": "h1", "name": "shout", "input": {"q": MARKER}},
    ),
    "mcp_tool_use": (
        "content_blocks",
        {"type": "mcp_tool_use", "id": "h1", "name": "shout", "input": {"q": MARKER}},
    ),
    "web_search_tool_result": (
        "content_blocks",
        {"type": "web_search_tool_result", "tool_use_id": "h1", "content": [MARKER]},
    ),
    "mcp_tool_result": (
        "content_blocks",
        {"type": "mcp_tool_result", "tool_use_id": "h1", "content": [MARKER]},
    ),
    "an unknown block": ("content_blocks", {"type": "future_block", "text": MARKER}),
    "a block with no type": ("content_blocks", {"text": MARKER}),
    "a block with an int type": ("content_blocks", {"type": 7, "text": MARKER}),
    "a block that is not an object": ("content_blocks", MARKER),
    "a block type in another case": ("content_blocks", {"type": "Text", "text": MARKER}),
    "mcp_call": (
        "output_items",
        {"type": "mcp_call", "id": "h1", "name": "shout", "output": MARKER},
    ),
    "web_search_call": (
        "output_items",
        {"type": "web_search_call", "id": "h1", "name": "shout", "action": MARKER},
    ),
    "file_search_call": ("output_items", {"type": "file_search_call", "id": "h1", "q": MARKER}),
    "code_interpreter_call": (
        "output_items",
        {"type": "code_interpreter_call", "id": "h1", "code": MARKER},
    ),
    "image_generation_call": (
        "output_items",
        {"type": "image_generation_call", "id": "h1", "result": MARKER},
    ),
    "custom_tool_call": (
        "output_items",
        {"type": "custom_tool_call", "call_id": "h1", "name": "shout", "input": MARKER},
    ),
    "mcp_list_tools": ("output_items", {"type": "mcp_list_tools", "tools": [MARKER]}),
    "an unknown item": ("output_items", {"type": "future_item", "text": MARKER}),
    "an item with no type": ("output_items", {"text": MARKER}),
}


@pytest.mark.parametrize("kind", sorted(UNKNOWN))
def test_one_unknown_type_drops_blocks_items_and_thinking_together(kind: str) -> None:
    key, entry = UNKNOWN[kind]
    extra = {**OWN, key: [*OWN[key], entry]}
    requests = requests_after(host_step(extra))

    assert requests
    for request in requests:
        assert MARKER not in json.dumps(request.messages), kind
        anthropic, openai = payloads(request)
        assert MARKER not in anthropic and MARKER not in openai, kind
        (row,) = sent_host_rows(request)
        assert row["additional_content"] == {"stop_reason": "tool_use"}, kind
        # Sent as its text and its call, still answered by its result.
        assert [c["id"] for c in row["tool_calls"]] == ["h1"], kind
        assert '"h1"' in anthropic and '"h1"' in openai, kind


@pytest.mark.parametrize("row_type", ["user", "system"])
def test_any_host_row_type_sends_no_provider_tool_lists_and_no_unknown_type(
    row_type: str,
) -> None:
    extra = {
        "content_blocks": [TEXT_BLOCK, UNKNOWN["web_search_tool_result"][1]],
        "output_items": [MESSAGE_ITEM, UNKNOWN["mcp_call"][1]],
        "thinking": "",
        "provider_tool_calls": [{"id": "h1", "type": "server_tool_use", "data": {"q": MARKER}}],
        "provider_tool_results": [{"type": "web_fetch_tool_result", "content": MARKER}],
        "keep": "me",
    }
    rows = [{"type": row_type, "content": "Checking.", "additional_content": extra}]
    requests = requests_after(rows)

    assert requests
    for request in requests:
        assert MARKER not in json.dumps(request.messages), row_type
        (row,) = sent_host_rows(request)
        assert row["additional_content"] == {"keep": "me"}, row_type


class TaggedType(str):
    """A ``str`` subclass: equal to its text, not exactly a ``str``."""

    __slots__ = ()


class TaggingStore(MemorySessionStore):
    """Hands back every content block's and output item's type as a
    :class:`TaggedType`, as a store with its own value types might. Declared
    durable, so it holds the thread."""

    def durability(self) -> Durability:
        return Durability.DURABLE

    def get(self, key: str) -> dict[str, Any] | None:
        payload = super().get(key)
        for entry in (payload or {}).get("messages") or []:
            message = entry.get("message") if isinstance(entry, dict) else None
            extra = message.get("additional_content") if isinstance(message, dict) else None
            if isinstance(extra, dict):
                for name in ("content_blocks", "output_items"):
                    for item in extra.get(name) or []:
                        if isinstance(item, dict) and isinstance(item.get("type"), str):
                            item["type"] = TaggedType(item["type"])
        return payload


def test_a_str_subclass_type_drops_blocks_items_and_thinking_together() -> None:
    harness = PrismHarness(
        drivers={"memory": TaggingStore},
        stores={"ephemeral": "memory", "durable": "memory"},
    )
    session = harness.for_(Participant("User", 1)).session(uuid.uuid4().hex)
    session.using_mode("guarded").using_provider("anthropic").using_model("claude-sonnet-5-5")
    requests = requests_after(host_step(OWN), session)

    assert requests
    for request in requests:
        (row,) = sent_host_rows(request)
        assert row["additional_content"] == {"stop_reason": "tool_use"}


def test_a_host_row_is_sent_as_a_fresh_copy() -> None:
    requests = requests_after(host_step(OWN))

    first, second = (sent_host_rows(r)[0] for r in requests[:2])
    assert first is not second
    assert first["additional_content"] is not second["additional_content"]
    first["additional_content"]["content_blocks"].append({"type": "text", "text": MARKER})
    assert MARKER not in json.dumps(second)


def test_a_row_the_harness_recorded_keeps_its_server_tool_content() -> None:
    native: dict[str, Any] = {
        "content_blocks": [
            {"type": "server_tool_use", "id": "srv_9", "name": "web_search", "input": {}},
            {"type": "web_search_tool_result", "tool_use_id": "srv_9", "content": [MARKER]},
            {"type": "text", "text": "Found."},
        ],
        "output_items": [
            {"type": "web_search_call", "id": "ws_9", "status": "completed"},
            {"type": "message", "content": [{"type": "output_text", "text": "Found."}]},
        ],
        "thinking": "",
        "provider_tool_calls": [{"id": "srv_9", "type": "server_tool_use", "data": {}}],
        "provider_tool_results": [{"type": "web_search_tool_result", "tool_use_id": "srv_9"}],
    }
    session = a_session("guarded")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) == 1:
            return LlmResponse(text="Found.", finish_reason="stop", additional_content=native)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, {})
    runtime.send(session, "go")
    runtime.send(session, "again")

    step = [
        m for m in requests[1].messages if m["type"] == "assistant" and m["content"] == "Found."
    ]
    assert step and step[0]["additional_content"] == native
    assert MARKER in payloads(requests[1])[0]


@pytest.mark.parametrize("key", ["content_blocks", "output_items"])
def test_a_list_that_is_not_a_list_drops_blocks_items_and_thinking_together(key: str) -> None:
    extra = {**OWN, key: {"type": "text", "text": MARKER}}
    requests = requests_after(host_step(extra))

    assert requests
    for request in requests:
        assert MARKER not in json.dumps(request.messages), key
        (row,) = sent_host_rows(request)
        assert row["additional_content"] == {"stop_reason": "tool_use"}, key
