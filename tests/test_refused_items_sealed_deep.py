"""A refused call's provider items are stored sealed at every depth.

An item naming a call whose arguments cannot be used is stored with its
identity keys only ("type", "id", "call_id", "name", "status",
"tool_use_id"), and its "input" (an Anthropic tool use) or "arguments" (a
Responses function call) as the core marker TEXT; every other key of it, at
any depth, is dropped. That holds for an item at any depth: nested inside a
wrapper item, or kept under a key that is not a list. A wrapper that only
holds such an item keeps everything else. The refused call itself is stored
as the marker with its name, so core pairs the sealed item to it and never
sends its real argument text. A row whose calls all run is stored exactly
as written.

Entered where the real callers enter: the runtime storing a model's step
(``AgentRuntime.send``) and a host's ``thread().record``; every stored byte
is scanned, and every later request, as core puts it on the wire.

The expected stored forms are written out by hand: an oracle on output, not
a copy of the rule.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
from collections.abc import Callable
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.mistral.maps import map_messages as chat_map
from prism.providers.openai.maps import map_messages as responses_map
from prism.value_objects.messages import SystemMessage, message_from_dict

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
)
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD

TOKEN = "ZQSEALDEEP"
RAW = TOKEN + " not json {"
ACCEPTED = '{"tz":"UTC"}'
SEALED = UNUSABLE_ARGUMENTS_RECORD


def _fc(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": "fc_1",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_1",
        "name": "clock",
        "arguments": text,
        **extra,
    }


#: Each shape's provider content, built around the text written in every
#: argument field: the raw text as the model sent it, or the marker for
#: what is expected stored once the call is refused.
SHAPES: dict[str, Callable[[str], dict[str, Any]]] = {
    "nested-item-in-the-item": lambda a: {
        "output_items": [_fc(a, extra={"id": "w", "arguments": a, "keep": "kept"})]
    },
    "nested-item-in-a-list-of-the-item": lambda a: {
        "output_items": [_fc(a, parts=[{"id": "p", "input": a}, {"text": "kept"}])]
    },
    "call-item-in-a-wrapper": lambda a: {
        "output_items": [{"id": "blk", "type": "wrapper", "content": [_fc(a)]}]
    },
    "call-item-two-wrappers-deep": lambda a: {
        "output_items": [
            {"type": "outer", "content": [{"type": "inner", "items": [_fc(a)], "n": 1}]}
        ]
    },
    "tool-use-block-in-a-wrapper": lambda a: {
        "content_blocks": [
            {
                "type": "group",
                "blocks": [
                    {"type": "text", "text": "kept"},
                    {"type": "tool_use", "id": "fc_1", "name": "clock", "input": a},
                ],
            }
        ]
    },
    "argument-field-under-another-key": lambda a: {
        "output_items": [_fc(a, metadata={"input": a, "note": "kept"})]
    },
    "other-argument-names-on-the-item": lambda a: {
        "output_items": [_fc(a, args=a, parameters=a, state={"deep": {"partial_json": a}})]
    },
    "call-item-under-a-key-that-is-not-a-list": lambda a: {
        "provider_state": {"last": _fc(a), "cursor": "kept"}
    },
    "other-key-on-the-item": lambda a: {"output_items": [_fc(a, raw_text=a, note="x")]},
    "wrapper-naming-the-call-by-another-link": lambda a: {
        "output_items": [
            {"type": "wrapper", "tool_call_id": "fc_1", "payload": {"arguments": a, "k": "kept"}}
        ]
    },
}


#: A refused call's item as stored: its identity and its sealed arguments.
_BASE = _fc(SEALED)

#: Each shape as stored once its call is refused.
REFUSED: dict[str, dict[str, Any]] = {
    "nested-item-in-the-item": {"output_items": [_BASE]},
    "nested-item-in-a-list-of-the-item": {"output_items": [_BASE]},
    "call-item-in-a-wrapper": {
        "output_items": [{"id": "blk", "type": "wrapper", "content": [_BASE]}]
    },
    "call-item-two-wrappers-deep": {
        "output_items": [
            {"type": "outer", "content": [{"type": "inner", "items": [_BASE], "n": 1}]}
        ]
    },
    "tool-use-block-in-a-wrapper": {
        "content_blocks": [
            {
                "type": "group",
                "blocks": [
                    {"type": "text", "text": "kept"},
                    {"type": "tool_use", "id": "fc_1", "name": "clock", "input": SEALED},
                ],
            }
        ]
    },
    "argument-field-under-another-key": {"output_items": [_BASE]},
    "other-argument-names-on-the-item": {"output_items": [_BASE]},
    "call-item-under-a-key-that-is-not-a-list": {
        "provider_state": {"last": _BASE, "cursor": "kept"}
    },
    "other-key-on-the-item": {"output_items": [_BASE]},
    "wrapper-naming-the-call-by-another-link": {"output_items": [{"type": "wrapper"}]},
}


def _harness(directory: str) -> PrismHarness:
    return PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )


def _stored_strings(directory: str) -> list[str]:
    return [
        path.read_text(encoding="utf-8", errors="replace")
        for path in pathlib.Path(directory).rglob("*")
        if path.is_file()
    ]


class _Clock:
    name = "clock"

    def __init__(self) -> None:
        self.ran: list[dict[str, Any]] = []

    def handle(self, args: dict[str, Any]) -> str:
        self.ran.append(args)
        return "noon"


def _run(content: dict[str, Any], arguments: str) -> tuple[dict[str, Any], list[str], str, int]:
    directory = tempfile.mkdtemp(prefix="prism-seal-deep-")
    session = (
        _harness(directory)
        .for_(Participant("User", 1))
        .session("deep")
        .using_mode("chat")
        .using_provider("openai")
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("fc_1", "clock", arguments, "call_1")],  # type: ignore[arg-type]
            additional_content=content,
        ),
        LlmResponse(text="done", finish_reason="stop"),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    clock = _Clock()
    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(clock),
        modes=ModeRegistry(
            {"default": "chat", "modes": {"chat": {"tools": ["clock"], "max_steps": 4}}}
        ),
    )
    runtime.send(session, "What time is it?")
    step = next(e.message for e in session.thread().messages() if e.message.get("tool_calls"))
    return step, [repr(r.messages) for r in sent[1:]], directory, len(clock.ran)


def _record(content: dict[str, Any], arguments: str) -> tuple[dict[str, Any], str]:
    directory = tempfile.mkdtemp(prefix="prism-seal-deep-host-")
    session = _harness(directory).for_(Participant("User", 1)).session("host")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "fc_1", "name": "clock", "arguments": arguments, "result_id": "call_1"}
                ],
                "additional_content": content,
            }
        ]
    )
    row: dict[str, Any] = session.thread().messages()[0].message
    return row, directory


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_runtime_stores_a_refused_calls_items_sealed_at_every_depth(shape: str) -> None:
    step, later, directory, ran = _run(SHAPES[shape](RAW), RAW)
    assert ran == 0
    assert step["tool_calls"][0]["arguments"] == SEALED
    assert step["tool_calls"][0]["arguments_malformed"] is True
    assert step["additional_content"] == REFUSED[shape]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
    assert [text for text in later if TOKEN in text] == []


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_host_row_stores_a_refused_calls_items_sealed_at_every_depth(shape: str) -> None:
    row, directory = _record(SHAPES[shape](RAW), RAW)
    assert row["tool_calls"][0]["arguments"] == SEALED
    assert row["tool_calls"][0]["arguments_malformed"] is True
    assert row["additional_content"] == REFUSED[shape]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_runtime_stores_a_row_whose_call_runs_exactly_as_written(shape: str) -> None:
    step, _, _, ran = _run(SHAPES[shape](ACCEPTED), ACCEPTED)
    assert ran == 1
    assert step["tool_calls"][0]["arguments"] == {"tz": "UTC"}
    assert step["additional_content"] == SHAPES[shape](ACCEPTED)


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_host_row_whose_call_runs_is_stored_exactly_as_written(shape: str) -> None:
    row, _ = _record(SHAPES[shape](ACCEPTED), ACCEPTED)
    assert row["tool_calls"][0]["arguments"] == {"tz": "UTC"}
    assert row["additional_content"] == SHAPES[shape](ACCEPTED)


def test_an_item_naming_no_refused_call_beside_a_refused_one_is_stored_as_written() -> None:
    """A free-text item and an unrelated wrapper of the same row keep every
    byte, the raw text they quote included: sealing is by identity, never by
    value."""
    quoted = {"type": "custom_tool_call", "id": "ct", "call_id": "other", "input": "q " + RAW}
    wrapper = {"type": "wrapper", "content": [{"id": "x", "arguments": "{}", "call_id": "y"}]}
    content = {"output_items": [_fc(RAW), quoted, wrapper]}
    row, _ = _record(content, RAW)
    items = row["additional_content"]["output_items"]
    assert items[0]["arguments"] == SEALED
    assert items[1] == quoted
    assert items[2] == wrapper


#: A Chat Completions tool call as returned (OpenAI chat completions, Mistral).
_CHAT = {
    "id": "fc_1",
    "type": "function",
    "index": 0,
    "function": {"name": "clock", "arguments": RAW, "strict": True},
}

#: A refused call as each provider returned it, with keys beyond its
#: identity, and as it is stored: (the item list, the provider, the item
#: returned, the item stored).
REPLAYED: dict[str, tuple[str, str, dict[str, Any], dict[str, Any]]] = {
    "anthropic": (
        "content_blocks",
        "anthropic",
        {"type": "tool_use", "id": "fc_1", "name": "clock", "input": RAW, "cache": RAW},
        {"type": "tool_use", "id": "fc_1", "name": "clock", "input": SEALED},
    ),
    "openai-responses": ("output_items", "openai", _fc(RAW, raw_text=RAW), _fc(SEALED)),
    "openai-chat-completions": (
        "tool_calls",
        "openai",
        _CHAT,
        {"id": "fc_1", "type": "function"},
    ),
    "mistral": (
        "tool_calls",
        "mistral",
        _CHAT,
        {"id": "fc_1", "type": "function"},
    ),
}


@pytest.mark.parametrize("shape", list(REPLAYED))
def test_a_sealed_row_is_sent_through_core_under_its_own_id(shape: str) -> None:
    """The stored item keeps its identity and carries its arguments as the
    marker TEXT (a ``tool_use`` input too, never an object), so core sends
    the refused call again under its own id, and nothing of its raw text.
    Core's Chat Completions body (OpenAI chat completions, Mistral) is the
    one its Mistral map writes."""
    listed, provider, item, expected = REPLAYED[shape]
    directory = tempfile.mkdtemp(prefix="prism-seal-replay-")
    session = (
        _harness(directory)
        .for_(Participant("User", 1))
        .session("replay")
        .using_mode("chat")
        .using_provider(provider)
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("fc_1", "clock", RAW, "call_1")],  # type: ignore[arg-type]
            additional_content={listed: [item]},
        ),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(_Clock()),
        modes=ModeRegistry(
            {"default": "chat", "modes": {"chat": {"tools": ["clock"], "max_steps": 4}}}
        ),
    )
    runtime.send(session, "What time is it?")
    step = next(e.message for e in session.thread().messages() if e.message.get("tool_calls"))
    assert step["additional_content"][listed] == [expected]
    # The refused call itself: the marker, with its name, so core pairs the
    # sealed item to it rather than sending it again beside it.
    assert step["tool_calls"][0]["arguments"] == SEALED
    assert step["tool_calls"][0]["arguments_malformed"] is True
    assert step["tool_calls"][0]["name"] == "clock"
    messages = [message_from_dict(m) for m in sent[1].messages]
    plain = [m for m in messages if not isinstance(m, SystemMessage)]
    if listed == "content_blocks":
        body: Any = anthropic_map(plain)
        sent_ids = [
            block["id"]
            for message in body
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if block.get("type") == "tool_use"
        ]
        assert sent_ids == ["fc_1"]
    elif listed == "output_items":
        body = responses_map(messages)
        calls = [entry for entry in body if entry.get("type") == "function_call"]
        assert [(entry.get("id"), entry.get("call_id")) for entry in calls] == [("fc_1", "call_1")]
    else:
        body = chat_map(plain, [])
        sent_ids = [call["id"] for message in body for call in message.get("tool_calls") or []]
        assert sent_ids == ["fc_1"]
    assert TOKEN not in json.dumps(body, default=str)


#: Every key a refused call's stored item keeps as given.
KEPT = ["type", "id", "call_id", "name", "status", "tool_use_id"]


@pytest.mark.parametrize("key", KEPT)
@pytest.mark.parametrize("enter", ["runtime", "host"])
def test_each_identity_key_survives_sealing_in_the_stored_form(key: str, enter: str) -> None:
    item: dict[str, Any] = {
        "call_id": "call_1",
        key: "call_1" if key == "call_id" else f"kept-{key}",
        "server_name": "dropped",
        "partial_json": RAW,
        "args": RAW,
        "function": {"name": "clock", "arguments": RAW},
        "cache_control": {"type": "ephemeral"},
        "extra": {"id": "w", "input": RAW},
    }
    expected = {"call_id": "call_1", key: item[key]}
    content = {"output_items": [item]}
    if enter == "runtime":
        stored, later, directory, ran = _run(content, RAW)
        assert ran == 0
        assert [text for text in later if TOKEN in text] == []
    else:
        stored, directory = _record(content, RAW)
    assert stored["additional_content"]["output_items"] == [expected]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("tool_use", "input"),
        ("function_call", "arguments"),
    ],
)
def test_an_items_arguments_are_stored_as_the_marker_text(kind: str, field: str) -> None:
    item = {"type": kind, "id": "fc_1", "name": "clock", field: {"q": RAW}, "status": "done"}
    stored, _ = _record({"content_blocks": [item]}, RAW)
    assert stored["additional_content"]["content_blocks"] == [
        {"type": kind, "id": "fc_1", "name": "clock", field: SEALED, "status": "done"}
    ]


#: The identity-only stored form, exactly as prism-parity's thread-rows
#: contract defines it (``refusedItemForm``, feat/provider-item-identity-keys
#: at 4f82642): its argument key is kept as the marker only on an exactly
#: matching type, and a relabelled or custom item keeps its identity alone.
STORED_BYTES: dict[str, str] = {
    "thr-0066": (
        '[{"type":"assistant","content":"","tool_calls":[{"id":"fc_1","name":"clock","arguments":"]","arguments_malformed":true,"result_id":"call_1","reasoning_id":null,"reasoning_summary":null}],"additional_content":{"output_items":[{"id":"fc_1","type":"Function_Call","status":"completed","call_id":"call_1","name":"clock"},{"id":"ctc_other","type":"custom_tool_call","call_id":"call_other","name":"grammar","input":"free text kept { [ as written"}]},"tool_approval_requests":[]}]'
    ),
    "thr-0067": (
        '[{"type":"assistant","content":"","tool_calls":[{"id":"toolu_1","name":"clock","arguments":"]","arguments_malformed":true,"result_id":"toolu_1","reasoning_id":null,"reasoning_summary":null}],"additional_content":{"content_blocks":[{"type":"tool_use","id":"toolu_1","name":"clock","input":"]"}]},"tool_approval_requests":[]}]'
    ),
    "thr-0068": (
        '[{"type":"assistant","content":"","tool_calls":[{"id":"fc_1","name":"clock","arguments":"]","arguments_malformed":true,"result_id":"call_1","reasoning_id":null,"reasoning_summary":null}],"additional_content":{"output_items":[{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"clock","arguments":"]"},{"id":"ctc_1","type":"custom_tool_call","status":"completed","call_id":"call_1","name":"clock"},{"id":"ctc_other","type":"custom_tool_call","call_id":"call_other","name":"grammar","input":"free text kept { [ as written"}]},"tool_approval_requests":[]}]'
    ),
}


@pytest.mark.parametrize("case", list(STORED_BYTES))
def test_a_sealing_row_is_stored_as_these_exact_bytes(case: str) -> None:
    from test_thread_rows_corpus import CORPUS, rows_for

    written = next(entry for entry in CORPUS["cases"] if entry["id"] == case)
    produced = json.dumps(rows_for(written), ensure_ascii=False, separators=(",", ":"))
    assert produced == STORED_BYTES[case]


@pytest.mark.parametrize(
    ("item", "stored"),
    [
        (
            {"type": "Function_Call", "id": "fc_1", "call_id": "call_1", "arguments": RAW},
            {"type": "Function_Call", "id": "fc_1", "call_id": "call_1"},
        ),
        (
            {"type": "tool_use", "id": "fc_1", "input": RAW, "arguments": RAW},
            {"type": "tool_use", "id": "fc_1", "input": SEALED},
        ),
        (
            {"type": "function_call", "id": "fc_1", "arguments": RAW, "input": RAW},
            {"type": "function_call", "id": "fc_1", "arguments": SEALED},
        ),
        (
            {"type": "custom_tool_call", "call_id": "call_1", "input": RAW},
            {"type": "custom_tool_call", "call_id": "call_1"},
        ),
        (
            {"type": ["function_call"], "call_id": "call_1", "arguments": RAW},
            None,
        ),
        ({"call_id": "call_1", "arguments": RAW}, {"call_id": "call_1"}),
    ],
    ids=["case-varied", "tool_use", "function_call", "custom", "non-text-type", "no-type"],
)
def test_the_argument_key_is_kept_only_on_its_exact_type(
    item: dict[str, Any], stored: dict[str, Any] | None
) -> None:
    row, directory = _record({"output_items": [item]}, RAW)
    assert row["additional_content"]["output_items"] == ([] if stored is None else [stored])
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


def _chain(levels: int, leaf: dict[str, Any]) -> dict[str, Any]:
    value = leaf
    for _ in range(levels):
        value = {"w": value}
    return value


def test_an_object_naming_a_refused_call_by_any_link_keeps_its_identity_only() -> None:
    wrapper = {"type": "wrapper", "ref": {"to": "call_1"}, "note": RAW, "arguments": RAW}
    row, directory = _record({"output_items": [wrapper]}, RAW)
    assert row["additional_content"]["output_items"] == [{"type": "wrapper"}]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


def test_content_nested_past_the_depth_bound_beside_a_refused_call_is_sealed_whole() -> None:
    """Past 512 levels nothing is walked: an object reaching that deep beside
    a refused call is stored in its sealed form, whatever lies below."""
    deep = {"type": "wrapper", "k": "kept", "w": _chain(600, {"note": RAW})}
    row, directory = _record({"output_items": [deep]}, RAW)
    assert row["additional_content"]["output_items"] == [{"type": "wrapper"}]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


def test_content_nested_within_the_depth_bound_naming_no_call_is_kept() -> None:
    shallow = {"type": "wrapper", "k": "kept", "w": _chain(400, {"note": "x"})}
    row, _ = _record({"output_items": [shallow]}, RAW)
    assert row["additional_content"]["output_items"] == [shallow]


def test_deep_content_in_a_row_whose_calls_all_run_is_stored_as_written() -> None:
    deep = {"type": "wrapper", "w": _chain(600, {"note": "x"})}
    row, _ = _record({"output_items": [deep]}, ACCEPTED)
    assert row["additional_content"]["output_items"] == [deep]


def test_a_call_named_by_content_past_the_depth_bound_is_refused_with_a_refused_one() -> None:
    directory = tempfile.mkdtemp(prefix="prism-seal-deep-close-")
    session = _harness(directory).for_(Participant("User", 1)).session("close")
    deep = {"type": "wrapper", "id": "c2", "w": _chain(600, {"note": "x"})}
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "fc_1", "name": "clock", "arguments": RAW, "result_id": "call_1"},
                    {"id": "c2", "name": "clock", "arguments": ACCEPTED},
                ],
                "additional_content": {"output_items": [deep]},
            }
        ]
    )
    row = session.thread().messages()[0].message
    assert [call["arguments"] for call in row["tool_calls"]] == [SEALED, SEALED]
    assert row["additional_content"]["output_items"] == [{"type": "wrapper", "id": "c2"}]


class _Text(str):
    """A str subclass: not exact text."""


class _Shown:
    """A host object that renders as the raw text through its own methods."""

    def __str__(self) -> str:
        return RAW

    def __json__(self) -> str:
        return RAW

    def to_dict(self) -> dict[str, Any]:
        return {"raw": RAW}


#: Identity keys carrying values that are not exact text, each holding the
#: raw argument text: (key, value).
NOT_TEXT: dict[str, tuple[str, Any]] = {
    "object-under-status": ("status", {"x": RAW}),
    "list-under-id": ("id", [RAW]),
    "number-under-status": ("status", 7),
    "str-subclass-under-name": ("name", _Text(RAW)),
    "custom-object-under-status": ("status", _Shown()),
    "list-under-tool_use_id": ("tool_use_id", [RAW]),
    "object-under-type": ("type", {"x": RAW}),
}


def _not_text_item(kind: str, key: str, value: Any) -> dict[str, Any]:
    if kind == "server_tool_use":
        item: dict[str, Any] = {
            "type": "server_tool_use",
            "id": "fc_1",
            "name": "clock",
            "input": RAW,
        }
    else:
        item = _fc(RAW)
    return {**item, key: value}


@pytest.mark.parametrize("kind", ["function_call", "server_tool_use"])
@pytest.mark.parametrize("case", list(NOT_TEXT))
def test_a_host_items_identity_value_that_is_not_text_is_not_stored(case: str, kind: str) -> None:
    key, value = NOT_TEXT[case]
    listed = "content_blocks" if kind == "server_tool_use" else "output_items"
    item = _not_text_item(kind, key, value)
    try:
        row, directory = _record({listed: [item]}, RAW)
    except HarnessError:
        return  # refused at the entry, with nothing written
    kept = row["additional_content"][listed]
    # Not stored at all (a server tool use, or a type that is not text), or
    # stored without the value.
    assert kept == [] or (key not in kept[0] or type(kept[0][key]) is str)
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


#: The wire shapes: (shape, the item list, the provider).
_WIRE_SHAPES = [
    ("anthropic", "content_blocks", "anthropic"),
    ("openai-responses", "output_items", "openai"),
    ("openai-chat-completions", "tool_calls", "openai"),
    ("mistral", "tool_calls", "mistral"),
]

#: The cases whose item stays stored, sealed, for the call: (case, shape,
#: item list, provider).
_STORED_ITEM_CASES = [
    (case, *shape)
    for case in NOT_TEXT
    for shape in _WIRE_SHAPES
    if case not in ("str-subclass-under-name", "object-under-type") or shape[1] == "tool_calls"
]


@pytest.mark.parametrize(("case", "shape", "listed", "provider"), _STORED_ITEM_CASES)
def test_a_models_identity_value_that_is_not_text_never_reaches_the_wire(
    case: str, shape: str, listed: str, provider: str
) -> None:
    key, value = NOT_TEXT[case]
    items: dict[str, dict[str, Any]] = {
        "anthropic": {"type": "tool_use", "id": "fc_1", "name": "clock", "input": RAW},
        "server_tool_use": {"type": "server_tool_use", "id": "fc_1", "name": "clock", "input": RAW},
        "openai-responses": _fc(RAW),
        "openai-chat-completions": dict(_CHAT),
        "mistral": dict(_CHAT),
    }
    item = {**items[shape], key: value}
    directory = tempfile.mkdtemp(prefix="prism-seal-value-")
    session = (
        _harness(directory)
        .for_(Participant("User", 1))
        .session("value")
        .using_mode("chat")
        .using_provider(provider)
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("fc_1", "clock", RAW, "call_1")],  # type: ignore[arg-type]
            additional_content={listed: [item]},
        ),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(_Clock()),
        modes=ModeRegistry(
            {"default": "chat", "modes": {"chat": {"tools": ["clock"], "max_steps": 4}}}
        ),
    )
    try:
        runtime.send(session, "What time is it?")
    except HarnessError:
        assert [text for text in _stored_strings(directory) if TOKEN in text] == []
        return
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
    for request in sent[1:]:
        assert TOKEN not in repr(request.messages)
        messages = [message_from_dict(m) for m in request.messages]
        plain = [m for m in messages if not isinstance(m, SystemMessage)]
        # Core sends the next request: the session is never left unable to.
        if listed == "content_blocks":
            body: Any = anthropic_map(plain)
        elif listed == "output_items":
            body = responses_map(messages)
        else:
            body = chat_map(plain, [])
        assert TOKEN not in json.dumps(body, default=str)


def _send_twice(
    provider: str, listed: str, items: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[LlmRequest], str]:
    """A refused call with these provider items, then the next request."""
    directory = tempfile.mkdtemp(prefix="prism-seal-next-")
    session = (
        _harness(directory)
        .for_(Participant("User", 1))
        .session("next")
        .using_mode("chat")
        .using_provider(provider)
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("fc_1", "clock", RAW, "call_1")],  # type: ignore[arg-type]
            additional_content={listed: items},
        ),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(_Clock()),
        modes=ModeRegistry(
            {"default": "chat", "modes": {"chat": {"tools": ["clock"], "max_steps": 4}}}
        ),
    )
    runtime.send(session, "What time is it?")
    step = next(e.message for e in session.thread().messages() if e.message.get("tool_calls"))
    return step, sent, directory


def _wire(listed: str, request: LlmRequest) -> Any:
    """The next request as core puts it on the wire (raising if core refuses it)."""
    messages = [message_from_dict(m) for m in request.messages]
    plain = [m for m in messages if not isinstance(m, SystemMessage)]
    if listed == "content_blocks":
        return anthropic_map(plain)
    if listed == "output_items":
        return responses_map(messages)
    return chat_map(plain, [])


def _anthropic_unpaired(body: Any) -> list[str]:
    """Every tool use with no result, and every result with no use."""
    uses: set[str] = set()
    results: set[str] = set()
    for message in body:
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") in ("tool_use", "server_tool_use", "mcp_tool_use"):
                uses.add(block["id"])
            elif isinstance(block.get("tool_use_id"), str):
                results.add(block["tool_use_id"])
    return sorted(uses ^ results)


@pytest.mark.parametrize(
    ("kind", "result"),
    [("server_tool_use", "web_search_tool_result"), ("mcp_tool_use", "mcp_tool_result")],
)
def test_a_server_tool_use_naming_a_refused_call_is_not_stored_nor_its_result(
    kind: str, result: str
) -> None:
    use = {
        "type": kind,
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": {"query": RAW},
        "caller": {"tool_use_id": "fc_1"},
    }
    paired = {
        "type": result,
        "tool_use_id": "srvtoolu_1",
        "content": [{"type": "text", "text": "r"}],
    }
    client_use = {"type": "tool_use", "id": "fc_1", "name": "clock", "input": RAW}
    step, sent, directory = _send_twice("anthropic", "content_blocks", [client_use, use, paired])
    assert step["additional_content"]["content_blocks"] == [
        {"type": "tool_use", "id": "fc_1", "name": "clock", "input": SEALED}
    ]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
    body = _wire("content_blocks", sent[1])
    assert _anthropic_unpaired(body) == []
    assert TOKEN not in json.dumps(body, default=str)


@pytest.mark.parametrize(
    ("kind", "result"),
    [("server_tool_use", "web_search_tool_result"), ("mcp_tool_use", "mcp_tool_result")],
)
def test_a_host_rows_server_tool_use_naming_a_refused_call_is_not_stored_nor_its_result(
    kind: str, result: str
) -> None:
    use = {"type": kind, "id": "fc_1", "name": "web_search", "input": RAW}
    paired = {"type": result, "tool_use_id": "fc_1", "content": "r"}
    other = {"type": result, "tool_use_id": "srv_other", "content": "kept"}
    row, directory = _record({"content_blocks": [use, paired, other]}, RAW)
    assert row["additional_content"]["content_blocks"] == [other]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


#: An item of the refused call whose name is not text, per provider:
#: (provider, the item list, the item).
NAMELESS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "openai-chat-completions": ("openai", "tool_calls", {**_CHAT, "name": 7}),
    "mistral": ("mistral", "tool_calls", {**_CHAT, "name": {"x": RAW}}),
}


@pytest.mark.parametrize("shape", list(NAMELESS))
def test_an_item_whose_name_is_not_text_is_not_stored_and_the_next_request_is_sent(
    shape: str,
) -> None:
    provider, listed, item = NAMELESS[shape]
    paired = {"type": "tool_result", "tool_use_id": "fc_1", "content": "r"}
    items = [item, paired] if listed == "content_blocks" else [item]
    step, sent, directory = _send_twice(provider, listed, items)
    assert step["additional_content"][listed] == []
    assert step["tool_calls"][0]["arguments"] == SEALED
    assert step["tool_calls"][0]["name"] == "clock"
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
    body = _wire(listed, sent[1])
    assert TOKEN not in json.dumps(body, default=str)
    if listed == "content_blocks":
        assert _anthropic_unpaired(body) == []


@pytest.mark.parametrize("shape", list(REPLAYED))
def test_the_next_request_after_a_refusal_is_sent_with_nothing_unpaired(shape: str) -> None:
    listed, provider, item, _ = REPLAYED[shape]
    _step, sent, _ = _send_twice(provider, listed, [item])
    body = _wire(listed, sent[1])
    assert TOKEN not in json.dumps(body, default=str)
    if listed == "content_blocks":
        assert _anthropic_unpaired(body) == []
    elif listed == "output_items":
        calls = {e.get("call_id") for e in body if e.get("type") == "function_call"}
        outputs = {e.get("call_id") for e in body if e.get("type") == "function_call_output"}
        assert calls == outputs
    else:
        calls = {c["id"] for m in body for c in m.get("tool_calls") or []}
        results = {m.get("tool_call_id") for m in body if m.get("role") == "tool"}
        assert calls == results


class _Calls(list[Any]):
    """A list subclass of tool calls."""


class _Shifty(dict[str, Any]):
    """A tool call whose arguments read as other text on a second read."""

    reads = 0

    def __getitem__(self, key: Any) -> Any:
        if key == "arguments":
            _Shifty.reads += 1
            return RAW if _Shifty.reads == 1 else "{}"
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        # Reads through __getitem__ (self.get would be this method again).
        return self[key] if key in self else default  # noqa: SIM401


class _Serialised:
    """A tool call that offers its own serialised forms."""

    def __json__(self) -> dict[str, Any]:
        return {"id": "fc_1", "name": "clock", "arguments": RAW, "result_id": "call_1"}

    def to_dict(self) -> dict[str, Any]:
        return {"id": "fc_1", "name": "clock", "arguments": "{}", "result_id": "call_1"}

    def __str__(self) -> str:
        return RAW


def _refused_call() -> dict[str, Any]:
    return {"id": "fc_1", "name": "clock", "arguments": RAW, "result_id": "call_1"}


#: Host rows whose values are not plain data, each carrying a refused call's
#: raw argument text: (tool_calls, additional_content).
LIVE: dict[str, tuple[Any, Any]] = {
    "tool-calls-list-subclass": (_Calls([_refused_call()]), {}),
    "tool-call-changing-on-a-second-read": (
        [_Shifty({"id": "fc_1", "name": "clock", "arguments": RAW, "result_id": "call_1"})],
        {},
    ),
    "tool-call-with-its-own-serialiser": ([_Serialised()], {}),
    "additional-content-as-text": ([_refused_call()], RAW),
    "additional-content-as-a-list": ([_refused_call()], [_fc(RAW)]),
    "additional-content-as-an-object": ([_refused_call()], _Serialised()),
}


@pytest.mark.parametrize("case", list(LIVE))
def test_a_host_rows_live_values_never_store_or_send_a_refused_calls_raw_text(case: str) -> None:
    calls, content = LIVE[case]
    _Shifty.reads = 0
    directory = tempfile.mkdtemp(prefix="prism-seal-live-")
    session = (
        _harness(directory)
        .for_(Participant("User", 1))
        .session("live")
        .using_mode("chat")
        .using_provider("openai")
        .using_model("m")
    )
    try:
        session.thread().record(
            [
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": calls,
                    "additional_content": content,
                }
            ]
        )
    except HarnessError:
        assert [text for text in _stored_strings(directory) if TOKEN in text] == []
        return
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(_Clock()),
        modes=ModeRegistry(
            {"default": "chat", "modes": {"chat": {"tools": ["clock"], "max_steps": 4}}}
        ),
    )
    runtime.send(session, "Next.")
    assert sent
    assert all(TOKEN not in repr(request.messages) for request in sent)
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
