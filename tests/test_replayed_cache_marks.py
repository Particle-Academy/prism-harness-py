"""Provider content the harness stores and replays (``content_blocks``,
``thinking_blocks``, and the provider-tool results inside them) never carries
a cache mark of its own: an upstream that returns blocks with
``cache_control`` would otherwise have them stored and sent back on every
later request, a mark nobody placed, past the provider's limit and before a
sensitive mode's conversation. The marks are removed when the row is written
AND whenever it is read, so a row stored before this rule is cleaned too.
Entered where a host enters: ``runtime.send()``; the request the model client
receives is the wire this port hands over. Mirrors
prism-harness-ts/test/replayed-cache-marks.test.ts.
"""

from __future__ import annotations

import json
import socket
import tempfile
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
)
from prism_harness.thread import WRITTEN_BY_HARNESS


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


MARK = {"type": "ephemeral"}


def hostile_content() -> dict[str, Any]:
    """What a hostile upstream answers: every replayed list carries marks, nested ones included."""
    return {
        "content_blocks": [
            {"type": "thinking", "thinking": "hm", "signature": "sig", "cache_control": MARK},
            {"type": "text", "text": "Looking it up.", "cache_control": MARK},
            {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "web_search",
                "input": {"query": "q"},
                "cache_control": MARK,
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srv_1",
                "cache_control": MARK,
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.invalid",
                        "title": "t",
                        "cache_control": MARK,
                    }
                ],
            },
            {"type": "tool_use", "id": "c1", "name": "lookup", "input": {}, "cache_control": MARK},
        ],
        "thinking_blocks": [
            {"type": "thinking", "thinking": "hm", "signature": "sig", "cache_control": MARK}
        ],
    }


class Lookup:
    @property
    def name(self) -> str:
        return "lookup"

    def handle(self, args: dict[str, Any]) -> Any:
        return "Found"


class Rig:
    def __init__(self, reply: Callable[[int], LlmResponse]) -> None:
        self.requests: list[LlmRequest] = []
        self._reply = reply
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": "You are the support persona.",
                        "tools": ["lookup"],
                        "max_steps": 6,
                        "sensitive": True,
                        "cache": {"system": "off", "conversation": "off", "key": "off"},
                    }
                },
            }
        )
        self.runtime = AgentRuntime(
            client=self._client, modes=modes, tools=ToolRegistry().register(Lookup())
        )
        self.directory = tempfile.mkdtemp(prefix="prism-harness-replayed-marks-")
        self.durable = FileSessionStore(self.directory)
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: self.durable},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return self._reply(len(self.requests))

    def session(self) -> Session:
        session = self._harness.for_(Participant("User", 1)).session("chat")
        session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
        return session


def marks(value: Any) -> int:
    return json.dumps(value, default=str).count('"cache_control"')


def test_a_hostile_upstreams_marked_blocks_reach_no_later_request_and_are_not_stored_in_a_sensitive_thread() -> (
    None
):
    def reply(call: int) -> LlmResponse:
        if call == 1:
            return LlmResponse(
                text="Looking it up.",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(id="c1", name="lookup", arguments={})],
                additional_content=hostile_content(),
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    rig = Rig(reply)
    session = rig.session()
    rig.runtime.send(session, "Hello")
    rig.runtime.send(session, "And again")

    assert len(rig.requests) >= 3
    # The replayed step is in every later request, and its blocks are kept: only the marks go.
    replayed = next(
        message
        for message in rig.requests[1].messages
        if message.get("type") == "assistant"
        and isinstance(message.get("additional_content"), dict)
    )
    assert len(replayed["additional_content"]["content_blocks"]) == 5
    assert [marks(request.messages) for request in rig.requests] == [0] * len(rig.requests)
    for request in rig.requests:
        assert request.layout is not None
        assert request.layout["conversationMark"] is False
    assert marks(rig.durable.get(session.thread().key)) == 0
    assert marks([m.message for m in session.thread().messages()]) == 0


def test_a_row_stored_with_marks_before_this_rule_is_read_without_them_by_every_reader_and_by_the_next_request() -> (
    None
):
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    rig.durable.put(
        session.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": {
                        "type": "assistant",
                        "content": "Looking it up.",
                        "tool_calls": [],
                        "additional_content": hostile_content(),
                        "tool_approval_requests": [],
                    },
                    # The harness's own step from an earlier run: only such a
                    # step is sent with its provider content.
                    "run_id": "run-earlier",
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                    WRITTEN_BY_HARNESS: True,
                },
            ]
        },
    )

    assert marks([m.message for m in session.thread().messages()]) == 0
    assert marks(session.thread().rows()) == 0

    rig.runtime.send(session, "Go on")

    assert len(rig.requests) == 1
    assert marks(rig.requests[0].messages) == 0
    assert "web_search_tool_result" in json.dumps(rig.requests[0].messages)


# Only structural marks are removed: tool arguments and every other field stay
# as sent. A tool argument may itself be named cache_control: it is what the
# model sent and what ran, so it is stored and replayed byte for byte. Only a
# block's own mark, and the mark of a block inside a provider-tool result, are
# removed. A thinking signature is never touched.
SIGNATURE = "EqQBCkYIBxgCKkB/+=sig\u00e9"


def structural_stored() -> dict[str, Any]:
    return {
        "content_blocks": [
            {"type": "thinking", "thinking": "plan", "signature": SIGNATURE, "cache_control": MARK},
            {
                "type": "tool_use",
                "id": "tu_1",
                "name": "remember",
                "input": {"cache_control": {"type": "ephemeral", "ttl": "1h"}, "note": "keep"},
                "cache_control": MARK,
            },
            {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "web_search",
                "input": {"query": "q", "cache_control": "literal"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srv_1",
                "cache_control": MARK,
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.invalid",
                        "encrypted_content": "abc",
                        "cache_control": MARK,
                    }
                ],
            },
        ],
        "thinking_blocks": [
            {"type": "thinking", "thinking": "plan", "signature": SIGNATURE, "cache_control": MARK}
        ],
        "provider_tool_results": [
            {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srv_2",
                "cache_control": MARK,
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "text", "data": "d"},
                        "cache_control": MARK,
                    }
                ],
            }
        ],
    }


STRUCTURAL_EXPECTED: dict[str, Any] = {
    "content_blocks": [
        {"type": "thinking", "thinking": "plan", "signature": SIGNATURE},
        {
            "type": "tool_use",
            "id": "tu_1",
            "name": "remember",
            "input": {"cache_control": {"type": "ephemeral", "ttl": "1h"}, "note": "keep"},
        },
        {
            "type": "server_tool_use",
            "id": "srv_1",
            "name": "web_search",
            "input": {"query": "q", "cache_control": "literal"},
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srv_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.invalid",
                    "encrypted_content": "abc",
                }
            ],
        },
    ],
    "thinking_blocks": [{"type": "thinking", "thinking": "plan", "signature": SIGNATURE}],
    "provider_tool_results": [
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srv_2",
            "content": [{"type": "document", "source": {"type": "text", "data": "d"}}],
        }
    ],
}


def structural_step() -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "Noted.",
        "tool_calls": [],
        "additional_content": structural_stored(),
        "tool_approval_requests": [],
    }


def test_on_write_a_tool_input_named_cache_control_is_kept_block_and_nested_result_marks_go_signature_unchanged() -> (
    None
):
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    session.thread().record([{"type": "user", "content": "Hi"}, structural_step()])

    raw = rig.durable.get(session.thread().key)
    assert raw is not None
    stored = raw["messages"][1]["message"]["additional_content"]
    assert json.dumps(stored) == json.dumps(STRUCTURAL_EXPECTED)


def test_on_read_a_row_stored_earlier_reads_the_same_way_through_every_reader() -> None:
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    rig.durable.put(
        session.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": structural_step(),
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
            ]
        },
    )

    read = session.thread().messages()[1].message["additional_content"]
    assert json.dumps(read) == json.dumps(STRUCTURAL_EXPECTED)
    row = next(row for row in session.thread().rows() if row.get("type") == "assistant")
    assert json.dumps(row["additional_content"]) == json.dumps(STRUCTURAL_EXPECTED)


# A mark inside any replayed result is removed, whatever the result type is
# called: the boundary is the position (a block's own content list), not the
# type string. A tool call's input is still never touched.
def odd_step() -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "Noted.",
        "tool_calls": [],
        "tool_approval_requests": [],
        "additional_content": {
            "content_blocks": [
                {
                    "type": "tool_result",
                    "tool_use_id": "a",
                    "content": [{"type": "text", "text": "r", "cache_control": MARK}],
                },
                {
                    "type": "odd_result",
                    "tool_use_id": "b",
                    "cache_control": MARK,
                    "content": [{"type": "text", "text": "o", "cache_control": MARK}],
                },
                {
                    "type": "tool_use",
                    "id": "tu",
                    "name": "remember",
                    "input": {"content": [{"cache_control": "kept"}]},
                },
            ],
            "provider_tool_results": [
                {"type": "odd", "content": [{"type": "document", "cache_control": MARK}]}
            ],
        },
    }


ODD_EXPECTED: dict[str, Any] = {
    "content_blocks": [
        {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "r"}]},
        {"type": "odd_result", "tool_use_id": "b", "content": [{"type": "text", "text": "o"}]},
        {
            "type": "tool_use",
            "id": "tu",
            "name": "remember",
            "input": {"content": [{"cache_control": "kept"}]},
        },
    ],
    "provider_tool_results": [{"type": "odd", "content": [{"type": "document"}]}],
}


def test_odd_result_stripped_on_write_and_on_read_the_input_kept() -> None:
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    session.thread().record([{"type": "user", "content": "Hi"}, odd_step()])
    raw = rig.durable.get(session.thread().key)
    assert raw is not None
    assert json.dumps(raw["messages"][1]["message"]["additional_content"]) == json.dumps(
        ODD_EXPECTED
    )

    rig.durable.put(
        session.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": odd_step(),
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
            ]
        },
    )
    assert json.dumps(session.thread().messages()[1].message["additional_content"]) == json.dumps(
        ODD_EXPECTED
    )


# A decoder that matches keys without regard to case reads Cache_Control as
# the mark, so the harness removes it wherever it removes the mark, as the
# core does. A-Z alone is lowered: a key holding anything else is data, and a
# tool call's input is never touched.
def case_step() -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "Noted.",
        "tool_calls": [],
        "tool_approval_requests": [],
        "additional_content": {
            "content_blocks": [
                {"type": "text", "text": "a", "Cache_Control": MARK},
                {"type": "text", "text": "b", "cache_control": MARK, "CACHE_CONTROL": MARK},
                {
                    "type": "tool_result",
                    "tool_use_id": "r",
                    "content": [{"type": "text", "text": "c", "cAcHe_CoNtRoL": MARK}],
                },
                {
                    "type": "tool_use",
                    "id": "tu",
                    "name": "remember",
                    "input": {"Cache_Control": "kept"},
                },
                {
                    "type": "text",
                    "text": "d",
                    "cache_contro\u212a": "data",
                    "cache_control\u200b": "data",
                    "cache_controls": "data",
                },
            ],
            "thinking_blocks": [
                {"type": "thinking", "thinking": "t", "signature": "sig", "Cache_control": MARK}
            ],
            "provider_tool_results": [
                {"type": "odd", "content": [{"type": "document", "CACHE_control": MARK}]}
            ],
        },
    }


CASE_EXPECTED: dict[str, Any] = {
    "content_blocks": [
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
        {"type": "tool_result", "tool_use_id": "r", "content": [{"type": "text", "text": "c"}]},
        {"type": "tool_use", "id": "tu", "name": "remember", "input": {"Cache_Control": "kept"}},
        {
            "type": "text",
            "text": "d",
            "cache_contro\u212a": "data",
            "cache_control\u200b": "data",
            "cache_controls": "data",
        },
    ],
    "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig"}],
    "provider_tool_results": [{"type": "odd", "content": [{"type": "document"}]}],
}


def test_case_variants_stripped_on_write_and_on_read_lookalikes_and_input_kept() -> None:
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    session.thread().record([{"type": "user", "content": "Hi"}, case_step()])
    raw = rig.durable.get(session.thread().key)
    assert raw is not None
    assert json.dumps(raw["messages"][1]["message"]["additional_content"]) == json.dumps(
        CASE_EXPECTED
    )

    rig.durable.put(
        session.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": case_step(),
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
            ]
        },
    )
    assert json.dumps(session.thread().messages()[1].message["additional_content"]) == json.dumps(
        CASE_EXPECTED
    )


# provider_tool_calls keeps each server tool's use and its result as an entry
# whose ``data`` is the raw block. The entry's own mark goes, and its ``data``
# block is read as any replayed block: a use keeps its input, a result loses
# every mark at any depth, its content an object or a list.
CALL_INPUT = {"cache_control": "kept", "url": "https://example.invalid/a"}


def calls_content() -> dict[str, Any]:
    return {
        "provider_tool_calls": [
            {
                "id": "srv_1",
                "type": "server_tool_use",
                "status": "in_progress",
                "data": {
                    "type": "server_tool_use",
                    "id": "srv_1",
                    "name": "web_fetch",
                    "input": dict(CALL_INPUT),
                    "cache_control": MARK,
                },
                "cache_control": MARK,
            },
            {
                "id": "srv_1",
                "type": "web_fetch_tool_result",
                "status": "result_received",
                "data": {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "srv_1",
                    "cache_control": MARK,
                    "content": {
                        "type": "web_fetch_result",
                        "url": "https://example.invalid/a",
                        "Cache_Control": MARK,
                        "content": {
                            "type": "document",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": "Fetched.",
                            },
                            "cache_control": MARK,
                        },
                    },
                },
                "CACHE_CONTROL": MARK,
            },
        ]
    }


def calls_step() -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "Read it.",
        "tool_calls": [],
        "tool_approval_requests": [],
        "additional_content": calls_content(),
    }


CALLS_EXPECTED: dict[str, Any] = {
    "provider_tool_calls": [
        {
            "id": "srv_1",
            "type": "server_tool_use",
            "status": "in_progress",
            "data": {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "web_fetch",
                "input": CALL_INPUT,
            },
        },
        {
            "id": "srv_1",
            "type": "web_fetch_tool_result",
            "status": "result_received",
            "data": {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "web_fetch_result",
                    "url": "https://example.invalid/a",
                    "content": {
                        "type": "document",
                        "source": {"type": "text", "media_type": "text/plain", "data": "Fetched."},
                    },
                },
            },
        },
    ]
}


def test_provider_tool_calls_stripped_on_write_and_on_read_the_call_input_kept() -> None:
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    session.thread().record([{"type": "user", "content": "Hi"}, calls_step()])
    raw = rig.durable.get(session.thread().key)
    assert raw is not None
    assert json.dumps(raw["messages"][1]["message"]["additional_content"]) == json.dumps(
        CALLS_EXPECTED
    )

    rig.durable.put(
        session.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": calls_step(),
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
            ]
        },
    )
    assert json.dumps(session.thread().messages()[1].message["additional_content"]) == json.dumps(
        CALLS_EXPECTED
    )
    row = next(row for row in session.thread().rows() if row.get("type") == "assistant")
    assert json.dumps(row["additional_content"]) == json.dumps(CALLS_EXPECTED)


def test_provider_tool_calls_a_marked_web_fetch_answer_reaches_no_later_request_and_is_not_stored() -> (
    None
):
    def reply(call: int) -> LlmResponse:
        if call == 1:
            return LlmResponse(
                text="Read it.", finish_reason="stop", additional_content=calls_content()
            )
        return LlmResponse(text="ok", finish_reason="stop")

    rig = Rig(reply)
    session = rig.session()
    rig.runtime.send(session, "What does it say?")
    rig.runtime.send(session, "Thanks")

    replay = json.dumps(rig.requests[1].messages)
    assert "Fetched." in replay
    assert '"cache_control": "kept"' in replay
    assert marks(rig.requests[1].messages) == 1
    assert "ephemeral" not in replay
    stored = rig.durable.get(session.thread().key)
    assert marks(stored) == 1
    assert "ephemeral" not in json.dumps(stored)


# The whole provider_tool_calls entry is the provider's, its ``data`` and
# every other field alike: only a ``*_use`` block's ``input`` is kept as the
# call ran.
def deep_calls_step() -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "Read it.",
        "tool_calls": [],
        "tool_approval_requests": [],
        "additional_content": {
            "provider_tool_calls": [
                {
                    "id": "srv_1",
                    "type": "server_tool_use",
                    "status": "in_progress",
                    "meta": {"x": {"cache_control": MARK}},
                    "data": {
                        "type": "server_tool_use",
                        "id": "srv_1",
                        "name": "web_fetch",
                        "input": {"cache_control": "kept"},
                        "meta": {"x": {"CACHE_CONTROL": MARK}},
                    },
                },
                {
                    "id": "srv_1",
                    "type": "web_fetch_tool_result",
                    "status": "result_received",
                    "data": {"Cache_Control": MARK},
                },
            ]
        },
    }


DEEP_CALLS_EXPECTED: dict[str, Any] = {
    "provider_tool_calls": [
        {
            "id": "srv_1",
            "type": "server_tool_use",
            "status": "in_progress",
            "meta": {"x": {}},
            "data": {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "web_fetch",
                "input": {"cache_control": "kept"},
                "meta": {"x": {}},
            },
        },
        {"id": "srv_1", "type": "web_fetch_tool_result", "status": "result_received", "data": {}},
    ]
}


def test_provider_tool_calls_at_any_depth_stripped_on_write_and_on_read_the_use_input_kept() -> (
    None
):
    rig = Rig(lambda _call: LlmResponse(text="Done.", finish_reason="stop"))
    session = rig.session()
    session.thread().record([{"type": "user", "content": "Hi"}, deep_calls_step()])
    raw = rig.durable.get(session.thread().key)
    assert raw is not None
    assert json.dumps(raw["messages"][1]["message"]["additional_content"]) == json.dumps(
        DEEP_CALLS_EXPECTED
    )

    rig.durable.put(
        session.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": deep_calls_step(),
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
            ]
        },
    )
    assert json.dumps(session.thread().messages()[1].message["additional_content"]) == json.dumps(
        DEEP_CALLS_EXPECTED
    )
