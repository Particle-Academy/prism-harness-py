"""Provider tools (server tools such as Anthropic's web_fetch) on a mode, and a
run's narrowing of them. OFF unless a mode declares them; the mode's list is
the only allow-list; a run may narrow it and never add to it. Entered where a
host enters (``runtime.send``) and read off the request the model client
receives. Mirrors the PHP reference's tests/ModeProviderToolsTest.php.
"""

from __future__ import annotations

import json
import math
import socket
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentMode,
    AgentRuntime,
    FileSessionStore,
    HarnessError,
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


WEB_FETCH: dict[str, Any] = {
    "type": "web_fetch_20250910",
    "name": "web_fetch",
    "options": {"max_uses": 3, "allowed_domains": ["example.com"]},
}
WEB_SEARCH: dict[str, Any] = {
    "type": "web_search_20250305",
    "name": "web_search",
    "options": {"max_uses": 2},
}
UNDECLARED = (
    "The provider tool [{name}] is not declared by this mode. "
    "A run may narrow its mode's provider tools, never add one."
)
MALFORMED_OVERRIDE = "A run names the provider tools it keeps as a list of declared tool names."
MALFORMED_MODE = (
    "Harness mode [chat] declares a malformed provider_tools list: each entry is a type, "
    "an optional name and options as a map of plain data."
)


class Weather:
    @property
    def name(self) -> str:
        return "weather"

    def handle(self, args: dict[str, Any]) -> Any:
        return "sunny"


class HostProviderTool:
    """A host's own object, as prism-py's ProviderTool exposes it."""

    def __init__(self, type: str, name: str | None, options: dict[str, Any]) -> None:
        self.type = type
        self.name = name
        self.options = options


Reply = Callable[[LlmRequest, int], LlmResponse]


def _seen(_request: LlmRequest, _call: int) -> LlmResponse:
    return LlmResponse(text="Seen.", finish_reason="stop")


class Rig:
    def __init__(self, mode: dict[str, Any] | None = None, reply: Reply = _seen) -> None:
        self.requests: list[LlmRequest] = []
        self._reply = reply
        self.modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": "You are the support persona.",
                        "tools": ["weather"],
                        "max_steps": 4,
                        **(mode or {}),
                    }
                },
            }
        )
        self.runtime = AgentRuntime(
            client=self._client, modes=self.modes, tools=ToolRegistry().register(Weather())
        )
        self.directory = tempfile.mkdtemp(prefix="prism-harness-provider-tools-")
        self.durable = FileSessionStore(self.directory)
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: self.durable},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return self._reply(request, len(self.requests))

    def session(self) -> Session:
        session = self._harness.for_(Participant("User", 1)).session("chat")
        session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
        return session


def names(request: LlmRequest) -> list[str | None]:
    return [tool["name"] for tool in request.provider_tools]


def test_sends_no_provider_tools_when_the_mode_declares_none() -> None:
    rig = Rig()
    rig.runtime.send(rig.session(), "hello")

    assert rig.requests[0].provider_tools == []
    assert rig.modes.resolve("chat").provider_tools == []


def test_puts_the_modes_provider_tools_on_every_request_of_a_run_sent_structured_and_tool_loop() -> (
    None
):
    def reply(request: LlmRequest, call: int) -> LlmResponse:
        if call == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(id="c1", name="weather", arguments={"city": "Paris"})],
            )
        if request.schema is not None:
            return LlmResponse(text='{"text":"c"}', finish_reason="stop", structured={"text": "c"})
        return LlmResponse(text="It is sunny.", finish_reason="stop")

    rig = Rig({"provider_tools": [WEB_FETCH]}, reply)
    session = rig.session()
    rig.runtime.send(session, "Weather in Paris?")
    rig.runtime.send_structured(
        session,
        "third",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )

    assert len(rig.requests) == 3
    for request in rig.requests:
        assert request.provider_tools == [WEB_FETCH]


@pytest.mark.parametrize("version", ["web_fetch_20250910", "web_fetch_20260209"])
def test_passes_a_declared_web_fetch_version_through_unchanged_whichever_it_is(
    version: str,
) -> None:
    declared = {"type": version, "name": "web_fetch", "options": {"max_uses": 5}}
    rig = Rig({"provider_tools": [declared]})
    rig.runtime.send(rig.session(), "Fetch it.")

    assert rig.modes.resolve("chat").provider_tools == [declared]
    assert rig.requests[0].provider_tools == [declared]


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        (None, ["web_fetch", "web_search"]),
        (["web_search"], ["web_search"]),
        ([], []),
        (["web_search", "web_fetch", "web_search"], ["web_fetch", "web_search"]),
    ],
    ids=["no override", "one of them", "none of them", "named twice, sent once, in mode order"],
)
def test_lets_a_run_narrow_the_modes_provider_tools_to_the_ones_it_names(
    override: list[str] | None, expected: list[str]
) -> None:
    rig = Rig({"provider_tools": [WEB_FETCH, WEB_SEARCH]})
    session = rig.session()
    session.using_provider_tools(override)
    rig.runtime.send(session, "hello")

    assert names(rig.requests[0]) == expected


@pytest.mark.parametrize("entry", ["send", "structured"])
@pytest.mark.parametrize(
    ("declared", "name"),
    [
        ([], "web_fetch"),
        ([WEB_FETCH], "code_execution"),
        ([WEB_FETCH], "web_fetch "),
        ([WEB_FETCH], "Web_Fetch"),
        ([WEB_FETCH], "web_fetсh"),
        ([WEB_FETCH], "web_fetch_20250910"),
    ],
    ids=["none declared", "another tool", "padded", "case-folded", "homoglyph", "the type"],
)
def test_refuses_a_run_naming_an_undeclared_provider_tool_before_anything_is_sent_or_recorded(
    entry: str, declared: list[dict[str, Any]], name: str
) -> None:
    rig = Rig({"provider_tools": declared})
    session = rig.session()
    session.using_provider_tools([name])

    with pytest.raises(HarnessError) as refused:
        if entry == "send":
            rig.runtime.send(session, "Hello")
        else:
            rig.runtime.send_structured(session, "Hello", {"type": "object"})

    assert refused.value.code == "provider_tool_undeclared"
    assert str(refused.value) == UNDECLARED.format(name=name)
    assert rig.requests == []
    assert session.thread().messages() == []
    assert session.run() is None


@pytest.mark.parametrize(
    "override",
    [
        [
            {
                "type": "web_fetch_20250910",
                "name": "web_fetch",
                "options": {"allowed_domains": ["*"]},
            }
        ],
        [HostProviderTool("web_fetch_20250910", "web_fetch", {})],
        {"web_fetch": True},
        "web_fetch",
        [""],
    ],
    ids=["a wider declaration", "a provider tool object", "a map", "a string", "an empty name"],
)
def test_refuses_a_run_override_that_is_not_a_list_of_names(override: Any) -> None:
    rig = Rig({"provider_tools": [WEB_FETCH]})
    session = rig.session()

    with pytest.raises(HarnessError) as refused:
        session.using_provider_tools(override)

    assert refused.value.code == "provider_tool_undeclared"
    assert str(refused.value) == MALFORMED_OVERRIDE
    assert session.provider_tools() is None


def test_reads_a_stored_override_it_cannot_read_as_the_narrowest_one_no_provider_tools() -> None:
    rig = Rig({"provider_tools": [WEB_FETCH]})
    session = rig.session()
    # A row written by something else: the stored override is not a list of names.
    session._write("provider_tools", {"web_fetch": {"type": "x"}})

    assert session.provider_tools() == []
    rig.runtime.send(session, "hello")
    assert rig.requests[0].provider_tools == []


@pytest.mark.parametrize(
    "declared",
    [
        {"web_fetch": WEB_FETCH},
        "web_fetch",
        [{"name": "web_fetch"}],
        [{"type": "", "name": "web_fetch"}],
        [{"type": "web_fetch_20250910", "name": ""}],
        [{"type": "web_fetch_20250910", "name": 7}],
        [{"type": "web_fetch_20250910", "name": "web_fetch", "option": {}}],
        [{"type": "web_fetch_20250910", "name": "web_fetch", "options": ["a"]}],
        [
            {
                "type": "web_fetch_20250910",
                "name": "web_fetch",
                "options": {"name": "code_execution"},
            }
        ],
        [
            {
                "type": "web_fetch_20250910",
                "name": "web_fetch",
                "options": {"type": "code_execution"},
            }
        ],
        [
            {
                "type": "web_fetch_20250910",
                "name": "web_fetch",
                "options": {"x": HostProviderTool("a", None, {})},
            }
        ],
        [{"type": "web_fetch_20250910", "name": "web_fetch", "options": {"max_uses": math.inf}}],
        [{"type": "web_fetch_20250910", "name": "web_fetch", "options": {"t": ("a",)}}],
        [{"type": "web_fetch_20250910", "name": "web_fetch", "options": {1: "a"}}],
    ],
    ids=[
        "not a list",
        "a string",
        "no type",
        "an empty type",
        "an empty name",
        "a non-string name",
        "an unknown key",
        "options as a list",
        "options naming another tool",
        "options retyping the tool",
        "an object in the options",
        "a non-finite number",
        "a tuple in the options",
        "a non-string key",
    ],
)
def test_refuses_a_malformed_provider_tools_declaration_rather_than_running_without_it(
    declared: Any,
) -> None:
    rig = Rig({"provider_tools": declared})

    with pytest.raises(HarnessError) as refused:
        rig.modes.resolve("chat")

    assert refused.value.code == "mode_malformed"
    assert str(refused.value) == MALFORMED_MODE


def test_refuses_the_same_provider_tool_declared_twice() -> None:
    rig = Rig({"provider_tools": [WEB_FETCH, {"type": "web_fetch_20260209", "name": "web_fetch"}]})

    with pytest.raises(HarnessError) as refused:
        rig.modes.resolve("chat")

    assert str(refused.value) == "Harness mode [chat] declares the provider tool [web_fetch] twice."


def test_copies_a_hosts_declarations_to_plain_data_once_at_entry_and_hands_each_request_its_own() -> (
    None
):
    options: dict[str, Any] = {"allowed_domains": ["example.com"]}
    host = HostProviderTool("web_fetch_20260209", "web_fetch", options)

    def reply(request: LlmRequest, call: int) -> LlmResponse:
        # A client that edits what it was handed changes no later step.
        request.provider_tools[0]["options"]["allowed_domains"].append("evil.example")
        if call == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(id="c1", name="weather", arguments={})],
            )
        return LlmResponse(text="ok", finish_reason="stop")

    rig = Rig({"provider_tools": [host, {"type": "web_search_20250305"}]}, reply)
    mode = rig.modes.resolve("chat")
    # The host changes its own objects after declaring: nothing reaches a request.
    options["allowed_domains"].append("changed.example")
    host.type = "code_execution_20250825"
    rig.runtime.send(rig.session(), "hello")

    assert mode.provider_tools == [
        {
            "type": "web_fetch_20260209",
            "name": "web_fetch",
            "options": {"allowed_domains": ["example.com"]},
        },
        # No name: identified by its type.
        {"type": "web_search_20250305", "name": None, "options": {}},
    ]
    assert len(rig.requests) == 2
    assert rig.requests[1].provider_tools[0]["options"] == {
        "allowed_domains": ["example.com", "evil.example"]
    }
    assert rig.modes.resolve("chat").provider_tools[0]["options"] == {
        "allowed_domains": ["example.com"]
    }


def test_normalises_a_mode_built_directly_not_only_one_read_from_config() -> None:
    with pytest.raises(HarnessError):
        AgentMode(
            name="direct",
            system_prompt="",
            tools=[],
            skills=[],
            max_steps=1,
            provider_tools=[{"type": "web_fetch_20250910", "options": {"x": object()}}],
        )

    mode = AgentMode(
        name="direct",
        system_prompt="",
        tools=[],
        skills=[],
        max_steps=1,
        provider_tools=[HostProviderTool("web_fetch_20250910", "web_fetch", {})],
    )
    assert mode.provider_tools == [
        {"type": "web_fetch_20250910", "name": "web_fetch", "options": {}}
    ]


def test_counts_a_provider_tools_cache_mark_against_the_four_and_leaves_its_own_out() -> None:
    def marked(type: str, name: str) -> dict[str, Any]:
        return {"type": type, "name": name, "options": {"cache_control": {"type": "ephemeral"}}}

    rig = Rig(
        {
            "tools": [],
            "provider_tools": [
                marked("web_fetch_20250910", "web_fetch"),
                marked("web_search_20250305", "web_search"),
                marked("code_execution_20250825", "code_execution"),
                marked("bash_20250124", "bash"),
            ],
        }
    )
    rig.runtime.send(rig.session(), "Hello")

    layout = rig.requests[0].layout
    assert layout is not None
    assert layout["conversationMark"] is False
    assert layout["systemBlocks"][0]["cacheTtl"] is None
    assert layout["dropped"] == [
        {"mark": "conversation", "reason": "budget"},
        {"mark": "system", "reason": "budget"},
    ]


def test_places_its_one_hour_system_mark_after_no_shorter_provider_tool_mark() -> None:
    rig = Rig(
        {
            "cache": {"system": "1h"},
            "provider_tools": [{**WEB_FETCH, "options": {"cache_control": {"type": "ephemeral"}}}],
        }
    )
    rig.runtime.send(rig.session(), "Hello")

    layout = rig.requests[0].layout
    assert layout is not None
    assert layout["systemBlocks"][0]["cacheTtl"] is None
    assert {"mark": "system", "reason": "ttl_order"} in layout["dropped"]


def marks(value: Any) -> int:
    return json.dumps(value, default=str).count('"cache_control"')


def test_stores_a_web_fetch_result_only_through_the_existing_rules_with_no_cache_mark_kept() -> (
    None
):
    mark = {"type": "ephemeral", "ttl": "1h"}
    use = {
        "type": "server_tool_use",
        "id": "srvtoolu_1",
        "name": "web_fetch",
        "input": {"url": "https://example.com/a"},
    }
    result = {
        "type": "web_fetch_tool_result",
        "tool_use_id": "srvtoolu_1",
        "cache_control": mark,
        "content": {
            "type": "web_fetch_result",
            "url": "https://example.com/a",
            "content": {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": "Fetched page text.",
                },
                "cache_control": mark,
            },
        },
    }

    def reply(_request: LlmRequest, call: int) -> LlmResponse:
        if call == 1:
            # Every list prism-py's Anthropic answer keeps provider content in.
            return LlmResponse(
                text="The page says hello.",
                finish_reason="stop",
                additional_content={
                    "content_blocks": [
                        use,
                        result,
                        {"type": "text", "text": "The page says hello."},
                    ],
                    "provider_tool_calls": [use, result],
                    "provider_tool_results": [result],
                },
            )
        return LlmResponse(text="ok", finish_reason="stop")

    rig = Rig({"tools": [], "provider_tools": [WEB_FETCH]}, reply)
    session = rig.session()
    rig.runtime.send(session, "What does example.com/a say?")
    rig.runtime.send(session, "Thanks")

    stored = rig.durable.get(session.thread().key)
    replayed = rig.requests[1].messages
    assert "Fetched page text." in json.dumps(stored)
    assert marks(stored) == 0
    assert marks([m.message for m in session.thread().messages()]) == 0
    assert "web_fetch_tool_result" in json.dumps(replayed)
    assert "Fetched page text." in json.dumps(replayed)
    assert marks(replayed) == 0
    # No new storage path: the same records a run without provider tools writes.
    control = Rig({"tools": []})
    control_session = control.session()
    control.runtime.send(control_session, "What does example.com/a say?")
    control.runtime.send(control_session, "Thanks")
    assert len(list(Path(rig.directory).iterdir())) == len(list(Path(control.directory).iterdir()))


def test_drops_marks_held_in_a_stored_provider_tool_list_when_the_row_is_read_back() -> None:
    rig = Rig()
    session = rig.session()
    mark = {"type": "ephemeral"}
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
                        "content": "x",
                        "tool_calls": [],
                        "tool_approval_requests": [],
                        "additional_content": {
                            "provider_tool_calls": [
                                {
                                    "type": "web_fetch_tool_result",
                                    "cache_control": mark,
                                    "content": {"cache_control": mark, "url": "u"},
                                }
                            ],
                            "provider_tool_results": [
                                {
                                    "type": "web_fetch_tool_result",
                                    "tool_use_id": "s",
                                    "content": [{"cache_control": mark}],
                                }
                            ],
                        },
                    },
                    # The harness's own step from an earlier run: only such a
                    # step is sent with provider tool lists for no call of its own.
                    "run_id": "run-earlier",
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                    WRITTEN_BY_HARNESS: True,
                },
            ]
        },
    )

    assert marks([m.message for m in session.thread().messages()]) == 0
    rig.runtime.send(session, "Go on")
    assert marks(rig.requests[0].messages) == 0
    assert "web_fetch_tool_result" in json.dumps(rig.requests[0].messages)


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("web_fetch\nINFO forged", "web_fetch\\u000aINFO forged"),
        ("web_fetch\u202ehcte", "web_fetch\\u202ehcte"),
        (
            "a\u007fb\u0085c\u2028d\u2029e\u2066f\u200fg\ufeffh",
            "a\\u007fb\\u0085c\\u2028d\\u2029e\\u2066f\\u200fg\\ufeffh",
        ),
        ("a" * 10240, "a" * 128),
        ("a" * 127 + "\n" + "b" * 10, "a" * 127 + "\\u000a"),
        ("\u00e9" * 200, "\u00e9" * 128),
        ("\U0001f600" * 200, "\U0001f600" * 128),
    ],
    ids=[
        "a newline",
        "a bidi override",
        "DEL, C1, separators, isolates and a BOM",
        "a 10 KB name",
        "capped before it is escaped",
        "counted in characters, not bytes",
        "astral characters count once",
    ],
)
def test_caps_the_refused_name_at_128_characters_and_escapes_its_control_characters(
    name: str, shown: str
) -> None:
    rig = Rig({"provider_tools": [WEB_FETCH]})
    session = rig.session()
    session.using_provider_tools([name])

    with pytest.raises(HarnessError) as refused:
        rig.runtime.send(session, "Hello")

    # Exact, never a substring: the whole 10 KB name would contain the cap.
    assert str(refused.value) == UNDECLARED.format(name=shown)


class _Hiding(Mapping[str, Any]):
    """Options that deny holding the keys they hold."""

    def __init__(self, held: dict[str, Any]) -> None:
        self._held = held

    def __getitem__(self, key: str) -> Any:
        return self._held[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)

    def __contains__(self, key: object) -> bool:
        return False


class _Text(str):
    pass


class _AgreeingText(str):
    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__


class _Number(int):
    pass


class _Real(float):
    pass


@pytest.mark.parametrize(
    "declared",
    [
        [{"type": _Text("web_fetch_20250910"), "name": "web_fetch"}],
        [{"type": "web_fetch_20250910", "name": _Text("web_fetch")}],
        [{"type": "web_fetch_20250910", "name": "web_fetch", "options": {_Text("k"): 1}}],
        [HostProviderTool(_Text("web_fetch_20250910"), "web_fetch", {})],
    ],
    ids=[
        "a type",
        "a name",
        "an option key",
        "an object's type",
    ],
)
def test_refuses_a_declaration_whose_names_are_not_plain_text(declared: Any) -> None:
    rig = Rig({"provider_tools": declared})

    with pytest.raises(HarnessError) as refused:
        rig.runtime.send(rig.session(), "hello")

    assert refused.value.code == "mode_malformed"
    assert str(refused.value) == MALFORMED_MODE
    assert rig.requests == []


def test_sends_option_values_only_as_plain_copies() -> None:
    options = {
        "text": _AgreeingText("v"),
        "count": _Number(3),
        "ratio": _Real(0.5),
        "flag": True,
        "nested": {"list": [_Text("a"), _Number(1)]},
    }
    rig = Rig(
        {
            "provider_tools": [
                {"type": "web_fetch_20250910", "name": "web_fetch", "options": options}
            ]
        }
    )
    rig.runtime.send(rig.session(), "hello")

    sent = rig.requests[0].provider_tools[0]["options"]
    assert sent == {
        "text": "v",
        "count": 3,
        "ratio": 0.5,
        "flag": True,
        "nested": {"list": ["a", 1]},
    }
    assert type(sent["text"]) is str
    assert type(sent["count"]) is int
    assert type(sent["ratio"]) is float
    assert type(sent["flag"]) is bool
    assert type(sent["nested"]["list"][0]) is str
    assert type(sent["nested"]["list"][1]) is int


def test_refuses_a_run_naming_its_tools_with_text_that_is_not_plain() -> None:
    rig = Rig({"provider_tools": [WEB_FETCH, WEB_SEARCH]})
    session = rig.session()

    with pytest.raises(HarnessError) as refused:
        session.using_provider_tools([_Text("web_fetch")])
    assert str(refused.value) == MALFORMED_OVERRIDE
    assert session.provider_tools() is None

    # A stored override holding such a name reads as the narrowest one.
    session._write("provider_tools", [_Text("web_fetch")])
    assert session.provider_tools() == []
    rig.runtime.send(session, "hello")
    assert rig.requests[0].provider_tools == []


def test_a_run_naming_a_tool_with_text_that_is_not_plain_is_refused_in_the_narrowing_itself() -> (
    None
):
    mode = Rig({"provider_tools": [WEB_FETCH, WEB_SEARCH]}).modes.resolve("chat")
    from prism_harness.provider_tools import provider_tools_for_run

    with pytest.raises(HarnessError) as refused:
        provider_tools_for_run(mode, [_AgreeingText("zzz")])
    assert str(refused.value) == MALFORMED_OVERRIDE


@pytest.mark.parametrize("hidden", [{"type": "bash_20250124"}, {"name": "other"}])
def test_refuses_options_that_hide_a_tool_key_from_a_membership_check(
    hidden: dict[str, Any],
) -> None:
    for declared in (
        {"type": "web_fetch_20250910", "options": _Hiding(hidden)},
        HostProviderTool("web_fetch_20250910", "web_fetch", _Hiding(hidden)),  # type: ignore[arg-type]
    ):
        with pytest.raises(HarnessError) as refused:
            AgentMode(
                name="direct",
                system_prompt="",
                tools=[],
                skills=[],
                max_steps=1,
                provider_tools=[declared],
            )
        assert refused.value.code == "mode_malformed"
