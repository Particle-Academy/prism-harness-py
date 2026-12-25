"""Prompt caching, entered where a host enters (``runtime.send``) and
read off the request the model client receives. Shapes:
the PHP reference's ``prompt-cache-layout`` corpus. Mirrors prism-harness-ts/test/prompt-caching.test.ts.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    CachePolicy,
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
    build_prompt_layout,
    context_index,
)

CORPUS: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "prompt-cache-layout.json").read_text(encoding="utf-8")
)


class NamedTool:
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        return "ok"


Reply = Callable[[LlmRequest, int], LlmResponse]


def _seen(_request: LlmRequest, _call: int) -> LlmResponse:
    return LlmResponse(text="Seen.", finish_reason="stop")


class Rig:
    def __init__(
        self,
        mode: dict[str, Any] | None = None,
        provider: str = "anthropic",
        model: str = "claude-sonnet-5-5",
        reply: Reply = _seen,
    ) -> None:
        self.requests: list[LlmRequest] = []
        self._reply = reply
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": "You are the support persona.",
                        "tools": ["lookup", "weather"],
                        "max_steps": 4,
                        **(mode or {}),
                    }
                },
            }
        )
        tools = ToolRegistry().register(NamedTool("weather")).register(NamedTool("lookup"))
        self.runtime = AgentRuntime(client=self._client, modes=modes, tools=tools)
        directory = tempfile.mkdtemp(prefix="prism-harness-cache-")
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        self._provider = provider
        self._model = model

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return self._reply(request, len(self.requests))

    def session(self) -> Session:
        session = self._harness.for_(Participant("User", 1)).session("chat")
        session.using_mode("chat").using_provider(self._provider).using_model(self._model)
        return session

    def layout(self, index: int = 0) -> dict[str, Any]:
        layout = self.requests[index].layout
        assert layout is not None
        return layout


def test_produces_the_reference_layout_for_every_corpus_vector_byte_for_byte() -> None:
    assert len(CORPUS) > 0
    for name, vector in CORPUS.items():
        given = vector["input"]
        policy = given["policy"]

        def build(given: dict[str, Any] = given, policy: dict[str, str] = policy) -> dict[str, Any]:
            return build_prompt_layout(
                given["provider"],
                given["model"],
                given["base"],
                given["contexts"],
                CachePolicy(policy["system"], policy["conversation"], policy["key"]),
                given["toolNames"],
                given["hostMarks"],
                given["position"],
                given["newUserTurn"],
                given.get("sensitive", False),
            )

        if "error" in vector:
            with pytest.raises(HarnessError) as refused:
                build()
            assert refused.value.code == vector["error"], name
            continue
        assert json.dumps(build()) == json.dumps(vector["layout"]), name


def test_asks_an_anthropic_client_for_the_system_mark_and_the_moving_mark_by_default() -> None:
    rig = Rig()

    rig.runtime.send(rig.session(), "Hello")

    request = rig.requests[0]
    assert request.system_prompt == "You are the support persona."
    assert rig.layout()["systemBlocks"] == [
        {"text": "You are the support persona.", "stable": True, "cacheTtl": "5m"}
    ]
    assert rig.layout()["conversationMark"] is True
    assert rig.layout()["promptCacheKey"] is None
    assert request.context_index is None


def test_gives_openai_a_key_built_from_the_shared_prefix_never_from_who_is_asking() -> None:
    ada = Rig(provider="openai", model="gpt-4o")
    ada.runtime.send(ada.session(), "Hello")
    bob = Rig(provider="openai", model="gpt-4o")
    bob_session = bob.session()
    bob.runtime.send(bob_session, "Something else entirely")

    key = ada.layout()["promptCacheKey"]
    assert isinstance(key, str) and re.fullmatch(r"phk1_[0-9a-f]{32}", key)
    assert bob.layout()["promptCacheKey"] == key
    assert bob_session.key() not in json.dumps(ada.layout())
    assert bob_session.key() not in json.dumps(bob.layout())
    assert ada.layout()["conversationMark"] is False
    assert ada.layout()["systemBlocks"][0]["cacheTtl"] is None


def test_counts_the_modes_own_automatic_mark_and_does_not_ask_for_a_second() -> None:
    rig = Rig({"provider_options": {"cache_control": {"type": "ephemeral"}}})

    rig.runtime.send(rig.session(), "Hello")

    assert rig.layout()["conversationMark"] is False
    assert rig.layout()["dropped"] == [{"mark": "conversation", "reason": "host_automatic"}]


def test_defaults_a_sensitive_modes_conversation_caching_to_off() -> None:
    rig = Rig({"sensitive": True})

    rig.runtime.send(rig.session(), "Hello")

    assert rig.layout()["cache"] == {"system": "5m", "conversation": "off", "key": "auto"}
    assert rig.layout()["conversationMark"] is False


def test_lets_a_session_narrow_and_refuses_a_widening_before_anything_is_sent_or_recorded() -> None:
    rig = Rig()
    narrow = rig.session()
    narrow.using_cache(CachePolicy.off())
    rig.runtime.send(narrow, "Hello")
    assert rig.layout()["systemBlocks"][0]["cacheTtl"] is None
    assert rig.layout()["conversationMark"] is False

    wide = Rig({"cache": {"system": "5m"}})
    widened = wide.session()
    widened.using_cache(CachePolicy("1h", "on", "auto"))
    with pytest.raises(HarnessError) as refused:
        wide.runtime.send(widened, "Hello")
    assert refused.value.code == "cache_policy_widened"
    assert wide.requests == []
    assert widened.thread().messages() == []


@pytest.mark.parametrize(
    "mode",
    [
        {"cache": {"system": "2h"}},
        {"cache": {"conversaton": "off"}},
        {"sensitive": "false"},
        {"sensitive": 0},
        {"context_position": "user"},
        {"cache": ["5m"]},
        {"cache": {"system": True}},
        {"sensitive": True, "cache": {"conversation": "on"}},
    ],
)
def test_refuses_a_malformed_cache_declaration_rather_than_caching_anyway(
    mode: dict[str, Any],
) -> None:
    rig = Rig(mode)
    with pytest.raises(HarnessError) as refused:
        rig.runtime.send(rig.session(), "Hello")
    assert refused.value.code == "mode_malformed"
    assert rig.requests == []


def test_places_context_after_the_last_user_message_never_before_it_and_never_in_it() -> None:
    contexts = [{"text": "<memory>tea</memory>", "stable": False}]
    layout = build_prompt_layout(
        "openai", "gpt-4o", "P", contexts, CachePolicy.defaults(), [], [], "conversation", True
    )
    messages: list[dict[str, Any]] = [
        {"type": "user", "content": "a"},
        {"type": "assistant", "content": "b"},
        {"type": "user", "content": "c"},
        {"type": "assistant", "content": "", "tool_calls": []},
        {"type": "tool_result", "tool_results": []},
    ]

    assert layout["contextMessages"] == [{"role": "system", "content": "<memory>tea</memory>"}]
    assert context_index(layout, messages) == 3
    # A resume (no new user message) keeps the context in a system block.
    resume = build_prompt_layout(
        "openai", "gpt-4o", "P", contexts, CachePolicy.defaults(), [], [], "conversation", False
    )
    assert resume["contextMessages"] == []
    assert resume["systemBlocks"][1] == {
        "text": "<memory>tea</memory>",
        "stable": False,
        "cacheTtl": None,
    }
    assert context_index(resume, messages) is None


def test_keeps_the_key_free_of_stable_context_a_host_wrongly_declared_shared() -> None:
    policy = CachePolicy.defaults()
    ada = build_prompt_layout(
        "openai",
        "gpt-4o",
        "persona",
        [{"text": "Ada, tenant acme", "stable": True}],
        policy,
        ["t"],
        [],
        "conversation",
        True,
    )
    bob = build_prompt_layout(
        "openai",
        "gpt-4o",
        "persona",
        [{"text": "Bob, tenant globex", "stable": True}],
        policy,
        ["t"],
        [],
        "conversation",
        True,
    )

    assert ada["promptCacheKey"] == bob["promptCacheKey"]
    assert ada["prefixDigest"] != bob["prefixDigest"]


def test_never_exceeds_four_marks_and_drops_its_own_conversation_first() -> None:
    tools = {"at": "tools", "ttl": "5m"}
    defaults = CachePolicy.defaults()
    three = build_prompt_layout(
        "anthropic", "m", "P", [], defaults, [], [tools] * 3, "conversation", True
    )
    four = build_prompt_layout(
        "anthropic", "m", "P", [], defaults, [], [tools] * 4, "conversation", True
    )
    order = build_prompt_layout(
        "anthropic", "m", "P", [], CachePolicy("1h"), [], [tools], "conversation", True
    )

    assert [three["systemBlocks"][0]["cacheTtl"], three["conversationMark"]] == ["5m", False]
    assert [
        four["systemBlocks"][0]["cacheTtl"],
        four["conversationMark"],
        [d["mark"] for d in four["dropped"]],
    ] == [None, False, ["conversation", "system"]]
    assert order["systemBlocks"][0]["cacheTtl"] is None
    assert order["dropped"] == [{"mark": "system", "reason": "ttl_order"}]


def test_does_not_fold_a_lookalike_provider_name_into_a_marked_one() -> None:
    # A lookalike is not Anthropic and gets none of its marks. Lowercasing is
    # ASCII only, as PHP's strtolower(): str.lower() would turn the Kelvin sign
    # into "k" and hash a different digest, which the provider-case-kelvin
    # corpus vector pins.
    layout = build_prompt_layout(
        "KANTHROPIC", "m", "P", [], CachePolicy.defaults(), [], [], "conversation", True
    )
    assert layout["systemBlocks"][0]["cacheTtl"] is None
    assert layout["conversationMark"] is False


def test_hands_every_request_its_own_layout_a_client_editing_it_never_changes_a_later_step() -> (
    None
):
    seen: list[str] = []

    def careless(request: LlmRequest, call: int) -> LlmResponse:
        seen.append(json.dumps(request.layout))
        layout = request.layout
        assert layout is not None
        layout["systemBlocks"][0]["text"] = "tampered"
        layout["systemBlocks"][0]["cacheTtl"] = None
        layout["dropped"].append({"mark": "system", "reason": "tampered"})
        layout["conversationMark"] = False
        if call == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(id="c1", name="lookup", arguments={})],
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    rig = Rig(reply=careless)
    rig.runtime.send(rig.session(), "Hello")

    assert len(rig.requests) == 2
    # Both steps arrive laid out exactly as the reference lays out this run,
    # the edits to step 1's copy nowhere in step 2's.
    reference = json.dumps(CORPUS["seam-two-step-anthropic"]["layout"])
    assert seen == [reference, reference]
    assert rig.requests[0].layout is not rig.requests[1].layout


def test_never_puts_a_sensitive_modes_context_before_a_mark_or_into_the_key() -> None:
    policy = CachePolicy.defaults(True)
    contexts = [{"text": "Ada, diagnosis", "stable": True}]
    anthropic = build_prompt_layout(
        "anthropic", "m", "P", contexts, policy, [], [], "conversation", True, True
    )
    assert anthropic["systemBlocks"] == [
        {"text": "P", "stable": True, "cacheTtl": "5m"},
        {"text": "Ada, diagnosis", "stable": False, "cacheTtl": None},
    ]
    assert anthropic["conversationMark"] is False

    ada = build_prompt_layout(
        "openai", "gpt-4o", "P", contexts, policy, ["t"], [], "conversation", True, True
    )
    bob = build_prompt_layout(
        "openai",
        "gpt-4o",
        "P",
        [{"text": "Bob, diagnosis", "stable": True}],
        policy,
        ["t"],
        [],
        "conversation",
        True,
        True,
    )
    assert ada["promptCacheKey"] == bob["promptCacheKey"]
    assert ada["prefixDigest"] == bob["prefixDigest"]
    assert ada["contextMessages"] == [{"role": "system", "content": "Ada, diagnosis"}]


@pytest.mark.parametrize(
    "options",
    [{"cache_control": {"type": "ephemeral"}}, {"tool_result_cache_type": "ephemeral"}],
)
def test_refuses_a_sensitive_run_whose_conversation_would_sit_before_a_host_mark(
    options: dict[str, Any],
) -> None:
    rig = Rig({"sensitive": True, "provider_options": options})
    session = rig.session()
    with pytest.raises(HarnessError) as refused:
        rig.runtime.send(session, "Hello")
    assert refused.value.code == "cache_policy_widened"
    assert rig.requests == []
    assert session.thread().messages() == []


class _AgreeingText(str):
    """A text that says it equals anything: a near miss must not pass for a
    policy value."""

    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__


def test_refuses_a_mode_cache_declared_with_text_that_is_not_plain() -> None:
    rig = Rig(
        {
            "cache": {
                "system": _AgreeingText("1h"),
                "conversation": _AgreeingText("on"),
                "key": _AgreeingText("auto"),
            }
        }
    )
    with pytest.raises(HarnessError) as refused:
        rig.runtime.send(rig.session(), "Hello")
    assert refused.value.code == "mode_malformed"
    assert rig.requests == []


def test_a_session_cannot_widen_a_fully_off_mode_with_text_that_is_not_plain() -> None:
    rig = Rig({"cache": {"system": "off", "conversation": "off", "key": "off"}})
    session = rig.session()
    with pytest.raises(HarnessError) as refused:
        session.using_cache(
            CachePolicy.from_config(
                {
                    "system": _AgreeingText("1h"),
                    "conversation": _AgreeingText("on"),
                    "key": _AgreeingText("auto"),
                }
            )
        )
    assert refused.value.code == "mode_malformed"
    with pytest.raises(HarnessError):
        CachePolicy(_AgreeingText("1h"), "off", "off")

    # A stored request holding such text reads as the narrowest policy.
    session._write(
        "cache",
        {"system": _AgreeingText("1h"), "conversation": _AgreeingText("on"), "key": "auto"},
    )
    rig.runtime.send(session, "Hello")
    assert rig.layout()["systemBlocks"][0]["cacheTtl"] is None
    assert rig.layout()["conversationMark"] is False
    assert rig.layout()["cache"] == {"system": "off", "conversation": "off", "key": "off"}
    assert all(type(v) is str for v in rig.layout()["cache"].values())
