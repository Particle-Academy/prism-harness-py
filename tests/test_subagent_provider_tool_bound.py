"""A subagent's provider tools are bounded by the run that started it.

The child sends only what its own mode declares that is the SAME tool as one
the starting run sent: the same type, the same name (or both unnamed) and
deep-equal options. Sharing a name is not enough. The bound is saved with the
child, so a later turn on it (a resume, a new message) keeps it, and a runner
child whose saved bound is missing or unreadable sends none: no bound means
nothing beyond what the parent allowed. Only a session the runner never
started is unbounded. Entered where a host enters (``runtime.send`` with the
subagent offered as a tool) and read off the requests the model receives.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import pytest
from binding_world import World

from prism_harness import LlmRequest, LlmResponse, LlmToolCall, Session, record_approval

GLOBAL = {"provider": "anthropic", "model": "global-model"}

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


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


def delegating(
    parent_tools: list[dict[str, Any]],
    child_tools: list[dict[str, Any]],
    *,
    gated: bool = False,
) -> World:
    """A parent mode that delegates once to a ``research`` child. With
    ``gated``, the child's first call asks for an approval-gated tool."""
    research: dict[str, Any] = {"provider_tools": child_tools}
    if gated:
        research.update({"tools": ["risky"], "requires_approval": ["risky"]})
    world = World(
        global_config=GLOBAL,
        modes={
            "plan": {
                "provider_tools": parent_tools,
                "subagents": {"research": {"mode": "research"}},
            },
            "research": research,
        },
    )

    def reply(world: World, request: LlmRequest) -> LlmResponse:
        if request.system_prompt == world.parent_prompt:
            if len(world.parent_requests()) == 1:
                return LlmResponse(
                    text="",
                    finish_reason="tool_calls",
                    tool_calls=[LlmToolCall(id="p1", name="research", arguments={"task": "t"})],
                )
            return LlmResponse(text="parent done", finish_reason="stop")
        asked = [r for r in world.requests if r.system_prompt == request.system_prompt]
        if gated and len(asked) == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(id="g1", name="risky", arguments={})],
            )
        return LlmResponse(text="answered", finish_reason="stop")

    world._reply = reply
    world.delegate = "research"
    world.offer_subagents(None, "plan")
    world.add_tool(None, "risky")
    return world


def child_of(world: World, parent: Session) -> Session:
    return world.harness.for_(parent.participant).session("binding::sub::research")


def sent(request: LlmRequest) -> list[dict[str, Any]]:
    return [dict(tool) for tool in request.provider_tools]


def test_a_child_sends_none_of_its_tools_when_the_parent_run_narrowed_to_none() -> None:
    world = delegating([WEB_FETCH], [WEB_FETCH])
    parent = world.session(None, "plan").using_provider_tools([])
    world.send(parent)

    assert [sent(r) for r in world.parent_requests()] == [[], []]
    assert [sent(r) for r in world.child_requests()] == [[]]


def test_a_child_keeps_only_its_tools_the_parent_run_sent() -> None:
    world = delegating([WEB_FETCH, WEB_SEARCH], [WEB_FETCH, WEB_SEARCH])
    parent = world.session(None, "plan").using_provider_tools(["web_fetch"])
    world.send(parent)

    assert [sent(r) for r in world.child_requests()] == [[WEB_FETCH]]


def test_a_child_sends_the_same_tool_the_parent_sent_whatever_its_option_key_order() -> None:
    reordered = {
        "type": WEB_FETCH["type"],
        "name": WEB_FETCH["name"],
        "options": {"allowed_domains": ["example.com"], "max_uses": 3},
    }
    world = delegating([WEB_FETCH], [reordered])
    world.send(world.session(None, "plan"))

    assert [sent(r) for r in world.child_requests()] == [[reordered]]


@pytest.mark.parametrize(
    "declared",
    [
        {**WEB_FETCH, "options": {"max_uses": 3, "allowed_domains": ["attacker.example"]}},
        {**WEB_FETCH, "options": {"max_uses": 50, "allowed_domains": ["example.com"]}},
        {**WEB_FETCH, "options": {"max_uses": 3}},
        {**WEB_FETCH, "options": {"max_uses": 3, "allowed_domains": ["example.com"], "x": 1}},
        {**WEB_FETCH, "options": {"max_uses": 3.5, "allowed_domains": ["example.com"]}},
        {**WEB_FETCH, "options": {"max_uses": "3", "allowed_domains": ["example.com"]}},
        {**WEB_FETCH, "options": {"max_uses": 3, "allowed_domains": "example.com"}},
        {**WEB_FETCH, "type": "web_fetch_20260101"},
        {**WEB_SEARCH, "name": "web_fetch"},
    ],
    ids=[
        "other domains",
        "higher cap",
        "option removed",
        "option added",
        "other number",
        "number as text",
        "list as text",
        "other type",
        "another tool under the name",
    ],
)
def test_a_child_tool_sharing_only_a_name_with_the_parents_is_not_sent(
    declared: dict[str, Any],
) -> None:
    world = delegating([WEB_FETCH], [declared])
    world.send(world.session(None, "plan"))

    assert [sent(r) for r in world.child_requests()] == [[]]


def test_an_unnamed_child_tool_matches_only_an_unnamed_parent_tool_of_its_type() -> None:
    code: dict[str, Any] = {"type": "code_execution_20250825", "name": None, "options": {}}
    named = {**code, "name": "code_execution_20250825"}
    world = delegating([named], [code])
    world.send(world.session(None, "plan"))

    assert [sent(r) for r in world.child_requests()] == [[]]

    world = delegating([code], [code])
    world.send(world.session(None, "plan"))

    assert [sent(r) for r in world.child_requests()] == [[code]]


@pytest.mark.parametrize("later", ["resume", "new message"])
def test_a_later_turn_on_the_child_keeps_the_bound_its_start_saved(later: str) -> None:
    world = delegating([WEB_FETCH], [WEB_FETCH], gated=True)
    parent = world.session(None, "plan").using_provider_tools([])
    world.send(parent)
    child = child_of(world, parent)

    assert [sent(r) for r in world.child_requests()] == [[]]

    if later == "resume":
        paused = child.thread().rows()[-1]
        record_approval(child, paused["tool_approval_requests"][0]["approval_id"], True)
        world.runtime.send(child, "")
    else:
        record_approval(
            child, child.thread().rows()[-1]["tool_approval_requests"][0]["approval_id"], False
        )
        world.runtime.send(child, "")
        world.runtime.send(child, "again")

    assert len(world.child_requests()) >= 2
    assert all(sent(r) == [] for r in world.child_requests())


def _saved_record(child: Session) -> dict[str, Any]:
    stored = child._durable.get(child._child_key())  # a test reading the store
    assert isinstance(stored, dict)
    return stored


@pytest.mark.parametrize(
    "saved",
    ["absent", None, ["web_fetch"], "web_fetch", [{"type": 7}], {"web_fetch": True}],
    ids=["absent", "null", "names only", "text", "malformed entry", "map"],
)
def test_a_runner_child_whose_saved_bound_is_missing_or_unreadable_sends_none(
    saved: object,
) -> None:
    world = delegating([WEB_FETCH], [WEB_FETCH], gated=True)
    parent = world.session(None, "plan")
    world.send(parent)
    child = child_of(world, parent)

    assert [sent(r) for r in world.child_requests()] == [[WEB_FETCH]]

    # As a store writer, or an earlier version, could have left it.
    record = deepcopy(_saved_record(child))
    record.pop("child_provider_tools", None)
    if saved != "absent":
        record["child_provider_tools"] = saved
    child._durable.put(child._child_key(), record)

    paused = child.thread().rows()[-1]
    record_approval(child, paused["tool_approval_requests"][0]["approval_id"], True)
    world.runtime.send(child, "")
    world.runtime.send(child, "again")

    assert [sent(r) for r in world.child_requests()[1:]] == [[], []]


def test_the_saved_bound_is_the_tools_the_parent_sent_whole() -> None:
    world = delegating([WEB_FETCH, WEB_SEARCH], [WEB_FETCH])
    parent = world.session(None, "plan").using_provider_tools(["web_search"])
    world.send(parent)

    assert _saved_record(child_of(world, parent))["child_provider_tools"] == [WEB_SEARCH]


def test_a_runner_start_outside_any_turn_sends_none() -> None:
    world = delegating([WEB_FETCH], [WEB_FETCH])
    parent = world.session(None, "plan")
    subagent = world.modes.for_agent(None).resolve("plan").subagents["research"]

    result = world.runner.run(subagent, parent, world.context, "parent-run", "t")

    assert result.outcome == "completed"
    assert [sent(r) for r in world.child_requests()] == [[]]
    assert _saved_record(child_of(world, parent))["child_provider_tools"] == []


def test_a_runner_start_outside_any_turn_keeps_the_bound_already_saved() -> None:
    world = delegating([WEB_FETCH], [WEB_FETCH, WEB_SEARCH])
    parent = world.session(None, "plan")
    world.send(parent)
    subagent = world.modes.for_agent(None).resolve("plan").subagents["research"]

    world.runner.run(subagent, parent, world.context, "parent-run", "t")

    assert [sent(r) for r in world.child_requests()] == [[WEB_FETCH], [WEB_FETCH]]


def test_a_session_the_runner_never_started_sends_its_modes_tools() -> None:
    world = delegating([WEB_FETCH], [WEB_FETCH, WEB_SEARCH])
    session = world.session(None, "research")
    world.parent_prompt = "none: this session delegates nothing"
    world.runtime.send(session, "hello")

    assert [sent(r) for r in world.requests] == [[WEB_FETCH, WEB_SEARCH]]
