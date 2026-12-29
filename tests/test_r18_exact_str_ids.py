"""Every identifier a host or a model client passes is an exact ``str``.

A present (not None) id-like field that is not exactly a ``str`` -- bytes,
an int, a bool, any other object, or a ``str`` subclass, honest or not -- is
refused with ``inconsistent_host_value`` before anything is written, run or
emitted. The fields: a tool call's id, name, result id and reasoning id; an
approval request's approval id and tool call id; a tool result's tool call
id, tool name and result id; a decision's approval id.

Two exceptions. A model client's call id that is a number, true or false counts as its
JSON text. A decision whose approval id is no text at all is refused with
``approval_not_pending``.

A ``str`` subclass is refused even when it overrides nothing: it can
override ``__eq__``, ``__hash__`` or ``__str__`` to present one value while
serialising another, and only ``type(value) is str`` rules that out.
"""

from __future__ import annotations

import copy
import tempfile
from typing import Any

import pytest
from test_runtime import CountingTool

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
    record_approval,
)
from prism_harness.failures import harness_code

MODES = ModeRegistry(
    {"default": "m", "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["x"]}}}
)


class HonestStr(str):
    pass


class LyingStr(str):
    def __str__(self) -> str:
        return "other"

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return 0


class Thing:
    pass


BAD: dict[str, Any] = {
    "bytes": b"c1",
    "int": 5,
    "bool": True,
    "object": Thing(),
    "str-subclass": HonestStr("c1"),
    "str-subclass-lying": LyingStr("c1"),
}


class World:
    def __init__(self, replies: list[LlmResponse] | None = None) -> None:
        directory = tempfile.mkdtemp(prefix="prism-exact-ids-")
        self.counts: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.replies = list(replies or [])
        self.runtime = AgentRuntime(
            client=self._client,
            modes=MODES,
            tools=ToolRegistry().register(CountingTool("x", self.counts)),
        )
        self.harness = PrismHarness(
            drivers={"f": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "f", "durable": "f"},
            runtime=self.runtime,
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return self.replies.pop(0) if self.replies else LlmResponse(text="ok", finish_reason="stop")

    def session(self) -> Any:
        return (
            self.harness.for_(Participant("User", 1))
            .session("p")
            .using_mode("m")
            .using_provider("openai")
            .using_model("x")
        )

    def document(self) -> Any:
        thread = self.session().thread()
        return copy.deepcopy(thread._store.get(thread._key))


def _refused(world: World, act: Any, code: str = "inconsistent_host_value") -> None:
    before = world.document()
    with pytest.raises(HarnessError) as refused:
        act()
    assert harness_code(refused.value) == code
    assert world.document() == before
    assert world.counts == {}


def _call(**changed: Any) -> dict[str, Any]:
    return {
        "id": "c1",
        "name": "x",
        "arguments": {},
        "result_id": "r1",
        "reasoning_id": "s1",
        **changed,
    }


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("field", ["id", "name", "result_id", "reasoning_id"])
def test_a_host_tool_call_id_field_must_be_an_exact_str(field: str, bad: str) -> None:
    world = World()
    row = {"type": "assistant", "content": "", "tool_calls": [_call(**{field: BAD[bad]})]}

    _refused(world, lambda: world.session().thread().record([row]))


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("field", ["approval_id", "tool_call_id"])
def test_a_host_approval_request_id_field_must_be_an_exact_str(field: str, bad: str) -> None:
    world = World()
    request = {"approval_id": "a1", "tool_call_id": "c1", field: BAD[bad]}
    row = {
        "type": "assistant",
        "content": "",
        "tool_calls": [_call()],
        "tool_approval_requests": [request],
    }

    _refused(world, lambda: world.session().thread().record([row]))


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("field", ["tool_call_id", "tool_name", "tool_call_result_id"])
def test_a_host_tool_result_id_field_must_be_an_exact_str(field: str, bad: str) -> None:
    world = World()
    entry = {
        "tool_call_id": "c1",
        "tool_name": "x",
        "args": {},
        "result": "ok",
        "tool_call_result_id": "r1",
        field: BAD[bad],
    }
    row = {"type": "tool_result", "tool_results": [entry], "tool_approval_responses": []}

    _refused(world, lambda: world.session().thread().record([row]))


@pytest.mark.parametrize("bad", list(BAD))
def test_a_host_decision_row_approval_id_must_be_an_exact_str(bad: str) -> None:
    world = World()
    row = {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_responses": [{"approval_id": BAD[bad], "approved": True, "reason": None}],
    }

    _refused(world, lambda: world.session().thread().record([row]))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        (field, bad)
        for field in ("id", "name", "result_id", "reasoning_id")
        for bad in BAD
        if (field, bad) not in (("id", "int"), ("id", "bool"))
    ],
)
def test_a_model_client_tool_call_id_field_must_be_an_exact_str(field: str, bad: str) -> None:
    values: dict[str, Any] = {
        "id": "c1",
        "name": "x",
        "result_id": "r1",
        "reasoning_id": "s1",
        field: BAD[bad],
    }
    world = World(
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=[LlmToolCall(**values)])]
    )

    with pytest.raises(HarnessError) as refused:
        world.runtime.send(world.session(), "go")

    assert harness_code(refused.value) == "inconsistent_host_value"
    assert world.counts == {}
    stored = [entry["message"] for entry in world.document()["messages"]]
    assert not any(row.get("type") == "assistant" for row in stored)


@pytest.mark.parametrize(("bad", "text"), [("int", "5"), ("bool", "true")])
def test_a_model_client_call_id_that_is_no_text_counts_as_its_json_text(
    bad: str, text: str
) -> None:
    calls = [LlmToolCall(BAD[bad], "x", {})]
    world = World([LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)])

    [question] = world.runtime.send(world.session(), "go").pending_approvals
    assert world.counts == {}
    record_approval(world.session(), question.id, True)
    world.runtime.send(world.session(), "")
    assert world.counts == {"x": 1}
    world.runtime.send(world.session(), "")
    world.runtime.send(world.session(), "next")

    assert world.counts == {"x": 1}
    stored = [entry["message"] for entry in world.document()["messages"]]
    assert [c["id"] for row in stored for c in row.get("tool_calls") or []] == [text]
    assert [
        result["tool_call_id"] for row in stored for result in row.get("tool_results") or []
    ] == [text]


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("path", ["record_approval", "decide"])
def test_a_decision_approval_id_must_be_an_exact_str(path: str, bad: str) -> None:
    world = World(
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "x", {})])]
    )
    parked = world.runtime.send(world.session(), "go")
    assert parked.pending_approvals

    def decide() -> None:
        if path == "record_approval":
            record_approval(world.session(), BAD[bad], True)
        else:
            world.runtime.decide(world.session(), BAD[bad], True)

    is_text = isinstance(BAD[bad], str)
    _refused(world, decide, "inconsistent_host_value" if is_text else "approval_not_pending")


def test_exact_str_ids_are_accepted() -> None:
    world = World()
    world.session().thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [_call()],
                "tool_approval_requests": [{"approval_id": "a1", "tool_call_id": "c1"}],
            },
        ]
    )

    assert [row.get("type") for row in world.session().thread().rows()] == ["user", "assistant"]


# -- the check reads what is STORED, not what the value presents -------------


class IteratesClean(list):  # type: ignore[type-arg]
    """A list whose iteration presents string ids while its storage (what
    JSON writes) holds the int 7."""

    def __iter__(self) -> Any:
        return iter([_call()])

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: Any) -> Any:
        return _call()


class ItemsDiffer(dict):  # type: ignore[type-arg]
    """A mapping whose keys and ``[k]`` read clean while ``items()`` (what
    JSON writes) carries other values."""

    def __init__(self, shown: dict[str, Any], stored: dict[str, Any]) -> None:
        super().__init__(shown)
        self._stored = stored

    def items(self) -> Any:
        return self._stored.items()


def test_a_list_that_iterates_clean_ids_but_stores_an_int_id_is_refused() -> None:
    world = World()
    calls = IteratesClean([_call(id=7)])
    row = {"type": "assistant", "content": "", "tool_calls": calls}

    _refused(world, lambda: world.session().thread().record([row]))


def test_a_row_whose_stored_form_adds_a_call_with_an_int_id_is_refused() -> None:
    world = World()
    row = ItemsDiffer(
        {"type": "assistant", "content": "", "tool_calls": [_call()]},
        {"type": "assistant", "content": "", "tool_calls": [_call(), _call(id=7)]},
    )

    _refused(world, lambda: world.session().thread().record([row]))


def test_a_row_whose_stored_form_drops_its_clean_call_for_an_int_id_is_refused() -> None:
    world = World()
    row = ItemsDiffer(
        {"type": "assistant", "content": "", "tool_calls": [_call()]},
        {"type": "assistant", "content": "", "tool_calls": [_call(id=7)]},
    )

    _refused(world, lambda: world.session().thread().record([row]))


def test_a_tool_result_whose_stored_tool_name_is_an_int_is_refused() -> None:
    world = World()
    shown = {"tool_call_id": "c1", "tool_name": "x", "args": {}, "result": "ok"}
    entry = ItemsDiffer(shown, {**shown, "tool_name": 5})
    row = {"type": "tool_result", "tool_results": [entry], "tool_approval_responses": []}

    _refused(world, lambda: world.session().thread().record([row]))


@pytest.mark.parametrize("bad", list(BAD))
def test_a_0_1_0_request_row_approval_id_must_be_an_exact_str(bad: str) -> None:
    # A 0.1.0 thread kept each request in its own row; the reader takes the
    # request's ``id`` as both its approval id and its call id.
    world = World()
    step = {"type": "assistant", "content": "", "tool_calls": [_call()]}
    request = {"type": "tool_approval_request", "approvals": [{"id": BAD[bad]}]}

    _refused(world, lambda: world.session().thread().record([step, request]))


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("field", ["tool_call_id", "name", "tool_call_result_id"])
def test_a_0_1_0_result_row_own_id_field_must_be_an_exact_str(field: str, bad: str) -> None:
    # A 0.1.0 result row carries its one result in its own fields.
    world = World()
    step = {"type": "assistant", "content": "", "tool_calls": [_call()]}
    result = {"type": "tool_result", "tool_call_id": "c1", "name": "x", "result": "ok"}
    result[field] = BAD[bad]

    _refused(world, lambda: world.session().thread().record([step, result]))


def test_0_1_0_rows_with_exact_str_ids_are_accepted() -> None:
    world = World()
    step = {"type": "assistant", "content": "", "tool_calls": [_call()]}
    request = {"type": "tool_approval_request", "approvals": [{"id": "c1"}]}
    result = {"type": "tool_result", "tool_call_id": "c1", "name": "x", "result": "ok"}

    world.session().thread().record([step, request, result])

    assert world.counts == {}


#: The provider items an assistant row's ``additional_content`` may carry,
#: each naming a call by its identifiers.
_ITEMS: dict[str, tuple[str, dict[str, Any], tuple[str, ...]]] = {
    "output_items": (
        "output_items",
        {"type": "function_call", "id": "fc_1", "call_id": "r1", "name": "x", "arguments": "{}"},
        ("id", "call_id", "name"),
    ),
    "content_blocks": (
        "content_blocks",
        {"type": "tool_use", "id": "c1", "name": "x", "input": {}},
        ("id", "name"),
    ),
    "tool_calls": (
        "tool_calls",
        {"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}},
        ("id",),
    ),
}

_ITEM_CASES = [
    (items, field, bad)
    for items, (_, _, fields) in _ITEMS.items()
    for field in fields
    for bad in BAD
] + [("tool_calls", "function.name", bad) for bad in BAD]


def _item_with(items: str, field: str, value: Any) -> dict[str, Any]:
    item = copy.deepcopy(_ITEMS[items][1])
    if field == "function.name":
        item["function"]["name"] = value
    else:
        item[field] = value
    return item


@pytest.mark.parametrize(("items", "field", "bad"), _ITEM_CASES)
def test_a_host_provider_item_id_field_must_be_an_exact_str(
    items: str, field: str, bad: str
) -> None:
    world = World()
    row = {
        "type": "assistant",
        "content": "",
        "tool_calls": [_call()],
        "additional_content": {items: [_item_with(items, field, BAD[bad])]},
    }

    _refused(world, lambda: world.session().thread().record([row]))


@pytest.mark.parametrize(("items", "field", "bad"), _ITEM_CASES)
def test_a_model_client_provider_item_id_field_must_be_an_exact_str(
    items: str, field: str, bad: str
) -> None:
    world = World(
        [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "x", {}, result_id="r1")],
                additional_content={items: [_item_with(items, field, BAD[bad])]},
            ),
            LlmResponse(text="done", finish_reason="stop"),
        ]
    )

    with pytest.raises(HarnessError) as refused:
        world.runtime.send(world.session(), "go")

    assert harness_code(refused.value) == "inconsistent_host_value"
    assert world.counts == {}
    stored = [entry["message"] for entry in (world.document() or {}).get("messages", [])]
    assert not any(row.get("type") == "assistant" and row.get("tool_calls") for row in stored)
    assert len(world.requests) == 1


@pytest.mark.parametrize("items", list(_ITEMS))
def test_provider_items_with_exact_str_ids_are_accepted(items: str) -> None:
    world = World()
    row = {
        "type": "assistant",
        "content": "",
        "tool_calls": [_call()],
        "additional_content": {items: [_item_with(items, "id", "c1")]},
    }

    world.session().thread().record([row])
