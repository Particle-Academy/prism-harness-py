"""A step is sealed once, and what is checked is what runs and is stored.

The row a step is stored as (:func:`as_ran`) is closed over its provider
items, fail closed: a call whose own arguments cannot be used is refused,
and then, until nothing changes, every call named by an item that names a
refused call or carries a deciding field that cannot be used (the seal's own
marker included). So when an item's identifiers name both a usable call and
a refused one, both are refused. Properties:

- P1: sealing a sealed row changes nothing;
- P2: no call runs unless the stored row records it usable;
- P3: with no item naming a usable and a refused call, nothing changes;
- P4: the refused calls do not depend on the order of items or calls.

And the runtime decides on that one sealed row: the call it records as
unusable never runs, and gets the outcome an unusable call gets.
"""

from __future__ import annotations

import copy
import json
import random
import tempfile
from collections.abc import Callable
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
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD, as_ran

RAW = 'ZQXRAW{"a": '
USABLE = '{"a": 1}'
NOT_RUN = "Not run: the arguments for t are not a JSON object."


def _calls(*names: str) -> list[dict[str, Any]]:
    """``m`` is refused in itself; every other call is usable."""
    return [
        {"id": n, "result_id": "r" + n, "name": "t", "arguments": RAW if n == "m" else USABLE}
        for n in names
    ]


def _fc(id_: str, call_id: str, arguments: str = USABLE) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": id_,
        "call_id": call_id,
        "name": "t",
        "arguments": arguments,
    }


#: name -> (calls, provider items, the calls refused).
SHAPES: dict[str, tuple[list[str], dict[str, Any], set[str]]] = {
    "crossed": (["v", "m"], {"output_items": [_fc("m", "rv")]}, {"v", "m"}),
    "mirror": (["v", "m"], {"output_items": [_fc("v", "rm")]}, {"v", "m"}),
    "other-item-type-naming-both": (
        ["v", "m"],
        {"output_items": [{"type": "custom_tool_call", "id": "v", "call_id": "rm", "input": "x"}]},
        {"v", "m"},
    ),
    "call-item-with-no-argument-fields": (
        ["v", "m"],
        {"output_items": [{"type": "function_call", "id": "v", "call_id": "rm", "name": "t"}]},
        {"v", "m"},
    ),
    "other-item-with-no-argument-fields": (
        ["v", "m"],
        {"output_items": [{"type": "reasoning", "id": "m", "call_id": "rv"}]},
        {"v", "m"},
    ),
    "crossed-via-result-ids": (["v", "m"], {"output_items": [_fc("rm", "rv")]}, {"v", "m"}),
    "block-naming-both": (
        ["v", "m"],
        {"content_blocks": [{"type": "tool_use", "id": "rm", "name": "t", "input": {"a": 1}}]},
        {"m"},
    ),
    "chain-v-m-w": (
        ["v", "m", "w"],
        # The first item names two usable calls; only once the second has
        # refused v does it refuse w (a second iteration).
        {"output_items": [_fc("w", "rv"), _fc("v", "rm")]},
        {"v", "m", "w"},
    ),
    "uncrossed-control": (
        ["v", "m"],
        {"output_items": [_fc("fc_v", "rv"), _fc("fc_m", "rm", RAW)]},
        {"m"},
    ),
    "item-names-v-raw": (
        ["v"],
        {
            "output_items": [
                {"type": "function_call", "call_id": "rv", "name": "t", "arguments": RAW}
            ]
        },
        {"v"},
    ),
    "marker-in-item-naming-v": (
        ["v"],
        {"output_items": [_fc("fc_v", "rv", UNUSABLE_ARGUMENTS_RECORD)]},
        {"v"},
    ),
}


def _row(calls: list[dict[str, Any]], content: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": copy.deepcopy(calls),
        "additional_content": copy.deepcopy(content),
    }


def _refused(row: dict[str, Any]) -> set[str]:
    return {call["id"] for call in row["tool_calls"] if call.get("arguments_malformed") is True}


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_seal_refuses_every_call_an_item_ties_to_a_refused_one(name: str) -> None:
    names, content, refused = SHAPES[name]
    once = as_ran(_row(_calls(*names), content))
    assert _refused(once) == refused
    for call in once["tool_calls"]:
        if call["id"] not in refused:
            assert call["arguments"] == {"a": 1}
    assert as_ran(copy.deepcopy(once)) == once  # P1


def _run(
    names: list[str], content: dict[str, Any]
) -> tuple[list[str], dict[str, Any], list[dict[str, Any]]]:
    directory = tempfile.mkdtemp(prefix="prism-one-seal-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = (
        harness.for_(Participant("User", 1))
        .session("one-seal")
        .using_mode("chat")
        .using_provider("openai")
        .using_model("m")
    )
    calls = [
        LlmToolCall(call["id"], "t", call["arguments"], call["result_id"])
        for call in _calls(*names)
    ]
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=calls,
            additional_content=copy.deepcopy(content),
        ),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    ran: list[str] = []

    def client(request: LlmRequest) -> LlmResponse:
        return responses.pop(0)

    class Tool:
        name = "t"

        def handle(self, args: dict[str, Any]) -> str:
            ran.append(json.dumps(args, sort_keys=True))
            return "ok"

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(Tool()),
        modes=ModeRegistry(
            {
                "default": "chat",
                "modes": {"chat": {"tools": ["t"], "max_steps": 4, "requires_approval": []}},
            }
        ),
    )
    runtime.send(session, "go")
    rows = [record.message for record in session.thread().messages()]
    step: dict[str, Any] = next(
        row for row in rows if row.get("type") == "assistant" and row.get("tool_calls")
    )
    results: list[dict[str, Any]] = [
        entry for row in rows if row.get("type") == "tool_result" for entry in row["tool_results"]
    ]
    return ran, step, results


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_runtime_runs_exactly_the_calls_the_stored_row_records_usable(name: str) -> None:
    names, content, refused = SHAPES[name]
    ran, step, results = _run(names, content)
    assert _refused(step) == refused
    assert ran == ['{"a": 1}'] * (len(names) - len(refused))  # P2
    outcomes = {entry["tool_call_id"]: entry["result"] for entry in results}
    assert {k for k, v in outcomes.items() if v == NOT_RUN} == refused
    assert as_ran(copy.deepcopy(step)) == step  # stored as checked: one seal


# -- seeded property test: P1, P4 (and P2 at the runtime seam, fewer cases)


def _random_step(rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n = rng.randint(1, 4)
    calls = [
        {
            "id": f"c{i}",
            "result_id": f"r{i}",
            "name": "t",
            "arguments": rng.choice([USABLE, USABLE, RAW, "{}"]),
        }
        for i in range(n)
    ]
    identities = [f"c{i}" for i in range(n)] + [f"r{i}" for i in range(n)] + ["x1", "x2"]
    values = [USABLE, "{}", RAW, UNUSABLE_ARGUMENTS_RECORD]
    content: dict[str, Any] = {}
    for listed in ("output_items", "content_blocks", "tool_calls"):
        items: list[dict[str, Any]] = []
        for _ in range(rng.randint(0, 3)):
            kind = rng.choice(["function_call", "tool_use", "custom_tool_call", "function"])
            item: dict[str, Any] = {"type": kind, "name": "t"}
            for field in ("id", "call_id"):
                if rng.random() < 0.7:
                    item[field] = rng.choice(identities)
            if kind == "function_call":
                item["arguments"] = rng.choice(values)
            elif kind == "tool_use":
                item["input"] = rng.choice([{"a": 1}, {}, RAW, UNUSABLE_ARGUMENTS_RECORD])
            elif kind == "function":
                item["function"] = {"arguments": rng.choice(values)}
            else:
                item["input"] = rng.choice(["free text", RAW])
            items.append(item)
        if items:
            content[listed] = items
    return calls, content


@pytest.mark.parametrize("seed", range(4))
def test_seeded_the_seal_is_a_fixed_point_and_order_free(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(100):
        calls, content = _random_step(rng)
        once = as_ran(_row(calls, content))
        assert as_ran(copy.deepcopy(once)) == once  # P1
        shuffled_calls = copy.deepcopy(calls)
        rng.shuffle(shuffled_calls)
        shuffled = {name: rng.sample(items, len(items)) for name, items in content.items()}
        assert _refused(as_ran(_row(shuffled_calls, shuffled))) == _refused(once)  # P4


def _held(store: FileSessionStore) -> Callable[[], FileSessionStore]:
    return lambda: store


@pytest.mark.parametrize("seed", range(2))
def test_seeded_no_call_runs_unless_stored_usable(seed: int) -> None:
    rng = random.Random(1000 + seed)
    for _ in range(12):
        calls, content = _random_step(rng)
        names = [call["id"] for call in calls]
        directory = tempfile.mkdtemp(prefix="prism-one-seal-p2-")
        store = FileSessionStore(directory)
        harness = PrismHarness(
            drivers={"files": _held(store)},
            stores={"ephemeral": "files", "durable": "files"},
        )
        session = (
            harness.for_(Participant("User", 1))
            .session("p2")
            .using_mode("chat")
            .using_provider("openai")
            .using_model("m")
        )
        responses = [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall(c["id"], "t", c["arguments"], c["result_id"]) for c in calls
                ],
                additional_content=content,
            ),
            LlmResponse(text="done", finish_reason="stop"),
        ]
        ran: list[str] = []

        def client(request: LlmRequest, replies: list[LlmResponse] = responses) -> LlmResponse:
            return replies.pop(0)

        class Tool:
            name = "t"

            def handle(self, args: dict[str, Any], seen: list[str] = ran) -> str:
                seen.append(json.dumps(args, sort_keys=True))
                return "ok"

        AgentRuntime(
            client=client,
            tools=ToolRegistry().register(Tool()),
            modes=ModeRegistry(
                {
                    "default": "chat",
                    "modes": {"chat": {"tools": ["t"], "max_steps": 4, "requires_approval": []}},
                }
            ),
        ).send(session, "go")
        step = next(
            record.message
            for record in session.thread().messages()
            if record.message.get("type") == "assistant" and record.message.get("tool_calls")
        )
        assert len(ran) == len(names) - len(_refused(step))  # P2
        assert step == as_ran(copy.deepcopy(step))
