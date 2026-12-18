"""Each tool call is sent under a wire id no earlier row of the request used.

Read as OUTPUT only: the messages each model request carries, and the bodies
prism-py's own provider maps build from them (Anthropic ``messages``, OpenAI
Responses ``input``, Chat Completions ``messages``). No request carries a
tool call id (or a Responses item id or call id) twice; every call is
answered by the result written for ITS arguments; request k is sent again
unchanged at the start of request k+1; the rows as stored keep the original
ids and an approval stays bound to the stored call. Offline; every store is
in memory.
"""

from __future__ import annotations

import copy
import itertools
import json
from collections.abc import Sequence
from typing import Any

import pytest
from test_g418_duplicate_item_ids import duplicate_ids

from prism_harness import (
    AgentRuntime,
    Durability,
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
    record_approval,
)
from prism_harness.thread_rows import placed_view, thread_view


def request_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from prism_harness.thread_rows import request_view as view

    return view(rows)


def with_wire_ids(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from prism_harness.wire_ids import with_wire_ids as wire

    return wire(rows)


class _Durable(MemorySessionStore):
    def durability(self) -> Durability:
        return Durability.DURABLE


class _Weather:
    def __init__(self, ran: list[dict[str, Any]]) -> None:
        self._ran = ran

    @property
    def name(self) -> str:
        return "weather"

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(dict(args))
        return f"weather in {args.get('city')}"


class Rig:
    def __init__(
        self, steps: list[LlmResponse], gated: tuple[str, ...] = (), extra: tuple[Any, ...] = ()
    ) -> None:
        harness = PrismHarness(
            drivers={"m": MemorySessionStore, "d": _Durable},
            stores={"ephemeral": "m", "durable": "d"},
        )
        self.session: Session = harness.for_(Participant("User", 1)).session("wire")
        self.session.using_mode("m").using_provider("anthropic")
        self.ran: list[dict[str, Any]] = []
        self.requests: list[LlmRequest] = []
        queue = list(steps)
        tools = ToolRegistry().register(_Weather(self.ran))
        for tool in extra:
            tools.register(tool)

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            if queue:
                return queue.pop(0)
            return LlmResponse(text="Done.", finish_reason="stop")

        self.agent = AgentRuntime(
            client=client,
            modes=ModeRegistry(
                {
                    "default": "m",
                    "modes": {
                        "m": {
                            "system_prompt": "W.",
                            "tools": ["weather", *(tool.name for tool in extra)],
                            "max_steps": 6,
                            "requires_approval": list(gated),
                        }
                    },
                }
            ),
            tools=tools,
        )

    def messages(self, at: int) -> list[dict[str, Any]]:
        plain: list[dict[str, Any]] = json.loads(json.dumps(self.requests[at].messages))
        return plain

    def stored_call_ids(self) -> list[str]:
        return [
            call["id"]
            for entry in self.session.thread().messages()
            if entry.message.get("type") == "assistant"
            for call in entry.message.get("tool_calls") or []
            if isinstance(call, dict)
        ]


def step(*calls: LlmToolCall) -> LlmResponse:
    return LlmResponse(text="", finish_reason="tool_calls", tool_calls=list(calls))


def call(id: str, city: str, result_id: str | None = None) -> LlmToolCall:
    return LlmToolCall(id, "weather", {"city": city}, result_id)


def wire(messages: list[dict[str, Any]]) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Every id a request sends for a call, and for each result the call it
    names with the arguments of both."""
    ids: list[str] = []
    args: dict[str, str] = {}
    pairs: list[tuple[str, str, str]] = []
    for row in messages:
        if row["type"] == "assistant":
            for sent in row.get("tool_calls") or []:
                ids.append(sent["id"])
                if isinstance(sent.get("result_id"), str) and sent["result_id"] != sent["id"]:
                    ids.append(sent["result_id"])
                args[sent["id"]] = json.dumps(sent["arguments"], sort_keys=True)
        if row["type"] == "tool_result":
            for result in row.get("tool_results") or []:
                pairs.append(
                    (
                        result["tool_call_id"],
                        args.get(result["tool_call_id"], "?"),
                        json.dumps(result["args"], sort_keys=True),
                    )
                )
    return ids, pairs


def assert_clean(rig: Rig) -> None:
    for at, request in enumerate(rig.requests):
        ids, pairs = wire(rig.messages(at))
        assert len(set(ids)) == len(ids), (at, ids)
        for id_, sent, answered in pairs:
            assert answered == sent, (at, id_)
        for provider in ("anthropic", "openai", "mistral"):
            assert duplicate_ids(request) == [], (at, provider)


def assert_prefixes(rig: Rig) -> None:
    for at in range(1, len(rig.requests)):
        earlier = rig.messages(at - 1)
        assert rig.messages(at)[: len(earlier)] == earlier, at


# --- each same-id instance gets its own result, at the runtime's seam ------


def test_two_calls_the_model_emits_in_one_step_with_one_id_each_get_their_own_result() -> None:
    rig = Rig([step(call("c1", "Paris"), call("c1", "Rome"))])
    rig.agent.send(rig.session, "Paris and Rome?")

    assert rig.ran == [{"city": "Paris"}, {"city": "Rome"}]
    ids, pairs = wire(rig.messages(1))
    assert ids == ["c1", "c1_1"]
    assert pairs == [
        ("c1", '{"city": "Paris"}', '{"city": "Paris"}'),
        ("c1_1", '{"city": "Rome"}', '{"city": "Rome"}'),
    ]
    results = [
        (r["tool_call_id"], r["result"])
        for m in rig.messages(1)
        if m["type"] == "tool_result"
        for r in m["tool_results"]
    ]
    assert results == [("c1", "weather in Paris"), ("c1_1", "weather in Rome")]
    assert_clean(rig)
    # Stored: both calls keep the id the model gave them.
    assert rig.stored_call_ids() == ["c1", "c1"]


def test_a_later_step_reusing_an_answered_id_is_sent_under_a_new_wire_id() -> None:
    rig = Rig([step(call("c1", "Paris")), step(call("c1", "Rome"))])
    rig.agent.send(rig.session, "Paris, then Rome?")

    assert wire(rig.messages(-1))[0] == ["c1", "c1_1"]
    assert_clean(rig)
    assert_prefixes(rig)
    assert rig.stored_call_ids() == ["c1", "c1"]


def test_a_responses_call_reused_keeps_the_fc_prefix_and_renames_its_call_id() -> None:
    rig = Rig([step(call("fc_1", "Paris", "call_1")), step(call("fc_1", "Rome", "call_1"))])
    rig.session.using_provider("openai")
    rig.agent.send(rig.session, "Paris, then Rome?")

    last = rig.messages(-1)
    assert wire(last)[0] == ["fc_1", "call_1", "fc_1_1", "call_1_1"]
    results = [
        (r["tool_call_id"], r["tool_call_result_id"])
        for m in last
        if m["type"] == "tool_result"
        for r in m["tool_results"]
    ]
    assert results == [("fc_1", "call_1"), ("fc_1_1", "call_1_1")]
    assert_clean(rig)


def test_an_item_id_equal_to_its_call_id_stays_equal_when_renamed() -> None:
    rig = Rig([step(call("c1", "Paris", "c1")), step(call("c1", "Rome", "c1"))])
    rig.agent.send(rig.session, "Paris, then Rome?")

    calls = [
        (c["id"], c["result_id"])
        for m in rig.messages(-1)
        if m["type"] == "assistant"
        for c in m.get("tool_calls") or []
    ]
    assert calls == [("c1", "c1"), ("c1_1", "c1_1")]


@pytest.mark.parametrize("order", ["decided-first", "copied-first"])
@pytest.mark.parametrize("shape", ["changed-args", "original-and-changed"])
def test_a_host_changed_copy_of_the_parked_step_never_sends_an_id_twice(
    order: str, shape: str
) -> None:
    """A host records a copy of the parked step with other arguments (alone,
    or beside the original call): every request sends each call once, each
    answered for its own arguments; the stored steps still name c1."""
    rig = Rig([step(call("c1", "Paris"))], gated=("weather",))
    first = rig.agent.send(rig.session, "go")
    approval = first.pending_approvals[0].id

    def decide() -> None:
        try:
            record_approval(rig.session, approval, True)
        except HarnessError:
            pass

    if order == "decided-first":
        decide()
    parked = next(
        entry.message
        for entry in rig.session.thread().messages()
        if entry.message.get("type") == "assistant" and entry.message.get("tool_calls")
    )
    copied = copy.deepcopy(parked)
    original = copied["tool_calls"][0]
    changed = {**original, "arguments": {"city": "Rome"}}
    copied["tool_calls"] = [changed] if shape == "changed-args" else [original, changed]
    rig.session.thread().record([copied])
    if order == "copied-first":
        decide()
    for _ in range(3):
        try:
            rig.agent.send(rig.session, "")
        except HarnessError:
            pass
    rig.agent.send(rig.session, "next")

    assert len(rig.requests) > 1
    assert_clean(rig)
    assert set(rig.stored_call_ids()) == {"c1"}


def test_the_request_view_names_an_approval_by_its_calls_wire_id_and_storage_keeps_the_original() -> (
    None
):
    """thr-0079/thr-0080's shape at the seam: weather w1 runs, then book w1
    needs approval. Stored, both calls and the approval name w1; the view
    sent names the second call and its approval request w1_1; the decision
    binds the stored call and it runs."""
    ran: list[str] = []

    class Book:
        name = "book"

        def handle(self, args: dict[str, Any]) -> Any:
            ran.append("book")
            return "booked"

    rig = Rig(
        [
            step(LlmToolCall("w1", "weather", {"city": "Paris"})),
            step(LlmToolCall("w1", "book", {"city": "Rome"})),
        ],
        gated=("book",),
        extra=(Book(),),
    )
    paused = rig.agent.send(rig.session, "Weather in Paris, then book Rome?")
    assert rig.stored_call_ids() == ["w1", "w1"]
    stored_requests = [
        request["tool_call_id"]
        for entry in rig.session.thread().messages()
        if entry.message.get("type") == "assistant"
        for request in entry.message.get("tool_approval_requests") or []
    ]
    assert stored_requests == ["w1"]

    view = request_view(list(rig.session.thread().rows()))
    steps = [m for m in view if m["type"] == "assistant" and m["tool_calls"]]
    assert [c["id"] for s in steps for c in s["tool_calls"]] == ["w1", "w1_1"]
    assert [r["tool_call_id"] for r in steps[-1]["tool_approval_requests"]] == ["w1_1"]

    record_approval(rig.session, paused.pending_approvals[0].id, True)
    rig.agent.send(rig.session, "")
    assert ran == ["book"]
    assert_clean(rig)
    assert rig.stored_call_ids() == ["w1", "w1"]


def test_a_stored_step_whose_same_id_results_contradict_their_calls_is_refused_and_nothing_is_sent() -> (
    None
):
    rig = Rig([])
    rig.session.thread().record(
        [
            {"type": "user", "content": "Paris and Rome?"},
            assistant([("c1", "weather", "Paris"), ("c1", "weather", "Rome")]),
            results([("c1", "weather", "Rome"), ("c1", "weather", "Paris")]),
        ]
    )
    with pytest.raises(HarnessError) as refused:
        rig.agent.send(rig.session, "next")
    assert refused.value.code == "duplicate_tool_call_id"
    assert rig.requests == []


# --- rows straight through the request view --------------------------------


def assistant(calls: list[tuple[str, str, str]]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": id_,
                "name": name,
                "arguments": {"city": city},
                "result_id": None,
                "reasoning_id": None,
                "reasoning_summary": None,
            }
            for id_, name, city in calls
        ],
        "additional_content": {},
        "tool_approval_requests": [],
    }


def results(entries: Sequence[tuple[str, str | None, str]]) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [
            {
                "tool_call_id": id_,
                **({} if name is None else {"tool_name": name}),
                "args": {"city": city},
                "result": f"{name}-{city}",
                "tool_call_result_id": None,
                "artifacts": [],
            }
            for id_, name, city in entries
        ],
        "tool_approval_responses": [],
    }


def sent_calls(view: list[dict[str, Any]]) -> list[str]:
    return [c["id"] for m in view if m["type"] == "assistant" for c in m.get("tool_calls") or []]


def sent_results(view: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (r["tool_call_id"], r["result"])
        for m in view
        if m["type"] == "tool_result"
        for r in m["tool_results"]
    ]


def test_an_original_lookalike_id_moves_the_remap_past_it() -> None:
    """An original c1_1 beside two c1: the second c1 skips c1_1 (taken) and
    is sent as c1_2."""
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("c1", "weather", "A"), ("c1_1", "weather", "B"), ("c1", "weather", "C")]),
        results([("c1", "weather", "A"), ("c1_1", "weather", "B"), ("c1", "weather", "C")]),
    ]
    view = request_view(rows)
    assert sent_calls(view) == ["c1", "c1_1", "c1_2"]
    assert sent_results(view) == [
        ("c1", "weather-A"),
        ("c1_1", "weather-B"),
        ("c1_2", "weather-C"),
    ]


def test_an_id_at_the_64_character_cap_takes_the_hash_form_when_repeated() -> None:
    long = "a" * 64
    view = request_view(
        [
            {"type": "user", "content": "Go."},
            assistant([(long, "weather", "A"), (long, "weather", "B")]),
            results([(long, "weather", "A"), (long, "weather", "B")]),
        ]
    )
    first, second = sent_calls(view)
    assert first == long
    assert second != long and len(second) <= 64
    assert set(second) <= set("abcdefghijklmnopqrstuvwxyz0123456789_-ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert sent_results(view) == [(long, "weather-A"), (second, "weather-B")]


def test_an_id_outside_the_wire_alphabet_takes_the_hash_form_when_repeated() -> None:
    view = request_view(
        [
            {"type": "user", "content": "Go."},
            assistant([("call.x", "weather", "A"), ("call.x", "weather", "B")]),
            results([("call.x", "weather", "A"), ("call.x", "weather", "B")]),
        ]
    )
    first, second = sent_calls(view)
    assert first == "call.x"
    assert second.startswith("callx_") and len(second) == len("callx_") + 16
    assert sent_results(view) == [("call.x", "weather-A"), (second, "weather-B")]


def test_two_long_ids_sharing_a_prefix_are_sent_under_four_distinct_ids() -> None:
    one, two = "y" * 47 + "_tail_one_xxxxxxx", "y" * 47 + "_tail_two_xxxxxxx"
    view = request_view(
        [
            {"type": "user", "content": "Go."},
            assistant([(one, "weather", "A"), (one, "weather", "B")]),
            results([(one, "weather", "A"), (one, "weather", "B")]),
            assistant([(two, "weather", "C"), (two, "weather", "D")]),
            results([(two, "weather", "C"), (two, "weather", "D")]),
        ]
    )
    ids = sent_calls(view)
    assert len(set(ids)) == 4 and all(len(i) <= 64 for i in ids)


def test_an_empty_id_is_sent_once_and_its_repeat_is_renamed() -> None:
    view = request_view(
        [
            {"type": "user", "content": "Go."},
            assistant([("", "weather", "A"), ("", "weather", "B")]),
            results([("", "weather", "A"), ("", "weather", "B")]),
        ]
    )
    first, second = sent_calls(view)
    assert first == "" and second not in ("", None)
    assert sent_results(view) == [("", "weather-A"), (second, "weather-B")]


def test_request_k_is_sent_again_unchanged_at_the_start_of_request_k_plus_one() -> None:
    rows: list[dict[str, Any]] = [{"type": "user", "content": "Go."}]
    views = []
    for city in ("A", "B", "C"):
        rows += [assistant([("c1", "weather", city)]), results([("c1", "weather", city)])]
        views.append(request_view(rows))
    for earlier, later in itertools.pairwise(views):
        assert later[: len(earlier)] == earlier
    assert sent_calls(views[-1]) == ["c1", "c1_1", "c1_2"]


def test_the_rows_given_are_never_changed() -> None:
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("c1", "weather", "A"), ("c1", "weather", "B")]),
        results([("c1", "weather", "A"), ("c1", "weather", "B")]),
    ]
    before = copy.deepcopy(rows)
    request_view(rows)
    assert rows == before


def test_a_result_for_an_earlier_steps_call_after_the_next_steps_calls_is_refused() -> None:
    with pytest.raises(HarnessError) as refused:
        with_wire_ids(
            [
                assistant([("c1", "weather", "A")]),
                results([("c1", "weather", "A")]),
                assistant([("c2", "weather", "B")]),
                results([("c2", "weather", "B"), ("c1", "weather", "A")]),
            ]
        )
    assert refused.value.code == "duplicate_tool_call_id"


def test_more_same_id_results_than_calls_is_refused() -> None:
    with pytest.raises(HarnessError) as refused:
        with_wire_ids(
            [
                assistant([("c1", "weather", "A"), ("c1", "weather", "B")]),
                results([("c1", "weather", "A"), ("c1", "weather", "B"), ("c1", "weather", "B")]),
            ]
        )
    assert refused.value.code == "duplicate_tool_call_id"


def test_fewer_same_id_results_than_calls_is_refused_and_none_at_all_is_sent() -> None:
    with pytest.raises(HarnessError):
        with_wire_ids(
            [
                assistant([("c1", "weather", "A"), ("c1", "weather", "B")]),
                results([("c1", "weather", "A")]),
            ]
        )
    sent = with_wire_ids([assistant([("c1", "weather", "A"), ("c1", "weather", "B")])])
    assert sent_calls(sent) == ["c1", "c1_1"]


def test_same_id_results_with_absent_or_empty_arguments_make_no_claim() -> None:
    bare = results([("c1", "weather", "A"), ("c1", "weather", "B")])
    del bare["tool_results"][0]["args"]
    bare["tool_results"][1]["args"] = {}
    sent = with_wire_ids([assistant([("c1", "weather", "A"), ("c1", "weather", "B")]), bare])
    assert [r["tool_call_id"] for r in sent[1]["tool_results"]] == ["c1", "c1_1"]


def test_distinct_ids_pair_by_id_in_any_order() -> None:
    sent = with_wire_ids(
        [
            assistant([("a", "weather", "A"), ("b", "weather", "B")]),
            results([("b", "weather", "B"), ("a", "weather", "A")]),
        ]
    )
    assert [r["tool_call_id"] for r in sent[1]["tool_results"]] == ["b", "a"]


# --- reorder rule v2 ---------------------------------------------------------


def test_g392_shrunk_case_is_sent_each_result_to_its_own_call() -> None:
    """b/free, b/echo (gated, denied), b/free; results stored free, free,
    echo: the frees fill the two free calls in row order and echo its call."""
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("b", "free", "1"), ("b", "echo", "2"), ("b", "free", "3")]),
        results([("b", "free", "1"), ("b", "free", "3"), ("b", "echo", "2")]),
    ]
    view = request_view(rows)
    assert sent_calls(view) == ["b", "b_1", "b_2"]
    assert sent_results(view) == [("b", "free-1"), ("b_1", "echo-2"), ("b_2", "free-3")]
    assert placed_view(rows)[-1]["tool_results"][1]["tool_name"] == "echo"


def test_the_g392_shrunk_case_at_the_seam_is_sent_and_each_result_answers_its_own_call() -> None:
    rig = Rig([])
    rig.session.thread().record(
        [
            {"type": "user", "content": "Go."},
            assistant([("b", "free", "1"), ("b", "echo", "2"), ("b", "free", "3")]),
            results([("b", "free", "1"), ("b", "free", "3"), ("b", "echo", "2")]),
        ]
    )
    rig.agent.send(rig.session, "next")
    assert len(rig.requests) == 1
    assert sent_results(rig.messages(0)) == [
        ("b", "free-1"),
        ("b_1", "echo-2"),
        ("b_2", "free-3"),
    ]
    assert_clean(rig)


def test_two_same_id_calls_with_different_tools_stored_in_the_other_order_are_put_in_call_order() -> (
    None
):
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("dup", "echo", "1"), ("dup", "free", "2")]),
        results([("dup", "free", "2"), ("dup", "echo", "1")]),
    ]
    view = request_view(rows)
    assert sent_results(view) == [("dup", "echo-1"), ("dup_1", "free-2")]


def test_same_id_calls_sharing_a_tool_name_keep_row_order_and_a_contradiction_is_refused() -> None:
    """thr-0049's rule: the name cannot decide, row order is kept, and a
    result whose arguments contradict its in-order call is refused."""
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("x", "echo", "1"), ("x", "echo", "2")]),
        results([("x", "echo", "2"), ("x", "echo", "1")]),
    ]
    with pytest.raises(HarnessError) as refused:
        request_view(rows)
    assert refused.value.code == "duplicate_tool_call_id"


def test_a_result_with_no_name_under_a_repeated_id_keeps_row_order_and_contradiction_refuses() -> (
    None
):
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("dup", "echo", "1"), ("dup", "free", "2")]),
        results([("dup", None, "2"), ("dup", "echo", "1")]),
    ]
    with pytest.raises(HarnessError) as refused:
        request_view(rows)
    assert refused.value.code == "duplicate_tool_call_id"


def test_a_step_whose_call_ids_are_all_distinct_is_never_reordered() -> None:
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("a", "echo", "1"), ("b", "free", "2")]),
        results([("b", "free", "2"), ("a", "echo", "1")]),
    ]
    assert sent_results(request_view(rows)) == [("b", "free-2"), ("a", "echo-1")]


def test_a_later_steps_results_are_never_moved_into_an_earlier_step() -> None:
    rows = [
        {"type": "user", "content": "Go."},
        assistant([("dup", "echo", "1"), ("dup", "free", "2")]),
        results([("dup", "echo", "1"), ("dup", "free", "2")]),
        assistant([("dup", "free", "3"), ("dup", "echo", "4")]),
        results([("dup", "echo", "4"), ("dup", "free", "3")]),
    ]
    assert sent_results(request_view(rows)) == [
        ("dup", "echo-1"),
        ("dup_1", "free-2"),
        ("dup_2", "free-3"),
        ("dup_3", "echo-4"),
    ]
    # The fold readers see is not the request: it keeps the stored ids.
    assert [c["id"] for m in thread_view(rows) for c in m.get("tool_calls") or []] == ["dup"] * 4


# --- the contradiction check covers the whole request -------------------------


def test_a_host_result_for_a_later_steps_call_stating_an_earlier_calls_arguments_is_refused() -> (
    None
):
    """The later step's single call reuses the earlier step's id, and the
    result a host recorded after it states the earlier call's arguments: it
    cannot be paired with exactly one call, so nothing is sent."""
    rig = Rig([])
    rig.session.thread().record(
        [
            {"type": "user", "content": "Paris, then Rome?"},
            assistant([("c1", "weather", "Paris")]),
            results([("c1", "weather", "Paris")]),
            assistant([("c1", "weather", "Rome")]),
            results([("c1", "weather", "Paris")]),
        ]
    )

    with pytest.raises(HarnessError) as refused:
        rig.agent.send(rig.session, "next")

    assert refused.value.code == "duplicate_tool_call_id"
    assert rig.requests == []


def test_a_later_steps_result_stating_its_own_calls_arguments_is_sent_under_its_wire_id() -> None:
    rig = Rig([])
    rig.session.thread().record(
        [
            {"type": "user", "content": "Paris, then Rome?"},
            assistant([("c1", "weather", "Paris")]),
            results([("c1", "weather", "Paris")]),
            assistant([("c1", "weather", "Rome")]),
            results([("c1", "weather", "Rome")]),
        ]
    )

    rig.agent.send(rig.session, "next")

    assert wire(rig.messages(0))[1] == [
        ("c1", '{"city": "Paris"}', '{"city": "Paris"}'),
        ("c1_1", '{"city": "Rome"}', '{"city": "Rome"}'),
    ]


def test_a_contradiction_through_an_id_that_appears_once_is_not_compared() -> None:
    sent = with_wire_ids(
        [
            assistant([("c9", "weather", "Paris")]),
            results([("c9", "weather", "Rome")]),
        ]
    )
    assert sent_results(sent) == [("c9", "weather-Rome")]


def _stored_block_step(city: str) -> dict[str, Any]:
    """A step whose replayed content holds a tool_use block and no call."""
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [],
        "additional_content": {
            "content_blocks": [
                {"type": "tool_use", "id": "c1", "name": "weather", "input": {"city": city}}
            ]
        },
        "tool_approval_requests": [],
    }


@pytest.mark.parametrize(
    ("first", "second"),
    [("Paris", "Paris"), ("Rome", "Rome")],
    ids=["later-step-result-states-the-stored-arguments", "stored-result-states-the-later-call"],
)
def test_replayed_content_holding_no_call_counts_when_finding_repeated_ids(
    first: str, second: str
) -> None:
    """A row's replayed tool_use block that holds no call shares c1 with a
    later step's call: a result stating the other's arguments is refused,
    whichever of the two it answers."""
    with pytest.raises(HarnessError) as refused:
        with_wire_ids(
            [
                {"type": "user", "content": "Paris, then Rome?"},
                _stored_block_step("Paris"),
                results([("c1", "weather", first)]),
                assistant([("c1", "weather", "Rome")]),
                results([("c1", "weather", second)]),
            ]
        )

    assert refused.value.code == "duplicate_tool_call_id"


def test_replayed_content_holding_no_call_with_results_stating_their_own_arguments_is_sent() -> (
    None
):
    sent = with_wire_ids(
        [
            {"type": "user", "content": "Paris, then Rome?"},
            _stored_block_step("Paris"),
            results([("c1", "weather", "Paris")]),
            assistant([("c1", "weather", "Rome")]),
            results([("c1", "weather", "Rome")]),
        ]
    )

    assert sent_calls(sent) == ["c1_1"]
    assert sent_results(sent) == [("c1", "weather-Paris"), ("c1_1", "weather-Rome")]


def test_a_stored_function_call_item_holding_no_call_counts_by_its_call_id() -> None:
    rows: list[dict[str, Any]] = [
        {"type": "user", "content": "go"},
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [],
            "additional_content": {
                "output_items": [
                    {
                        "type": "function_call",
                        "id": "fc_s",
                        "call_id": "call_x",
                        "name": "weather",
                        "arguments": '{"city":"Paris"}',
                    }
                ]
            },
            "tool_approval_requests": [],
        },
        {
            "type": "tool_result",
            "tool_results": [
                {
                    "tool_call_id": "fc_s",
                    "tool_name": "weather",
                    "args": {},
                    "result": "x",
                    "tool_call_result_id": "call_x",
                    "artifacts": [],
                }
            ],
            "tool_approval_responses": [],
        },
        {
            **assistant([("fc_2", "weather", "Rome")]),
        },
        {
            "type": "tool_result",
            "tool_results": [
                {
                    "tool_call_id": "fc_2",
                    "tool_name": "weather",
                    "args": {"city": "Paris"},
                    "result": "y",
                    "tool_call_result_id": "call_x",
                    "artifacts": [],
                }
            ],
            "tool_approval_responses": [],
        },
    ]
    rows[3]["tool_calls"][0]["result_id"] = "call_x"

    with pytest.raises(HarnessError) as refused:
        with_wire_ids(rows)

    assert refused.value.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("stated", ["Paris", "Rome"], ids=["stored-arguments", "own-arguments"])
def test_a_model_steps_replayed_block_holding_no_call_counts_at_the_seam(stated: str) -> None:
    """The model's first step carries a tool_use block for c1 beside its one
    call c2; its next step calls c1 (gated, parked). A host records c1's
    result stating ``stated``: the stored block's arguments contradict the
    call the result pairs with and nothing is sent; its own are sent."""

    class Book:
        name = "book"

        def handle(self, args: dict[str, Any]) -> Any:
            return "booked"

    first = LlmResponse(
        text="",
        finish_reason="tool_calls",
        tool_calls=[LlmToolCall("c2", "weather", {"city": "Oslo"})],
        additional_content={
            "content_blocks": [
                {"type": "tool_use", "id": "c2", "name": "weather", "input": {"city": "Oslo"}},
                {"type": "tool_use", "id": "c1", "name": "book", "input": {"city": "Paris"}},
            ]
        },
    )
    rig = Rig(
        [first, step(LlmToolCall("c1", "book", {"city": "Rome"}))],
        gated=("book",),
        extra=(Book(),),
    )
    assert rig.agent.send(rig.session, "go").finish_reason == "awaiting_approval"
    rig.session.thread().record([results([("c1", "book", stated)])])
    sent = len(rig.requests)

    if stated == "Paris":
        with pytest.raises(HarnessError) as refused:
            rig.agent.send(rig.session, "next")
        assert refused.value.code == "duplicate_tool_call_id"
        assert len(rig.requests) == sent
    else:
        rig.agent.send(rig.session, "next")
        assert len(rig.requests) == sent + 1


def test_a_call_run_by_a_refused_turn_is_recorded_and_never_runs_again() -> None:
    """A refused turn sends nothing, and a call it ran is recorded: the
    approved sibling runs once, its turn is then refused (a host's result for
    the reused id states the earlier call's arguments), and neither a second
    resume nor a new message runs it again."""
    booked: list[dict[str, Any]] = []

    class Book:
        name = "book"

        def handle(self, args: dict[str, Any]) -> Any:
            booked.append(dict(args))
            return f"booked {args.get('city')}"

    rig = Rig(
        [
            step(LlmToolCall("c1", "book", {"city": "Paris"})),
            step(
                LlmToolCall("c1", "book", {"city": "Rome"}),
                LlmToolCall("b1", "book", {"city": "Oslo"}),
            ),
        ],
        gated=("book",),
        extra=(Book(),),
    )
    first = rig.agent.send(rig.session, "Paris, then Rome and Oslo?")
    record_approval(rig.session, first.pending_approvals[0].id, True)
    parked = rig.agent.send(rig.session, "")
    assert parked.finish_reason == "awaiting_approval"
    assert booked == [{"city": "Paris"}]
    sibling = next(p for p in parked.pending_approvals if p.arguments == {"city": "Oslo"})
    # A host answers the reused id with the EARLIER call's arguments.
    rig.session.thread().record([results([("c1", "book", "Paris")])])
    record_approval(rig.session, sibling.id, True)
    sent = len(rig.requests)

    for prompt in ("", "", "Something else."):
        with pytest.raises(HarnessError) as refused:
            rig.agent.send(rig.session, prompt)
        assert refused.value.code == "duplicate_tool_call_id"

    assert len(rig.requests) == sent
    assert booked == [{"city": "Paris"}, {"city": "Oslo"}]
    stored = [
        result["result"]
        for entry in rig.session.thread().messages()
        if entry.message.get("type") == "tool_result"
        for result in entry.message.get("tool_results") or []
        if result.get("tool_call_id") == "b1"
    ]
    assert stored == ["booked Oslo"]


# --- same-id calls whose provider items are stored in another order ----------


def _sent_by_call(messages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """For each wire id a request sends a call under: the call's arguments,
    the replayed provider content sent under that id, and the result sent
    for it."""
    sent: dict[str, dict[str, Any]] = {}
    for row in messages:
        if row["type"] == "assistant":
            for call in row.get("tool_calls") or []:
                sent.setdefault(call["id"], {})["call"] = call["arguments"]
            extra = row.get("additional_content") or {}
            for block in extra.get("content_blocks") or []:
                if block.get("type") == "tool_use":
                    sent.setdefault(block["id"], {}).setdefault("blocks", []).append(block["input"])
            for item in extra.get("output_items") or []:
                if item.get("type") == "function_call":
                    entry = sent.setdefault(item["id"], {})
                    entry.setdefault("items", []).append(
                        (item.get("call_id"), json.loads(item["arguments"]))
                    )
        if row["type"] == "tool_result":
            for result in row.get("tool_results") or []:
                entry = sent.setdefault(result["tool_call_id"], {})
                entry.setdefault("results", []).append((result["args"], result["result"]))
    return sent


SWAPPED_BLOCKS = [
    {"type": "tool_use", "id": "c1", "name": "weather", "input": {"city": "Rome"}},
    {"type": "tool_use", "id": "c1", "name": "weather", "input": {"city": "Oslo"}},
    {"type": "tool_use", "id": "c1", "name": "weather", "input": {"city": "Paris"}},
]


@pytest.mark.parametrize("writer", ["host", "model"])
def test_same_id_calls_with_provider_blocks_in_another_order_are_each_sent_with_their_own(
    writer: str,
) -> None:
    """Three calls share c1; the stored tool_use blocks hold them in another
    order. Each call's wire id carries its own block, and its own result
    with its own arguments, whatever position each was stored at."""
    calls = [("c1", "weather", "Paris"), ("c1", "weather", "Rome"), ("c1", "weather", "Oslo")]
    if writer == "host":
        rig = Rig([])
        row = assistant(calls)
        row["additional_content"] = {"content_blocks": copy.deepcopy(SWAPPED_BLOCKS)}
        rig.session.thread().record(
            [{"type": "user", "content": "Three cities?"}, row, results(calls)]
        )
        rig.agent.send(rig.session, "next")
        messages = rig.messages(0)
    else:
        rig = Rig(
            [
                LlmResponse(
                    text="",
                    finish_reason="tool_calls",
                    tool_calls=[LlmToolCall(i, n, {"city": c}) for i, n, c in calls],
                    additional_content={"content_blocks": copy.deepcopy(SWAPPED_BLOCKS)},
                )
            ]
        )
        rig.agent.send(rig.session, "Three cities?")
        messages = rig.messages(1)

    sent = _sent_by_call(messages)
    assert sorted(sent) == ["c1", "c1_1", "c1_2"]
    for wire_id, entry in sent.items():
        own = entry["call"]
        assert entry["blocks"] == [own], wire_id
        assert [args for args, _ in entry["results"]] == [own], wire_id
        assert entry["results"][0][1].endswith(own["city"]), wire_id


def test_same_id_responses_calls_with_items_in_another_order_are_each_sent_with_their_own() -> None:
    rig = Rig([])
    rig.session.using_provider("openai")
    row = assistant([("fc_1", "weather", "Paris"), ("fc_1", "weather", "Rome")])
    for call in row["tool_calls"]:
        call["result_id"] = "call_1"
    row["additional_content"] = {
        "output_items": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "weather",
                "arguments": '{"city":"Rome"}',
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "weather",
                "arguments": '{"city":"Paris"}',
            },
        ]
    }
    answered = results([("fc_1", "weather", "Paris"), ("fc_1", "weather", "Rome")])
    for result in answered["tool_results"]:
        result["tool_call_result_id"] = "call_1"
    rig.session.thread().record([{"type": "user", "content": "Two cities?"}, row, answered])

    rig.agent.send(rig.session, "next")

    sent = _sent_by_call(rig.messages(0))
    assert sorted(sent) == ["fc_1", "fc_1_1"]
    calls = {
        call["id"]: call["result_id"]
        for m in rig.messages(0)
        if m["type"] == "assistant"
        for call in m.get("tool_calls") or []
    }
    for wire_id, entry in sent.items():
        own = entry["call"]
        assert entry["items"] == [(calls[wire_id], own)], wire_id
        assert [args for args, _ in entry["results"]] == [own], wire_id


@pytest.mark.parametrize("kind", ["content_blocks", "output_items"])
def test_a_stored_row_whose_same_id_items_are_in_another_order_binds_each_by_its_arguments(
    kind: str,
) -> None:
    """The stored row itself holds the provider items in another order than
    its calls (a store another writer edited): each item is still sent under
    the wire id of the call it carries, tied by id and arguments, never by
    position."""
    rig = Rig([])
    calls = [("c1", "weather", "Paris"), ("c1", "weather", "Rome"), ("c1", "weather", "Oslo")]
    row = assistant(calls)
    if kind == "output_items":
        rig.session.using_provider("openai")
        for call in row["tool_calls"]:
            call["result_id"] = "c1"
    rig.session.thread().record([{"type": "user", "content": "Three cities?"}, row, results(calls)])
    swapped: list[dict[str, Any]] = [
        {"type": "tool_use", "id": "c1", "name": "weather", "input": {"city": city}}
        if kind == "content_blocks"
        else {
            "type": "function_call",
            "id": "c1",
            "call_id": "c1",
            "name": "weather",
            "arguments": json.dumps({"city": city}),
        }
        for city in ("Rome", "Oslo", "Paris")
    ]
    thread = rig.session.thread()
    document = thread._store.get(thread._key)
    assert document is not None
    for entry in document["messages"]:
        if entry["message"].get("type") == "assistant":
            entry["message"]["additional_content"] = {kind: swapped}
    thread._store.put(thread._key, document)

    rig.agent.send(rig.session, "next")

    sent = _sent_by_call(rig.messages(0))
    assert sorted(sent) == ["c1", "c1_1", "c1_2"]
    for wire_id, entry in sent.items():
        own = entry["call"]
        replayed = (
            entry["blocks"]
            if kind == "content_blocks"
            else [arguments for _, arguments in entry["items"]]
        )
        assert replayed == [own], wire_id
        assert [args for args, _ in entry["results"]] == [own], wire_id


def _model_turn_with_extra(kind: str, calls: list[LlmToolCall], items: list[Any]) -> Rig:
    """A rig whose model answers the first send with ``calls`` and their
    provider content (``content_blocks`` or ``output_items``), then text."""
    step = LlmResponse(
        text="",
        finish_reason="tool_calls",
        tool_calls=calls,
        additional_content={kind: items},
    )
    rig = Rig([step])
    if kind == "output_items":
        rig.session.using_provider("openai")
    return rig


def _call_item(kind: str, id_: str, arguments: Any, name: str = "weather") -> dict[str, Any]:
    if kind == "content_blocks":
        return {"type": "tool_use", "id": id_, "name": name, "input": arguments}
    return {
        "type": "function_call",
        "id": id_,
        "call_id": id_,
        "name": name,
        "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
    }


def _replayed(kind: str, row: dict[str, Any]) -> list[tuple[str, Any]]:
    """A sent assistant row's replayed call items as (id, arguments)."""
    extra = row.get("additional_content") or {}
    if kind == "content_blocks":
        return [(b["id"], b["input"]) for b in extra.get("content_blocks") or []]
    return [(i["id"], i["arguments"]) for i in extra.get("output_items") or []]


@pytest.mark.parametrize("kind", ["content_blocks", "output_items"])
def test_a_usable_call_sharing_its_id_with_a_malformed_one_keeps_its_arguments_and_item(
    kind: str,
) -> None:
    """A model turn returns two calls under one id, one with arguments that
    cannot be used. Only that call and its own item are stored as unusable;
    the other runs, keeps its arguments and its item, and each call is sent
    on the next request with its own item."""
    calls = [
        LlmToolCall("c1", "weather", {"city": "Paris"}),
        LlmToolCall("c1", "weather", "{bad"),  # type: ignore[arg-type]
    ]
    items = [_call_item(kind, "c1", {"city": "Paris"}), _call_item(kind, "c1", "{bad")]
    rig = _model_turn_with_extra(kind, calls, items)

    rig.agent.send(rig.session, "first")
    rig.agent.send(rig.session, "next")

    assert rig.ran == [{"city": "Paris"}]
    sent = rig.messages(len(rig.requests) - 1)
    row = next(r for r in sent if r["type"] == "assistant" and r.get("tool_calls"))
    assert [(c["id"], c["arguments"]) for c in row["tool_calls"]] == [
        ("c1", {"city": "Paris"}),
        ("c1_1", "]"),
    ]
    # A Responses item carries what ran as canonical JSON text.
    paris = {"city": "Paris"} if kind == "content_blocks" else '{"city":"Paris"}'
    assert _replayed(kind, row) == [("c1", paris), ("c1_1", "]")]


def _store_extra(rig: Rig, kind: str, items: list[Any]) -> None:
    """Replace the stored assistant row's provider content (a store another
    writer edited)."""
    thread = rig.session.thread()
    document = thread._store.get(thread._key)
    assert document is not None
    for entry in document["messages"]:
        if entry["message"].get("type") == "assistant" and entry["message"].get("tool_calls"):
            entry["message"]["additional_content"] = {kind: items}
    thread._store.put(thread._key, document)


@pytest.mark.parametrize("kind", ["content_blocks", "output_items"])
@pytest.mark.parametrize(
    ("calls", "cities"),
    [
        ([("c1", "weather", "Paris")], ["Rome"]),
        ([("c1", "weather", "Paris"), ("c1", "weather", "Rome")], ["Paris", "Berlin"]),
    ],
    ids=["one-call", "two-calls"],
)
def test_a_stored_item_that_holds_no_call_under_a_call_id_refuses_the_request(
    kind: str, calls: list[tuple[str, str, str]], cities: list[str]
) -> None:
    """A stored item whose id is a call's but whose arguments are no call's
    is never sent: the request is refused, and nothing reaches the provider."""
    rig = Rig([])
    row = assistant(calls)
    if kind == "output_items":
        rig.session.using_provider("openai")
    rig.session.thread().record([{"type": "user", "content": "Cities?"}, row, results(calls)])
    _store_extra(rig, kind, [_call_item(kind, "c1", {"city": city}) for city in cities])

    with pytest.raises(HarnessError) as refused:
        rig.agent.send(rig.session, "next")

    assert refused.value.code == "duplicate_tool_call_id"
    assert rig.requests == []


def test_a_responses_item_of_a_call_with_no_call_id_follows_its_call_wire_id() -> None:
    """Two Responses calls share an id and carry no call id of their own:
    each is sent with its wire id as its call id, and its item's call_id
    names that same wire id."""
    calls = [
        LlmToolCall("c1", "weather", {"city": "Paris"}),
        LlmToolCall("c1", "weather", {"city": "Rome"}),
    ]
    items = [
        _call_item("output_items", "c1", {"city": "Paris"}),
        _call_item("output_items", "c1", {"city": "Rome"}),
    ]
    rig = _model_turn_with_extra("output_items", calls, items)

    rig.agent.send(rig.session, "first")
    rig.agent.send(rig.session, "next")

    sent = rig.messages(len(rig.requests) - 1)
    row = next(r for r in sent if r["type"] == "assistant" and r.get("tool_calls"))
    pairs = [(i["id"], i["call_id"]) for i in row["additional_content"]["output_items"]]
    assert pairs == [("c1", "c1"), ("c1_1", "c1_1")]
    answered = [
        r["tool_call_id"] for x in sent if x["type"] == "tool_result" for r in x["tool_results"]
    ]
    assert answered == ["c1", "c1_1"]


@pytest.mark.parametrize("kind", ["content_blocks", "output_items"])
@pytest.mark.parametrize("writer", ["host", "model"])
@pytest.mark.parametrize(
    ("name", "city", "code"),
    [
        ("lookup", "Paris", "unreplayable_stored_content"),
        (None, "Paris", "unreplayable_stored_content"),
        ("weather", "Rome", "duplicate_tool_call_id"),
        ("lookup", "Rome", "unreplayable_stored_content"),
    ],
    ids=["name-differs", "no-name", "arguments-differ", "both-differ"],
)
def test_a_stored_item_under_a_call_id_that_is_not_that_call_is_refused_and_nothing_is_sent(
    kind: str, writer: str, name: str | None, city: str, code: str
) -> None:
    """A stored block or item under a call's id with another tool name (or
    none) is stored content that cannot be replayed, whatever its arguments;
    one with the call's name and other arguments holds no call and
    contradicts its result. Either way the request is refused, nothing is
    sent, and the item is never dropped in silence."""
    calls = [("c1", "weather", "Paris")]
    if writer == "host":
        rig = Rig([])
        if kind == "output_items":
            rig.session.using_provider("openai")
        rig.session.thread().record(
            [{"type": "user", "content": "Paris?"}, assistant(calls), results(calls)]
        )
    else:
        rig = _model_turn_with_extra(
            kind,
            [LlmToolCall("c1", "weather", {"city": "Paris"})],
            [_call_item(kind, "c1", {"city": "Paris"})],
        )
        rig.agent.send(rig.session, "Paris?")
    item = _call_item(kind, "c1", {"city": city})
    if name is None:
        del item["name"]
    else:
        item["name"] = name
    _store_extra(rig, kind, [item])
    before = len(rig.requests)

    with pytest.raises(HarnessError) as refused:
        rig.agent.send(rig.session, "next")

    assert refused.value.code == code
    assert len(rig.requests) == before


def test_the_unusable_record_is_the_one_rows_store() -> None:
    from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD
    from prism_harness.wire_ids import _UNUSABLE

    assert _UNUSABLE == UNUSABLE_ARGUMENTS_RECORD
