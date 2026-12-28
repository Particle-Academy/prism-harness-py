"""The results of one step and the order of its calls.

Chat Completions and Mistral name a call by one id. The steps here have calls that
share an id, calls without one, and calls with an id each.

The model is scripted. Judged on the bodies prism-ai-core builds from the request.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from prism.providers.mistral.maps import map_messages as mistral_map
from prism.providers.openai.chat_completions import map_chat_messages
from prism.value_objects.messages import SystemMessage, message_from_dict
from test_calls_without_an_id_are_sent import MAY_HAVE_RUN, REPEATED, Talk, answer, refused

from prism_harness import LlmRequest
from prism_harness.thread import _HARNESS_RECORDING
from prism_harness.thread_rows import started_row

#: The id and the result id of each call.
Ids = list[tuple[str, str | None]]

NO_ID: Ids = [("", "r1"), ("", "r2"), ("", "r3"), ("", "r4")]
ONE_ID: Ids = [("c", None), ("c", None), ("c", None), ("c", None)]
ONE_WITHOUT: Ids = [("c1", None), ("", None), ("c3", None)]

DENIED = "User denied tool execution"
#: The rows with this text are built here: 0.5.4 did not store them.
NOT_ALLOWED = "Not run: this call to shout is not authorized."


def result(call: dict[str, Any], text: str) -> dict[str, Any]:
    return {
        "tool_call_id": call["id"],
        "tool_name": call["name"],
        "args": call["arguments"],
        "result": text,
        "tool_call_result_id": call["result_id"],
        "artifacts": [],
    }


def by_the_harness(talk: Talk, run_id: str, entries: list[dict[str, Any]]) -> None:
    row: dict[str, Any] = {
        "type": "tool_result",
        "tool_results": entries,
        "tool_approval_responses": [],
        "harness_answers_step": {"position": 2},
    }
    talk.session.thread().record([row], run_id, _HARNESS_RECORDING)


def output(call: dict[str, Any]) -> str:
    return f"shout:{call['arguments']['value']['n']}"


def a_step(talk: Talk, tools: str, ids: Ids, stores: bool = True) -> list[dict[str, Any]]:
    """A step as 0.5.4 stored it: each call of ``echo`` was asked about, each of
    ``shout`` ran, and what it gave is stored when ``stores``. Returns the calls."""
    calls: list[dict[str, Any]] = [
        {
            "id": own,
            "name": tool,
            "arguments": {"value": {"n": str(at)}},
            "result_id": result_id,
            "reasoning_id": None,
            "reasoning_summary": None,
        }
        for at, (tool, (own, result_id)) in enumerate(zip(tools.split(), ids, strict=False))
    ]
    asked = [call for call in calls if call["name"] == "echo"]
    step: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": calls,
        "additional_content": {},
        "tool_approval_requests": [
            {"approval_id": f"apr_{at:032x}", "tool_call_id": call["id"], "arguments_format": 1}
            for at, call in enumerate(asked)
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    rows: list[dict[str, Any]] = [{"type": "user", "content": "go"}, step]
    talk.session.thread().record(rows, "run_1", _HARNESS_RECORDING)
    if stores:
        ran = [result(call, output(call)) for call in calls if call["name"] == "shout"]
        by_the_harness(talk, "run_1", ran)
    return calls


def outcomes(talk: Talk, calls: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """What 0.5.4 stored once the questions were answered. Returns the entries."""
    entries = [result(call, output(call)) for call in calls if call["name"] == "shout"]
    entries += [result(call, text) for call in calls if call["name"] == "echo"]
    by_the_harness(talk, "run_2", entries)
    return entries


def bodies(request: LlmRequest) -> list[list[dict[str, Any]]]:
    """The messages of this request for Chat Completions and for Mistral."""
    messages = [message_from_dict(message) for message in deepcopy(request.messages)]
    talk = [message for message in messages if not isinstance(message, SystemMessage)]
    return [map_chat_messages(talk, []), mistral_map(talk, [])]


def ids_of_the_calls(body: list[dict[str, Any]]) -> list[str]:
    return [call["id"] for message in body for call in message.get("tool_calls") or []]


def results_in(body: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(m["tool_call_id"], m["content"]) for m in body if m["role"] == "tool"]


@pytest.mark.parametrize("stored", [False, True], ids=["answered", "answered-and-stored"])
@pytest.mark.parametrize(
    "tools",
    ["echo shout", "shout echo", "echo shout echo", "echo shout shout", "shout echo shout"],
)
@pytest.mark.parametrize(
    ("ids", "no", "text"),
    [
        (NO_ID, "no", REPEATED),
        (NO_ID, "no Too expensive.", refused("Too expensive.")),
        (ONE_ID, "no", REPEATED),
        (ONE_WITHOUT, "no", DENIED),
    ],
    ids=["no-id", "no-id-and-a-reason", "one-id", "one-without-an-id"],
)
def test_the_results_stand_in_the_order_of_the_calls(
    ids: Ids, no: str, text: str, tools: str, stored: bool
) -> None:
    talk = Talk()
    calls = a_step(talk, tools, ids)
    answer(talk, *(no for call in calls if call["name"] == "echo"))
    if stored:
        outcomes(talk, calls, text)
    talk.send("next")
    talk.send("more")

    texts = [text if call["name"] == "echo" else output(call) for call in calls]
    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            assert results_in(body) == list(zip(ids_of_the_calls(body), texts, strict=True))
    assert talk.ran == {}


@pytest.mark.parametrize(
    ("ids", "named"),
    [
        (NO_ID, {"tool_call_id": "", "tool_call_result_id": "r9"}),
        (NO_ID, {"tool_call_id": "c9"}),
        (ONE_ID, {"tool_call_id": "c9"}),
    ],
    ids=["no-id-and-a-result-id", "no-id-and-an-id", "one-id-and-an-id"],
)
@pytest.mark.parametrize("tools", ["echo shout shout", "shout echo shout"])
def test_a_result_that_names_no_call_stands_behind_the_calls(
    tools: str, ids: Ids, named: dict[str, str]
) -> None:
    talk = Talk()
    calls = a_step(talk, tools, ids)
    answer(talk, "no")
    entries = outcomes(talk, calls, REPEATED)
    other = {**named, "tool_name": "shout", "args": {"value": "z"}, "result": "paid"}
    talk.session.thread().record([{"type": "tool_result", "tool_results": [other]}])
    talk.send("next")
    talk.send("more")

    texts = [REPEATED if call["name"] == "echo" else output(call) for call in calls]
    kept = sorted([*(entry["result"] for entry in entries), "paid"])
    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            at_the_calls = list(zip(ids_of_the_calls(body), texts, strict=True))
            assert results_in(body) == [*at_the_calls, (named["tool_call_id"], "paid")]
            assert sorted(text for _, text in results_in(body)) == kept
    assert talk.ran == {}


@pytest.mark.parametrize("ids", [NO_ID, ONE_ID], ids=["no-id", "one-id"])
@pytest.mark.parametrize("tools", ["echo shout shout", "shout echo shout"])
def test_a_result_that_fits_none_of_the_calls_is_not_sent(tools: str, ids: Ids) -> None:
    talk = Talk()
    calls = a_step(talk, tools, ids)
    answer(talk, "no")
    outcomes(talk, calls, REPEATED)
    other = {"tool_call_id": ids[0][0], "tool_name": "shout", "args": {"value": "z"}}
    row = {"type": "tool_result", "tool_results": [{**other, "result": "paid"}]}
    talk.session.thread().record([row])
    talk.send("next")
    talk.send("more")

    texts = [REPEATED if call["name"] == "echo" else output(call) for call in calls]
    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            assert results_in(body) == list(zip(ids_of_the_calls(body), texts, strict=True))
    assert row in talk.rows()
    assert talk.ran == {}


@pytest.mark.parametrize("ids", [NO_ID, ONE_ID], ids=["no-id", "one-id"])
@pytest.mark.parametrize(
    ("left", "texts"),
    [
        ("11", ["shout:0", "shout:1"]),
        ("11", ["shout:0", NOT_ALLOWED]),
        ("00", ["shout:0", "shout:1"]),
        ("00", [NOT_ALLOWED, "shout:1"]),
        ("09", ["shout:0", "shout:1"]),
        ("90", ["shout:0", "shout:1"]),
        ("212", ["shout:0", "shout:1", "shout:2"]),
    ],
    ids=[
        "the-first-changed",
        "the-first-changed-and-the-second-not-run",
        "the-second-changed",
        "the-second-changed-and-the-first-not-run",
        "the-second-fits-none",
        "the-first-fits-none",
        "three-calls",
    ],
)
def test_results_stored_with_the_arguments_a_tool_left(
    left: str, texts: list[str], ids: Ids
) -> None:
    """0.5.4 stored the arguments of a result as the tool had left them."""
    talk = Talk()
    calls = a_step(talk, " ".join(["shout"] * len(texts)), ids, stores=False)
    entries = [
        result({**call, "arguments": {"value": {"n": n}}}, text)
        for call, n, text in zip(calls, left, texts, strict=True)
    ]
    by_the_harness(talk, "run_1", entries)
    talk.send("next")
    talk.send("more")

    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            assert results_in(body) == list(zip(ids_of_the_calls(body), texts, strict=True))
    assert talk.ran == {}


def stored_as_left(talk: Talk, calls: list[dict[str, Any]], left: str) -> None:
    """What each call of ``shout`` gave, with the arguments its tool left."""
    ran = [call for call in calls if call["name"] == "shout"]
    entries = [
        result({**call, "arguments": {"value": {"n": n}}}, output(call))
        for call, n in zip(ran, left, strict=True)
    ]
    by_the_harness(talk, "run_1", entries)


@pytest.mark.parametrize(
    ("ids", "no", "text"),
    [
        (NO_ID, "no", REPEATED),
        (NO_ID, "no Too expensive.", refused("Too expensive.")),
        (ONE_ID, "no", REPEATED),
    ],
    ids=["no-id", "no-id-and-a-reason", "one-id"],
)
@pytest.mark.parametrize(
    ("tools", "left"),
    [("shout shout echo", "11"), ("echo shout shout", "22"), ("shout shout shout echo", "212")],
)
def test_results_stored_once_more_in_another_order(
    tools: str, left: str, ids: Ids, no: str, text: str
) -> None:
    """The answer stores the results again, in the order of the calls their arguments fit."""
    talk = Talk()
    calls = a_step(talk, tools, ids, stores=False)
    stored_as_left(talk, calls, left)
    answer(talk, no)
    talk.send("")
    talk.send("more")

    given = [output(call) for call in calls if call["name"] == "shout"]
    _, second = [row["tool_results"] for row in talk.rows() if row.get("tool_results")]
    kept = [entry["result"] for entry in second if entry["tool_name"] == "shout"]
    assert kept != given
    assert sorted(kept) == given
    texts = [text if call["name"] == "echo" else output(call) for call in calls]
    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            assert results_in(body) == list(zip(ids_of_the_calls(body), texts, strict=True))
    assert talk.ran == {}


@pytest.mark.parametrize("ids", [NO_ID, ONE_ID], ids=["no-id", "one-id"])
def test_changed_arguments_beside_a_call_that_started(ids: Ids) -> None:
    talk = Talk()
    calls = a_step(talk, "shout shout echo", ids, stores=False)
    stored_as_left(talk, calls, "11")
    start = started_row(calls[2]["id"], "echo", f"apr_{0:032x}", 2)
    talk.session.thread().record([start], "run_2", _HARNESS_RECORDING)
    talk.send("next")
    talk.send("more")

    texts = ["shout:0", "shout:1", MAY_HAVE_RUN]
    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            assert results_in(body) == list(zip(ids_of_the_calls(body), texts, strict=True))
    assert talk.ran == {}


@pytest.mark.parametrize("ids", [NO_ID, ONE_ID], ids=["no-id", "one-id"])
def test_more_results_than_calls_go_by_their_arguments(ids: Ids) -> None:
    """Another worker stored that calls did not run while the first one ran them."""
    talk = Talk()
    calls = a_step(talk, "shout shout echo", ids, stores=False)
    by_the_harness(talk, "run_2", [result(calls[0], REPEATED), result(calls[2], REPEATED)])
    stored_as_left(talk, calls, "91")
    talk.send("next")
    talk.send("more")

    texts = [REPEATED, "shout:1", REPEATED]
    assert len(talk.requests) == 2
    for request in talk.requests:
        for body in bodies(request):
            assert results_in(body) == list(zip(ids_of_the_calls(body), texts, strict=True))
    assert talk.ran == {}


@pytest.mark.parametrize("stored", [False, True], ids=["answered", "answered-and-stored"])
@pytest.mark.parametrize(
    "ids",
    [[("c1", None), ("c2", None)], [("c1", "r1"), ("c2", "r2")]],
    ids=["ids", "ids-and-result-ids"],
)
def test_the_request_of_a_step_with_an_id_for_each_call(ids: Ids, stored: bool) -> None:
    talk = Talk()
    calls = a_step(talk, "echo shout", ids)
    answer(talk, "no")
    if stored:
        outcomes(talk, calls, DENIED)
    talk.send("next")

    rows: list[dict[str, Any]] = [
        {"type": "user", "content": "go"},
        {
            "type": "assistant",
            "content": "",
            "tool_calls": calls,
            "additional_content": {},
            "tool_approval_requests": [],
        },
        {
            "type": "tool_result",
            "tool_results": [result(calls[1], "shout:1"), result(calls[0], DENIED)],
            "tool_approval_responses": [],
        },
        {"type": "user", "content": "next"},
    ]
    expected = [message_from_dict(row) for row in deepcopy(rows)]
    [request] = talk.requests
    assert [json.dumps(body) for body in bodies(request)] == [
        json.dumps(map_chat_messages(expected, [])),
        json.dumps(mistral_map(expected, [])),
    ]
    assert talk.ran == {}
