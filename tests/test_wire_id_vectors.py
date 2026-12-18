"""The shared wire-id vectors, and wire ids over random id sequences.

The vectors (prism-parity ``tools/harness-wire-ids``, vendored byte for byte)
give each case's messages as the request view's rows, put a step's results
into call order (the replay's rule), then the wire-id pass, and read back the
ids each request sends. Output only: never how they are computed. The
``responses`` and ``mistral`` sections are core's (raw provider items), not
the request view's.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest

from prism_harness import HarnessError

FILE = Path(__file__).parent / "fixtures" / "harness-wire-id-vectors.json"
#: prism-parity 588780f, line endings as LF.
PINNED = "0454a1f07cf43339afcca7e140bfa14cdcad8c7302c693f7b7d3290129fa4fc6"

TEXT = FILE.read_text(encoding="utf-8")
VECTORS: dict[str, Any] = json.loads(TEXT)


def sent_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A step's results put in call order, then the wire ids."""
    from prism_harness.thread_rows import results_in_call_order
    from prism_harness.wire_ids import with_wire_ids

    return with_wire_ids(results_in_call_order(rows))


def wire_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from prism_harness.wire_ids import with_wire_ids

    return with_wire_ids(rows)


def rows_of(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Vector messages as the rows the request view holds. A Responses result
    names its call by call_id."""
    latest: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for message in messages:
        if message["role"] == "assistant":
            calls = message.get("tool_calls") or []
            if calls:
                latest = calls
            rows.append(
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "name": call.get("name", "weather"),
                            "arguments": call.get("arguments", {}),
                            "result_id": call.get("call_id"),
                            "reasoning_id": None,
                            "reasoning_summary": None,
                        }
                        for call in calls
                    ],
                    "additional_content": {}
                    if "content_blocks" not in message
                    else {"content_blocks": message["content_blocks"]},
                    "tool_approval_requests": [],
                }
            )
            continue
        results = []
        for result in message.get("results") or []:
            responses = next((c for c in latest if c.get("call_id") == result["id"]), None)
            entry: dict[str, Any] = {
                "tool_call_id": responses["id"] if responses is not None else result["id"]
            }
            # A result's tool name as the vector gives it; none given reads as no name.
            if "name" in result:
                entry["tool_name"] = result["name"]
            entry.update(
                {
                    "args": result.get("arguments", {}),
                    "result": result["content"],
                    "tool_call_result_id": None if responses is None else result["id"],
                    "artifacts": [],
                }
            )
            results.append(entry)
        rows.append({"type": "tool_result", "tool_results": results, "tool_approval_responses": []})
    return rows


def sent_of(rows: list[dict[str, Any]], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """View rows read back in the vectors' sent shape."""
    out: list[dict[str, Any]] = []
    for row, message in zip(rows, messages, strict=True):
        if row["type"] == "assistant":
            sent: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": [
                    {"id": call["id"]}
                    if call["result_id"] is None
                    else {"id": call["id"], "call_id": call["result_id"]}
                    for call in row["tool_calls"]
                ],
            }
            if "content_blocks" in message:
                sent["content_blocks"] = [
                    {"id": block["id"]} for block in row["additional_content"]["content_blocks"]
                ]
            out.append(sent)
            continue
        out.append(
            {
                "role": "tool_results",
                "results": [
                    {"id": result["tool_call_id"], "content": result["result"]}
                    if result["tool_call_result_id"] is None
                    else {
                        "id": result["tool_call_id"],
                        "call_id": result["tool_call_result_id"],
                        "content": result["result"],
                    }
                    for result in row["tool_results"]
                ],
            }
        )
    return out


def test_the_vectors_are_the_vendored_file_byte_for_byte() -> None:
    digest = hashlib.sha256(TEXT.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    assert digest == PINNED


@pytest.mark.parametrize("vector", [pytest.param(v, id=v["id"]) for v in VECTORS["vectors"]])
def test_each_shared_vector_sends_what_it_pins(vector: dict[str, Any]) -> None:
    rows = rows_of(vector["messages"])
    before = json.dumps(rows)
    if "refused" in vector["expected"]:
        with pytest.raises(HarnessError) as refused:
            sent_rows(rows)
        assert refused.value.code == vector["expected"]["refused"]
        return
    assert sent_of(sent_rows(rows), vector["messages"]) == vector["expected"]["sent"]
    # The rows the pass was given are never changed.
    assert json.dumps(rows) == before


#: The core vectors whose refusal is the request view's own: a result that
#: contradicts the call (or the replayed content holding no call) it pairs
#: with, wherever that id repeats in the whole request.
WHOLE_REQUEST = [
    "core-repeated-id-across-steps-contradiction-anthropic",
    "core-repeated-id-across-steps-contradiction-openai-chat",
    "core-stored-block-without-call-repeats-id-contradiction-later-step",
    "core-stored-block-without-call-repeats-id-contradiction-own-step",
    "core-stored-item-without-call-repeats-call-id-contradiction",
    "core-responses-call-id-falls-back-to-id-contradiction",
    "core-responses-call-id-falls-back-to-id-contradiction-reversed",
]


def core_rows(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Core vector messages as the rows the request view holds: a call's
    call_id is its result id, stored provider content is the row's additional
    content, and a result names its call by id and call_id."""
    rows: list[dict[str, Any]] = []
    for message in messages:
        if message["role"] == "user":
            rows.append({"type": "user", "content": message["content"]})
            continue
        if message["role"] == "assistant":
            rows.append(
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "name": call["name"],
                            "arguments": call["arguments"],
                            "result_id": call.get("call_id"),
                            "reasoning_id": None,
                            "reasoning_summary": None,
                        }
                        for call in message.get("tool_calls") or []
                    ],
                    "additional_content": {
                        key: message[key]
                        for key in ("content_blocks", "output_items")
                        if key in message
                    },
                    "tool_approval_requests": [],
                }
            )
            continue
        rows.append(
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": result["id"],
                        **({"tool_name": result["name"]} if "name" in result else {}),
                        "args": result.get("arguments", {}),
                        "result": result["content"],
                        "tool_call_result_id": result.get("call_id"),
                        "artifacts": [],
                    }
                    for result in message["results"]
                ],
                "tool_approval_responses": [],
            }
        )
    return rows


@pytest.mark.parametrize("vector_id", WHOLE_REQUEST)
def test_a_result_contradicting_a_call_whose_id_repeats_anywhere_in_the_request_is_refused(
    vector_id: str,
) -> None:
    vector = next(v for v in VECTORS["core"]["vectors"] if v["id"] == vector_id)
    assert vector["expected"] == {"refused": "duplicate_tool_call_id"}
    rows = core_rows(vector["messages"])
    before = json.dumps(rows)

    with pytest.raises(HarnessError) as refused:
        sent_rows(rows)

    assert refused.value.code == "duplicate_tool_call_id"
    assert json.dumps(rows) == before


#: Core vectors whose refusal (``invalid_tool_call_id``) is core's, made when
#: it reads a stored Responses item with no call_id: the request view has no
#: call id to judge such an item by, so it passes the item through unchanged
#: and never refuses it under another code first (core's order holds: an
#: invalid id before any pairing refusal).
LEFT_TO_CORE = [
    "core-responses-stored-item-without-call-id",
    "core-responses-held-stored-item-without-call-id",
]


@pytest.mark.parametrize("vector_id", LEFT_TO_CORE)
def test_a_stored_item_with_no_call_id_is_left_to_core_which_refuses_it_as_an_invalid_id(
    vector_id: str,
) -> None:
    vector = next(v for v in VECTORS["core"]["vectors"] if v["id"] == vector_id)
    assert vector["expected"] == {"refused": "invalid_tool_call_id"}
    rows = core_rows(vector["messages"])
    stored = [
        item
        for row in rows
        if row["type"] == "assistant"
        for item in row["additional_content"].get("output_items", [])
    ]
    sent = [
        item
        for row in sent_rows(rows)
        if row["type"] == "assistant"
        for item in row["additional_content"].get("output_items", [])
    ]
    assert sent == stored
    assert all("call_id" not in item for item in sent)


#: Ids drawn from a small pool with lookalikes, long ids and characters
#: outside the wire alphabet, so collisions are common.
POOL = [
    "c1",
    "c1_1",
    "c1_2",
    "c2",
    "call.x",
    "callx_83b2efcd8daa9c1a",
    "x" * 64,
    "y" * 47 + "_tail_one",
    "y" * 47 + "_tail_two",
    "fc_1",
    "call_1",
    "é",
    "",
]


def test_random_id_sequences_send_every_id_once_and_each_result_with_its_own_call() -> None:
    """Rows as the harness writes them: each result names its own call's ids,
    in the order of the calls. Whatever the ids, every id is sent once, at
    most 64 characters from the wire alphabet (an id the pool gives as stored
    is sent as stored the first time), and each result is sent with the wire
    ids of the call it was written for. Seeded: a failure names its seed."""
    for seed in range(300):
        _one_random_request(seed)


def _one_random_request(seed: int) -> None:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for step in range(1 + rng.randrange(4)):
        calls = [
            {
                "id": rng.choice(POOL),
                "name": "weather",
                "arguments": {"step": step, "at": at},
                "result_id": rng.choice(POOL) if rng.random() < 0.3 else None,
                "reasoning_id": None,
                "reasoning_summary": None,
            }
            for at in range(1 + rng.randrange(3))
        ]
        rows.append(
            {
                "type": "assistant",
                "content": "",
                "tool_calls": calls,
                "additional_content": {},
                "tool_approval_requests": [],
            }
        )
        rows.append(
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": call["id"],
                        "tool_name": "weather",
                        "args": {},
                        "result": f"result {step}.{at}",
                        "tool_call_result_id": call["result_id"],
                        "artifacts": [],
                    }
                    for at, call in enumerate(calls)
                ],
                "tool_approval_responses": [],
            }
        )
    stored = copy.deepcopy(rows)
    sent = wire_only(rows)
    assert rows == stored

    ids: list[str] = []
    for row in sent:
        if row["type"] != "assistant":
            continue
        for call in row["tool_calls"]:
            ids.append(call["id"])
            if call["result_id"] is not None and call["result_id"] != call["id"]:
                ids.append(call["result_id"])
    assert len(set(ids)) == len(ids), (seed, ids)
    assert all(len(i) <= 64 for i in ids), (seed, ids)
    for at in range(0, len(sent), 2):
        calls = sent[at]["tool_calls"]
        for position, result in enumerate(sent[at + 1]["tool_results"]):
            assert result["tool_call_id"] == calls[position]["id"], seed
            assert result["tool_call_result_id"] == calls[position]["result_id"], seed
            assert result["result"] == f"result {at // 2}.{position}", seed
    # Prefix stability: the request without its last step sends the same
    # ids for every earlier row.
    if len(rows) > 2:
        assert wire_only(rows[:-2]) == sent[:-2], seed
