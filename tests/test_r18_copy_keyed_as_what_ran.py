"""A stored call is keyed, as a copy is judged, as what core runs it with.

Rows an earlier build stored keep the raw text the model sent (``"0"``,
``"null"``), which core runs with no arguments. Both key as ``{}``, so a host
step that re-carries those calls as ``{}`` is a copy: no row, and each id is
sent once. Text core refuses stays keyed by its raw value.
"""

from __future__ import annotations

from typing import Any

from prism_harness.thread_rows import placed_rows


def _call(call_id: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "name": "clock",
        "arguments": arguments,
        "result_id": None,
        "reasoning_id": None,
        "reasoning_summary": None,
    }


def _rows(earlier: list[Any], later: list[Any]) -> list[dict[str, Any]]:
    ids = [f"c{n}" for n in range(1, len(earlier) + 1)]
    return [
        {"type": "user", "content": "What time is it?", "harness": True},
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [_call(i, a) for i, a in zip(ids, earlier, strict=True)],
            "additional_content": {},
            "tool_approval_requests": [],
            "harness": True,
        },
        {
            "type": "tool_result",
            "tool_results": [
                {
                    "tool_call_id": i,
                    "tool_name": "clock",
                    "args": {},
                    "result": "noon",
                    "tool_call_result_id": None,
                    "artifacts": [],
                }
                for i in ids
            ],
            "tool_approval_responses": [],
            "harness": True,
        },
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [_call(i, a) for i, a in zip(ids, later, strict=True)],
            "additional_content": {},
            "tool_approval_requests": [],
        },
    ]


def _sent_ids(rows: list[dict[str, Any]]) -> list[str]:
    return [
        call["id"]
        for row in placed_rows(rows)
        if row.get("type") == "assistant"
        for call in row.get("tool_calls") or []
    ]


def test_a_host_copy_stored_as_empty_of_a_raw_zero_or_null_call_is_a_copy() -> None:
    assert _sent_ids(_rows(["0", "null"], [{}, {}])) == ["c1", "c2"]


def test_a_host_copy_of_an_empty_text_or_empty_list_call_is_a_copy() -> None:
    assert _sent_ids(_rows(["", []], [{}, {}])) == ["c1", "c2"]


def test_refused_text_stays_keyed_by_its_raw_value() -> None:
    # " " is refused; a {} call reusing its id is another call.
    assert _sent_ids(_rows([" "], [{}])) == ["c1", "c1"]
