"""Identity beats the type label for a call whose arguments cannot be used.

Any item of a row's ``output_items``, ``content_blocks`` or ``tool_calls``
that names a malformed call (its ``id`` or ``call_id`` is the call's id or
result id) is sealed, whatever its type label says: a case-varied, unknown,
missing or non-string type, or a custom tool call carrying that identity.
Such an item keeps its identity keys only, with its ``input`` (on a type
exactly ``tool_use``, ``server_tool_use`` or ``mcp_tool_use``) or its
``arguments`` (on a type exactly ``function_call``) as the marker; every
other argument-carrying field is dropped. A separate custom tool item, naming no call, is untouched.

And one call carried in several lists, or twice in one list (a streamed
block beside the final one), is sealed in every item: an item finding every
matching call claimed takes the first.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD, as_ran

RAW = 'ZQXRAW{"a": '
MALFORMED = [{"id": "c1", "result_id": "r1", "name": "t", "arguments": RAW}]


def _sealed(calls: list[dict[str, Any]], content: dict[str, Any]) -> dict[str, Any]:
    row = {"type": "assistant", "content": "", "tool_calls": calls, "additional_content": content}
    out: dict[str, Any] = as_ran(row)
    return out


@pytest.mark.parametrize(
    "item",
    [
        {"type": "Function_Call", "call_id": "r1", "arguments": RAW},
        {"call_id": "r1", "arguments": RAW},
        {"type": "fn_call", "call_id": "r1", "arguments": RAW},
        {"type": "custom_tool_call", "call_id": "r1", "input": RAW},
        {"type": "tool_use", "id": "c1", "input": {"x": 1}, "arguments": RAW},
        {"type": "function_call", "call_id": "r1", "arguments": "{}", "input": RAW},
        {
            "type": "function_call",
            "call_id": "r1",
            "arguments": "{}",
            "function": {"arguments": RAW},
        },
        {"type": "tool_use", "id": "c1", "input": {}, "function": {"arguments": RAW}},
        {"type": ["function_call"], "call_id": "r1", "arguments": RAW},
        {"type": "tool_use", "id": "c1", "input": {}, "partial_json": RAW},
    ],
    ids=[
        "case-varied",
        "missing-type",
        "unknown-type",
        "custom-naming-the-call",
        "tool_use-with-arguments",
        "function_call-with-input",
        "function_call-nested",
        "tool_use-nested",
        "non-string-type",
        "tool_use-partial-json",
    ],
)
@pytest.mark.parametrize("listed", ["output_items", "content_blocks", "tool_calls"])
def test_an_item_naming_a_malformed_call_keeps_no_raw_text(
    item: dict[str, Any], listed: str
) -> None:
    out = _sealed(MALFORMED, {listed: [item]})
    assert "ZQXRAW" not in json.dumps(out)
    if "type" in item and not isinstance(item["type"], str):
        # A type that is not text: the item is not stored at all.
        assert out["additional_content"][listed] == []
        return
    sealed = out["additional_content"][listed][0]
    # Its arguments as the marker text, under the one key its EXACT type
    # carries them in; no other argument-carrying key is kept at all.
    kept = {"function_call": "arguments", "tool_use": "input"}.get(
        item["type"] if isinstance(item.get("type"), str) else ""
    )
    for field in ("arguments", "input", "partial_json", "function"):
        if field == kept:
            assert sealed[field] == UNUSABLE_ARGUMENTS_RECORD, field
        else:
            assert field not in sealed, field


def test_a_separate_custom_tool_item_naming_no_call_is_untouched() -> None:
    custom = {"type": "custom_tool_call", "call_id": "other", "input": RAW}
    out = _sealed(MALFORMED, {"output_items": [dict(custom)]})
    assert out["additional_content"]["output_items"][0] == custom


def test_one_malformed_call_in_all_three_lists_is_sealed_in_each() -> None:
    out = _sealed(
        MALFORMED,
        {
            "output_items": [
                {"type": "function_call", "id": "fc1", "call_id": "r1", "arguments": RAW}
            ],
            "content_blocks": [{"type": "tool_use", "id": "c1", "input": {"raw": RAW}}],
            "tool_calls": [
                {"type": "function", "id": "c1", "function": {"arguments": '{"note":"ZQXRAW-2"}'}}
            ],
        },
    )
    assert "ZQXRAW" not in json.dumps(out)


def test_two_blocks_sharing_an_id_are_both_sealed() -> None:
    out = _sealed(
        [{"id": "c1", "name": "t", "arguments": RAW}],
        {
            "content_blocks": [
                {"type": "tool_use", "id": "c1", "input": {}, "partial_json": RAW},
                {"type": "tool_use", "id": "c1", "input": {"q": "ZQXRAW-3"}},
            ]
        },
    )
    assert "ZQXRAW" not in json.dumps(out)


def test_usable_duplicates_store_what_ran() -> None:
    out = _sealed(
        [{"id": "c1", "result_id": "r1", "name": "t", "arguments": '{"a":  1}'}],
        {
            "output_items": [
                {"type": "function_call", "call_id": "r1", "arguments": '{"a":  1}'},
                {"type": "function_call", "call_id": "r1", "arguments": '{"a":  "other"}'},
            ]
        },
    )
    items = out["additional_content"]["output_items"]
    assert [item["arguments"] for item in items] == ['{"a":1}', '{"a":1}']


@pytest.mark.parametrize(
    "content",
    [
        {"content_blocks": [{"type": "tool_use", "id": "r1", "input": {"q": "ZQXRAW-1"}}]},
        {
            "output_items": [
                {"type": "function_call", "call_id": "c1", "arguments": '{"q":"ZQXRAW-2"}'}
            ]
        },
        {
            "tool_calls": [
                {"type": "function", "id": "r1", "function": {"arguments": '{"q":"ZQXRAW-3"}'}}
            ]
        },
    ],
    ids=["tool_use-id-is-result-id", "function_call-call_id-is-id", "function-id-is-result-id"],
)
def test_a_call_item_naming_a_malformed_call_by_a_crossed_identity_is_sealed(
    content: dict[str, Any],
) -> None:
    """Ownership for a usable call is never crossed, but identity beats the
    type label for a malformed one: a call item whose id or call_id is the
    malformed call's id or result id, either way round, is sealed."""
    out = _sealed(MALFORMED, content)
    assert "ZQXRAW" not in json.dumps(out)


def test_a_usable_call_is_never_owned_through_a_crossed_identity() -> None:
    out = _sealed(
        [{"id": "c1", "result_id": "r1", "name": "t", "arguments": '{"a": 1}'}],
        {"content_blocks": [{"type": "tool_use", "id": "r1", "input": {"q": "own"}}]},
    )
    assert out["additional_content"]["content_blocks"][0]["input"] == {"q": "own"}
