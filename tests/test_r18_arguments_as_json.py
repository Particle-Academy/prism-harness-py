"""What ran, as the JSON text a provider field carries, is the reference's
bytes exactly.

``fixtures/php-arguments-as-json.json`` holds, for each raw argument text,
what the reference core's ``ToolCall::argumentsAsJson()`` returns (PHP 8.4,
``json_encode`` with no flags): slashes escaped, every non-ASCII character
and U+2028/U+2029 escaped (surrogate pairs above the BMP), a float with an
integral value written as an integer, the shortest round-trip digits, an
exponent past 17 significant places or below 1e-4 written ``1.0e+20``, and a
whole number outside 64 bits held as a double. Each must come out of this
port byte for byte, and a raw text the reference refuses must be refused.

Also entered at a host's ``thread().record``: the stored ``function_call``
item carries those bytes.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from prism_harness import FileSessionStore, Participant, PrismHarness
from prism_harness.tool_arguments import arguments_as_json, usable_arguments

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "php-arguments-as-json.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", CASES, ids=[str(i) for i in range(len(CASES))])
def test_the_canonical_json_text_is_the_references_bytes(case: dict[str, Any]) -> None:
    usable = usable_arguments(case["raw"])
    if case["malformed"]:
        assert usable is None
        return
    assert usable is not None
    assert arguments_as_json(usable) == case["json"]


def test_a_stored_function_call_item_carries_the_references_bytes() -> None:
    case = next(c for c in CASES if "é" in c["raw"] and "/" in c["raw"])
    directory = tempfile.mkdtemp(prefix="prism-as-json-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("as-json")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "h-1", "name": "t", "arguments": case["raw"]}],
                "additional_content": {
                    "output_items": [
                        {
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "h-1",
                            "name": "t",
                            "arguments": case["raw"],
                        }
                    ]
                },
            }
        ]
    )
    row = session.thread().messages()[0].message
    assert row["additional_content"]["output_items"][0]["arguments"] == case["json"]
