"""The digest of a call's arguments, on examples every language of the harness tests.

``fixtures/arguments-digests.json`` holds each example as a reply sends it, with
the canonical text (RFC 8785) and its digest. An example without a digest has no
usable arguments, and no digest is asked for.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prism_harness.arguments_digest import args_digest, canonical_json
from prism_harness.tool_arguments import usable_arguments

EXAMPLES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures/arguments-digests.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("example", EXAMPLES, ids=[example["name"] for example in EXAMPLES])
def test_the_digest_is_the_same_in_every_language(example: dict[str, Any]) -> None:
    arguments = usable_arguments(example["text"])
    if example["digest"] is None:
        assert arguments is None
        return
    assert arguments is not None
    assert canonical_json(arguments) == example["canonical"]
    assert args_digest(arguments) == example["digest"]
