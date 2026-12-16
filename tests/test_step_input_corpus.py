"""G-391.4: the cross-language corpus every port drives with the same inputs.

Mirrors prism-harness tests/StepInputCorpusTest.php. The fixture is the
reference's ``tests/Fixtures/harness-step-input.json``, copied unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prism_harness.injected_input import (
    BLANK_CODEPOINTS,
    DEFAULT_MAX_BYTES,
    is_blank,
    text_of,
)
from prism_harness.skills import SkillRegistry

FIXTURE = Path(__file__).parent / "fixtures" / "harness-step-input.json"


def corpus() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def test_spells_the_blank_codepoints_and_the_byte_cap_as_the_corpus_does() -> None:
    assert list(BLANK_CODEPOINTS) == corpus()["blank_codepoints"]
    assert DEFAULT_MAX_BYTES == corpus()["max_bytes_default"]


def test_parses_declared_tools_as_the_corpus_pins() -> None:
    cases = corpus()["declared_tools"]
    assert len(cases) >= 18
    for case in cases:
        assert SkillRegistry.parse_declared_tools(case["contents"]) == case["expected"], case[
            "name"
        ]


def test_accepts_or_refuses_injected_text_as_the_corpus_pins() -> None:
    cases = corpus()["inject_text"]
    assert len(cases) >= 10
    for case in cases:
        assert (text_of(case["text"], DEFAULT_MAX_BYTES) is not None) == case["expected"], case[
            "name"
        ]


def test_a_lone_surrogate_is_not_valid_utf8_and_is_refused() -> None:
    # Python strings can hold a lone surrogate, which no UTF-8 encoder accepts:
    # the reference's mb_check_encoding refuses the same bytes.
    assert text_of("\ud800", DEFAULT_MAX_BYTES) is None
    assert text_of("ok \udfff", DEFAULT_MAX_BYTES) is None


def test_blank_is_the_explicit_set_never_the_languages_own_whitespace() -> None:
    # str.isspace() calls U+3000, U+2028 and U+0085 whitespace; the set does not.
    for text in ("\u3000", "\u2028", "\u0085", "\u1680"):
        assert not is_blank(text)
        assert text_of(text, DEFAULT_MAX_BYTES) == text
    assert is_blank("\u200b\ufeff\u00a0 \t")


def test_only_a_plain_user_message_is_accepted() -> None:
    assert text_of({"type": "user", "content": "hi"}, DEFAULT_MAX_BYTES) == "hi"
    for hostile in (
        {"type": "assistant", "content": "hi"},
        {"type": "user", "content": "hi", "additional_content": [{"image": "x"}]},
        {"type": "user", "content": "hi", "additional_attributes": {"a": 1}},
        {"type": "user", "content": "hi", "provider_options": {"cache": True}},
        {"type": "user", "content": "hi", "harness_written": True},
        {"type": "user", "content": ["hi"]},
        {"content": "hi"},
    ):
        assert text_of(hostile, DEFAULT_MAX_BYTES) is None, hostile
    assert text_of("a" * 10, 9) is None


def test_finds_what_a_delivery_already_recorded_as_the_corpus_pins() -> None:
    # Imported here so the rest of the corpus stays green without it.
    from prism_harness.injected_input import already_recorded

    cases = corpus()["delivery_dedup"]
    assert len(cases) >= 10
    for case in cases:
        assert already_recorded(case["entries"], case["rows"]) == case["expected"], case["name"]
