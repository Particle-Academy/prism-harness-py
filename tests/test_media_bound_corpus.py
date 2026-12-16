"""The cross-language media-bound corpus (G-391.1, suite harness-media-bound).

Ports prism-harness's tests/Unit/MediaBoundCorpusTest.php: every row runs its
parts through ``media_input_bound`` and the result, or the refusal code, is
compared with what the PHP reference recorded. A part one language reserves
lower than another, or admits where another refuses, fails here instead of
reaching a capped run.

Each part carries its row index in ``media`` so the inspector and counter can
look up that part's recorded answer; ``"throws"`` means the callable raises.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    DEFAULT_COUNT_MARGIN,
    MAX_TOKENS,
    HarnessError,
    MediaPart,
    MediaUnits,
    media_input_bound,
)

CORPUS: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "harness-media-bound.json").read_text(encoding="utf-8")
)
CASES: list[dict[str, Any]] = CORPUS["cases"]
SOURCES = {"inspector", "bytes", "provider_cap", "context_window", "counted"}


def _answer(answers: list[Any], what: str) -> Callable[[MediaPart], Any]:
    def call(part: MediaPart) -> Any:
        value = answers[int(part.media)]
        if value == "throws":
            raise RuntimeError(f"{what} failure")
        if what == "inspector" and isinstance(value, dict):
            return MediaUnits(pages=value.get("pages"), seconds=value.get("seconds"))
        return value

    return call


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    parts = [
        MediaPart(part["kind"], part["transport"], part["bytes"], media=index)
        for index, part in enumerate(case["parts"])
    ]
    # PHP encodes an empty price table as a JSON list.
    price = case["price"] if isinstance(case["price"], dict) else {}
    try:
        return media_input_bound(
            parts,
            price,
            provider=case["provider"],
            base_tokens=case["baseTokens"],
            server_tools=case.get("serverTools", False),
            inspector=_answer(case["inspector"], "inspector") if "inspector" in case else None,
            counter=_answer(case["counter"], "counter") if "counter" in case else None,
        ).to_dict()
    except HarnessError as refused:
        return {"refused": refused.code}


def test_corpus_is_the_media_bound_suite() -> None:
    assert CORPUS["suite"] == "harness-media-bound"
    assert len(CASES) == 52
    assert MAX_TOKENS == 9007199254740991
    assert DEFAULT_COUNT_MARGIN == 0.25


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_reproduces_every_row(case: dict[str, Any]) -> None:
    assert run_case(case) == case["expected"], f"{case['id']}: {case['title']}"


def test_no_admitted_part_is_reserved_at_zero_or_without_a_source() -> None:
    # The trust-rubric row: a part with no justified bound is refused, never reserved at zero.
    for case in CASES:
        for part in case["expected"].get("parts", []):
            assert part["source"] in SOURCES, case["id"]
            assert part["tokens"] > 0, case["id"]


# -- hostile inputs beyond the corpus -------------------------------------

CAPPED = {"documentPageTokenBound": 4568, "maxDocumentPagesPerRequest": 100}
FILE_PDF = MediaPart("document", "file_id", None)


@pytest.mark.parametrize(
    "reported",
    [
        MediaUnits(pages=math.nan),
        MediaUnits(pages=math.inf),
        MediaUnits(pages=-math.inf),
        MediaUnits(pages=True),
        MediaUnits(pages="3"),  # type: ignore[arg-type]
    ],
    ids=["nan", "inf", "-inf", "bool", "string"],
)
def test_an_unusable_inspector_value_is_ignored(reported: MediaUnits) -> None:
    bound = media_input_bound(
        [FILE_PDF], CAPPED, provider="anthropic", base_tokens=0, inspector=lambda _p: reported
    )
    assert bound.to_dict()["parts"] == [
        {"kind": "document", "source": "provider_cap", "units": 100, "tokens": 456800, "usd": 0.0}
    ]
    assert bound.diagnostics == ("media_inspector_failed",)


def test_an_integer_too_large_for_a_double_is_ignored_like_infinity() -> None:
    # PHP and JS cannot hold 10**400 as an integer; as a double it is infinite.
    bound = media_input_bound(
        [FILE_PDF],
        CAPPED,
        provider="anthropic",
        base_tokens=0,
        inspector=lambda _p: MediaUnits(pages=10**400),
    )
    assert bound.parts[0].source == "provider_cap"
    assert bound.diagnostics == ("media_inspector_failed",)


@pytest.mark.parametrize("counted", [True, False, "1000", -1, 1.5, math.nan, MAX_TOKENS + 1, None])
def test_an_unusable_count_falls_back(counted: Any) -> None:
    bound = media_input_bound(
        [FILE_PDF],
        {**CAPPED, "countPolicy": "provider"},
        provider="anthropic",
        base_tokens=0,
        counter=lambda _p: counted,
    )
    assert bound.parts[0].source == "provider_cap"
    assert bound.parts[0].tokens == 456800
    assert bound.diagnostics == ("input_counter_failed",)


def test_a_huge_margin_saturates_instead_of_overflowing() -> None:
    bound = media_input_bound(
        [FILE_PDF],
        {**CAPPED, "countPolicy": "provider", "countMargin": 1e308},
        provider="anthropic",
        base_tokens=0,
        counter=lambda _p: MAX_TOKENS,
    )
    assert bound.parts[0].source == "provider_cap"
    assert bound.diagnostics == ()


@pytest.mark.parametrize("size", [True, -1, 1.0, None])
def test_a_text_document_needs_a_whole_byte_count(size: Any) -> None:
    with pytest.raises(HarnessError) as refused:
        media_input_bound(
            [MediaPart("document", "text", size)], {}, provider="openai", base_tokens=0
        )
    assert refused.value.code == "budget_input_unbounded"


def test_boolean_inline_bytes_give_no_byte_bound() -> None:
    bound = media_input_bound(
        [MediaPart("audio", "inline", True)],
        {
            "audioSecondTokenBound": 32,
            "audioMinBytesPerSecond": 500,
            "maxAudioSecondsPerRequest": 600,
        },
        provider="gemini",
        base_tokens=0,
    )
    assert bound.parts[0].source == "provider_cap"


@pytest.mark.parametrize(
    "price",
    [
        {"contextWindowTokens": True},
        {"contextWindowTokens": 1.5},
        {"contextWindowTokens": math.inf},
        {"contextWindowTokens": float(MAX_TOKENS + 1)},
        {"documentPerPageUsd": True},
        {"documentPerPageUsd": math.nan},
        {"documentPerPageUsd": 10**400},
        {"countMargin": False},
        {"countMargin": math.inf},
        {"countPolicy": None},
    ],
)
def test_a_present_but_invalid_key_refuses(price: dict[str, Any]) -> None:
    with pytest.raises(HarnessError) as refused:
        media_input_bound([], price, provider="openai", base_tokens=0)
    assert refused.value.code == "budget_input_unbounded"


def test_an_integral_float_config_int_is_accepted() -> None:
    bound = media_input_bound(
        [], {"contextWindowTokens": 100.0}, provider="openai", base_tokens=500
    )
    assert bound.input_tokens == 100
    assert bound.diagnostics == ("input_window_bound",)


def test_provider_matching_is_ascii_case_folding_only() -> None:
    with pytest.raises(HarnessError) as refused:
        media_input_bound(
            [MediaPart("audio", "inline", 10)], {}, provider="ANTHROPIC", base_tokens=0
        )
    assert refused.value.code == "media_unsupported"
