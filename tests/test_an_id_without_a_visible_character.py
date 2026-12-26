"""A stored result belongs to the call with exactly its id.

That holds for an id made only of spaces or invisible characters as well: two
such ids are two ids, and only a missing id is the same as an empty one. Judged
on the requests.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_calls_without_an_id_are_sent import MAY_HAVE_RUN
from test_which_result_a_call_reads import WORDS, result, step, texts_read

SPACE, HIDDEN = " ", "\u200b"
WORDS_BETWEEN = pytest.mark.parametrize("words", [[], [WORDS]], ids=["right-after", "later"])


@WORDS_BETWEEN
@pytest.mark.parametrize("value", [10, None], ids=["equal-arguments", "no-arguments"])
@pytest.mark.parametrize("own", [0, 1], ids=["the-first", "the-second"])
def test_the_result_is_read_for_the_call_with_its_id(
    own: int, value: int | None, words: list[dict[str, Any]]
) -> None:
    ids = (SPACE, HIDDEN)
    told = result(ids[own], value, "told")
    read = texts_read(step((SPACE, 10), (HIDDEN, 10)), *words, told)
    assert read == (["told", MAY_HAVE_RUN] if own == 0 else [MAY_HAVE_RUN, "told"])


@WORDS_BETWEEN
def test_each_of_two_calls_reads_its_own_result(words: list[dict[str, Any]]) -> None:
    rows = [result(HIDDEN, 10, "second"), result(SPACE, 10, "first")]
    assert texts_read(step((SPACE, 10), (HIDDEN, 10)), *words, *rows) == ["first", "second"]


@pytest.mark.parametrize("named", ["c1", ""], ids=["a-visible-id", "no-id"])
def test_a_result_with_such_an_id_is_never_read_for_a_call_with_another(named: str) -> None:
    assert texts_read(step((named, 10)), result(SPACE, 10, "told")) == [MAY_HAVE_RUN]


def test_a_result_without_an_id_goes_to_the_call_without_one() -> None:
    assert texts_read(step((SPACE, 10), ("", 10)), result("", 10, "told")) == [MAY_HAVE_RUN, "told"]
