"""A call with several stored results reads the one recorded with its own arguments.

In whatever order they were recorded. When there are several and none has the
call's arguments, the model reads that the call may have run and none of the
texts. Judged on the requests and the run counts.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_calls_without_an_id_are_sent import MAY_HAVE_RUN, Talk
from test_which_result_a_call_reads import WORDS, answers, read_after, result, step, texts_read

from prism_harness import LlmToolCall

OWN = result("a", 10, "own")
IDS = pytest.mark.parametrize("words", [[], [WORDS]], ids=["in-a-row", "a-message-between"])


@IDS
@pytest.mark.parametrize("own_first", [True, False], ids=["own-first", "own-last"])
@pytest.mark.parametrize(
    "other",
    [result("a", 99, "other"), result("a", None, "other"), result("a", 10, "other", tool="shout")],
    ids=["other-arguments", "no-arguments", "another-tool"],
)
def test_the_result_with_the_calls_arguments_is_read(
    other: dict[str, Any], own_first: bool, words: list[dict[str, Any]]
) -> None:
    told = [OWN, *words, other] if own_first else [other, *words, OWN]
    assert texts_read(step(("a", 10)), *told) == ["own"]


@IDS
@pytest.mark.parametrize(
    ("one", "two"),
    [
        (result("a", 98, "one"), result("a", 99, "two")),
        (result("a", 99, "one"), result("a", 99, "two")),
        (result("a", None, "one"), result("a", None, "two")),
        (result("a", 99, "same"), result("a", None, "same")),
    ],
    ids=["other-arguments", "the-same-other-arguments", "no-arguments", "one-text"],
)
def test_of_several_results_with_other_arguments_none_is_read(
    one: dict[str, Any], two: dict[str, Any], words: list[dict[str, Any]]
) -> None:
    rows = [step(("a", 10)), one, *words, two]
    assert texts_read(*rows) == [MAY_HAVE_RUN]
    # The one with its arguments ends that.
    assert texts_read(*rows, OWN) == ["own"]


def test_one_result_recorded_twice_is_one_result() -> None:
    told = result("a", 99, "paid")
    assert texts_read(step(("a", 10)), told, told) == ["paid"]


def test_the_latest_of_two_results_with_the_calls_arguments_is_read() -> None:
    assert texts_read(step(("a", 10)), result("a", 10, "first"), OWN) == ["own"]


def test_under_another_tools_name_a_result_does_not_count_beside_one_under_the_calls() -> None:
    named, other = result("a", 99, "named"), result("a", 99, "other", tool="shout")
    assert texts_read(step(("a", 10)), named, other) == ["named"]
    assert texts_read(step(("a", 10)), other, named) == ["named"]


@pytest.mark.parametrize("value", [99, None], ids=["other-arguments", "no-arguments"])
def test_a_later_result_of_the_application_is_read_also_with_other_arguments(
    value: int | None,
) -> None:
    talk = Talk(LlmToolCall("a", "shout", {"value": "b"}))
    talk.send("go")
    assert talk.ran == {"shout": 1}
    assert read_after(talk, result("a", value, "other", tool="shout")) == ["other"]
    # With the call's own arguments, the application's is the one read.
    assert read_after(talk, result("a", "b", "corrected", tool="shout")) == ["corrected"]
    assert [text for _, text in answers(talk.requests[-1])] == ["corrected"]


def test_two_later_results_with_other_arguments_do_not_replace_what_the_tool_gave() -> None:
    talk = Talk(LlmToolCall("a", "shout", {"value": "b"}))
    talk.send("go")
    told = [result("a", 98, "one", tool="shout"), result("a", 99, "two", tool="shout")]
    assert read_after(talk, *told) == ["shout:b"]


@pytest.mark.parametrize("value", ["b", 99, None], ids=["the-same", "others", "none"])
@pytest.mark.parametrize("second_id", ["a", "c"], ids=["one-id", "own-ids"])
def test_what_the_tool_gave_stays_once_a_later_step_stands_behind_it(
    second_id: str, value: Any
) -> None:
    talk = Talk(LlmToolCall("a", "shout", {"value": "b"}))
    talk.send("go")
    talk._calls = [LlmToolCall(second_id, "shout", {"value": "d"})]
    talk.send("again")
    read = read_after(talk, result("a", value, "other", tool="shout"))
    assert read == ["shout:b", "shout:d"]
    assert talk.ran == {"shout": 2}
