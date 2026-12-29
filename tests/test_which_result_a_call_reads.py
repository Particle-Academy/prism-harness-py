"""Which stored result each call of the conversation reads.

An application may record results with a call's id and arguments, with one of
them, or with neither. The model reads a result for a call only when that is
the one call it can mean; for every other call it reads that the call may have
run. Every call is sent with one result and an id no other call has, and the
stored conversation is not changed.

Judged on the requests, the run counts and the stored rows.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.openai.chat_completions import map_chat_messages
from prism.providers.openai.maps import map_messages as openai_map
from prism.value_objects.messages import SystemMessage, message_from_dict
from test_calls_without_an_id_are_sent import (
    GIVEN,
    MAY_HAVE_RUN,
    REPEATED,
    Ending,
    Gone,
    Talk,
    waiting,
)
from test_runtime import CountingTool, refuses_approval

from prism_harness import HarnessError, LlmRequest, LlmToolCall, record_approval
from prism_harness.thread import _HARNESS_RECORDING

GO: dict[str, Any] = {"type": "user", "content": "go"}
WORDS: dict[str, Any] = {"type": "user", "content": "In between."}
REPLACED = "Tool call was not run because a later step replaced it"
DENIED = "User denied tool execution"


def step(*calls: tuple[str, Any], tool: str = "echo") -> dict[str, Any]:
    """A step the application recorded, each call as its id and its value;
    ``None`` is a call without arguments."""
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "name": tool, "arguments": {} if value is None else {"value": value}}
            for call_id, value in calls
        ],
    }


def result(call_id: str, value: Any, text: str, tool: str = "echo") -> dict[str, Any]:
    """A result the application recorded; ``None`` is one without arguments."""
    entry = {
        "tool_call_id": call_id,
        "tool_name": tool,
        "args": {} if value is None else {"value": value},
        "result": text,
    }
    return {"type": "tool_result", "tool_results": [entry]}


def answers(request: LlmRequest) -> list[tuple[str, str]]:
    """The id of each call and the text it reads, in order. Every call has one
    result in the row right after its step, no result is left over, no id is
    there twice, and the bodies prism-ai-core builds say the same."""
    found: list[tuple[str, str]] = []
    for at, message in enumerate(request.messages):
        calls = message.get("tool_calls") or []
        if not calls:
            continue
        beside = [
            (e["tool_call_id"], str(e["result"])) for e in request.messages[at + 1]["tool_results"]
        ]
        assert sorted(name for name, _ in beside) == sorted(call["id"] for call in calls)
        found += [(call["id"], dict(beside)[call["id"]]) for call in calls]
    assert len(dict(found)) == len(found)
    assert sum(len(m.get("tool_results") or []) for m in request.messages) == len(found)

    messages = [message_from_dict(m) for m in deepcopy(request.messages)]
    body = anthropic_map([m for m in messages if not isinstance(m, SystemMessage)])
    blocks = [b for m in body if isinstance(m["content"], list) for b in m["content"]]
    assert {b["tool_use_id"]: b["content"] for b in blocks if b["type"] == "tool_result"} == dict(
        found
    )
    chat = map_chat_messages(messages, [])
    assert {m["tool_call_id"]: m["content"] for m in chat if m["role"] == "tool"} == dict(found)
    outputs = [i["output"] for i in openai_map(messages) if i.get("type") == "function_call_output"]
    assert sorted(outputs) == sorted(text for _, text in found)
    return found


def texts_read(*rows: dict[str, Any]) -> list[str]:
    """What each call reads in every request after these rows. Nothing runs."""
    talk = Talk()
    talk.session.thread().record([GO, *rows])
    talk.send("next")
    talk.send("more")
    assert talk.ran == {}
    first, second = ([text for _, text in answers(request)] for request in talk.requests)
    assert first == second
    return first


@pytest.mark.parametrize("words", [[], [WORDS]], ids=["right-after", "after-a-message"])
@pytest.mark.parametrize(
    ("ids", "recorded", "read"),
    [
        # Two calls under one id.
        (("c", "c"), ("c", None), None),
        (("c", "c"), ("c", 10), 0),
        (("c", "c"), ("c", 25), 1),
        (("c", "c"), ("c", 99), None),
        # A call with an id beside one without.
        (("a", ""), ("", None), None),
        (("a", ""), ("", 99), None),
        (("a", ""), ("", 10), 0),
        (("a", ""), ("", 25), 1),
        (("a", ""), ("a", None), 0),
        (("", "a"), ("", None), None),
        (("", "a"), ("a", None), 1),
        # No id at all.
        (("", ""), ("", None), None),
        (("", ""), ("", 25), 1),
    ],
)
def test_a_result_is_read_for_a_call_only_when_it_can_mean_no_other(
    ids: tuple[str, str],
    recorded: tuple[str, int | None],
    read: int | None,
    words: list[dict[str, Any]],
) -> None:
    rows = [step((ids[0], 10), (ids[1], 25)), *words, result(*recorded, "paid")]
    assert texts_read(*rows) == ["paid" if at == read else MAY_HAVE_RUN for at in (0, 1)]


def test_a_result_without_an_id_goes_to_the_call_without_one_first() -> None:
    rows = [step(("a", 10), ("", 10)), result("", 10, "paid")]
    assert texts_read(*rows) == [MAY_HAVE_RUN, "paid"]


@pytest.mark.parametrize("call_id", ["", "call_0"], ids=["no-id", "the-same-id"])
@pytest.mark.parametrize("values", [(10, 25, 40), (None, None, None)], ids=["values", "none"])
def test_each_step_is_answered_without_arguments(
    values: tuple[int | None, ...], call_id: str
) -> None:
    rows: list[dict[str, Any]] = []
    for at, value in enumerate(values):
        rows += [step((call_id, value)), result(call_id, None, f"paid {at}")]
    # The same id, tool and arguments once more are a copy: one call, its last result.
    same = bool(call_id) and values[0] is None
    assert texts_read(*rows) == (["paid 2"] if same else ["paid 0", "paid 1", "paid 2"])


@pytest.mark.parametrize("call_id", ["", "call_0"], ids=["no-id", "the-same-id"])
def test_an_open_call_can_be_the_one_a_later_result_means(call_id: str) -> None:
    rows = [
        step((call_id, 10)),
        step((call_id, 25)),
        result(call_id, None, "paid 25"),
        step((call_id, 40)),
        result(call_id, None, "paid 40"),
    ]
    assert texts_read(*rows) == [MAY_HAVE_RUN] * 3
    # One result for the open call, with its arguments, ends that.
    assert texts_read(*rows, result(call_id, 10, "paid 10")) == ["paid 10", "paid 25", "paid 40"]


def test_an_open_call_with_another_id_can_be_the_one_a_result_without_an_id_means() -> None:
    rows = [
        step(("a", 10)),
        step(("call_0", 25)),
        result("", None, "first"),
        step(("call_0", 40)),
        result("call_0", None, "second"),
    ]
    assert texts_read(*rows) == [MAY_HAVE_RUN] * 3
    assert texts_read(*rows, result("a", 10, "paid 10")) == ["paid 10", "first", "second"]


@pytest.mark.parametrize("call_id", ["", "call_0"], ids=["no-id", "the-same-id"])
@pytest.mark.parametrize("reason", [None, "Too expensive."])
def test_a_refused_call_is_not_one_a_later_result_can_mean(
    reason: str | None, call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    talk.send("go")
    talk.decide(False, reason)
    talk.send("")
    talk.session.thread().record([step((call_id, 25)), result(call_id, None, "paid 25")])
    talk.session.thread().record([step((call_id, 40)), result(call_id, None, "paid 40")])
    talk.requests = []
    talk.send("next")
    talk.send("more")

    refused = reason or DENIED
    for request in talk.requests:
        assert [text for _, text in answers(request)] == [refused, "paid 25", "paid 40"]
    assert talk.ran == {}


def test_an_exact_result_is_not_replaced_by_one_that_could_mean_another_call() -> None:
    rows = [
        step(("", 10)),
        result("", 10, "paid 10"),
        step(("", 25)),
        result("", 25, "paid 25"),
        result("", None, "paid"),
    ]
    assert texts_read(*rows) == ["paid 10", "paid 25"]


@pytest.mark.parametrize("told", ["before", "after"], ids=["result-first", "text-first"])
def test_a_call_told_it_was_not_run_may_have_run_when_a_result_could_be_its_own(told: str) -> None:
    talk = Talk.of_0_5_5(
        LlmToolCall("c", "echo", {"value": 10}),
        LlmToolCall("c", "echo", {"value": 25}),
    )
    if told == "after":
        talk.send("")
    talk.session.thread().record([result("c", None, "paid")])
    talk.send("")
    stored = talk.rows()
    assert REPEATED in [e["result"] for row in stored for e in row.get("tool_results") or []]
    talk.requests = []
    talk.send("next")
    talk.send("more")

    assert len(talk.requests) == 2
    for request in talk.requests:
        assert [text for _, text in answers(request)] == [MAY_HAVE_RUN, MAY_HAVE_RUN]
    # Only what is read says so: the stored text stays, and nothing runs.
    assert talk.rows()[: len(stored)] == stored
    assert talk.ran == {}


@pytest.mark.parametrize("value", [None, 99], ids=["no-arguments", "other-arguments"])
@pytest.mark.parametrize("call_id", ["c", ""], ids=["the-same-id", "no-id"])
def test_a_replaced_call_may_have_run_when_a_later_result_could_be_its_own(
    call_id: str, value: int | None
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    talk.send("go")
    talk.session.thread().record([step((call_id, 25)), result(call_id, value, "paid")])
    talk.send("next")
    talk.send("more")

    assert REPLACED in [e["result"] for row in talk.rows() for e in row.get("tool_results") or []]
    for request in talk.requests[1:]:
        assert [text for _, text in answers(request)] == [MAY_HAVE_RUN, MAY_HAVE_RUN]
    assert talk.ran == {}


def test_a_result_without_an_id_says_nothing_of_a_replaced_call_with_one() -> None:
    talk = Talk(LlmToolCall("c", "echo", {"value": 10}))
    talk.send("go")
    talk.session.thread().record([step(("", 25)), result("", None, "paid")])
    talk.requests = []
    talk.send("next")
    assert [text for _, text in answers(talk.requests[-1])] == [REPLACED, MAY_HAVE_RUN]


def test_a_call_said_to_be_replaced_before_the_result_is_not_the_one_it_means() -> None:
    talk = Talk(LlmToolCall("", "echo", {"value": 10}))
    talk.send("go")
    talk.session.thread().record([step(("", 25))])
    talk.send("next")
    talk.session.thread().record([result("", None, "paid")])
    talk.requests = []
    talk.send("more")
    assert [text for _, text in answers(talk.requests[-1])] == [REPLACED, "paid"]


FIXTURE = Path(__file__).parent / "fixtures" / "stored-0.5.4-repeated-id.json"


def test_a_conversation_stored_by_0_5_4_reads_that_both_calls_may_have_run() -> None:
    """The rows prism-ai-harness 0.5.4 stored for two waiting calls under one id
    and one result under that id without arguments."""
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))["two calls under one id"]["rows"]
    texts = [e["result"] for r in rows for e in r["message"].get("tool_results") or []]
    assert {"paid", REPEATED} == set(texts)
    talk = Talk()
    thread = talk.session.thread()
    thread._store.put(thread._key, {"messages": deepcopy(rows)})
    talk.send("next")
    talk.send("more")

    assert len(talk.requests) == 2
    for request in talk.requests:
        assert [text for _, text in answers(request)] == [MAY_HAVE_RUN, MAY_HAVE_RUN]
    assert talk.rows()[: len(rows)] == [row["message"] for row in rows]
    assert talk.ran == {}


@pytest.mark.parametrize(
    ("recorded", "read"),
    [
        ([], [REPEATED, REPEATED]),
        # The result is certainly the first call's, so nothing changes for the other.
        ([result("c", 10, "paid")], ["paid", REPEATED]),
        ([result("other", None, "paid")], [REPEATED, REPEATED]),
    ],
    ids=["no-result", "an-exact-result", "a-result-of-another-id"],
)
def test_a_call_that_was_not_run_says_so_where_no_result_could_be_its_own(
    recorded: list[dict[str, Any]], read: list[str]
) -> None:
    talk = Talk.of_0_5_5(
        LlmToolCall("c", "echo", {"value": 10}),
        LlmToolCall("c", "echo", {"value": 25}),
    )
    talk.session.thread().record(recorded)
    talk.send("")
    talk.requests = []
    talk.send("next")

    texts = [
        str(entry["result"])
        for message in talk.requests[-1].messages
        for entry in message.get("tool_results") or []
        if entry["tool_call_id"] != "other"
    ]
    assert texts == read
    assert talk.ran == {}


def test_a_refused_call_keeps_its_text_where_a_result_could_mean_another() -> None:
    talk = Talk.of_0_5_5(
        LlmToolCall("c", "echo", {"value": 10}),
        LlmToolCall("c", "echo", {"value": 25}),
    )
    [asked] = [row for row in talk.rows() if row.get("tool_approval_requests")]
    record_approval(talk.session, asked["tool_approval_requests"][0]["approval_id"], False)
    talk.send("")
    talk.session.thread().record([result("c", None, "paid")])
    talk.requests = []
    talk.send("next")

    # The person refused the first call. The other one was told it was not run.
    assert [text for _, text in answers(talk.requests[-1])] == [REPEATED, MAY_HAVE_RUN]
    assert talk.ran == {}


class Says(CountingTool):
    """A tool whose real output is the harness's own text."""

    def handle(self, args: dict[str, Any]) -> Any:
        super().handle(args)
        return REPLACED


def test_what_an_approved_tool_gave_is_read_as_it_is_even_when_it_is_our_text() -> None:
    talk = Talk(LlmToolCall("c", "echo", {"value": 10}), echo=Says)
    talk.send("go")
    talk.decide(True)
    talk.send("")
    assert talk.ran == {"echo": 1}
    talk._calls = [LlmToolCall("c", "echo", {"value": 25})]
    talk.send("again")
    talk.send("Never mind.")
    talk.session.thread().record([result("c", None, "paid")])
    talk.requests = []
    talk.send("next")

    # The second call was replaced and never started: only its text changes.
    assert [text for _, text in answers(talk.requests[-1])] == [REPLACED, MAY_HAVE_RUN]
    assert talk.ran == {"echo": 1}


@pytest.mark.parametrize("call_id", ["", "c"], ids=["no-id", "the-same-id"])
def test_a_call_whose_number_is_written_otherwise_is_not_found_by_elimination(
    call_id: str,
) -> None:
    rows = [step((call_id, 1), (call_id, 1)), result(call_id, 1, "first"), WORDS]
    assert texts_read(*rows, result(call_id, 1.0, "second")) == ["first", MAY_HAVE_RUN]


@pytest.mark.parametrize(
    "told",
    [result("a", 99, "paid"), result("a", 25, "paid", tool="shout"), result("a", None, "paid")],
    ids=["other-arguments", "other-tool-and-arguments", "no-arguments"],
)
def test_a_result_with_an_id_only_one_call_has_is_that_calls(told: dict[str, Any]) -> None:
    assert texts_read(step(("a", 10), ("b", 25)), told) == ["paid", MAY_HAVE_RUN]
    # A later step with the id does not change whose it was when it was recorded.
    assert texts_read(step(("a", 10)), told, step(("a", 25))) == ["paid", MAY_HAVE_RUN]
    # Once two calls have the id, nothing tells whose it is.
    read = texts_read(step(("a", 10)), step(("a", 30)), result("a", 99, "paid"))
    assert read == [MAY_HAVE_RUN, MAY_HAVE_RUN]


def refuse(talk: Talk, reason: str | None, told: dict[str, Any], when: str) -> list[str]:
    """The call's person says no, and the application records a result ``when``.
    What the call reads in every request afterwards; nothing runs."""
    talk.send("go")
    if when == "before-the-no":
        talk.session.thread().record([told])
    talk.decide(False, reason)
    if when == "once-the-no-is-stored-as-its-outcome":
        talk.send("")
    if when != "before-the-no":
        talk.session.thread().record([told])
    talk.send("")
    talk.requests = []
    talk.send("next")
    talk.send("more")
    assert talk.ran == {}
    assert len(talk.requests) == 2
    read = [[text for _, text in answers(request)] for request in talk.requests]
    assert read[0] == read[1]
    return read[0]


REASONS = pytest.mark.parametrize("reason", [None, "Too expensive."], ids=["no-reason", "a-reason"])
AFTER = ["after-the-no", "once-the-no-is-stored-as-its-outcome"]
VALUES = pytest.mark.parametrize(
    "value", [10, 10.0, 9, None], ids=["exact", "other-number-form", "other-arguments", "none"]
)


@REASONS
@VALUES
@pytest.mark.parametrize("when", AFTER)
def test_a_persons_no_is_read_and_not_a_later_result_with_the_calls_id(
    when: str, value: Any, reason: str | None
) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    read = refuse(talk, reason, result("a", value, "paid"), when)
    assert read == [reason or DENIED]


@REASONS
@pytest.mark.parametrize("when", AFTER)
def test_a_persons_no_is_read_where_a_later_step_has_the_id_too(
    when: str, reason: str | None
) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    talk.decide(False, reason)
    if when == "once-the-no-is-stored-as-its-outcome":
        talk.send("")
    talk.session.thread().record([step(("a", 25)), WORDS, result("a", 10, "paid")])
    talk.requests = []
    talk.send("next")
    talk.send("more")

    assert len(talk.requests) == 2
    for request in talk.requests:
        assert [text for _, text in answers(request)] == [reason or DENIED, "paid"]
    assert talk.ran == {}


@VALUES
def test_a_result_with_the_calls_id_recorded_before_the_no_stays_its_own(value: Any) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    read = refuse(talk, "Too expensive.", result("a", value, "paid"), "before-the-no")
    assert read == ["paid"]


CALL_ID = pytest.mark.parametrize("call_id", ["", "a"], ids=["no-id", "an-id"])


@REASONS
@VALUES
@pytest.mark.parametrize("when", AFTER)
@CALL_ID
def test_a_result_without_an_id_recorded_after_the_no_is_not_read(
    call_id: str, when: str, value: Any, reason: str | None
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    read = refuse(talk, reason, result("", value, "paid"), when)
    assert read == [reason or DENIED]


@REASONS
@CALL_ID
def test_a_result_without_an_id_that_fits_exactly_and_came_before_the_no_is_read(
    call_id: str, reason: str | None
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    read = refuse(talk, reason, result("", 10, "paid"), "before-the-no")
    assert read == ["paid"]


@REASONS
@CALL_ID
@pytest.mark.parametrize(
    "told",
    [
        result("", 10.0, "paid"),
        result("", 9, "paid"),
        result("", None, "paid"),
        result("", 10, "paid", tool="shout"),
        result("", 10, "paid", tool=""),
        result("", 10, DENIED),
        result("", 10, REPLACED),
        result("", 10, MAY_HAVE_RUN),
        result("", 10, "Not run: the policy says no."),
    ],
    ids=[
        "other-number-form",
        "other-arguments",
        "no-arguments",
        "another-tool",
        "no-tool",
        "the-text-of-a-no",
        "the-text-of-a-replaced-call",
        "the-text-of-an-open-call",
        "a-text-not-run",
    ],
)
def test_any_other_result_without_an_id_from_before_the_no_is_not_read(
    told: dict[str, Any], call_id: str, reason: str | None
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    assert refuse(talk, reason, told, "before-the-no") == [reason or DENIED]


@pytest.mark.parametrize("other", ["answered-before", "open-before", "recorded-later"])
def test_such_a_result_is_not_read_where_another_call_is_the_same(other: str) -> None:
    talk = Talk(LlmToolCall("", "echo", {"value": 10}))
    twin = [GO, step(("b", 10)), result("b", 10, "first")]
    if other != "recorded-later":
        talk.session.thread().record(twin if other == "answered-before" else twin[:2])
    talk.send("go")
    talk.session.thread().record([result("", 10, "paid")])
    talk.decide(False)
    talk.send("")
    if other == "recorded-later":
        talk.session.thread().record(twin)
    talk.requests = []
    talk.send("next")
    talk.send("more")

    read = {
        "answered-before": ["first", DENIED],
        "open-before": [MAY_HAVE_RUN, DENIED],
        "recorded-later": [DENIED, "first"],
    }[other]
    assert len(talk.requests) == 2
    for request in talk.requests:
        assert [text for _, text in answers(request)] == read
    assert talk.ran == {}


ORDER = pytest.mark.parametrize("no_first", [False, True], ids=["before-the-no", "after-the-no"])


def read_beside_a_no(
    talk: Talk, told: dict[str, Any], reason: str | None, no_first: bool
) -> list[str]:
    """The person refuses the waiting call, and the application records a result
    before or after that. What each call reads in every request; nothing runs."""
    if not no_first:
        talk.session.thread().record([told])
    record_approval(talk.session, f"apr_{0:032x}", False, reason)
    if no_first:
        talk.session.thread().record([told])
    talk.send("next")
    talk.send("more")
    assert talk.ran == {}
    first, second = ([text for _, text in answers(request)] for request in talk.requests)
    assert first == second
    return first


@REASONS
@CALL_ID
@ORDER
@pytest.mark.parametrize("harness", [True, False], ids=["by-the-harness", "by-the-application"])
def test_a_result_with_a_refused_calls_arguments_is_the_later_calls(
    harness: bool, no_first: bool, call_id: str, reason: str | None
) -> None:
    # A result stored before the no stays the refused call's own, unless a later call
    # already had the same id and tool: then it goes to the later call. One stored after
    # the no is never read for the refused call.
    talk = Talk()
    waiting(talk, call_id, harness=harness)
    talk.session.thread().record([step((call_id, "1"))])

    read = read_beside_a_no(talk, result(call_id, "0", "paid"), reason, no_first)
    assert read == [reason or DENIED, "paid"]


@CALL_ID
@ORDER
def test_such_a_result_is_read_for_none_of_two_other_calls(no_first: bool, call_id: str) -> None:
    talk = Talk()
    talk.session.thread().record([GO, step((call_id, "earlier"))])
    waiting(talk, call_id, harness=False)
    talk.session.thread().record([step((call_id, "1"))])

    read = read_beside_a_no(talk, result(call_id, "0", "paid"), "Too expensive.", no_first)
    assert read == [MAY_HAVE_RUN, "Too expensive.", MAY_HAVE_RUN]


@CALL_ID
@ORDER
def test_such_a_result_never_replaces_what_the_tool_gave_for_the_later_call(
    no_first: bool, call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))

    def last_question() -> str:
        asked = [q for row in talk.rows() for q in row.get("tool_approval_requests") or []]
        return str(asked[-1]["approval_id"])

    talk.send("go")
    refused = last_question()
    if no_first:
        record_approval(talk.session, refused, False, "Too expensive.")
    talk._calls = [LlmToolCall(call_id, "echo", {"value": 25})]
    talk.send("again")
    record_approval(talk.session, last_question(), True)
    talk.send("")
    talk.session.thread().record([result(call_id, 10, "paid")])
    if not no_first:
        record_approval(talk.session, refused, False, "Too expensive.")

    assert read_after(talk) == ["Too expensive.", "echo:25"]
    assert talk.ran == {"echo": 1}


NOBODY = "No approval response provided"

#: One more step with a call and a result of its own.
FURTHER = [step(("z", 1), tool="shout"), result("z", 1, "further", tool="shout")]


def asked_last(talk: Talk) -> str:
    asked = [q for row in talk.rows() for q in row.get("tool_approval_requests") or []]
    return str(asked[-1]["approval_id"])


@CALL_ID
@pytest.mark.parametrize(
    ("first", "later", "recorded", "read"),
    [
        (10, 10, 10, [NOBODY, "paid"]),
        (10, 25, 25, [NOBODY, "paid"]),
        (10, 25, None, [NOBODY, "paid"]),
        (None, 25, None, [NOBODY, "paid"]),
        # It names the first call, and no other one.
        (10, 25, 10, ["paid", "echo:25"]),
    ],
    ids=["equal", "the-later-ones", "none", "none-on-the-first", "the-first-ones"],
)
def test_a_result_behind_a_later_call_that_ran_and_an_earlier_one_nobody_answered(
    first: int | None, later: int, recorded: int | None, read: list[str], call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {} if first is None else {"value": first}))
    talk.send("go")
    talk._calls = [LlmToolCall(call_id, "echo", {"value": later})]
    talk.send("again")
    record_approval(talk.session, asked_last(talk), True)
    talk.send("")
    assert read_after(talk, result(call_id, recorded, "paid")) == read
    assert talk.ran == {"echo": 1}


@CALL_ID
@pytest.mark.parametrize(
    ("first", "recorded", "read"),
    [
        (10, 10, [MAY_HAVE_RUN, "paid"]),
        (10, None, [MAY_HAVE_RUN, "echo:10"]),
        (25, 25, ["paid", "echo:10"]),
    ],
    ids=["equal", "none", "the-first-ones"],
)
def test_a_result_behind_a_later_call_that_ran_and_an_earlier_one_that_may_have_run(
    first: int, recorded: int | None, read: list[str], call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    talk.session.thread().record([GO, step((call_id, first)), WORDS])
    talk.send("again")
    record_approval(talk.session, asked_last(talk), True)
    talk.send("")
    assert read_after(talk, result(call_id, recorded, "paid")) == read
    assert talk.ran == {"echo": 1}


def test_a_call_of_a_tool_the_turn_did_not_offer_is_stored_and_its_yes_runs_nothing() -> None:
    talk = Talk(LlmToolCall("b", "echo", {"value": 10}))
    talk.session.thread().record([GO, step(("a", 10))])
    talk.send("again")
    assert talk.requests[0].tools == []
    [asked] = [row for row in talk.rows() if row.get("tool_approval_requests")]
    assert [call["id"] for call in asked["tool_calls"]] == ["b"]
    assert asked["harness_tool_names"] == []

    record_approval(talk.session, asked_last(talk), True)
    talk.send("")
    not_offered = "Tool call was not run because its tool is not offered"
    assert read_after(talk) == [MAY_HAVE_RUN, not_offered]
    assert talk.ran == {}


@REASONS
@CALL_ID
def test_a_result_that_fits_a_refused_call_is_not_read_for_an_earlier_equal_one(
    call_id: str, reason: str | None
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    talk.send("go")
    talk._calls = [LlmToolCall(call_id, "echo", {"value": 10})]
    talk.send("again")
    record_approval(talk.session, asked_last(talk), False, reason)
    talk.send("")
    assert read_after(talk, result(call_id, 10, "paid")) == [NOBODY, reason or DENIED]
    assert talk.ran == {}


@CALL_ID
@pytest.mark.parametrize("over", [False, True], ids=["it-waits", "nobody-answered-it-either"])
def test_a_result_that_fits_two_calls_nobody_answered_is_the_later_ones(
    over: bool, call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    talk.send("go")
    talk._calls = [LlmToolCall(call_id, "echo", {"value": 10})]
    talk.send("again")
    if over:
        talk.send("no more")
    assert read_after(talk, result(call_id, 10, "paid")) == [NOBODY, "paid"]
    assert talk.ran == {}


@CALL_ID
@pytest.mark.parametrize("refused", [False, True], ids=["nobody-answered", "then-a-no"])
@pytest.mark.parametrize("later", [10, 25], ids=["equal", "other-arguments"])
def test_a_result_recorded_before_the_later_step_stays_the_earlier_calls(
    later: int, refused: bool, call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 10}))
    talk.send("go")
    talk.session.thread().record([result(call_id, 10, "paid")])
    talk._calls = [LlmToolCall(call_id, "echo", {"value": later})]
    talk.send("again")
    record_approval(talk.session, asked_last(talk), not refused)
    talk.send("")
    assert read_after(talk) == ["paid", DENIED if refused else f"echo:{later}"]
    assert talk.ran == ({} if refused else {"echo": 1})


@CALL_ID
@pytest.mark.parametrize(
    ("values", "recorded", "read"),
    [
        ((10, 10), 10, None),
        ((10, 25), 10, 0),
        ((10, 25), 25, 1),
        ((10, 25), 99, None),
        ((10, 25), None, None),
        ((None, None), None, None),
    ],
    ids=["both", "the-earlier", "the-later", "neither", "none", "none-on-the-calls-either"],
)
def test_behind_a_further_step_a_result_is_read_for_the_one_call_its_arguments_fit(
    values: tuple[int | None, int | None], recorded: int | None, read: int | None, call_id: str
) -> None:
    rows = [step((call_id, value)) for value in values]
    texts = ["paid" if at == read else MAY_HAVE_RUN for at in (0, 1)]
    if call_id and values[0] == values[1]:
        texts = ["paid"]  # The second step is a copy, so there is one call it can mean.
    assert texts_read(*rows, *FURTHER, result(call_id, recorded, "paid")) == [*texts, "further"]


@CALL_ID
@pytest.mark.parametrize("further", [[], FURTHER], ids=["right-behind", "behind-a-further-step"])
@pytest.mark.parametrize("recorded", [99, None], ids=["others", "none"])
def test_the_only_call_that_can_have_run_does_not_read_a_result_without_its_arguments(
    recorded: int | None, further: list[dict[str, Any]], call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "echo", {"value": 25}))
    talk.session.thread().record([GO, step((call_id, 10))])
    talk.send("again")
    talk.send("no more")
    read = read_after(talk, *further, result(call_id, recorded, "paid"))
    assert read[0] == MAY_HAVE_RUN
    assert "paid" not in read
    assert talk.ran == {}


@CALL_ID
def test_a_result_that_fits_two_earlier_calls_is_read_for_neither_unless_one_is_a_copy(
    call_id: str,
) -> None:
    rows = [step((call_id, 10)), step((call_id, 10)), step((call_id, 25))]
    read = ["paid", MAY_HAVE_RUN] if call_id else [MAY_HAVE_RUN] * 3
    assert texts_read(*rows, result(call_id, 10, "paid")) == read


def test_a_result_without_an_id_that_fits_calls_of_two_steps_is_not_the_earlier_ones() -> None:
    rows, told = [step(("a", 10)), step(("b", 10))], result("", 10, "paid")
    assert texts_read(*rows, told) == [MAY_HAVE_RUN, "paid"]
    assert texts_read(*rows, *FURTHER, told) == [MAY_HAVE_RUN, MAY_HAVE_RUN, "further"]


@pytest.mark.parametrize("recorded", [None, 99], ids=["none", "others"])
@pytest.mark.parametrize("value", [None, 10], ids=["a-tool-without-parameters", "a-value"])
@pytest.mark.parametrize("further", [[], FURTHER], ids=["right-behind", "behind-a-further-step"])
def test_control_an_id_used_once_keeps_its_late_result(
    further: list[dict[str, Any]], value: int | None, recorded: int | None
) -> None:
    rows = [step(("a", value)), *further, result("a", recorded, "paid")]
    assert texts_read(*rows) == ["paid", *(["further"] if further else [])]


def test_a_call_with_an_old_yes_and_then_a_no_leaves_the_result_to_the_later_call() -> None:
    talk = stored_by_an_earlier_version((True, None))
    talk.session.thread().record([step(("a", 25)), result("a", 10, "paid")])
    record_approval(talk.session, "apr_1", False, "Too expensive.")
    assert read_after(talk) == [f"{MAY_HAVE_RUN}. Too expensive.", "paid"]
    assert talk.ran == {}


def test_a_late_no_is_read_in_the_place_of_the_text_that_nobody_answered() -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    talk.send("")
    assert read_after(talk) == ["No approval response provided"]
    talk.decide(False, "Too expensive.")
    assert read_after(talk) == ["Too expensive."]
    assert read_after(talk, result("a", 10, "paid")) == ["Too expensive."]
    assert talk.ran == {}


@pytest.mark.parametrize("refused", [True, False], ids=["then-a-no", "nobody-refused"])
def test_an_old_yes_whose_call_an_earlier_version_said_was_replaced_may_have_run(
    refused: bool,
) -> None:
    talk = stored_by_an_earlier_version((True, None))
    talk.session.thread().record([WORDS])
    replaced = result("a", 10, REPLACED) | {"harness_replaced_step": {"position": 2}}
    talk.session.thread().record([replaced], "run_2", _HARNESS_RECORDING)
    assert read_after(talk) == [MAY_HAVE_RUN]
    if refused:
        record_approval(talk.session, "apr_1", False, "Too expensive.")
        assert read_after(talk) == [f"{MAY_HAVE_RUN}. Too expensive."]
    assert read_after(talk, result("a", 10, "paid")) == ["paid"]
    assert talk.ran == {}


def test_a_result_without_an_id_after_a_no_is_read_for_a_call_that_may_have_run() -> None:
    talk = Talk()
    waiting(talk, "", harness=False)
    approval = f"apr_{0:032x}"
    yes = {"approval_id": approval, "approved": True, "reason": None}
    talk.session.thread().record(
        [{"type": "tool_result", "tool_results": [], "tool_approval_responses": [yes]}]
    )
    record_approval(talk.session, approval, False, "Too expensive.")
    assert read_after(talk, result("", "0", "paid")) == ["paid"]
    assert talk.ran == {}


BEHIND = pytest.mark.parametrize("behind", [step(("b", "1")), WORDS], ids=["a-step", "a-message"])


def read_in_three(talk: Talk, behind: dict[str, Any], told: dict[str, Any]) -> list[str]:
    """The conversation goes on behind the waiting call. What the call reads in two
    requests, and in a third one once the application has stored a result."""
    talk.session.thread().record([behind])
    talk.send("next")
    talk.send("more")
    talk.session.thread().record([told])
    talk.send("last")
    assert talk.ran == {}
    return [answers(request)[0][1] for request in talk.requests]


@REASONS
@BEHIND
@pytest.mark.parametrize("harness", [True, False], ids=["by-the-harness", "by-the-application"])
def test_a_no_to_a_replaced_call_is_read_in_every_request(
    harness: bool, behind: dict[str, Any], reason: str | None
) -> None:
    talk = Talk()
    waiting(talk, "a", harness=harness)
    record_approval(talk.session, f"apr_{0:032x}", False, reason)
    assert read_in_three(talk, behind, result("a", "0", "paid")) == [reason or DENIED] * 3


@pytest.mark.parametrize(
    ("refused", "reason"),
    [(True, None), (True, "Too expensive."), (False, None)],
    ids=["no-reason", "a-reason", "nobody-answered"],
)
def test_a_replaced_call_stored_by_an_earlier_version(refused: bool, reason: str | None) -> None:
    talk = Talk()
    waiting(talk, "a")
    if refused:
        record_approval(talk.session, f"apr_{0:032x}", False, reason)
    talk.session.thread().record([WORDS])
    replaced = result("a", "0", REPLACED) | {"harness_replaced_step": {"position": 2}}
    talk.session.thread().record([replaced], "run_2", _HARNESS_RECORDING)
    # The rows of 0.5.4 do not say what recorded a decision.
    thread = talk.session.thread()
    stored = thread._store.get(thread._key)
    assert stored is not None
    rows = [{k: v for k, v in row.items() if k != "recorded_as"} for row in stored["messages"]]
    thread._store.put(thread._key, {**stored, "messages": rows})

    read = read_in_three(talk, WORDS, result("a", "0", "paid"))
    assert read == ([reason or DENIED] * 3 if refused else [REPLACED, REPLACED, "paid"])


@REASONS
@BEHIND
def test_control_with_a_yes_before_that_no_the_call_may_have_run(
    behind: dict[str, Any], reason: str | None
) -> None:
    talk = stored_by_an_earlier_version((True, None))
    record_approval(talk.session, "apr_1", False, reason)
    may_have_run = f"{MAY_HAVE_RUN}. {reason}" if reason else MAY_HAVE_RUN
    read = read_in_three(talk, behind, result("a", 10, "paid"))
    assert read == [may_have_run, may_have_run, "paid"]


@BEHIND
def test_control_a_replaced_call_nobody_answered_may_have_run(behind: dict[str, Any]) -> None:
    talk = Talk()
    waiting(talk, "a", harness=False)
    read = read_in_three(talk, behind, result("a", "0", "paid"))
    assert read == [MAY_HAVE_RUN, MAY_HAVE_RUN, "paid"]


@REASONS
@pytest.mark.parametrize("beside", ["two-calls-under-one-id", "an-answer-nobody-can-read"])
def test_a_clear_no_in_a_step_that_is_not_clear_is_read_in_every_request(
    beside: str, reason: str | None
) -> None:
    talk = Talk()
    others = ["b", "b"] if beside == "two-calls-under-one-id" else []
    waiting(talk, "a", *others, harness=False)
    record_approval(talk.session, f"apr_{0:032x}", False, reason)
    if not others:
        talk.session.thread().record([{"type": "answer", "approved": False}])
    talk.send("")
    talk.send("next")
    talk.send("more")

    assert talk.ran == {}
    expected = dict.fromkeys(["1", "2"][: len(others)], MAY_HAVE_RUN) | {"0": reason or DENIED}
    for request in talk.requests:
        entries = [e for m in request.messages for e in m.get("tool_results") or []]
        assert {e["args"]["value"]: e["result"] for e in entries} == expected
    assert len(talk.requests) == 3


def read_after(talk: Talk, *rows: dict[str, Any]) -> list[str]:
    """The application records rows, and what each call reads from then on."""
    runs = dict(talk.ran)
    talk.session.thread().record(list(rows))
    talk.requests = []
    talk.send("next")
    talk.send("more")
    assert talk.ran == runs
    first, second = ([text for _, text in answers(request)] for request in talk.requests)
    assert first == second
    return first


def a_started_call(reason: str | None) -> Talk:
    """The person says yes, the process ends while the tool runs, and the
    person then says no. That no is too late: it is refused and not stored."""
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}), echo=Ending)
    talk.send("go")
    talk.decide(True)
    with pytest.raises(Gone):
        talk.send("")
    stored = talk.rows()
    with pytest.raises(HarnessError) as refused:
        talk.decide(False, reason)
    assert refused.value.code == "approval_not_pending"
    assert talk.rows() == stored
    assert talk.ran == {"echo": 1}
    return talk


@REASONS
@VALUES
def test_a_call_that_started_before_the_no_reads_its_result(value: Any, reason: str | None) -> None:
    assert read_after(a_started_call(reason), result("a", value, "paid")) == ["paid"]


@REASONS
@pytest.mark.parametrize(
    ("rows", "read"),
    [
        ([], [MAY_HAVE_RUN]),
        # The call ran, no no is stored, and the result can mean no other call.
        ([result("", 10, "paid")], ["paid"]),
        ([result("", None, "paid")], ["paid"]),
        ([step(("a", 25)), WORDS, result("a", 10, "paid")], ["paid", MAY_HAVE_RUN]),
        # It ran, so it can be the one this result means.
        ([step(("b", 25)), WORDS, result("", None, "paid")], [MAY_HAVE_RUN] * 2),
    ],
    ids=["no-result", "no-id", "no-id-no-arguments", "an-id-of-two-calls", "one-of-two-calls"],
)
def test_a_call_that_started_before_the_no_never_reads_that_it_was_refused(
    rows: list[dict[str, Any]], read: list[str], reason: str | None
) -> None:
    assert read_after(a_started_call(reason), *rows) == read


@REASONS
@pytest.mark.parametrize("sent", [False, True], ids=["at-once", "once-the-no-was-acted-on"])
def test_a_yes_taken_back_before_a_send_runs_nothing_and_a_later_result_is_not_read(
    sent: bool, reason: str | None
) -> None:
    def taken_back() -> Talk:
        talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
        talk.send("go")
        talk.decide(True)
        talk.decide(False, reason)
        if sent:
            talk.send("")
        assert talk.ran == {}
        return talk

    # The harness did not start it, so the no is the answer, whatever is recorded later.
    unanswered = taken_back()
    unanswered.send("")
    assert read_after(unanswered) == [reason or DENIED]
    without_an_id = taken_back()
    without_an_id.session.thread().record([result("", 10, "paid")])
    without_an_id.send("")
    assert read_after(without_an_id) == [reason or DENIED]
    answered = taken_back()
    answered.session.thread().record([result("a", 10, "paid")])
    answered.send("")
    assert read_after(answered) == [reason or DENIED]


def stored_by_an_earlier_version(*answers_given: tuple[bool, str | None]) -> Talk:
    """A question and the person's answers as 0.5.3 stored them: no row says who
    recorded it, and none that a call started."""
    talk = Talk()
    call = {"id": "a", "name": "echo", "arguments": {"value": 10}}
    asked = {
        "type": "assistant",
        "content": "",
        "tool_calls": [call],
        "tool_approval_requests": [
            {"approval_id": "apr_1", "tool_call_id": "a", "arguments_format": 1}
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    given = [
        {
            "type": "tool_result",
            "tool_results": [],
            "tool_approval_responses": [
                {"approval_id": "apr_1", "approved": approved, "reason": reason}
            ],
        }
        for approved, reason in answers_given
    ]
    thread = talk.session.thread()
    rows = [
        {"position": at, "message": message, "run_id": "r", "recorded_at": ""}
        for at, message in enumerate([GO, asked, *given], 1)
    ]
    thread._store.put(thread._key, {"messages": rows})
    return talk


@REASONS
@pytest.mark.parametrize("by", ["this-version", "the-earlier-version"])
@pytest.mark.parametrize(
    ("rows", "read"),
    [
        ([result("a", 10, "paid")], "paid"),
        ([result("a", 9, "paid")], "paid"),
        ([], None),
        ([result("", 10, "paid")], None),
        # The outcome stored for the no.
        ([result("a", 10, DENIED)], None),
    ],
    ids=["its-id", "its-id-other-arguments", "no-result", "no-id", "the-no-as-its-outcome"],
)
def test_a_call_approved_by_an_earlier_version_and_then_refused(
    rows: list[dict[str, Any]], read: str | None, by: str, reason: str | None
) -> None:
    if by == "this-version":
        talk = stored_by_an_earlier_version((True, None))
        record_approval(talk.session, "apr_1", False, reason)
    else:
        talk = stored_by_an_earlier_version((True, None), (False, reason))
    if reason is not None and rows == [result("a", 10, DENIED)]:
        rows = [result("a", 10, reason)]

    # Nothing says whether it ran: the model reads that, and then the person's reason.
    may_have_run = f"{MAY_HAVE_RUN}. {reason}" if reason else MAY_HAVE_RUN
    assert read_after(talk, *rows) == [read or may_have_run]
    assert talk.ran == {}


@pytest.mark.parametrize("reason", ["", "  \n"], ids=["empty", "only-spaces"])
def test_an_empty_reason_adds_nothing_to_that_text(reason: str) -> None:
    talk = stored_by_an_earlier_version((True, None), (False, reason))
    assert read_after(talk) == [MAY_HAVE_RUN]


def test_a_result_that_fits_a_refused_call_and_an_equal_one_is_the_other_ones() -> None:
    talk = Talk(LlmToolCall("", "echo", {"value": 10}))
    talk.send("go")
    talk.decide(False)
    talk.send("")
    talk.session.thread().record([step(("", 10)), result("", 10, "paid")])
    talk.requests = []
    talk.send("next")
    assert [text for _, text in answers(talk.requests[-1])] == [DENIED, "paid"]


def test_a_call_the_application_recorded_may_have_run_whatever_the_harness_wrote() -> None:
    talk = Talk()
    waiting(talk, "", harness=False)
    talk.session.thread().record([step(("", 25)), result("", None, "paid")])
    talk.send("next")
    talk.send("more")

    assert len(talk.requests) == 2
    for request in talk.requests:
        assert [text for _, text in answers(request)] == [MAY_HAVE_RUN, MAY_HAVE_RUN]
    assert talk.ran == {}


@pytest.mark.parametrize("call_id", ["", "call_0"], ids=["no-id", "the-same-id"])
@pytest.mark.parametrize("value", ["b", None], ids=["a-value", "no-arguments"])
def test_a_result_of_the_harness_is_its_own_steps_beside_an_open_call(
    value: str | None, call_id: str
) -> None:
    talk = Talk(LlmToolCall(call_id, "shout", {} if value is None else {"value": value}))
    talk.session.thread().record([GO, step((call_id, "a"), tool="shout"), WORDS])
    talk.send("go on")
    talk.send("next")

    assert talk.ran == {"shout": 1}
    assert [[text for _, text in answers(request)] for request in talk.requests[1:]] == [
        [MAY_HAVE_RUN, f"shout:{value or ''}"]
    ] * 2


LARGEST = 9007199254740991


@pytest.mark.parametrize("swapped", [False, True], ids=["call-whole", "result-whole"])
@pytest.mark.parametrize("nested", ["alone", "in-a-list", "in-an-object"])
@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        (1, 1.0, True),
        (LARGEST, float(LARGEST), True),
        (-LARGEST, -float(LARGEST), True),
        (LARGEST + 1, float(LARGEST + 1), False),
        (-LARGEST - 1, -float(LARGEST + 1), False),
        (1, True, False),
        (1.0, True, False),
        (0, False, False),
        (1, "1", False),
        (1, 1.5, False),
    ],
)
def test_a_whole_number_written_with_a_point_is_the_same_number(
    one: Any, other: Any, same: bool, nested: str, swapped: bool
) -> None:
    def within(value: Any) -> Any:
        return {"alone": value, "in-a-list": [0, [value]], "in-an-object": {"n": [{"m": value}]}}[
            nested
        ]

    call, told = (other, one) if swapped else (one, other)
    rows = [step(("", within(call)), ("", "b")), WORDS, result("", within(told), "paid")]
    assert texts_read(*rows) == ["paid" if same else MAY_HAVE_RUN, MAY_HAVE_RUN]


def test_a_number_written_otherwise_that_fits_two_calls_is_read_for_neither() -> None:
    rows = [step(("", 1), ("", 1)), WORDS, result("", 1.0, "paid")]
    assert texts_read(*rows) == [MAY_HAVE_RUN, MAY_HAVE_RUN]


def test_the_call_left_open_is_judged_by_the_same_numbers() -> None:
    talk = Talk()
    rows = [GO, step(("c", 1), ("c", 2)), result("c", 2.0, "paid"), WORDS]
    talk.session.thread().record(rows)
    talk.send("next")

    # The outcome stored for the call with no result is the other call's.
    closed = [
        entry["args"]
        for row in talk.rows()[len(rows) :]
        for entry in row.get("tool_results") or []
        if entry["result"] == MAY_HAVE_RUN
    ]
    assert closed == [{"value": 1}]
    assert [text for _, text in answers(talk.requests[-1])] == [MAY_HAVE_RUN, "paid"]
    assert talk.ran == {}


def test_the_arguments_decide_even_where_the_result_stands_after_another_step() -> None:
    """The one case in which a result can stand under a call it was not made
    for: the application stores it with exactly the arguments of an earlier call
    that has the same id. Nothing tells that the arguments are the wrong ones."""
    later = step(("c", "new"), ("c", "x"))
    later["tool_calls"][1]["name"] = "shout"
    rows = [
        step(("c", "old")),
        later,
        result("c", "old", "made for new"),
        result("c", "x", "shouted", tool="shout"),
        WORDS,
        result("c", "none of these", "stray"),
    ]
    assert texts_read(*rows) == ["made for new", MAY_HAVE_RUN, "shouted"]


def test_a_result_behind_a_copy_is_read_for_the_call_it_copies() -> None:
    rows = [step(("c", 10)), step(("c", 10)), result("c", 10, "paid")]
    assert texts_read(*rows) == ["paid"]


def test_the_second_call_under_one_id_is_sent_under_its_own() -> None:
    talk = Talk()
    rows = [GO, step(("c", 10), ("c", 25)), result("c", 25, "second"), result("c", 10, "first")]
    talk.session.thread().record(rows)
    stored = talk.rows()
    talk.send("next")
    talk.send("more")

    for request in talk.requests:
        [(first, _), (second, _)] = found = answers(request)
        assert [text for _, text in found] == ["first", "second"]
        assert first == "c"
        assert GIVEN.fullmatch(second)
    assert answers(talk.requests[0]) == answers(talk.requests[1])
    assert talk.rows()[: len(stored)] == stored


@pytest.mark.parametrize("result_id", [None, "c1"], ids=["one-id", "with-a-result-id"])
def test_one_call_told_twice_in_a_reply_never_runs(result_id: str | None) -> None:
    call = LlmToolCall("c1", "shout", {"value": "a"}, result_id=result_id)
    talk = Talk(call, deepcopy(call))
    with pytest.raises(HarnessError) as refused:
        talk.send("go")

    assert talk.ran == {}
    assert refused.value.code == "duplicate_tool_call_id"
    assert [row["type"] for row in talk.rows()] == ["user"]


@pytest.mark.parametrize("result_id", [None, "c1"], ids=["one-id", "with-a-result-id"])
def test_one_call_told_twice_in_a_stored_step_reads_one_result(result_id: str | None) -> None:
    call = LlmToolCall("c1", "shout", {"value": "a"}, result_id=result_id)
    talk = Talk.of_0_5_5(call, deepcopy(call), told_again=1)

    first, second = talk.goes_on("shout:a", REPEATED)
    assert first == "c1"
    assert GIVEN.fullmatch(second)
    assert talk.ran == {}


def test_two_calls_a_stored_step_gives_one_id_each_read_their_own_result() -> None:
    talk = Talk.of_0_5_5(
        LlmToolCall("c1", "shout", {"value": "a"}), LlmToolCall("c1", "shout", {"value": "b"})
    )

    talk.goes_on("shout:a", "shout:b")
    assert talk.ran == {}


def test_a_yes_runs_only_the_call_it_was_given_for() -> None:
    talk = Talk(LlmToolCall("c", "echo", {"value": "ALICE"}))
    talk.send("go")
    talk._calls = [LlmToolCall("c", "echo", {"value": "BOB"})]
    talk.send("Not her. Him.")
    alice, bob = (
        request["approval_id"]
        for row in talk.rows()
        for request in row.get("tool_approval_requests") or []
    )
    record_approval(talk.session, bob, True)
    talk.send("")
    assert talk.ran == {"echo": 1}

    # A yes for the call the message replaced is refused.
    refuses_approval(talk.session, alice)
    talk.send("")
    talk.send("next")

    assert talk.ran == {"echo": 1}
    nobody = "No approval response provided"
    assert [text for _, text in answers(talk.requests[-1])] == [nobody, "echo:BOB"]


THINKING: dict[str, Any] = {"type": "thinking", "thinking": "Hm.", "signature": "c2lnbmVk"}
REASONING: dict[str, Any] = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "c2VhbGVk",
}


def used(call_id: str, value: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": "shout", "input": {"value": value}}


def called(call_id: str, value: str) -> dict[str, Any]:
    # Written as the harness stores the text of a call's arguments.
    arguments = json.dumps({"value": value}, separators=(",", ":"))
    return {
        "type": "function_call",
        "id": f"fc_{value}",
        "call_id": call_id,
        "name": "shout",
        "arguments": arguments,
    }


def contents(request: LlmRequest) -> list[dict[str, Any]]:
    return [m["additional_content"] for m in request.messages if m.get("tool_calls")]


def test_a_changed_id_is_changed_in_the_providers_own_content_and_nothing_else_is() -> None:
    for kind, signed, item, key in (
        ("content_blocks", THINKING, used, "id"),
        ("output_items", REASONING, called, "call_id"),
    ):
        content = {kind: [signed, item("c1", "a")]}
        talk = Talk(LlmToolCall("c1", "shout", {"value": "a"}, result_id="c1"), content=content)
        talk.send("go")
        talk._calls = [LlmToolCall("c1", "shout", {"value": "b"}, result_id="c1")]
        talk._content = {kind: [signed, item("c1", "b")]}
        talk.send("again")
        stored = [row["additional_content"] for row in talk.rows() if row.get("tool_calls")]
        talk.send("next")

        (first, _), (second, _) = answers(talk.requests[-1])
        assert second == "c1" != first
        [earlier, later] = contents(talk.requests[-1])
        changed = {**item("c1", "a"), key: first}
        if kind == "output_items":
            del changed["id"]
        assert earlier == {kind: [signed, changed]}
        assert later == {kind: [signed, item("c1", "b")]}
        assert stored == [content, later]
        assert [r["additional_content"] for r in talk.rows() if r.get("tool_calls")] == stored
        assert talk.ran == {"shout": 2}


def test_the_second_call_under_one_id_is_named_by_its_own_in_the_providers_content() -> None:
    blocks = [THINKING, used("c1", "a"), used("c1", "b")]
    talk = Talk.of_0_5_5(
        LlmToolCall("c1", "shout", {"value": "a"}),
        LlmToolCall("c1", "shout", {"value": "b"}),
        content={"content_blocks": blocks},
    )

    first, second = talk.goes_on("shout:a", "shout:b")
    [sent] = contents(talk.requests[-1])
    assert sent == {"content_blocks": [THINKING, used(first, "a"), used(second, "b")]}


def test_content_that_names_the_old_id_elsewhere_is_left_out() -> None:
    note = {"type": "note", "tool_use_id": "c1", "text": "c2lnbmVk"}
    talk = Talk(
        LlmToolCall("c1", "shout", {"value": "a"}),
        content={"content_blocks": [THINKING, used("c1", "a"), note], "kept": "as it is"},
    )
    talk.send("go")
    talk._calls, talk._content = [LlmToolCall("c1", "shout", {"value": "b"})], None
    talk.send("again")
    talk.send("next")

    # The step is sent as its calls, and what cannot be changed is not sent.
    assert contents(talk.requests[-1])[0] == {"kept": "as it is"}
    assert [text for _, text in answers(talk.requests[-1])] == ["shout:a", "shout:b"]
    assert contents(talk.requests[1])[0]["content_blocks"] == [THINKING, used("c1", "a"), note]


SIGNED = pytest.mark.parametrize(
    ("kind", "signed", "item"),
    [("content_blocks", THINKING, used), ("output_items", REASONING, called)],
    ids=["signed-thinking", "encrypted-reasoning"],
)


def a_conversation(
    kind: str, signed: dict[str, Any], item: Any, *ids: str
) -> tuple[Talk, list[dict[str, Any]]]:
    """One reply for each id, each with signed content beside its call, and the
    stored steps. On Responses a call has an item id beside its call id."""

    def reply(call_id: str, value: str) -> tuple[list[LlmToolCall], dict[str, Any]]:
        own = call_id if kind == "content_blocks" else f"fc_{value}"
        call = LlmToolCall(own, "shout", {"value": value}, result_id=call_id)
        return [call], {kind: [signed, item(call_id, value)]}

    talk = Talk()
    for call_id, value in zip(ids, "abc", strict=False):
        talk._calls, talk._content = reply(call_id, value)
        talk.send(f"Do {value}.")
    stored = [row for row in talk.rows() if row.get("tool_calls")]
    talk.send("next")
    return talk, stored


@SIGNED
def test_a_conversation_whose_ids_are_all_different_is_sent_as_it_is_stored(
    kind: str, signed: dict[str, Any], item: Any
) -> None:
    talk, stored = a_conversation(kind, signed, item, "c1", "c2", "c3")

    sent = [m for m in talk.requests[-1].messages if m.get("tool_calls")]
    assert len(sent) == 3
    for step_sent, step_stored in zip(sent, stored, strict=True):
        assert step_sent["additional_content"] == step_stored["additional_content"]
        assert step_sent["tool_calls"] == step_stored["tool_calls"]
    named = [
        (entry["tool_call_id"], entry["tool_call_result_id"])
        for message in talk.requests[-1].messages
        for entry in message.get("tool_results") or []
    ]
    assert named == [(c["id"], c["result_id"]) for row in stored for c in row["tool_calls"]]


def test_beside_a_repeated_id_a_step_with_an_id_of_its_own_is_sent_as_it_is_stored() -> None:
    talk, stored = a_conversation("content_blocks", THINKING, used, "c1", "c2", "c1")

    sent = [m for m in talk.requests[-1].messages if m.get("tool_calls")]
    assert sent[0]["additional_content"] != stored[0]["additional_content"]
    assert sent[0]["additional_content"]["content_blocks"][0] == THINKING
    for at in (1, 2):
        assert sent[at]["additional_content"] == stored[at]["additional_content"]
        assert sent[at]["tool_calls"] == stored[at]["tool_calls"]


STORED_BY_0_5_3 = Path(__file__).parent / "fixtures" / "stored-0.5.3-copied-result.json"


def test_a_result_stored_a_second_time_is_not_read_as_a_second_one() -> None:
    """Two calls without arguments under one id, one result, and a third call
    that was still waiting: the result is stored again from when the step was
    finished, in a row that does not say the harness wrote it."""
    rows = json.loads(STORED_BY_0_5_3.read_text(encoding="utf-8"))["one result, twice"]["rows"]
    texts = [e["result"] for r in rows for e in r["message"].get("tool_results") or []]
    assert texts == ["paid", "paid", "No approval response provided"]
    assert not any(row.get("harness") for row in rows)
    talk = Talk()
    thread = talk.session.thread()
    thread._store.put(thread._key, {"messages": deepcopy(rows)})
    talk.send("next")
    talk.send("more")

    assert len(talk.requests) == 2
    for request in talk.requests:
        assert [text for _, text in answers(request)] == ["paid", MAY_HAVE_RUN, texts[2]]
    assert talk.rows()[: len(rows)] == [row["message"] for row in rows]
    assert talk.ran == {}


@pytest.mark.parametrize("call_id", ["", "call_0"], ids=["no-id", "the-same-id"])
def test_two_equal_results_of_the_application_are_read_for_two_equal_calls(call_id: str) -> None:
    rows = [step((call_id, None), (call_id, None))]
    rows += [result(call_id, None, "paid"), result(call_id, None, "paid")]
    assert texts_read(*rows) == ["paid", "paid"]


def paired_on_responses(request: LlmRequest) -> list[tuple[str | None, str, str, str]]:
    """Each call of the body prism-ai-core builds for Responses: its item id,
    its call_id, its value and the output under that call_id. Every call_id is
    there once, and has one output."""
    items = openai_map([message_from_dict(m) for m in deepcopy(request.messages)])
    calls = [i for i in items if i.get("type") == "function_call"]
    outputs = [i for i in items if i.get("type") == "function_call_output"]
    text = {i["call_id"]: i["output"] for i in outputs}
    assert len({i["call_id"] for i in calls}) == len(calls) == len(outputs) == len(text)
    return [
        (i.get("id"), i["call_id"], json.loads(i["arguments"])["value"], text[i["call_id"]])
        for i in calls
    ]


@pytest.mark.parametrize("with_items", [True, False], ids=["stored-items", "no-stored-items"])
@pytest.mark.parametrize("own_ids", [True, False], ids=["item-ids", "no-item-id"])
def test_a_call_id_two_replies_use_on_responses_is_sent_once(
    own_ids: bool, with_items: bool
) -> None:
    talk = Talk()
    for value in "ab":
        own = f"fc_{value}" if own_ids else ""
        item = {k: v for k, v in called("call_0", value).items() if own_ids or k != "id"}
        talk._calls = [LlmToolCall(own, "shout", {"value": value}, result_id="call_0")]
        talk._content = {"output_items": [REASONING, item]} if with_items else None
        talk.send(value)
    stored = talk.rows()
    talk.send("next")
    talk.send("more")

    [earlier, later] = found = paired_on_responses(talk.requests[-2])
    assert paired_on_responses(talk.requests[-1]) == found
    assert GIVEN.fullmatch(earlier[1])
    assert later[1] == "call_0"
    assert [(own, value, text) for own, _, value, text in found] == [
        ("fc_a" if own_ids else None, "a", "shout:a"),
        ("fc_b" if own_ids else None, "b", "shout:b"),
    ]
    if with_items:
        assert [c["output_items"][0] for c in contents(talk.requests[-1])] == [REASONING] * 2
    assert talk.rows()[: len(stored)] == stored
    assert talk.ran == {"shout": 2}


def test_a_call_id_two_calls_of_one_reply_have_on_responses_is_sent_once() -> None:
    talk = Talk(
        *(LlmToolCall(f"fc_{v}", "shout", {"value": v}, result_id="call_0") for v in "ab"),
        content={"output_items": [REASONING, called("call_0", "a"), called("call_0", "b")]},
    )
    talk.send("go")
    talk.send("next")

    for request in talk.requests[1:]:
        [first, second] = paired_on_responses(request)
        assert first == ("fc_a", "call_0", "a", "shout:a")
        assert GIVEN.fullmatch(second[1])
        assert (second[0], *second[2:]) == ("fc_b", "b", "shout:b")
        assert contents(request)[0]["output_items"][0] == REASONING
    assert talk.ran == {"shout": 2}


def test_results_recorded_under_a_call_id_used_twice_go_by_their_arguments() -> None:
    rows: list[dict[str, Any]] = [GO]
    for value in "ab":
        one = step((f"fc_{value}", value))
        one["tool_calls"][0]["result_id"] = "call_0"
        rows.append(one)
    for value in "ba":
        told = result("", value, f"paid {value}")
        told["tool_results"][0]["tool_call_result_id"] = "call_0"
        rows.append(told)
    talk = Talk()
    talk.session.thread().record(rows)
    talk.send("next")

    found = paired_on_responses(talk.requests[-1])
    assert [(value, text) for _, _, value, text in found] == [("a", "paid a"), ("b", "paid b")]
    assert talk.ran == {}
