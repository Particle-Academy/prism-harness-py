"""A call that several questions could be about does not run on one of the answers.

A question names its call by id. One that fits no call one to one could be about
every call whose id is the same, or is the same without the unseen characters
around it. These calls do not run. Every answer is stored, except a yes to a
question that names no call of the step: that one is refused. The model reads
the person's reason or that the answer is not clear. A no to a question that no
call resembles stops every waiting call of the step.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING
from prism_harness.thread_rows import _seen_part

UNCLEAR = (
    "Not run: this call has more than one question, so it is not clear which answer belongs to it."
)
REPEATED = "Tool call was not run because another call in this step has the same id"
UNREADABLE = (
    "Not run: a question or an answer stored for this step cannot be read, "
    "so it is not clear whether this call may run."
)
NOBODY = "No approval response provided"
DENIED = "User denied tool execution"
SPACE, HIDDEN = " ", "\u200b"
Answer = tuple[bool, str | None] | None
YES: Answer = (True, None)
NO: Answer = (False, None)
WITH_REASON: Answer = (False, "not this week")


@dataclass
class Outcome:
    runs: int
    #: What the model read for each call, by the value in the call's arguments.
    read: dict[int, str]
    #: The question and the verdict of every answer stored.
    stored: set[tuple[str, bool]]
    #: The questions whose yes was refused: they name no call of the step.
    refused: set[str]


def answered(
    calls: list[str],
    questions: list[str],
    answers: list[Answer],
    marked: bool = True,
    last_first: bool = False,
) -> Outcome:
    """Each question answered in order, or the last one first, and the next send.
    Call number n has the value n."""
    session = a_session("guarded")
    ran: dict[str, int] = {}
    requests: list[LlmRequest] = []
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "name": "echo", "arguments": {"value": n}}
            for n, call_id in enumerate(calls, 1)
        ],
        "tool_approval_requests": [
            {"approval_id": f"apr_{at}", "tool_call_id": named, "arguments_format": 1}
            for at, named in enumerate(questions)
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    origin = _HARNESS_RECORDING if marked else None
    session.thread().record([{"type": "user", "content": "go"}, step], "run-1", origin)

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    refused: dict[str, str] = {}
    for at, answer in sorted(enumerate(answers), key=lambda one: one[0], reverse=last_first):
        if answer is None:
            continue
        try:
            record_approval(session, f"apr_{at}", *answer)
        except HarnessError as error:
            refused[f"apr_{at}"] = error.code
    # A yes to a question that names no call is refused, and nothing else is.
    assert refused == {
        f"apr_{at}": "approval_not_pending"
        for at, answer in enumerate(answers)
        if answer is not None and answer[0] and questions[at] not in calls
    }
    stored = {
        (decision["approval_id"], decision["approved"])
        for row in session.thread().messages()
        for decision in row.message.get("tool_approval_responses") or []
    }
    runtime.send(session, "")
    runtime.send(session, "next")
    read = {
        entry["args"]["value"]: str(entry["result"])
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
    }
    return Outcome(ran.get("echo", 0), read, stored, set(refused))


def verdicts(answers: list[Answer], refused: set[str]) -> set[tuple[str, bool]]:
    """Every answer given and not refused."""
    given = {(f"apr_{at}", answer[0]) for at, answer in enumerate(answers) if answer is not None}
    return {(question, verdict) for question, verdict in given if question not in refused}


@pytest.mark.parametrize("other", [SPACE, HIDDEN], ids=["space", "zero-width"])
@pytest.mark.parametrize("own_first", [True, False], ids=["own-question-first", "other-first"])
@pytest.mark.parametrize(
    "answers",
    [[YES, NO], [NO, YES], [YES, YES], [YES, None], [None, YES]],
    ids=["yes-no", "no-yes", "yes-yes", "yes-nothing", "nothing-yes"],
)
def test_it_does_not_run_and_the_model_reads_that_the_answer_is_not_clear(
    answers: list[Answer], own_first: bool, other: str
) -> None:
    questions = ["", other] if own_first else [other, ""]
    outcome = answered([""], questions, answers)
    stored = verdicts(answers, outcome.refused)
    # Where the only answer was refused, nobody has answered.
    assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR if stored else NOBODY})
    assert outcome.stored == stored


@pytest.mark.parametrize("answers", [[YES, WITH_REASON], [WITH_REASON, YES]], ids=["last", "first"])
@pytest.mark.parametrize("marked", [True, False], ids=["marked-step", "step-without-a-mark"])
def test_the_model_reads_the_reason_of_a_no(marked: bool, answers: list[Answer]) -> None:
    outcome = answered([""], ["", SPACE], answers, marked)
    assert (outcome.runs, outcome.read) == (0, {1: "not this week"})
    assert outcome.stored == verdicts(answers, outcome.refused)


@pytest.mark.parametrize("answers", [[YES, NO], [NO, YES], [YES, YES]], ids=["yn", "ny", "yy"])
def test_in_a_step_without_the_mark_it_may_have_run(answers: list[Answer]) -> None:
    outcome = answered([""], ["", HIDDEN], answers, marked=False)
    assert (outcome.runs, outcome.read[1].endswith(", it may have run")) == (0, True)


def test_with_no_answer_at_all_the_model_reads_that_there_was_none() -> None:
    outcome = answered([""], ["", SPACE], [None, None])
    assert (outcome.runs, outcome.read) == (0, {1: NOBODY})


@pytest.mark.parametrize("answers", [[YES, NO, YES], [NO, YES, YES]], ids=["yes-no", "no-yes"])
def test_a_call_beside_it_with_a_question_of_its_own_runs(answers: list[Answer]) -> None:
    outcome = answered(["", "call_2"], ["", SPACE, "call_2"], answers)
    assert (outcome.runs, outcome.read) == (1, {1: UNCLEAR, 2: "echo:2"})


def test_two_calls_and_two_questions_that_fit_one_to_one_run_on_their_own_answers() -> None:
    outcome = answered([SPACE, HIDDEN], [SPACE, HIDDEN], [NO, YES])
    assert (outcome.runs, outcome.read) == (1, {1: "User denied tool execution", 2: "echo:2"})


@pytest.mark.parametrize(
    "answers", [[YES, NO], [NO, YES], [YES, YES], [YES, None]], ids=["yn", "ny", "yy", "y-"]
)
def test_a_visible_id_that_two_questions_name_does_not_run(answers: list[Answer]) -> None:
    outcome = answered(["call_1"], ["call_1", "call_1"], answers)
    assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR})
    assert outcome.stored == verdicts(answers, outcome.refused)
    unmarked = answered(["call_1"], ["call_1", "call_1"], answers, marked=False)
    assert (unmarked.runs, unmarked.read[1].endswith(", it may have run")) == (0, True)


@pytest.mark.parametrize("marked", [True, False], ids=["marked-step", "step-without-a-mark"])
@pytest.mark.parametrize("answers", [[YES, WITH_REASON], [WITH_REASON, YES]], ids=["last", "first"])
def test_a_visible_id_that_two_questions_name_reads_the_reason(
    answers: list[Answer], marked: bool
) -> None:
    outcome = answered(["call_1"], ["call_1", "call_1"], answers, marked)
    assert (outcome.runs, outcome.read) == (0, {1: "not this week"})


@pytest.mark.parametrize("last_first", [False, True], ids=["in-order", "last-answered-first"])
def test_different_reasons_are_read_in_the_order_the_questions_are_stored(last_first: bool) -> None:
    answers: list[Answer] = [(False, "too much"), WITH_REASON]
    outcome = answered(["call_1"], ["call_1", "call_1"], answers, last_first=last_first)
    assert (outcome.runs, outcome.read) == (0, {1: "too much; not this week"})


def test_the_same_reason_given_twice_is_read_once() -> None:
    outcome = answered(["call_1"], ["call_1", "call_1"], [WITH_REASON, WITH_REASON])
    assert (outcome.runs, outcome.read) == (0, {1: "not this week"})


@pytest.mark.parametrize(
    ("reason", "said"),
    [(None, DENIED), ("not this week", "not this week")],
    ids=["without-a-reason", "with-a-reason"],
)
def test_a_no_to_the_first_of_two_questions_is_read_and_not_a_later_result(
    reason: str | None, said: str
) -> None:
    session = a_session("guarded")
    ran: dict[str, int] = {}
    requests: list[LlmRequest] = []
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "a", "name": "echo", "arguments": {"value": 1}}],
        "tool_approval_requests": [
            {"approval_id": each, "tool_call_id": "a", "arguments_format": 1}
            for each in ("apr_1", "apr_2")
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    session.thread().record([{"type": "user", "content": "go"}, step])
    record_approval(session, "apr_1", False, reason)
    record_approval(session, "apr_2", True)
    result = {"tool_call_id": "a", "tool_name": "echo", "args": {"value": 1}, "result": "paid"}
    session.thread().record([{"type": "tool_result", "tool_results": [result]}])

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    replies = [runtime.send(session, prompt).text for prompt in ("", "next")]

    assert ran == {}
    read = [
        [
            (entry["tool_call_id"], entry["result"])
            for message in request.messages
            for entry in message.get("tool_results") or []
        ]
        for request in requests
    ]
    assert read == [[("a", said)], [("a", said)]]
    assert replies == ["Done.", "Done."]


@pytest.mark.parametrize("marked", [True, False], ids=["marked-step", "step-without-a-mark"])
@pytest.mark.parametrize("call_id", ["call_1", "123"], ids=["text", "digits"])
@pytest.mark.parametrize("behind", ["", SPACE], ids=["the-same-id", "a-space-behind"])
def test_a_call_beside_one_with_two_questions_follows_its_own_answer(
    behind: str, call_id: str, marked: bool
) -> None:
    questions = [call_id, call_id + behind, "456"]
    own: list[tuple[Answer, int, str]] = [
        (YES, 1, "echo:2"),
        (NO, 0, DENIED),
        (WITH_REASON, 0, "not this week"),
    ]
    for answer, runs, text in own:
        outcome = answered([call_id, "456"], questions, [YES, NO, answer], marked)
        assert (outcome.runs, outcome.read[2]) == (runs, text)
        if marked:
            assert outcome.read[1] == UNCLEAR
        else:
            assert outcome.read[1].endswith(", it may have run")


def test_beside_one_with_two_questions_no_answer_runs_nothing() -> None:
    calls, questions = ["call_1", "call_2"], ["call_1", "call_1", "call_2"]
    outcome = answered(calls, questions, [YES, NO, None])
    assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR, 2: NOBODY})
    neither = answered(calls, questions, [None, None, YES])
    assert (neither.runs, neither.read) == (1, {1: NOBODY, 2: "echo:2"})


@pytest.mark.parametrize("marked", [True, False], ids=["marked-step", "step-without-a-mark"])
def test_two_calls_with_one_id_stop_the_whole_step(marked: bool) -> None:
    ids = ["call_1", "call_1", "call_2"]
    outcome = answered(ids, ids, [YES, YES, YES], marked)
    text = REPEATED if marked else "Tool call has no stored result, it may have run"
    assert (outcome.runs, outcome.read) == (0, {1: text, 2: text, 3: text})


ALIKE = ["call_1" + SPACE, "call_1" + HIDDEN, HIDDEN + "call_1", SPACE + "call_1" + HIDDEN]


@pytest.mark.parametrize("other", ALIKE, ids=["space", "zero-width", "before", "both-ends"])
@pytest.mark.parametrize("own_first", [True, False], ids=["own-question-first", "other-first"])
@pytest.mark.parametrize("answers", [[YES, NO], [NO, YES], [YES, None]], ids=["yn", "ny", "y-"])
def test_a_question_whose_id_differs_only_in_unseen_characters_stops_the_call(
    answers: list[Answer], own_first: bool, other: str
) -> None:
    questions = ["call_1", other] if own_first else [other, "call_1"]
    outcome = answered(["call_1"], questions, answers)
    stored = verdicts(answers, outcome.refused)
    # Where the only answer was refused, nobody has answered.
    assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR if stored else NOBODY})
    assert outcome.stored == stored


#: The characters left out at both ends, as ranges, first and last included.
UNSEEN = [
    (0x0000, 0x0020),
    (0x007F, 0x00A0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2028),
    (0x2029, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x115F),
    (0x1160, 0x1160),
    (0x17B4, 0x17B4),
    (0x17B5, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
    (0x2800, 0x2800),
    (0x1D159, 0x1D159),
]


@pytest.mark.parametrize("codes", UNSEEN, ids=[f"{first:04X}" for first, _ in UNSEEN])
def test_every_unseen_character_counts_at_both_ends(codes: tuple[int, int]) -> None:
    for unseen in map(chr, dict.fromkeys(codes)):
        for other in ("call_1" + unseen, unseen + "call_1"):
            outcome = answered(["call_1"], ["call_1", other], [YES, NO])
            assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR}), repr(other)
        outcome = answered([""], ["", unseen], [YES, NO])
        assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR}), repr(unseen)


@pytest.mark.parametrize(
    "other",
    ["call_1!", "call_1\u00a1", "call_1\u2801", "call\u200b_1"],
    ids=["after-the-space", "after-the-second-range", "a-braille-dot", "in-the-middle"],
)
def test_a_no_to_a_question_whose_id_differs_in_any_other_way_stops_the_call(other: str) -> None:
    outcome = answered(["call_1"], ["call_1", other], [YES, NO])
    assert (outcome.runs, outcome.read) == (0, {1: UNREADABLE})
    unanswered = answered(["call_1"], ["call_1", other], [YES, None])
    assert (unanswered.runs, unanswered.read) == (0, {1: UNREADABLE})


def test_an_id_that_is_not_well_formed_text_is_compared_whole() -> None:
    assert _seen_part("call_1\ud800 ") == "call_1\ud800 "
    assert _seen_part(" call_1 ") == "call_1"


def test_the_reason_of_a_no_to_such_a_question_is_read() -> None:
    outcome = answered(["call_1"], ["call_1", "call_1" + SPACE], [YES, WITH_REASON])
    assert (outcome.runs, outcome.read) == (0, {1: "not this week"})


def test_a_call_beside_a_call_with_such_a_question_runs_on_its_own_yes() -> None:
    questions = ["call_1", "call_1" + SPACE, "call_2"]
    outcome = answered(["call_1", "call_2"], questions, [YES, NO, YES])
    assert (outcome.runs, outcome.read) == (1, {1: UNCLEAR, 2: "echo:2"})


def test_two_calls_whose_ids_differ_only_in_unseen_characters_run_on_their_own_answers() -> None:
    ids = ["call_1", "call_1" + SPACE]
    outcome = answered(ids, ids, [YES, NO])
    assert (outcome.runs, outcome.read) == (1, {1: "echo:1", 2: "User denied tool execution"})


@pytest.mark.parametrize("call_id", ["call_1", ""], ids=["visible-id", "without-an-id"])
@pytest.mark.parametrize("marked", [True, False], ids=["marked-step", "step-without-a-mark"])
def test_an_answer_to_such_a_question_alone_runs_nothing(marked: bool, call_id: str) -> None:
    def only(answer: Answer) -> Outcome:
        outcome = answered([call_id], [call_id + SPACE], [answer], marked)
        assert (outcome.runs, outcome.stored) == (0, verdicts([answer], outcome.refused))
        return outcome

    assert only(WITH_REASON).read == {1: "not this week"}
    without, yes = only(NO).read[1], only(YES).read[1]
    if marked:
        assert (without, yes) == (DENIED, NOBODY)
    else:
        assert without.endswith(", it may have run")


def test_two_questions_for_one_call_do_not_stop_one_whose_id_looks_the_same() -> None:
    outcome = answered(["call_1", "call_1 "], ["call_1", "call_1", "call_1 "], [YES, NO, YES])
    assert (outcome.runs, outcome.read) == (1, {1: UNCLEAR, 2: "echo:2"})


@pytest.mark.parametrize("own", ["", "call_1"], ids=["without-an-id", "visible-id"])
@pytest.mark.parametrize("own_first", [True, False], ids=["own-question-first", "other-first"])
def test_a_no_to_a_question_that_names_no_call_stops_the_call(own_first: bool, own: str) -> None:
    questions = [own, "call_9"] if own_first else ["call_9", own]
    answers = [YES, NO] if own_first else [NO, YES]
    outcome = answered([own], questions, answers)
    assert (outcome.runs, outcome.read) == (0, {1: UNREADABLE})
    assert outcome.stored == verdicts(answers, outcome.refused)


def test_each_question_stops_only_the_calls_it_could_be_about() -> None:
    outcome = answered(["", "call_2"], ["", SPACE, "call_9", "call_2"], [YES, NO, NO, YES])
    assert (outcome.runs, outcome.read) == (0, {1: UNCLEAR, 2: UNREADABLE})
    both = answered([SPACE, HIDDEN], [SPACE, HIDDEN, ""], [YES, YES, NO])
    assert (both.runs, both.read) == (0, {1: UNCLEAR, 2: UNCLEAR})
