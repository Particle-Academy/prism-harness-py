"""Which call a stored question, answer or result is about.

A call can have two ids: its own, and its ``result_id``. A question, an answer or a result
that an application stores can name the call by either. Where one of them could mean another
call, or none, the call does not run and the model reads that this is not clear, or that the
call may have run. The conversation goes on in every case. The model is scripted, and the
tools count their own runs.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from test_runtime import GUARDED, a_session
from written_by_0_5_5 import APPLICATION, write

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING

Row = dict[str, Any]
#: Its own id, its second id and the value it is called with.
Call = tuple[str, str | None, int]

UNCLEAR = (
    "Not run: this call has more than one question, so it is not clear which answer belongs to it."
)
UNREADABLE = (
    "Not run: a question or an answer stored for this step cannot be read, "
    "so it is not clear whether this call may run."
)
DENIED = "User denied tool execution"
NOBODY = "No approval response provided"
NO_RESULT = "Tool call has no stored result, it may have run"
OF_ANOTHER = "Tool call was interrupted, it may have run"
REASON = "not this week"
STORED = "stored by the application"
REFUSED = "approval_not_pending"

ALICE: Call = ("fc_1", "call_1", 1)
BOB: Call = ("fc_2", "call_2", 2)
#: Its own id is the second id of ALICE's call.
BOB_AS_CALL_1: Call = ("call_1", "call_7", 2)
CAROL: Call = ("fc_3", "call_3", 3)
USER: Row = {"type": "user", "content": "go"}


class _Tool:
    def __init__(self, name: str, chat: _Chat) -> None:
        self.name = name
        self._chat = chat

    def handle(self, args: dict[str, Any]) -> str:
        self._chat.ran.append(args.get("value", -1))
        self._chat.record_meanwhile()
        return f"ran {args['value']}"


class _Chat:
    def __init__(self) -> None:
        self.ran: list[int] = []
        self.meanwhile: list[Row] = []
        self.fails = False
        self.session = a_session("guarded")
        self._requests: list[list[Row]] = []
        self._next: list[LlmToolCall] = []
        tools = ToolRegistry()
        for name in ("echo", "shout"):
            tools.register(_Tool(name, self))
        self._runtime = AgentRuntime(client=self._client, modes=GUARDED, tools=tools)

    def _client(self, request: LlmRequest) -> LlmResponse:
        self._requests.append(deepcopy(request.messages))
        if self.fails:
            self.fails = False
            raise ConnectionError("no answer")
        calls, self._next = self._next, []
        if calls:
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)
        return LlmResponse(text="Done.", finish_reason="stop")

    def send(self, prompt: str = "") -> list[str]:
        """One turn, and the ids of the questions it ends with."""
        return [each.id for each in self._runtime.send(self.session, prompt).pending_approvals]

    def asked(self, *calls: Call) -> list[str]:
        """The model makes these calls in one reply. The ids of the questions."""
        self._next = [
            LlmToolCall(own, "echo", {"value": value}, result_id=second)
            for own, second, value in calls
        ]
        questions = self.send("go")
        assert len(questions) == len(calls)
        return questions

    def free(self, call: Call, *asked: Call) -> list[str]:
        """The same, with one call before them of the tool that runs without a question."""
        own, second, value = call
        self._next = [LlmToolCall(own, "shout", {"value": value}, result_id=second)]
        self._next += [
            LlmToolCall(each, "echo", {"value": given}, result_id=other)
            for each, other, given in asked
        ]
        return self.send("go")

    def approved(self, *calls: Call) -> None:
        """The same, and a person says yes to each."""
        assert [self.decide(question, True) for question in self.asked(*calls)] == [None] * len(
            calls
        )

    def decide(self, question: str, approved: bool, reason: str | None = None) -> str | None:
        """The code when the answer is refused."""
        try:
            record_approval(self.session, question, approved, reason)
        except HarnessError as error:
            return str(error.code)
        return None

    def record(self, *rows: Row) -> None:
        self.session.thread().record(list(rows))

    def of_0_5_5(self, *rows: Row) -> None:
        """The application's rows as version 0.5.5 stored them, an id also as a number."""
        write(self.session, *rows, by=APPLICATION, run_id=None)

    def record_meanwhile(self) -> None:
        """What the application stores while a tool runs."""
        rows, self.meanwhile = self.meanwhile, []
        self.record(*rows)

    def harness(self, *rows: Row) -> None:
        """The rows as the harness stores them, each step with the tools it offered."""
        offered = {"harness_tool_names": ["echo", "shout"]}
        made = [{**row, **offered} if "tool_calls" in row else row for row in rows]
        self.session.thread().record(made, "run-1", _HARNESS_RECORDING)

    def goes_on(self, ran: list[int], read: list[str]) -> None:
        """Three more turns go out. After each, these calls have run and the model reads this."""
        for prompt in ("", "next", "more"):
            before = len(self._requests)
            self.send(prompt)
            assert len(self._requests) == before + 1
            assert (self.ran, self._read()) == (ran, read)

    def _read(self) -> list[str]:
        """The one result of each call in the last request, in the row right behind its step."""
        rows = self._requests[-1]
        texts: list[str] = []
        for row, behind in zip(rows, [*rows[1:], {}], strict=True):
            for call in row.get("tool_calls") or []:
                results = behind.get("tool_results") or []
                [text] = [one["result"] for one in results if one["tool_call_id"] == call["id"]]
                texts.append(text)
        assert sum(len(row.get("tool_results") or []) for row in rows) == len(texts)
        return texts


def _asks(names: str) -> Row:
    """One more question, in a row of its own. Its approval id is the id it names."""
    return {"type": "tool_approval_request", "approvals": [{"id": names}]}


def _answer(question: Any, approved: bool, reason: str | None = None) -> Row:
    said = {"approval_id": question, "approved": approved, "reason": reason}
    return {"type": "tool_result", "tool_results": [], "tool_approval_responses": [said]}


def _result(own: str, second: str | None = None, value: int = 1, tool: str = "echo") -> Row:
    entry = {
        "tool_call_id": own,
        "tool_name": tool,
        "args": {"value": value},
        "result": STORED,
        "tool_call_result_id": second,
    }
    return {"type": "tool_result", "tool_results": [entry]}


def _step(*calls: Call, asks: tuple[tuple[Any, str], ...] = (), tool: str = "echo") -> Row:
    """A step the application records, with a question for each approval id and call id."""
    row: Row = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": own, "name": tool, "arguments": {"value": value}, "result_id": second}
            for own, second, value in calls
        ],
    }
    if asks:
        row["tool_approval_requests"] = [
            {"approval_id": question, "tool_call_id": names, "arguments_format": 1}
            for question, names in asks
        ]
    return row


@pytest.mark.parametrize(
    ("rows", "read"),
    [
        ([_asks("call_1")], UNCLEAR),
        ([_asks("call_1"), _answer("call_1", True)], UNCLEAR),
        ([_asks("call_1"), _answer("call_1", False)], UNCLEAR),
        ([_asks("call_1"), _answer("call_1", False, REASON)], REASON),
    ],
    ids=["open", "a-yes", "a-no", "a-no-with-a-reason"],
)
def test_a_second_question_under_the_second_id_stops_that_call_alone(
    rows: list[Row], read: str
) -> None:
    chat = _Chat()
    chat.approved(ALICE, BOB)
    chat.record(*rows)
    chat.goes_on([2], [read, "ran 2"])


@pytest.mark.parametrize("reason", [None, REASON], ids=["no-reason", "a-reason"])
@pytest.mark.parametrize("named", ["fc_1", "call_1"], ids=["own-id", "second-id"])
def test_a_no_under_either_id_of_a_call_is_read_and_leaves_the_call_beside_it_alone(
    named: str, reason: str | None
) -> None:
    chat = _Chat()
    chat.approved(ALICE, BOB)
    chat.record(_answer(named, False, reason))
    chat.goes_on([2], [reason or DENIED, "ran 2"])


@pytest.mark.parametrize(
    ("calls", "ran", "read"),
    [
        ([ALICE, BOB_AS_CALL_1], [], [DENIED, DENIED]),
        ([BOB_AS_CALL_1, ALICE], [], [DENIED, DENIED]),
        ([ALICE, BOB_AS_CALL_1, CAROL], [3], [DENIED, DENIED, "ran 3"]),
    ],
    ids=["second-id-first", "own-id-first", "beside-a-third-call"],
)
def test_a_no_under_an_id_of_two_calls_stops_both(
    calls: list[Call], ran: list[int], read: list[str]
) -> None:
    chat = _Chat()
    chat.approved(*calls)
    chat.record(_answer("call_1", False))
    chat.goes_on(ran, read)


def test_such_a_no_still_stops_both_when_a_question_under_its_id_is_stored_later() -> None:
    chat = _Chat()
    chat.approved(ALICE, BOB_AS_CALL_1)
    chat.record(_answer("call_1", False), _asks("call_1"))
    chat.goes_on([], [DENIED, UNCLEAR])


@pytest.mark.parametrize(
    ("named", "read"), [("fc_1", REASON), ("call_1", UNREADABLE)], ids=["own-id", "second-id"]
)
def test_a_no_in_a_row_where_no_answer_belongs_stops_each_waiting_call(
    named: str, read: str
) -> None:
    chat = _Chat()
    chat.approved(ALICE, BOB)
    said = {"approval_id": named, "approved": False, "reason": REASON}
    chat.record({"type": "system", "content": "Noted.", "tool_approval_responses": [said]})
    chat.goes_on([], [read, UNREADABLE])


@pytest.mark.parametrize(
    "rows",
    [
        [_asks("zz")],
        [_asks("zz"), _answer("zz", True)],
        [_asks("zz"), _answer("zz", False)],
        [_asks("zz"), _answer("zz", False, REASON)],
    ],
    ids=["open", "a-yes", "a-no", "a-no-with-a-reason"],
)
def test_a_question_that_names_no_call_stops_the_step_and_a_new_call_is_free(
    rows: list[Row],
) -> None:
    chat = _Chat()
    chat.approved(("c1", None, 1), ("c2", None, 2))
    chat.record(*rows)
    chat.goes_on([], [UNREADABLE, UNREADABLE])

    chat.approved(("c9", None, 9))
    chat.goes_on([9], [UNREADABLE, UNREADABLE, "ran 9"])


def test_in_a_step_of_the_application_the_call_then_may_have_run() -> None:
    chat = _Chat()
    chat.record(USER, _step(("c1", None, 1), asks=(("q1", "c1"), ("q2", "zz"))))
    assert chat.decide("q1", True) is None
    assert chat.decide("q2", False, REASON) is None
    chat.goes_on([], [NO_RESULT])


@pytest.mark.parametrize("stored", [False, True], ids=["a-person", "the-application"])
def test_a_yes_to_a_question_asked_first_after_a_text_reply_starts_no_later_call(
    stored: bool,
) -> None:
    # The question is about no call of the reply it stands behind. Asked again behind a step
    # with a call under its id, it is still that first question.
    chat = _Chat()
    reply = {"type": "assistant", "content": "Shall I?"}
    chat.record(USER, reply, _asks("c1"), _step(("c1", None, 1)), _asks("c1"))
    assert chat.decide("c1", True) == REFUSED
    if stored:
        chat.record(_answer("c1", True))
    chat.goes_on([], [NO_RESULT])
    outcomes = [
        entry["result"]
        for row in chat.session.thread().rows()
        for entry in row.get("tool_results") or []
    ]
    assert outcomes == [NO_RESULT]

    chat.approved(("c9", None, 9))
    chat.goes_on([9], [NO_RESULT, "ran 9"])


def test_a_question_under_an_approval_id_of_an_earlier_step_stops_nothing() -> None:
    chat = _Chat()
    chat.record(USER, _step(("c0", None, 5), asks=(("q0", "c0"),)), _result("c0", value=5))
    chat.record(_step(("c1", None, 1), asks=(("q1", "c1"), ("q0", "zz"))))
    assert chat.decide("q1", True) is None
    chat.goes_on([1], [STORED, "ran 1"])


def test_a_call_asked_about_under_an_id_refused_in_an_earlier_step_reads_no_old_no() -> None:
    # An approval id belongs to the step that asked it first, also with its answer.
    chat = _Chat()
    chat.record(USER, _step(("c0", None, 5), asks=(("q0", "c0"),)))
    assert chat.decide("q0", False, REASON) is None
    chat.record(_step(("c1", None, 1), ("c2", None, 2), asks=(("q1", "c1"), ("q0", "c2"))))
    assert chat.decide("q1", True) is None
    assert chat.decide("q0", True) == REFUSED
    chat.meanwhile = [_step(("c9", None, 9), tool="shout")]
    chat.goes_on([1], [REASON, "ran 1", NO_RESULT, NO_RESULT])


def _with_an_older_question(*beside: Call) -> _Chat:
    """A step of the application that asks about its own call and about one that is done.
    A person refuses the calls beside its own."""
    asks = (("q1", "c1"), ("q0", "c0"), *((f"q{value}", own) for own, _, value in beside))
    chat = _Chat()
    chat.record(USER, _step(("c0", None, 5)), _result("c0", value=5))
    chat.record(_step(("c1", None, 1), *beside, asks=asks))
    assert chat.decide("q1", True) is None
    assert all(chat.decide(f"q{value}", False) is None for _, _, value in beside)
    return chat


@pytest.mark.parametrize("answer", [True, False], ids=["a-yes", "a-no"])
def test_a_question_about_a_call_of_an_earlier_step_stops_nothing_once_answered(
    answer: bool,
) -> None:
    chat = _with_an_older_question()
    chat.record(_answer("q0", answer))
    chat.goes_on([1], [STORED, "ran 1"])


@pytest.mark.parametrize("prompt", ["go on", ""], ids=["a-message", "an-answer-of-the-model"])
def test_an_answer_to_it_after_the_conversation_went_on_starts_nothing(prompt: str) -> None:
    chat = _with_an_older_question(("c2", None, 2))
    chat.send(prompt)
    chat.record(_answer("q0", True))
    chat.goes_on([], [STORED, NO_RESULT, DENIED])


@pytest.mark.parametrize(
    ("calls", "rows", "read"),
    [
        ([ALICE], [_result("call_1")], [STORED]),
        ([ALICE], [_result("other", "call_1")], [STORED]),
        ([ALICE, BOB], [_result("fc_1", "call_2")], [OF_ANOTHER, OF_ANOTHER]),
        (
            [ALICE, BOB],
            [_result("fc_1", "call_2"), _result("fc_1", "call_1")],
            [STORED, OF_ANOTHER],
        ),
        (
            [ALICE, BOB],
            [_result("fc_1", "call_1"), _result("fc_1", "call_2")],
            [STORED, OF_ANOTHER],
        ),
        ([ALICE, ("fc_2", "call_1", 2)], [_result("call_1")], [OF_ANOTHER, OF_ANOTHER]),
        ([ALICE, ("call_1", None, 2)], [_result("call_1", value=2)], [OF_ANOTHER, STORED]),
    ],
    ids=[
        "the-second-id",
        "the-second-id-beside-an-unknown-one",
        "an-id-of-each-call",
        "an-id-of-each-call-then-the-right-one",
        "the-right-one-then-an-id-of-each-call",
        "a-second-id-of-both-calls",
        "own-id-of-one-and-second-id-of-the-other",
    ],
)
def test_no_call_that_a_result_could_be_for_runs(
    calls: list[Call], rows: list[Row], read: list[str]
) -> None:
    chat = _Chat()
    chat.approved(*calls)
    chat.record(*rows)
    chat.goes_on([], read)


def test_a_result_under_the_second_id_leaves_the_call_beside_it_alone() -> None:
    chat = _Chat()
    chat.approved(ALICE, BOB)
    chat.record(_result("call_1"))
    chat.goes_on([2], [STORED, "ran 2"])


#: Its own id is the second id of the call of the later step.
EARLIER: Call = ("call_1", "r_a", 1)
LATER: Call = ("fc_2", "call_1", 2)


@pytest.mark.parametrize(
    ("result", "ran", "read"),
    [
        (_result("call_1"), [], [OF_ANOTHER, OF_ANOTHER]),
        (_result("call_1", value=2), [], [OF_ANOTHER, OF_ANOTHER]),
        (_result("call_1", "call_1"), [], [OF_ANOTHER, OF_ANOTHER]),
        (_result("other", "call_1"), [], [OF_ANOTHER, OF_ANOTHER]),
        (_result("call_1", "r_a"), [2], [STORED, "ran 2"]),
        (_result("fc_2", "call_1", 2), [], [NO_RESULT, STORED]),
    ],
    ids=[
        "the-shared-id-and-the-earlier-arguments",
        "the-shared-id-and-the-later-arguments",
        "the-shared-id-in-both-places",
        "the-shared-id-beside-an-unknown-one",
        "both-ids-of-the-earlier-call",
        "both-ids-of-the-later-call",
    ],
)
def test_a_result_under_an_id_that_calls_of_two_steps_have(
    result: Row, ran: list[int], read: list[str]
) -> None:
    chat = _Chat()
    chat.record(USER, _step(EARLIER), _step(LATER, asks=(("q1", "fc_2"),)))
    assert chat.decide("q1", True) is None
    chat.record(result)
    chat.goes_on(ran, read)


@pytest.mark.parametrize(
    ("earlier", "later", "result"),
    [
        (("call_1", "call_1", 1), LATER, _result("call_1", "call_1", 2)),
        (ALICE, BOB, _result("call_1", "call_2")),
        (ALICE, BOB, _result("fc_2", "call_1", 2)),
        (ALICE, BOB, _result("fc_1", "call_2")),
        (EARLIER, LATER, _result("", "call_1", 2)),
        (("1", "r1", 1), ("1", "r2", 2), _result("r1", "1")),
    ],
    ids=[
        "one-id-in-both-places",
        "the-second-id-of-each",
        "the-own-id-of-the-later-call",
        "the-own-id-of-the-earlier-call",
        "an-empty-id",
        "the-own-id-of-both",
    ],
)
def test_a_result_whose_ids_mean_calls_of_two_steps_is_read_by_neither(
    earlier: Call, later: Call, result: Row
) -> None:
    chat = _Chat()
    chat.record(USER, _step(earlier), _step(later, asks=(("q1", later[0]),)))
    assert chat.decide("q1", True) is None
    chat.record(result)
    chat.goes_on([], [OF_ANOTHER, OF_ANOTHER])


def test_a_result_that_means_two_earlier_calls_leaves_the_newest_one_alone() -> None:
    chat = _Chat()
    chat.record(USER, _step(ALICE), _step(BOB), _step(CAROL, asks=(("q3", "fc_3"),)))
    assert chat.decide("q3", True) is None
    chat.record(_result("call_1", "call_2"))
    chat.goes_on([3], [OF_ANOTHER, OF_ANOTHER, "ran 3"])


def test_control_both_ids_of_an_earlier_call_whose_own_id_came_back() -> None:
    chat = _Chat()
    chat.record(USER, _step(("1", "r1", 1)), _step(("1", "r2", 2), asks=(("q1", "1"),)))
    assert chat.decide("q1", True) is None
    chat.record(_result("1", "r1"))
    chat.goes_on([], [STORED, NO_RESULT])


def test_a_result_with_both_ids_of_a_call_says_nothing_of_an_earlier_one() -> None:
    chat = _Chat()
    chat.asked(("fc_e", "call_0", 5))
    chat.send("no more")
    chat.approved(("fc_a", "call_0", 2), ("fc_b", "call_0", 3))
    chat.record(_result("fc_a", "call_0", 2))
    chat.goes_on([], [NOBODY, STORED, OF_ANOTHER])


STORED_WHEN = pytest.mark.parametrize(
    "while_it_runs", [False, True], ids=["behind-its-output", "while-it-runs"]
)


def _once_it_ran(earlier: Call, later: Call, result: Row, while_it_runs: bool) -> _Chat:
    """The later call has run, and the application has stored the result."""
    chat = _Chat()
    chat.record(USER, _step(earlier))
    chat.send("go on")
    chat.approved(later)
    chat.meanwhile = [result] if while_it_runs else []
    chat.send()
    if not while_it_runs:
        chat.record(result)
    return chat


@STORED_WHEN
@pytest.mark.parametrize(
    ("earlier", "later", "result", "read"),
    [
        (EARLIER, LATER, _result("call_1"), OF_ANOTHER),
        (EARLIER, LATER, _result("", "call_1", 2), OF_ANOTHER),
        (ALICE, BOB, _result("call_1", "call_2", 2), OF_ANOTHER),
        (ALICE, BOB, _result("fc_2", "call_1", 2), OF_ANOTHER),
        (ALICE, BOB_AS_CALL_1, _result("other", "call_1", 2), NO_RESULT),
        (ALICE, BOB_AS_CALL_1, _result("", "call_1", 2), STORED),
        (ALICE, LATER, _result("call_1", value=2), NO_RESULT),
        (CAROL, BOB, _result("call_2", value=2), NO_RESULT),
        (CAROL, BOB, _result("", "call_2", 2), NO_RESULT),
    ],
    ids=[
        "own-id-of-the-earlier-call",
        "own-id-of-the-earlier-call-beside-an-empty-one",
        "a-second-id-of-each",
        "own-id-beside-the-second-id-of-the-earlier-call",
        "own-id-in-the-second-place-beside-an-unknown-one",
        "own-id-in-the-second-place-beside-an-empty-one",
        "a-second-id-of-both",
        "a-second-id-of-the-later-call-alone",
        "the-same-beside-an-empty-one",
    ],
)
def test_a_call_that_has_run_keeps_its_own_output_beside_such_a_result(
    earlier: Call, later: Call, result: Row, read: str, while_it_runs: bool
) -> None:
    chat = _once_it_ran(earlier, later, result, while_it_runs)
    chat.goes_on([2], [read, "ran 2"])


@STORED_WHEN
@pytest.mark.parametrize("second", [None, "call_2"], ids=["own-id", "both-ids"])
def test_control_a_result_under_the_own_id_is_read_in_the_place_of_the_output(
    second: str | None, while_it_runs: bool
) -> None:
    chat = _once_it_ran(ALICE, BOB, _result("fc_2", second, 2), while_it_runs)
    chat.goes_on([2], [NO_RESULT, STORED])


def test_control_a_call_without_an_outcome_reads_a_result_under_its_second_id() -> None:
    chat = _Chat()
    chat.record(USER, _step(ALICE))
    chat.send("go on")
    chat.record(_result("call_1"))
    chat.goes_on([], [STORED])


def _says(text: str, own: str, second: str | None, args: Row, tool: str = "echo") -> Row:
    """A result with a text and arguments of its own."""
    [entry] = _result(own, second, tool=tool)["tool_results"]
    return {"type": "tool_result", "tool_results": [{**entry, "args": args, "result": text}]}


#: What the tool gives for BOB's call. The application stores it too, while the tool runs.
AS_THE_TOOL = _says("ran 2", "fc_2", "call_2", {"value": 2})
ARGUMENTS = pytest.mark.parametrize("args", [{"value": 2}, {}], ids=["its-arguments", "none"])


@ARGUMENTS
def test_a_result_under_the_second_id_does_not_replace_the_same_text_under_the_own_id(
    args: Row,
) -> None:
    chat = _once_it_ran(CAROL, BOB, AS_THE_TOOL, while_it_runs=True)
    chat.record(_says(STORED, "call_2", None, args))
    chat.goes_on([2], [NO_RESULT, "ran 2"])


@ARGUMENTS
def test_nor_does_it_for_a_call_that_needs_no_approval(args: Row) -> None:
    chat = _Chat()
    chat.meanwhile = [_says("ran 2", "fc_2", "call_2", {"value": 2}, "shout")]
    chat.free(BOB)
    chat.record(_says(STORED, "call_2", None, args, "shout"))
    chat.goes_on([2], ["ran 2"])


def test_control_a_later_result_under_the_own_id_is_still_read() -> None:
    chat = _once_it_ran(CAROL, BOB, AS_THE_TOOL, while_it_runs=True)
    chat.record(_says(STORED, "call_2", None, {"value": 2}))
    chat.record(_says("corrected", "fc_2", "call_2", {"value": 2}))
    chat.goes_on([2], [NO_RESULT, "corrected"])


def test_control_a_call_without_an_outcome_reads_the_later_of_two_under_its_second_id() -> None:
    chat = _Chat()
    chat.record(USER, _step(ALICE))
    chat.send("go on")
    for text in ("first", "second"):
        chat.record(_says(text, "call_1", None, {"value": 1}))
    chat.goes_on([], ["second"])


#: The text the tool gives for BOB's call, stored under the call's second id.
BY_THE_SECOND_ID = _says("ran 2", "call_2", None, {"value": 2})
SHOUTED = _says("ran 2", "call_2", None, {"value": 2}, "shout")


@ARGUMENTS
def test_the_output_stays_when_its_text_was_stored_under_the_second_id_meanwhile(
    args: Row,
) -> None:
    chat = _once_it_ran(CAROL, BOB, BY_THE_SECOND_ID, while_it_runs=True)
    chat.record(_says(STORED, "call_2", None, args))
    chat.goes_on([2], [NO_RESULT, "ran 2"])


@pytest.mark.parametrize("copied", [False, True], ids=["at-once", "behind-a-copy"])
def test_so_does_that_of_a_call_that_needs_no_approval(copied: bool) -> None:
    chat = _Chat()
    chat.meanwhile = [SHOUTED]
    [question] = chat.free(BOB, CAROL)
    later = _says(STORED, "call_2", None, {"value": 2}, "shout")
    if not copied:
        chat.record(later)
    assert chat.decide(question, True) is None
    if copied:
        # The run that answers the other call repeats the result in its own row.
        chat.send()
        chat.record(later)
    chat.goes_on([2, 3], ["ran 2", "ran 3"])


@pytest.mark.parametrize("text", ["ran 2", STORED], ids=["its-text", "another-text"])
def test_control_a_copy_does_not_take_the_place_of_the_output_before_it(text: str) -> None:
    chat = _Chat()
    [question] = chat.free(BOB, CAROL)
    chat.record(_says(text, "call_2", None, {"value": 2}, "shout"))
    assert chat.decide(question, True) is None
    chat.send()
    chat.record(_says("a third text", "call_2", None, {"value": 2}, "shout"))
    chat.goes_on([2, 3], ["ran 2", "ran 3"])


def test_control_a_later_result_under_the_own_id_is_read_there_too() -> None:
    chat = _once_it_ran(CAROL, BOB, BY_THE_SECOND_ID, while_it_runs=True)
    chat.record(_says(STORED, "call_2", None, {"value": 2}))
    chat.record(_says("corrected", "fc_2", "call_2", {"value": 2}))
    chat.goes_on([2], [NO_RESULT, "corrected"])


def test_control_without_an_outcome_a_copy_is_none_and_the_later_result_is_read() -> None:
    chat = _Chat()
    chat.record(USER, _step(ALICE, CAROL, asks=(("q3", "fc_3"),)))
    chat.record(_says("first", "call_1", None, {"value": 1}))
    assert chat.decide("q3", True) is None
    chat.send()
    chat.record(_says("second", "call_1", None, {"value": 1}))
    chat.goes_on([3], ["second", "ran 3"])


ANSWERED = pytest.mark.parametrize(
    ("answer", "ran", "read"),
    [(True, [1, 2], "ran 2"), (False, [1], DENIED), (None, [1], NOBODY)],
    ids=["a-yes", "a-no", "no-answer"],
)


@STORED_WHEN
@ANSWERED
def test_the_output_stays_when_the_call_beside_it_gets_its_outcome_later(
    answer: bool | None, ran: list[int], read: str, while_it_runs: bool
) -> None:
    chat = _Chat()
    result = _result("call_1", tool="shout")
    chat.meanwhile = [result] if while_it_runs else []
    [question] = chat.free(ALICE, BOB)
    if not while_it_runs:
        chat.record(result)
    if answer is not None:
        assert chat.decide(question, answer) is None
    chat.goes_on(ran, ["ran 1", read])


@ANSWERED
def test_control_nor_does_a_result_for_an_earlier_call_with_its_id_take_its_place(
    answer: bool | None, ran: list[int], read: str
) -> None:
    chat = _Chat()
    chat.record(USER, _step(("1", None, 5), tool="shout"))
    [question] = chat.free(("1", None, 1), ("2", None, 2))
    chat.record(_result("1", value=5, tool="shout"))
    if answer is not None:
        assert chat.decide(question, answer) is None
    chat.goes_on(ran, [STORED, "ran 1", read])


def test_beside_such_a_result_a_refused_call_keeps_the_refusal() -> None:
    chat = _Chat()
    chat.record(USER, _step(EARLIER, asks=(("q0", "call_1"),)))
    chat.record(_step(LATER, asks=(("q1", "fc_2"),)))
    assert [chat.decide("q0", False, REASON), chat.decide("q1", True)] == [None, None]
    chat.record(_result("call_1"))
    chat.goes_on([], [REASON, OF_ANOTHER])


def test_a_no_on_the_row_of_a_result_of_two_calls_still_stops_the_call_it_names() -> None:
    chat = _Chat()
    calls: tuple[Call, ...] = (("c1", "r", 1), ("c2", "r", 2), ("c3", None, 3))
    chat.record(USER, _step(*calls, asks=(("q3", "c3"),)))
    assert chat.decide("q3", True) is None
    row = {"type": "tool_result", "tool_call_id": "r", "name": "echo", "result": STORED}
    chat.record({**row, "approval_id": "q3", "approved": False})
    chat.goes_on([], [OF_ANOTHER, OF_ANOTHER, DENIED])


@pytest.mark.parametrize("yes_first", [True, False], ids=["yes-first", "result-first"])
@pytest.mark.parametrize(
    "result",
    [_result("r1"), _result("r1", value=9), _result("r1", "r1")],
    ids=["its-arguments", "other-arguments", "in-both-places"],
)
def test_a_result_under_the_second_id_of_an_earlier_call_is_not_one_of_a_call_with_its_own_id(
    result: Row, yes_first: bool
) -> None:
    chat = _Chat()
    chat.record(USER, _step(("1", "r1", 1)), _step(("1", "r2", 2), asks=(("q1", "1"),)))
    if not yes_first:
        chat.record(result)
    assert chat.decide("q1", True) is None
    if yes_first:
        chat.record(result)
    chat.goes_on([2], [STORED, "ran 2"])


def test_nor_when_a_third_call_has_that_second_id_too_and_other_arguments() -> None:
    chat = _Chat()
    later = _step(("k", "r1", 2), ("1", "r2", 3), asks=(("q1", "k"), ("q2", "1")))
    chat.record(USER, _step(("1", "r1", 1)), later)
    assert [chat.decide(each, True) for each in ("q1", "q2")] == [None, None]
    chat.record(_result("r1"))
    chat.goes_on([3], [STORED, OF_ANOTHER, "ran 3"])


def test_a_result_for_one_of_two_steps_with_one_second_id_goes_by_its_arguments() -> None:
    chat = _Chat()
    chat.record(USER, _step(ALICE), _step(LATER, asks=(("q1", "fc_2"),)))
    assert chat.decide("q1", True) is None
    chat.record(_result("call_1"))
    chat.goes_on([], [STORED, OF_ANOTHER])


def test_a_late_result_of_another_tool_is_read_by_the_earlier_call_and_stops_the_later() -> None:
    chat = _Chat()
    chat.record(USER, _step(("c1", None, 1), tool="shout"))
    chat.record(_step(("c1", None, 2), asks=(("q1", "c1"),)))
    assert chat.decide("q1", True) is None
    chat.record(_result("c1", tool="shout"))
    chat.goes_on([], [STORED, NO_RESULT])


def test_a_late_result_takes_nothing_from_what_a_later_call_gave() -> None:
    chat = _Chat()
    chat.record(USER, _step(("c1", None, 1)), _step(("c1", None, 1)))
    chat.send("go on")
    chat.approved(("c1", None, 3))
    chat.send()
    chat.record(_result("c1"))
    # The second step is a copy, so the late result is the first call's.
    chat.goes_on([3], [STORED, "ran 3"])


BIG = 9007199254740993


@pytest.mark.parametrize(
    ("first", "second", "answers"),
    [
        ("5", 5.0, ["5", "5.0"]),
        (str(BIG), float(BIG), [str(BIG), str(float(BIG))]),
    ],
    ids=["small", "more-digits-than-a-float-holds"],
)
def test_two_questions_whose_ids_can_be_one_number_start_nothing(
    first: str, second: float, answers: list[str]
) -> None:
    chat = _Chat()
    asks = ((first, "c1"), (second, "c2"))
    chat.of_0_5_5(USER, _step(("c1", None, 1), ("c2", None, 2), asks=asks))
    assert [chat.decide(each, True) for each in answers] == [None, None]
    chat.goes_on([], [NO_RESULT, NO_RESULT])


def test_a_yes_that_comes_back_in_the_form_of_the_other_number_starts_nothing() -> None:
    chat = _Chat()
    asks = (("5", "c1"), (5.0, "c2"))
    offered = {"harness_tool_names": ["echo", "shout"]}
    step = {**_step(("c1", None, 1), ("c2", None, 2), asks=asks), **offered}
    write(chat.session, USER, step, run_id="run-1")
    chat.of_0_5_5(_answer(5, True))
    chat.goes_on([], [UNCLEAR, NOBODY])


def test_nor_does_one_whose_id_can_be_the_number_of_an_earlier_question() -> None:
    chat = _Chat()
    chat.of_0_5_5(USER, _step(("c1", None, 1), asks=((5.0, "c1"),)), _result("c1"))
    chat.record(_step(("c2", None, 2), asks=(("5", "c2"),)))
    assert chat.decide("5", True) is None
    chat.goes_on([], [STORED, NO_RESULT])


def test_control_whole_numbers_and_one_number_alone_run_on_their_own_yes() -> None:
    chat = _Chat()
    asks = ((BIG, "c1"), (BIG - 1, "c2"))
    chat.of_0_5_5(USER, _step(("c1", None, 1), ("c2", None, 2), asks=asks))
    assert [chat.decide(str(each), True) for each in (BIG, BIG - 1)] == [None, None]
    chat.goes_on([1, 2], ["ran 1", "ran 2"])

    alone = _Chat()
    alone.of_0_5_5(USER, _step(("c1", None, 1), asks=((7.0, "c1"),)))
    assert alone.decide("7.0", True) is None
    alone.goes_on([1], ["ran 1"])


@pytest.mark.parametrize(
    ("asked", "denied"),
    [("q1", "q1 "), ("q1", "\u200bq1"), ("5", "5.0"), ("5.0", "5"), ("5", " 5.0")],
    ids=["a-space", "an-invisible-character", "another-form", "the-whole-number", "both"],
)
def test_a_no_under_an_id_that_can_be_the_asked_one_counts_for_it(asked: str, denied: str) -> None:
    chat = _Chat()
    chat.record(USER, _step(("c1", None, 1), asks=((asked, "c1"),)))
    assert chat.decide(denied, False, REASON) is None
    assert chat.decide(asked, True) == REFUSED
    chat.goes_on([], [REASON])


def test_a_no_that_can_mean_two_questions_counts_for_both() -> None:
    chat = _Chat()
    asks = (("q1", "c1"), ("q1 ", "c2"))
    chat.record(USER, _step(("c1", None, 1), ("c2", None, 2), asks=asks))
    assert chat.decide("\u200bq1", False, REASON) is None
    assert [chat.decide(each, True) for each in ("q1", "q1 ")] == [REFUSED, REFUSED]
    chat.goes_on([], [REASON, REASON])


@pytest.mark.parametrize(
    ("asked", "denied"),
    [("1234567890123456788", "1234567890123456789"), ("5", "6"), ("q1", "q2"), ("q 1", "q1")],
    ids=["whole-numbers-of-one-float", "whole-numbers", "texts", "a-space-inside"],
)
def test_a_no_under_another_id_is_refused_and_stops_nothing(asked: str, denied: str) -> None:
    chat = _Chat()
    chat.record(USER, _step(("c1", None, 1), asks=((asked, "c1"),)))
    stored = chat.session.thread().count()
    assert (chat.decide(denied, False, REASON), chat.session.thread().count()) == (REFUSED, stored)
    assert chat.decide(asked, True) is None
    chat.goes_on([1], ["ran 1"])


WHOLE = "1234567890123456788"


@pytest.mark.parametrize("call", [(WHOLE, None, 1), ("c1", WHOLE, 1)], ids=["own-id", "second-id"])
def test_a_no_under_another_whole_number_is_about_nothing_and_stops_the_step(call: Call) -> None:
    chat = _Chat()
    chat.approved(call, ("c2", None, 2))
    chat.record(_answer("1234567890123456789", False, REASON))
    chat.goes_on([], [UNREADABLE, UNREADABLE])


def test_so_does_one_beside_such_an_approval_id_in_a_step_of_the_application() -> None:
    chat = _Chat()
    asks = ((WHOLE, "c1"), ("q2", "c2"))
    chat.record(USER, _step(("c1", None, 1), ("c2", None, 2), asks=asks))
    assert [chat.decide(each, True) for each in (WHOLE, "q2")] == [None, None]
    chat.record(_answer("1234567890123456789", False, REASON))
    chat.goes_on([], [NO_RESULT, NO_RESULT])


def test_control_a_no_under_another_form_of_a_call_id_stops_that_call_alone() -> None:
    chat = _Chat()
    chat.approved(("5", None, 1), ("c2", None, 2))
    chat.record(_answer("5.0", False, REASON))
    chat.goes_on([2], [REASON, "ran 2"])


def test_a_no_stored_before_its_question_is_not_undone_by_a_yes_behind_it() -> None:
    chat = _Chat()
    asked = _step(("c1", None, 1), asks=(("q1", "c1"),))
    chat.record(_answer("q1", False))
    chat.harness(USER, asked)
    chat.record(_answer("q1", True))
    chat.goes_on([], [DENIED])


def test_control_a_yes_stored_before_its_question_leaves_the_question_open() -> None:
    chat = _Chat()
    chat.record(_answer("q1", True), USER, _step(("c1", None, 1), asks=(("q1", "c1"),)))
    assert chat.decide("q1", True) is None
    chat.goes_on([1], ["ran 1"])


def test_a_yes_after_the_conversation_went_on_is_refused_when_the_call_has_an_outcome() -> None:
    chat = _Chat()
    [question] = chat.asked(("c1", None, 1))
    chat.send("no more")
    assert chat.decide(question, True) == REFUSED
    chat.goes_on([], [NOBODY])


def test_and_starts_nothing_when_the_tool_is_free_now() -> None:
    chat = _Chat()
    chat.record(USER, _step(("c1", None, 1), asks=(("q1", "c1"),), tool="shout"))
    chat.fails = True
    with pytest.raises(ConnectionError):
        chat.send()
    assert chat.decide("q1", True) == REFUSED
    chat.goes_on([], [NO_RESULT])
