"""A stored call that did not run says so, and one that could have run never does.

Two calls under one invisible id are two calls under one id, as with a visible one:
the model does not read that they have none. A question can name an id no call of its
step has. The harness asks about each call that needs a person and runs the others at
once, so none of these ran only if there is one such question for each call without its own.
"""

from __future__ import annotations

from typing import Any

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
from prism_harness.thread_rows import (
    ToolCallInput,
    started_row,
    tool_result_entry,
    tool_result_row,
)

REPEATED = "Tool call was not run because another call in this step has the same id"
MAY_HAVE_RUN = "Tool call has no stored result, it may have run"
NOBODY = "No approval response provided"
UNREADABLE = (
    "Not run: a question or an answer stored for this step cannot be read, "
    "so it is not clear whether this call may run."
)


def outcome(
    calls: list[tuple[str, str]],
    questions: list[str],
    answers: list[bool | None],
    started: tuple[str, str] | None = None,
    done: tuple[str, str] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Which tools ran, and what the model read for each call of a step the harness recorded.

    ``calls`` are ids and tools, ``started`` the one with a recorded start and
    ``done`` the first of them, with a stored result.
    """
    session = a_session("guarded")
    ran: dict[str, int] = {}
    requests: list[LlmRequest] = []
    step: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "name": tool, "arguments": {"value": at}}
            for at, (call_id, tool) in enumerate(calls)
        ],
        "tool_approval_requests": [
            {"approval_id": f"apr_{at}", "tool_call_id": named, "arguments_format": 1}
            for at, named in enumerate(questions)
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    rows = [{"type": "user", "content": "go"}, step]
    position = session.thread().record(rows, "run-1", _HARNESS_RECORDING)[-1].position
    if started is not None:
        row = started_row(*started, "apr_0", position)
        assert session.thread()._record_start(lambda _: row, "run-1")
    if done is not None:
        entry = tool_result_entry(ToolCallInput(*done, {"value": 0}), "stored")
        session.thread().record([tool_result_row([entry])], "run-1", _HARNESS_RECORDING)
    for at, answer in enumerate(answers):
        if answer and questions[at] not in dict(calls):
            with pytest.raises(HarnessError, match="names no call of its step"):
                record_approval(session, f"apr_{at}", True)
        elif answer is not None:
            record_approval(session, f"apr_{at}", answer)

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    runtime.send(session, "")
    runtime.send(session, "next")
    read = {
        entry["args"]["value"]: str(entry["result"])
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
    }
    return ran, [read[at] for at in range(len(calls))]


@pytest.mark.parametrize("answers", [(True, True), (True, False), (False, True), (None, None)])
@pytest.mark.parametrize("call_id", [" ", "\u200b", "call_1"], ids=["space", "hidden", "visible"])
def test_two_calls_under_one_id_read_that_the_id_is_the_same(
    call_id: str, answers: tuple[bool | None, bool | None]
) -> None:
    ran, read = outcome([(call_id, "echo")] * 2, [call_id] * 2, list(answers))
    assert (ran, read) == ({}, [REPEATED, REPEATED])


@pytest.mark.parametrize("answer", [True, False, None], ids=["yes", "no", "no-answer"])
def test_a_call_whose_question_names_another_id_did_not_run(answer: bool | None) -> None:
    ran, read = outcome([("call_1", "echo")], ["call_other"], [answer])
    assert (ran, read) == ({}, [UNREADABLE if answer is False else NOBODY])


def test_a_call_beside_it_does_not_run_on_its_own_yes() -> None:
    calls = [("call_1", "echo"), ("call_2", "echo")]
    ran, read = outcome(calls, ["call_other", "call_2"], [False, True])
    assert (ran, read) == ({}, [UNREADABLE, UNREADABLE])


@pytest.mark.parametrize("answer", [True, False, None], ids=["yes", "no", "no-answer"])
def test_a_call_with_a_recorded_start_may_have_run(answer: bool | None) -> None:
    calls = [("call_1", "echo")]
    ran, read = outcome(calls, ["call_other"], [answer], started=calls[0])
    assert (ran, read) == ({}, [MAY_HAVE_RUN])


def test_a_call_of_a_tool_that_needs_no_approval_may_have_run() -> None:
    assert outcome([("call_1", "shout")], ["call_other"], [True]) == ({}, [MAY_HAVE_RUN])


def test_with_more_calls_than_such_questions_each_may_have_run() -> None:
    """One of them could have run at once, and nothing stored tells which."""
    calls = [("call_1", "echo"), ("call_2", "shout")]
    assert outcome(calls, ["call_other"], [True]) == ({}, [MAY_HAVE_RUN, MAY_HAVE_RUN])
    calls = [("call_1", "echo"), ("call_2", "echo")]
    assert outcome(calls, ["call_other"], [True]) == ({}, [MAY_HAVE_RUN, MAY_HAVE_RUN])


@pytest.mark.parametrize("answer", [True, False, None], ids=["yes", "no", "no-answer"])
def test_the_question_can_be_about_a_call_that_is_done(answer: bool | None) -> None:
    """The other call could have run at once under a mode that did not ask about its tool."""
    calls = [("call_1", "echo"), ("call_2", "echo")]
    ran, read = outcome(calls, ["call_other"], [answer], done=calls[0])
    assert (ran, read) == ({}, ["stored", MAY_HAVE_RUN])


def test_or_about_one_with_a_recorded_start() -> None:
    calls = [("call_1", "echo"), ("call_2", "echo")]
    ran, read = outcome(calls, ["call_other"], [True], started=calls[0])
    assert (ran, read) == ({}, [MAY_HAVE_RUN, MAY_HAVE_RUN])
