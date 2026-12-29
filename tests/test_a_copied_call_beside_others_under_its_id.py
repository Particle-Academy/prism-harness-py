"""An application stores a call of an earlier step once more, beside another call that has
the same id. The one with the same arguments is a copy and no call, and the question about
it goes. The others keep their questions and results. The tools count their own runs.
"""

from __future__ import annotations

from typing import Any

from test_a_finished_call_asked_again import _Chat

from prism_harness import record_approval

MAY_HAVE_RUN = "Tool call has no stored result, it may have run"
Told = tuple[str, str, str]


def a_step(calls: list[Told], asked: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": i, "name": n, "arguments": {"token": t}} for i, n, t in calls],
        "tool_approval_requests": [
            {"approval_id": approval, "tool_call_id": i} for approval, i in asked
        ],
    }


def results(*calls: Told, **stored_with: str) -> dict[str, Any]:
    """A result for each call. ``stored_with``: the token it was stored with, if another."""
    return {
        "type": "tool_result",
        "tool_results": [
            {
                "tool_call_id": i,
                "tool_name": n,
                "args": {"token": stored_with.get(t, t)},
                "result": f"prior:{t}",
            }
            for i, n, t in calls
        ],
        "tool_approval_responses": [],
    }


def read(chat: _Chat) -> dict[str, list[list[str]]]:
    """For each call of the last request, by its token, the results under it."""
    messages = chat.requests[-1].messages
    found: dict[str, list[list[str]]] = {}
    for at, message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            texts = [
                entry["result"]
                for entry in messages[at + 1]["tool_results"]
                if entry["tool_call_id"] == call["id"]
            ]
            found.setdefault(call["arguments"]["token"], []).append(texts)
    return found


def test_a_copy_of_a_refused_call_beside_a_finished_one_under_its_id() -> None:
    """The question about the copy has its approval id in common with one about another call."""
    chat = _Chat()
    finished = [("", "echo", "t1"), ("c", "shout", "t2"), ("a", "echo", "t3")]
    chat.record(
        {"type": "user", "content": "go"},
        a_step([("", "echo", "other"), ("a", "echo", "t0")], [("old_1", ""), ("old_2", "a")]),
        a_step(
            [("a", "echo", "t0"), *finished, ("c", "echo", "t4")],
            [("apr_1", "a"), ("apr_1", ""), ("apr_3", "a"), ("apr_4", "c")],
        ),
        results(*finished, t1="other"),
    )
    record_approval(chat.session, "old_1", True)
    record_approval(chat.session, "old_2", False)
    record_approval(chat.session, "apr_1", False, "Not that one.")
    record_approval(chat.session, "apr_3", False)
    chat.refuses("apr_1")
    chat.goes_on()

    assert chat.counts == {}
    assert read(chat)["t0"] == [["User denied tool execution"]]
    assert read(chat)["t3"] == [["prior:t3"]]


def test_a_copy_with_a_result_beside_a_waiting_call_under_its_id() -> None:
    """Both questions of the step have one approval id. The result of the copy is that of
    the earlier call. It leaves the other call without a result of its own, and that one
    does not run: the application may have run it."""
    chat = _Chat()
    done = ("b", "echo", "t1")
    chat.record(
        {"type": "user", "content": "go"},
        a_step(
            [("b", "echo", "e0"), ("c", "echo", "e1"), ("a", "echo", "e2"), done],
            [("old_0", "b"), ("old_1", "c"), ("old_2", "a"), ("old_3", "b")],
        ),
        results(("c", "echo", "e1"), done),
        a_step([("b", "echo", "t0"), done], [("apr_2", "b"), ("apr_2", "b")]),
        results(done),
    )
    record_approval(chat.session, "old_0", True)
    record_approval(chat.session, "old_2", False)
    chat.refuses("apr_2")
    chat.goes_on()
    before = read(chat)
    stray = {"tool_call_id": "b", "tool_name": "echo", "args": {"token": "x"}, "result": "stray"}
    chat.record({"type": "tool_result", "tool_results": [stray]})
    chat.goes_on()

    assert chat.counts == {}
    for texts in (before, read(chat)):
        assert texts["t0"] == [[MAY_HAVE_RUN]]
        assert texts["t1"] == [["prior:t1"]]
