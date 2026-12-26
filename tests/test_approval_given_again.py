"""An approval with no record of a start beside it may already have run its
call. Such a call is not run, and the model reads that it may have run. Approving
it again is refused and stores nothing; an approval given later for another call
is taken and runs nothing. The tools count their own runs; the rest is read from
the stored rows and the requests.

The rows in fixtures/open-approvals-0.5.3.json were written by the released
prism-ai-harness 0.5.3: a step asking for pay and report, both approved.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

_MAY_HAVE_RUN = "Tool call has no stored result, it may have run"
_UNANSWERED = "No approval response provided"
_REPLACED = "Tool call was not run because a later step replaced it"
_EARLIER: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "open-approvals-0.5.3.json").read_text(encoding="utf-8")
)


class _Tool:
    def __init__(self, name: str, app: _App) -> None:
        self.name = name
        self._app = app

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._app.ran.append(self.name)
        self._app.while_running.get(self.name, lambda: None)()
        return f"{self.name} done"


class _App:
    def __init__(self, folder: Path) -> None:
        self.ran: list[str] = []
        self.while_running: dict[str, Callable[[], object]] = {}
        self.requests: list[dict[str, str]] = []
        #: The tools the next reply calls.
        self.calls: list[str] = []
        self.down = False
        self.while_answering: Callable[[], object] = lambda: None
        store = H.FileSessionStore(str(folder))
        self.store = store
        self._harness = H.PrismHarness(
            drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
        )
        modes = {
            name: {"system_prompt": "x", "max_steps": 9, "tools": tools, "requires_approval": asks}
            for name, tools, asks in (
                ("wide", ["pay", "report", "look"], ["pay", "report"]),
                ("narrow", ["pay", "report"], ["pay", "report"]),
                ("bare", ["look"], []),
                ("strict", ["pay", "report", "look"], ["pay", "report", "look"]),
            )
        }
        self._modes = H.ModeRegistry({"default": "wide", "modes": modes})

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def send(self, prompt: str) -> H.AgentResponse:
        tools = H.ToolRegistry()
        for name in ("pay", "report", "look"):
            tools.register(_Tool(name, self))
        return H.AgentRuntime(client=self._client, modes=self._modes, tools=tools).send(
            self.session(), prompt
        )

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.offered = [tool.name for tool in request.tools]
        if self.down:
            raise OSError("the provider is down")
        self.requests.append(
            {
                entry["tool_call_id"]: entry["result"]
                for row in request.messages
                if row["type"] == "tool_result"
                for entry in row["tool_results"]
            }
        )
        calls, self.calls = self.calls, []
        self.while_answering()
        return H.LlmResponse(
            text="" if calls else "done",
            finish_reason="tool_calls" if calls else "stop",
            tool_calls=[
                H.LlmToolCall(f"n{len(self.requests)}_{index}", name, {})
                for index, name in enumerate(calls)
            ],
        )

    def entries(self) -> list[dict[str, Any]]:
        thread = self.session().thread()
        stored = self.store.get(thread._key) or {"messages": []}
        return json.loads(json.dumps(stored["messages"]))  # type: ignore[no-any-return]

    def put(self, *entries: dict[str, Any]) -> None:
        """Rows as another version, or another worker, stored them."""
        key = self.session().thread()._key
        kept = self.entries()
        added = [{**entry, "position": len(kept) + i + 1} for i, entry in enumerate(entries)]
        self.store.put(key, {"messages": [*kept, *added]})

    def results(self) -> dict[str, str]:
        return {
            entry["tool_name"]: entry["result"]
            for row in self.entries()
            for entry in row["message"].get("tool_results", [])
        }

    def approve(self, approval: str) -> str | None:
        return self.decide(approval, True)

    def decide(self, approval: str, approved: bool, reason: str | None = None) -> str | None:
        """The code the decision is refused with, or None when it is taken."""
        try:
            H.record_approval(self.session(), approval, approved, reason)
        except H.HarnessError as refused:
            return refused.code
        return None


@pytest.fixture
def app(tmp_path: Path) -> _App:
    return _App(tmp_path)


def _earlier(app: _App) -> list[str]:
    app.put(*_EARLIER)
    return [r["approval_id"] for r in _EARLIER[1]["message"]["tool_approval_requests"]]


@pytest.mark.parametrize("prompt", ["", "next"], ids=["no-message", "a-message"])
def test_does_not_run_a_call_whose_approval_has_no_record_of_a_start(
    app: _App, prompt: str
) -> None:
    _earlier(app)
    app.send(prompt)
    app.send("last")

    assert app.ran == []
    assert app.requests == [{"c1": _MAY_HAVE_RUN, "c2": _MAY_HAVE_RUN}] * 2
    assert app.results() == {"pay": _MAY_HAVE_RUN, "report": _MAY_HAVE_RUN}


@pytest.mark.parametrize("fails_first", [False, True], ids=["at-once", "after-a-failed-send"])
def test_refuses_an_approval_given_again_and_never_runs_its_call(
    app: _App, fails_first: bool
) -> None:
    approvals = _earlier(app)
    if fails_first:
        app.down = True
        with pytest.raises(OSError):
            app.send("")
        app.down = False
    stored = app.entries()
    assert [app.approve(approval) for approval in approvals] == ["approval_not_pending"] * 2
    assert app.entries() == stored
    app.send("")
    app.send("next")

    assert app.ran == []
    assert app.requests[-1] == {"c1": _MAY_HAVE_RUN, "c2": _MAY_HAVE_RUN}


@pytest.mark.parametrize("again_first", [True, False], ids=["again-first", "again-last"])
def test_runs_the_waiting_call_on_its_first_approval_and_never_the_one_approved_before(
    app: _App, again_first: bool
) -> None:
    app.put(*_EARLIER[:3])
    pay, report = [r["approval_id"] for r in _EARLIER[1]["message"]["tool_approval_requests"]]
    stored = app.entries()
    if again_first:
        assert app.approve(pay) == "approval_not_pending"
        assert app.entries() == stored
    assert app.approve(report) is None
    if not again_first:
        stored = app.entries()
        assert app.approve(pay) == "approval_not_pending"
        assert app.entries() == stored
    app.send("")
    app.send("next")

    assert app.ran == ["report"]
    assert app.requests[-1] == {"c1": _MAY_HAVE_RUN, "c2": "report done"}


@pytest.mark.parametrize("by_harness", [True, False], ids=["harness-step", "recorded-step"])
def test_runs_an_approval_without_a_start_only_for_a_step_the_harness_recorded(
    app: _App, by_harness: bool
) -> None:
    """0.5.4 marked the steps it recorded itself, and recorded each start."""
    question, step, *decisions = _EARLIER
    app.put(question, {**step, "harness": True} if by_harness else step, *decisions)
    app.send("")
    app.send("next")

    assert app.ran == (["pay", "report"] if by_harness else [])
    assert app.requests[-1] == (
        {"c1": "pay done", "c2": "report done"}
        if by_harness
        else {"c1": _MAY_HAVE_RUN, "c2": _MAY_HAVE_RUN}
    )


@pytest.mark.parametrize("way_out", ["a-result", "a-denial"])
@pytest.mark.parametrize("by", ["0.5.4", "this-version"])
def test_a_result_or_a_denial_stops_an_approval_without_a_start_in_a_marked_step(
    app: _App, by: str, way_out: str
) -> None:
    """0.5.3 approved a call of a step 0.5.4 recorded, and may have started it."""
    question, step, *decisions = _EARLIER
    app.put(question, {**step, "harness": True}, *decisions)
    [pay] = decisions[0]["message"]["tool_approval_responses"]
    call = {"tool_call_id": "c1", "tool_name": "pay", "args": {"to": "ALICE"}}
    row: dict[str, Any] = {"type": "tool_result", "tool_results": []}
    if way_out == "a-result":
        row["tool_results"] = [{**call, "result": "by hand"}]
    else:
        row["tool_approval_responses"] = [{**pay, "approved": False, "reason": "by hand"}]
    if by == "0.5.4":
        app.put({**decisions[0], "message": row})
    elif way_out == "a-result":
        app.session().thread().record([row])
    else:
        assert app.decide(pay["approval_id"], False, "by hand") is None
    app.send("")
    app.send("next")

    assert app.ran == ["report"]
    assert app.requests[-1] == {"c1": "by hand", "c2": "report done"}


@pytest.mark.parametrize(
    ("renamed", "fresh"),
    [(False, False), (True, False), (True, True)],
    ids=["its-own-ids", "changed-ids", "changed-ids-approved-afresh"],
)
def test_a_copied_approval_runs_nothing_and_a_fresh_one_runs_its_call_once(
    app: _App, renamed: bool, fresh: bool
) -> None:
    rows = json.dumps([entry["message"] for entry in _EARLIER])
    if renamed:
        rows = rows.replace('"apr_', '"apr_copy_').replace('"c1"', '"d1"').replace('"c2"', '"d2"')
    messages = json.loads(rows)
    app.session().thread().record(messages)
    pay = messages[1]["tool_approval_requests"][0]["approval_id"]
    if fresh:
        assert app.approve(pay) is None
    app.send("")
    app.send("next")

    assert app.ran == (["pay"] if fresh else [])


def test_an_approval_the_application_recorded_itself_runs_a_harness_call_once(app: _App) -> None:
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    decision = {"approval_id": approval, "approved": True, "reason": None}
    app.session().thread().record(
        [{"type": "tool_result", "tool_results": [], "tool_approval_responses": [decision]}]
    )
    app.send("")
    app.send("next")

    assert app.ran == ["pay"]
    assert app.requests[-1] == {"n1_0": "pay done"}


@pytest.mark.parametrize("step_by", ["0.5.4-or-later", "0.5.3", "the-application"])
def test_an_approval_the_application_recorded_itself_runs_no_call_of_a_step_without_the_mark(
    app: _App, step_by: str
) -> None:
    question, step, *decisions = _EARLIER
    marked = step_by == "0.5.4-or-later"
    if step_by == "the-application":
        app.session().thread().record([question["message"], step["message"]])
    else:
        app.put(question, {**step, "harness": True} if marked else step)
    app.session().thread().record([decision["message"] for decision in decisions])
    app.send("")
    app.send("next")

    assert app.ran == (["pay", "report"] if marked else [])
    assert app.requests[-1] == (
        {"c1": "pay done", "c2": "report done"}
        if marked
        else {"c1": _MAY_HAVE_RUN, "c2": _MAY_HAVE_RUN}
    )


@pytest.mark.parametrize("after", ["a message", "no message", "a recorded message"])
def test_records_and_runs_nothing_for_an_approval_given_again_once_the_conversation_went_on(
    app: _App, after: str
) -> None:
    approvals = _earlier(app)
    if after == "a recorded message":
        app.session().thread().record([{"type": "user", "content": "never mind"}])
    else:
        app.send("next" if after == "a message" else "")
    stored = app.entries()

    assert [app.approve(a) for a in approvals] == ["approval_not_pending"] * 2
    taken = app.entries()
    app.send("last")

    assert app.ran == []
    assert app.requests[-1] == {"c1": _MAY_HAVE_RUN, "c2": _MAY_HAVE_RUN}
    # The step is over, so its calls have their outcome.
    assert app.results() == {"pay": _MAY_HAVE_RUN, "report": _MAY_HAVE_RUN}
    assert taken == stored


@pytest.mark.parametrize(
    "sends", [0, 1, 2], ids=["at-once", "after-one-message", "after-two-messages"]
)
@pytest.mark.parametrize("reason", ["Stopped. It may have run already.", None])
def test_takes_a_denial_of_such_an_approval_and_never_says_the_call_was_not_run(
    app: _App, sends: int, reason: str | None
) -> None:
    pay, _ = _earlier(app)
    for _ in range(sends):
        app.send("next")
    assert app.decide(pay, False, reason) is None
    app.approve(pay)
    app.send("last")

    assert app.ran == []
    # The reason follows the text, also when the text was stored as the outcome before.
    first = f"{_MAY_HAVE_RUN}. {reason}" if reason else _MAY_HAVE_RUN
    assert app.requests[-1] == {"c1": first, "c2": _MAY_HAVE_RUN}


@pytest.mark.parametrize("ends", ["a recorded message", "a recorded step"])
def test_never_says_such_a_call_was_not_run_whatever_ends_its_step(app: _App, ends: str) -> None:
    _earlier(app)
    row: dict[str, Any] = {"type": "user", "content": "never mind"}
    if ends == "a recorded step":
        call = {"id": "h1", "name": "other", "arguments": {}}
        row = {"type": "assistant", "content": "", "tool_calls": [call]}
    app.session().thread().record([row])
    app.send("next")

    assert app.ran == []
    assert app.requests[-1]["c1"] == app.requests[-1]["c2"] == _MAY_HAVE_RUN
    assert "was not run" not in json.dumps([app.entries(), app.requests])
    stored = [
        (entry["tool_call_id"], entry["result"])
        for row in app.entries()
        for entry in row["message"].get("tool_results", [])
        if entry["tool_call_id"] != "h1"
    ]
    assert stored == [("c1", _MAY_HAVE_RUN), ("c2", _MAY_HAVE_RUN)]


def test_never_says_such_a_call_was_not_run_when_its_tool_is_gone(app: _App) -> None:
    pay, _ = _earlier(app)
    app.approve(pay)
    app.session().using_mode("bare")
    app.send("next")

    assert app.ran == []
    assert app.requests[-1] == {"c1": _MAY_HAVE_RUN, "c2": _MAY_HAVE_RUN}
    assert app.results() == {}


@pytest.mark.parametrize("prompt", ["", "next"], ids=["no-message", "a-message"])
def test_records_an_approval_nobody_gave_before_the_conversation_went_on_and_runs_nothing(
    app: _App, prompt: str
) -> None:
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    app.session().thread().record([{"type": "user", "content": "never mind"}])
    stored = app.entries()

    assert app.approve(approval) is None
    added = app.entries()[len(stored) :]
    assert app.entries()[: len(stored)] == stored
    assert [row["message"]["tool_approval_responses"] for row in added] == [
        [{"approval_id": approval, "approved": True, "reason": None}]
    ]
    assert added[0]["message"]["tool_results"] == []
    app.send(prompt)
    app.send("last")

    assert app.ran == []
    assert list(app.requests[-1].values()) == [_REPLACED]


_ENDINGS = pytest.mark.parametrize(
    "ended_by",
    ["an-empty-send", "a-message", "a-turn-that-failed", "a-replaced-step", "a-recorded-result"],
)


def _ended_without_an_answer(app: _App, ended_by: str) -> tuple[str, str]:
    """A question nobody answered, whose call then got a result: its approval id
    and that result."""
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    if ended_by == "a-turn-that-failed":
        app.down = True
        with pytest.raises(OSError):
            app.send("next")
        app.down = False
    elif ended_by == "a-replaced-step":
        app.session().thread().record([{"type": "user", "content": "never mind"}])
        app.send("next")
        return approval, _REPLACED
    elif ended_by == "a-recorded-result":
        result = {"tool_call_id": "n1_0", "tool_name": "pay", "args": {}, "result": "by hand"}
        app.session().thread().record([{"type": "tool_result", "tool_results": [result]}])
        return approval, "by hand"
    else:
        app.send("" if ended_by == "an-empty-send" else "next")
    return approval, _UNANSWERED


@_ENDINGS
def test_refuses_a_first_approval_of_a_call_that_has_a_result_and_runs_nothing(
    app: _App, ended_by: str
) -> None:
    approval, text = _ended_without_an_answer(app, ended_by)
    stored = app.entries()
    said = None
    try:
        H.record_approval(app.session(), approval, True)
    except H.HarnessError as refused:
        said = refused.code, str(refused)

    assert (said, app.entries()[len(stored) :]) == (
        (
            "approval_not_pending",
            (
                f"The approval [{approval}] is not pending: its call already has a result, "
                "so approving it is not recorded and runs nothing."
            ),
        ),
        [],
    )
    app.send("")
    app.send("last")
    assert app.requests[-1] == {"n1_0": text}


@_ENDINGS
def test_a_first_approval_of_a_call_that_has_a_result_never_runs_it(
    app: _App, ended_by: str
) -> None:
    approval, _ = _ended_without_an_answer(app, ended_by)
    app.approve(approval)
    app.send("")
    app.send("last")

    assert app.ran == []


def test_an_approval_in_time_runs_its_call_once_and_one_too_late_runs_nothing(app: _App) -> None:
    app.calls = ["pay", "report"]
    pay, report = (request.id for request in app.send("go").pending_approvals)

    assert app.approve(pay) is None
    app.send("")
    stored = app.entries()
    assert app.approve(report) == "approval_not_pending"
    assert app.entries() == stored
    app.send("next")

    assert app.ran == ["pay"]
    assert app.requests[-1] == {"n1_0": "pay done", "n1_1": _UNANSWERED}


def test_a_turn_that_fails_after_an_approved_call_ran_keeps_its_result(app: _App) -> None:
    app.calls = ["pay"]
    app.approve(app.send("go").pending_approvals[0].id)
    app.down = True
    with pytest.raises(OSError):
        app.send("")
    app.down = False

    assert app.ran == ["pay"]
    assert app.results() == {"pay": "pay done"}
    app.send("next")

    assert app.ran == ["pay"]
    assert app.requests[-1] == {"n1_0": "pay done"}


def test_a_turn_that_fails_after_a_free_call_ran_keeps_its_result(app: _App) -> None:
    app.calls = ["look"]
    app.while_running["look"] = lambda: setattr(app, "down", True)
    with pytest.raises(OSError):
        app.send("go")
    app.down = False

    assert app.results() == {"look": "look done"}
    app.send("next")

    assert app.ran == ["look"]
    assert app.requests[-1] == {"n1_0": "look done"}


def test_takes_a_first_denial_after_two_messages_and_runs_nothing(app: _App) -> None:
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    app.send("one")
    app.send("two")

    assert app.decide(approval, False, "no") is None
    app.send("last")

    assert app.ran == []
    assert list(app.requests[-1].values()) == [_UNANSWERED]


def test_an_approval_sent_again_after_its_call_ran_records_nothing(app: _App) -> None:
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    app.approve(approval)
    app.send("")
    app.send("next")
    stored = app.entries()

    assert app.approve(approval) is None
    assert app.entries() == stored
    assert app.ran == ["pay"]


@pytest.mark.parametrize("by", ["started", "answered"])
def test_stores_nothing_for_a_call_another_worker_started_or_answered(app: _App, by: str) -> None:
    app.calls = ["pay", "report"]
    pending = app.send("go").pending_approvals
    for request in pending:
        app.approve(request.id)
    call = {"tool_call_id": "n1_1", "tool_name": "report"}
    row: dict[str, Any] = {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_responses": [],
        "harness_started": {**call, "approval_id": pending[1].id},
        "harness_answers_step": {"position": 2},
    }
    if by == "answered":
        del row["harness_started"]
        row["tool_results"] = [
            {
                **call,
                "args": {},
                "result": "ELSEWHERE",
                "tool_call_result_id": None,
                "artifacts": [],
            }
        ]
    app.while_running["pay"] = lambda: app.put(
        {"message": row, "run_id": "other", "recorded_at": "", "harness": True}
    )
    app.send("")

    assert app.ran == ["pay"]
    assert "Not run" not in json.dumps([app.entries(), app.requests])
    assert _MAY_HAVE_RUN not in json.dumps(app.entries())
    app.send("next")

    assert app.ran == ["pay"]
    assert app.requests[-1] == {
        "n1_0": "pay done",
        "n1_1": _MAY_HAVE_RUN if by == "started" else "ELSEWHERE",
    }


@pytest.mark.parametrize("asked_first", [True, False], ids=["asked-first", "asked-last"])
@pytest.mark.parametrize("ids", [("a", "b"), ("a", "a")], ids=["own-ids", "one-id"])
@pytest.mark.parametrize("then", ["next", "a recorded message"])
def test_does_not_say_a_call_nobody_was_asked_about_was_not_run(
    app: _App, ids: tuple[str, str], then: str, asked_first: bool
) -> None:
    calls = [
        {"id": ids[0], "name": "pay", "arguments": {}},
        {"id": ids[1], "name": "look", "arguments": {}},
    ]
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": calls if asked_first else calls[::-1],
        "tool_approval_requests": [
            {"approval_id": "apr_1", "tool_call_id": ids[0], "arguments_format": 1}
        ],
        "harness_tool_names": ["pay", "look"],
    }
    app.put({"message": step, "run_id": "r", "recorded_at": "", "harness": True})
    if then != "next":
        app.session().thread().record([{"type": "user", "content": "never mind"}])
    shown: list[dict[str, str]] = []
    client = app._client

    def watching(request: H.LlmRequest) -> H.LlmResponse:
        shown.append(
            {
                entry["tool_name"]: entry["result"]
                for row in request.messages
                if row["type"] == "tool_result"
                for entry in row["tool_results"]
            }
        )
        return client(request)

    app._client = watching  # type: ignore[method-assign]
    app.send("next")

    assert app.ran == []
    assert "look" not in app.results()
    assert shown[0].get("look") == _MAY_HAVE_RUN
    # Under one id nothing tells which of the two was asked about.
    assert (shown[0].get("pay") == _MAY_HAVE_RUN) is (ids[0] == ids[1])


@pytest.mark.parametrize("by", ["a message", "a step"])
def test_a_replaced_call_nobody_was_asked_about_gets_one_outcome_and_may_have_run(
    app: _App, by: str
) -> None:
    def step(call_id: str) -> dict[str, Any]:
        call = {"id": call_id, "name": "pay", "arguments": {}}
        return {"type": "assistant", "content": "", "tool_calls": [call]}

    message = {"type": "user", "content": "never mind"}
    app.session().thread().record([step("c1"), message if by == "a message" else step("c2")])
    app.send("next")
    app.send("last")

    assert app.ran == []
    assert app.requests[-1]["c1"] == _MAY_HAVE_RUN
    assert [
        entry["result"]
        for row in app.entries()
        for entry in row["message"].get("tool_results", [])
        if entry["tool_call_id"] == "c1"
    ] == [_MAY_HAVE_RUN]


def test_a_run_gains_no_tool_when_the_state_is_forgotten_while_it_runs(app: _App) -> None:
    app.session().using_mode("narrow")
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    app.approve(approval)
    app.while_running["pay"] = lambda: app.session().forget()
    app.send("")

    assert app.ran == ["pay"]
    assert "look" not in app.offered
    app.send("next")

    assert "look" in app.offered


def test_the_default_modes_further_tools_come_one_send_after_a_pause(app: _App) -> None:
    app.session().using_mode("narrow")
    app.calls = ["pay"]
    approval = app.send("go").pending_approvals[0].id
    app.session().forget()
    app.approve(approval)
    app.send("")

    assert app.ran == ["pay"]
    assert "look" not in app.offered
    app.send("next")

    assert "look" in app.offered


def test_a_call_still_asks_when_the_state_is_forgotten_while_the_model_answers(app: _App) -> None:
    app.session().using_mode("strict")
    app.calls = ["look"]
    app.while_answering = lambda: app.session().forget()
    pending = app.send("go").pending_approvals

    assert app.ran == []
    assert [request.tool for request in pending] == ["look"]
