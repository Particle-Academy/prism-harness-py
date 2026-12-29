"""The call policy is asked once for each call, before anything says that the
call started. When it raises, the run ends with that error and the call stays as it
was. The tools count their own runs, the policy its own questions.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H
from prism_harness.tools import AuthorizedTool

_NAMES = ["pay", "ship", "mail"]
_DONE = {name: f"{name} done" for name in _NAMES}
_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
_SECRET = "k-4711"
_NOT_STARTED = "Not run: the call could not be started."
_ERRORS: dict[str, Callable[[], Exception]] = {
    "an-ordinary-error": lambda: OSError(_SECRET),
    "an-error-of-the-harness": lambda: H.HarnessError.tool_not_available(_SECRET, []),
    "a-refusal-it-made-itself": lambda: H.HarnessError.call_not_authorized(_SECRET),
}


class _Tool:
    def __init__(
        self, name: str, ran: list[str], meanwhile: Callable[[str], None] = lambda _name: None
    ) -> None:
        self.name = name
        self._ran = ran
        self._meanwhile = meanwhile

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._ran.append(self.name)
        self._meanwhile(self.name)
        return f"{self.name} done"


class _KeepsHandle(AuthorizedTool):
    """A wrapper class of an application that leaves handle() as it is."""


class _OwnHandle(AuthorizedTool):
    def handle(self, args: dict[str, Any]) -> Any:
        return super().handle(args)


class _Renamed(AuthorizedTool):
    @property
    def name(self) -> str:
        return "pay"


class _Closed(_Renamed):
    def handle(self, _args: dict[str, Any]) -> Any:
        return "closed"


class _App:
    """One step with three calls, all approved by a person or all free."""

    def __init__(
        self,
        folder: Path,
        turn: str,
        asks: bool,
        inside: type[AuthorizedTool] | None = None,
        outside: bool = True,
    ) -> None:
        self.ran: list[str] = []
        self.asked: list[str] = []
        self.requests: list[H.LlmRequest] = []
        self.says: Callable[[str], bool] = lambda _name: True
        self.while_running: Callable[[str], None] = lambda _name: None
        self.asked_inside: list[str] = []
        self.says_inside: Callable[[str], bool] = lambda _name: True
        self.offers: Callable[[], bool] = lambda: True
        self.approvals: dict[str, str] = {}
        self._structured = turn == "send_structured"
        memory, files = H.MemorySessionStore(), H.FileSessionStore(str(folder))
        self._harness = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: files},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        tools = H.ToolRegistry()
        for name in _NAMES:
            tool: H.HarnessTool = _Tool(name, self.ran, lambda name: self.while_running(name))
            if inside is not None:
                own = H.ToolAuthorizer(enabled=True, offer=self._offers, call=self._policy_inside)
                tool = inside(tool, self.session(), own)
            tools.register(tool)
        mode = {"tools": _NAMES, "requires_approval": ["*"] if asks else []}
        self._runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry(
                {
                    "default": "build",
                    "modes": {
                        "build": mode,
                        "without-ship": {"tools": ["pay"]},
                        "asks-a-person": {"tools": _NAMES, "requires_approval": ["*"]},
                    },
                }
            ),
            tools=tools,
            authorizer=H.ToolAuthorizer(enabled=True, offer=self._offers, call=self._policy)
            if outside
            else None,
        )
        if not asks:
            return
        self.turn("go")
        assert list(self.approvals) == _NAMES
        for name in _NAMES:
            self.decide(name, True)

    def _offers(self, _session: H.Session, _tool: Any) -> bool:
        return self.offers()

    def _policy(self, _session: H.Session, tool: Any, _arguments: dict[str, Any]) -> bool:
        self.asked.append(tool.name)
        return self.says(tool.name)

    def _policy_inside(self, _session: H.Session, tool: Any, _arguments: dict[str, Any]) -> bool:
        self.asked_inside.append(tool.name)
        return self.says_inside(tool.name)

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.requests.append(request)
        if len(self.requests) > 1:
            document = {"ok": True} if self._structured else None
            return H.LlmResponse(text="done", finish_reason="stop", structured=document)
        calls = [H.LlmToolCall(f"call_{name}", name, {}) for name in _NAMES]
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def decide(self, name: str, approved: bool, reason: str | None = None) -> None:
        H.record_approval(self.session(), self.approvals[name], approved, reason)

    def turn(self, prompt: str, context: H.RunContext | None = None) -> Exception | None:
        """One turn, and the error it ended with."""
        try:
            if self._structured:
                pending = self._runtime.send_structured(
                    self.session(), prompt, _SCHEMA, context=context
                ).pending_approvals
            else:
                pending = self._runtime.send(
                    self.session(), prompt, context=context
                ).pending_approvals
        except Exception as error:  # noqa: BLE001 - which one it is, the rows compare
            return error
        self.approvals.update({request.tool: request.id for request in pending})
        return None

    def switches(self, mode: str, during: str) -> None:
        """Another worker switches the mode while a policy is asked about ship."""

        def offers() -> bool:
            if "pay" in self.ran and during == "offer":
                self.session().using_mode(mode)
            return True

        def says(name: str) -> bool:
            if name == "ship" and during == "call":
                self.session().using_mode(mode)
            return True

        self.offers, self.says = offers, says

    def reported(self) -> list[str]:
        """The tools the stored run names as called."""
        run = self.session().run()
        assert run is not None
        return list(run["tool_calls"])

    def rows(self) -> list[dict[str, Any]]:
        return [entry.message for entry in self.session().thread().messages()]

    def results(self) -> dict[str, str]:
        return {e["tool_name"]: e["result"] for r in self.rows() for e in r.get("tool_results", [])}

    def started(self) -> list[str]:
        marks = [row.get("harness_started") for row in self.rows()]
        return [mark["tool_name"] for mark in marks if mark]

    def read(self) -> dict[str, str]:
        """What the model reads for each call in the last request."""
        said = [e for m in self.requests[-1].messages for e in m.get("tool_results") or []]
        return {entry["tool_name"]: entry["result"] for entry in said}

    def leaked(self) -> bool:
        sent = [request.messages for request in self.requests]
        return _SECRET in json.dumps([self.rows(), sent])


def _raises_for_ship(error: Exception) -> Callable[[str], bool]:
    def says(name: str) -> bool:
        if name == "ship":
            raise error
        return True

    return says


@pytest.fixture(params=["send", "send_structured"])
def turn(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def approved(tmp_path: Path, turn: str) -> _App:
    return _App(tmp_path, turn, asks=True)


@pytest.fixture
def free(tmp_path: Path, turn: str) -> _App:
    return _App(tmp_path, turn, asks=False)


@pytest.mark.parametrize("kind", _ERRORS)
def test_an_error_of_the_policy_ends_the_run_and_the_approval_stays(
    approved: _App, kind: str
) -> None:
    error = _ERRORS[kind]()
    approved.says = _raises_for_ship(error)

    assert approved.turn("") is error
    assert (approved.ran, approved.asked) == (["pay"], ["pay", "ship"])
    assert (approved.results(), approved.started()) == ({"pay": "pay done"}, ["pay"])
    assert len(approved.requests) == 1

    approved.says = lambda _name: True
    assert approved.turn("") is None
    assert approved.ran == approved.started() == _NAMES
    assert approved.asked == ["pay", "ship", "ship", "mail"]
    assert approved.results() == approved.read() == _DONE
    assert not approved.leaked()


@pytest.mark.parametrize("kind", _ERRORS)
def test_an_error_of_the_policy_about_a_free_call_ends_the_run(free: _App, kind: str) -> None:
    error = _ERRORS[kind]()
    free.says = _raises_for_ship(error)

    assert free.turn("go") is error
    assert (free.ran, free.asked) == (["pay"], ["pay", "ship"])
    not_started = "Not run: the call could not be started."
    read = {"pay": "pay done", "ship": not_started, "mail": not_started}
    assert free.results() == read

    free.says = lambda _name: True
    assert free.turn("next") is None
    # No later run starts them, and the model may call them again.
    assert (free.ran, free.asked) == (["pay"], ["pay", "ship"])
    assert free.read() == read
    assert not free.leaked()


def test_a_no_after_the_yes_ends_a_call_whose_policy_always_raises(approved: _App) -> None:
    error = OSError(_SECRET)
    approved.says = _raises_for_ship(error)
    assert approved.turn("") is error
    assert approved.turn("") is error

    approved.decide("ship", False, "not today")
    assert approved.turn("") is None
    assert (approved.ran, approved.asked) == (["pay", "mail"], ["pay", "ship", "ship", "mail"])
    assert approved.read() == {**_DONE, "ship": "not today"}


def test_a_no_given_while_the_policy_is_asked_is_kept(approved: _App) -> None:
    def says(name: str) -> bool:
        if name == "ship":
            approved.decide("ship", False, "stop")
        return True

    approved.says = says
    assert approved.turn("") is None
    assert (approved.ran, approved.started()) == (["pay", "mail"], ["pay", "mail"])
    assert approved.read() == {**_DONE, "ship": "stop"}


def test_a_call_the_policy_refuses_is_not_stored_as_started(approved: _App) -> None:
    approved.says = lambda name: name != "ship"
    assert approved.turn("") is None
    assert approved.turn("next") is None

    assert (approved.ran, approved.started()) == (["pay", "mail"], ["pay", "mail"])
    assert approved.asked == _NAMES
    refused = "Not run: this call to ship is not authorized."
    assert approved.results() == approved.read() == {**_DONE, "ship": refused}


def test_a_free_call_the_policy_refuses_ends_the_run(free: _App) -> None:
    free.says = lambda name: name != "ship"
    error = free.turn("go")

    assert isinstance(error, H.HarnessError)
    assert error.code == "call_not_authorized"
    assert (free.ran, free.asked) == (["pay"], ["pay", "ship"])
    not_started = "Not run: the call could not be started."
    assert free.results() == {"pay": "pay done", "ship": not_started, "mail": not_started}


def test_control_each_allowed_call_is_asked_about_once_and_runs_once(
    approved: _App, tmp_path: Path, turn: str
) -> None:
    free = _App(tmp_path / "free", turn, asks=False)
    assert (approved.turn(""), free.turn("go")) == (None, None)

    for app in (approved, free):
        assert app.ran == app.asked == _NAMES
        assert app.results() == app.read() == _DONE


def test_an_error_of_the_offer_policy_sends_nothing_and_the_approvals_stay(
    approved: _App,
) -> None:
    error = OSError(_SECRET)

    def offers() -> bool:
        raise error

    approved.offers = offers
    assert approved.turn("") is error
    assert (approved.ran, approved.asked, len(approved.requests)) == ([], [], 1)

    approved.offers = lambda: True
    assert approved.turn("") is None
    assert (approved.ran, approved.results()) == (_NAMES, _DONE)
    assert not approved.leaked()


@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
def test_the_policy_of_a_tool_the_application_wrapped_is_asked_in_time_too(
    tmp_path: Path, turn: str, asks: bool
) -> None:
    app = _App(tmp_path, turn, asks, inside=AuthorizedTool)
    error = OSError(_SECRET)
    app.says_inside = _raises_for_ship(error)

    assert app.turn("" if asks else "go") is error
    # An approved call waits for the next turn, and a free one is over.
    over = {} if asks else dict.fromkeys(["ship", "mail"], _NOT_STARTED)
    assert (app.ran, app.results()) == (["pay"], {"pay": "pay done", **over})
    assert app.asked == app.asked_inside == ["pay", "ship"]
    assert app.started() == ["pay"]

    app.says_inside = lambda _name: True
    assert app.turn("" if asks else "next") is None
    assert app.ran == (_NAMES if asks else ["pay"])
    assert not app.leaked()


def test_the_policy_inside_is_not_asked_after_a_no_outside(tmp_path: Path, turn: str) -> None:
    app = _App(tmp_path, turn, asks=True, inside=AuthorizedTool)
    app.says = lambda name: name != "ship"
    assert app.turn("") is None
    assert (app.asked, app.asked_inside) == (_NAMES, ["pay", "mail"])
    assert (app.ran, app.started()) == (["pay", "mail"], ["pay", "mail"])


@pytest.mark.parametrize("outside", [False, True], ids=["alone", "inside-another"])
@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("answer", ["no", "raises", "yes"])
def test_a_wrapper_class_that_keeps_handle_is_asked_before_the_start(
    tmp_path: Path, turn: str, answer: str, asks: bool, outside: bool
) -> None:
    app = _App(tmp_path, turn, asks, inside=_KeepsHandle, outside=outside)
    error = OSError(_SECRET)
    if answer == "raises":
        app.says_inside = _raises_for_ship(error)
    else:
        app.says_inside = lambda name: name != "ship" or answer == "yes"
    ended = app.turn("" if asks else "go")

    goes_on = answer == "yes" or (answer == "no" and asks)
    ran = [name for name in _NAMES if name != "ship" or answer == "yes"] if goes_on else ["pay"]
    results = {name: _DONE[name] for name in ran}
    if not goes_on and not asks:
        for name in ("ship", "mail"):
            results[name] = "Not run: the call could not be started."
    if answer == "raises":
        assert ended is error
    elif goes_on:
        assert ended is None
        if answer == "no":
            results["ship"] = "Not run: this call to ship is not authorized."
    else:
        assert isinstance(ended, H.HarnessError)
        assert ended.code == "call_not_authorized"
    assert (app.ran, app.started()) == (ran, ran)
    assert app.asked_inside == (_NAMES if goes_on else ["pay", "ship"])
    assert app.asked == (app.asked_inside if outside else [])
    assert app.results() == results
    assert not app.leaked()


def test_a_wrapper_class_with_a_handle_of_its_own_asks_when_it_runs(
    tmp_path: Path, turn: str
) -> None:
    app = _App(tmp_path, turn, asks=True, inside=_OwnHandle)
    app.says_inside = lambda name: name != "ship"
    assert app.turn("") is None
    assert (app.ran, app.started()) == (["pay", "mail"], _NAMES)
    assert app.asked == app.asked_inside == _NAMES
    refused = "The tool failed: This call to [ship] was refused by the tool authorization policy."
    assert app.results() == {**_DONE, "ship": refused}


@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("kind", [AuthorizedTool, _KeepsHandle, _OwnHandle])
def test_a_tool_the_offer_policy_takes_away_during_the_run_does_not_run(
    tmp_path: Path, turn: str, kind: type[AuthorizedTool], asks: bool
) -> None:
    app = _App(tmp_path, turn, asks, inside=kind, outside=False)
    app.offers = lambda: "pay" not in app.ran
    assert app.turn("" if asks else "go") is None
    assert (app.ran, app.asked_inside) == (["pay"], ["pay"])
    assert app.started() == ["pay"]
    gone = {name: f"Not run: {name} is not available to this run." for name in ["ship", "mail"]}
    assert app.results() == app.read() == {"pay": "pay done", **gone}


@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("kind", [AuthorizedTool, _KeepsHandle, _OwnHandle])
def test_an_error_of_the_offer_policy_right_before_a_call_ends_the_run(
    tmp_path: Path, turn: str, kind: type[AuthorizedTool], asks: bool
) -> None:
    app = _App(tmp_path, turn, asks, inside=kind, outside=False)
    error = OSError(_SECRET)

    def offers() -> bool:
        if "pay" in app.ran:
            raise error
        return True

    app.offers = offers
    assert app.turn("" if asks else "go") is error
    assert (app.ran, app.asked_inside) == (["pay"], ["pay"])
    over = {} if asks else dict.fromkeys(["ship", "mail"], _NOT_STARTED)
    assert (app.results(), app.started()) == ({"pay": "pay done", **over}, ["pay"])

    app.offers = lambda: True
    assert app.turn("" if asks else "next") is None
    assert app.ran == (_NAMES if asks else ["pay"])
    assert not app.leaked()


@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("during", ["offer", "call"])
def test_a_tool_the_mode_loses_while_a_policy_is_asked_does_not_run(
    tmp_path: Path, turn: str, during: str, asks: bool
) -> None:
    app = _App(tmp_path, turn, asks)
    app.switches("without-ship", during)

    assert app.turn("" if asks else "go") is None
    assert (app.ran, app.asked, app.reported()) == (["pay"], ["pay", "ship"], ["pay"])
    assert app.started() == ["pay"]
    gone = {name: f"Not run: {name} is not available to this run." for name in ["ship", "mail"]}
    assert app.results() == app.read() == {"pay": "pay done", **gone}


@pytest.mark.parametrize("during", ["offer", "call"])
def test_a_free_call_that_needs_a_person_since_a_policy_was_asked_does_not_run(
    free: _App, during: str
) -> None:
    free.switches("asks-a-person", during)

    assert free.turn("go") is None
    assert (free.ran, free.asked, free.reported()) == (["pay"], ["pay", "ship"], ["pay"])
    waits = {
        name: f"Not run: {name} now needs a person's approval. Call the tool again if it is "
        "still needed, and the person will be asked."
        for name in ["ship", "mail"]
    }
    assert free.results() == free.read() == {"pay": "pay done", **waits}


@pytest.mark.parametrize("during", ["offer", "call"])
def test_control_an_approved_call_runs_in_a_mode_that_asks_and_has_its_tool(
    approved: _App, during: str
) -> None:
    approved.switches("asks-a-person", during)
    assert approved.turn("") is None
    assert approved.ran == approved.asked == approved.started() == approved.reported() == _NAMES
    assert approved.results() == approved.read() == _DONE


@pytest.mark.parametrize("reason", ["cancelled", "out-of-time"])
@pytest.mark.parametrize("during", ["the-first-call", "the-second-policy", "nothing"])
def test_a_stopped_run_starts_no_further_free_call(free: _App, during: str, reason: str) -> None:
    context = H.RunContext.root("r", H.RunBudget(4, max_seconds=600))

    def stop() -> None:
        if reason == "cancelled":
            context.ledger.cancel("closed")
        else:
            context.ledger._started_at -= 3600

    def says(name: str) -> bool:
        if (name, during) == ("ship", "the-second-policy"):
            stop()
        return True

    free.says = says
    free.while_running = lambda name: stop() if during == "the-first-call" else None
    assert free.turn("go", context) is None

    ran = _NAMES if during == "nothing" else ["pay"]
    not_run = (
        "Not run: this run was stopped before this call was started. "
        "Call the tool again if it is still needed."
    )
    results = {name: _DONE[name] if name in ran else not_run for name in _NAMES}
    asked = {"the-first-call": ["pay"], "the-second-policy": ["pay", "ship"], "nothing": _NAMES}
    assert (free.ran, free.reported(), free.asked) == (ran, ran, asked[during])
    assert free.results() == results
    assert len(free.requests) == (2 if during == "nothing" else 1)

    assert free.turn("next") is None
    assert (free.ran, free.read()) == (ran, results)


def test_a_run_cancelled_while_the_policy_is_asked_starts_no_approved_call(
    approved: _App,
) -> None:
    context = H.RunContext.root("r", H.RunBudget(4))

    def says(name: str) -> bool:
        if name == "ship":
            context.ledger.cancel("closed")
        return True

    approved.says = says
    assert approved.turn("", context) is None
    assert (approved.ran, approved.started()) == (["pay"], ["pay"])
    assert (approved.results(), len(approved.requests)) == ({"pay": "pay done"}, 1)

    assert approved.turn("") is None
    assert approved.ran == approved.started() == _NAMES
    assert approved.results() == approved.read() == _DONE


@pytest.mark.parametrize(
    ("kind", "runs", "said"),
    [(_Closed, [], "closed"), (_Renamed, ["old_pay"], "old_pay done")],
    ids=["its-own-handle", "its-own-name"],
)
def test_a_wrapper_class_of_the_application_stays_the_tool_that_runs(
    tmp_path: Path, kind: type[AuthorizedTool], runs: list[str], said: str
) -> None:
    ran: list[str] = []
    harness = H.PrismHarness(
        drivers={"memory": H.MemorySessionStore, "files": lambda: H.FileSessionStore(tmp_path)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(H.Participant("User", 1)).session("support")
    tool = kind(_Tool("old_pay", ran), session, H.ToolAuthorizer())
    replies = [
        H.LlmResponse("", "tool_calls", tool_calls=[H.LlmToolCall("c1", "pay", {})]),
        H.LlmResponse("done", "stop"),
    ]
    H.AgentRuntime(
        client=lambda _request: replies.pop(0),
        modes=H.ModeRegistry({"default": "build", "modes": {"build": {"tools": ["pay"]}}}),
        tools=H.ToolRegistry().register(tool),
    ).send(session, "go")

    results = [e for m in session.thread().messages() for e in m.message.get("tool_results", [])]
    assert (ran, [entry["result"] for entry in results]) == (runs, [said])
