"""An application keeps one session object, and another worker changes the session between two
turns. The next turn uses what is stored. Judged on what ran, who was asked, which tools were
offered, and what the model request and the run record name.

Also here: a change that cannot get its lock is an error and changes nothing, and what is left
of a capability that is taken away during a run.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

_MODES: dict[str, dict[str, Any]] = {
    "careful": {"tools": ["pay", "look"], "requires_approval": ["pay"]},
    "free": {"tools": ["pay", "look", "wipe"], "requires_approval": []},
    "reader": {"tools": ["look"], "requires_approval": []},
}


class _Store(H.FileSessionStore):
    refuses = ""

    def with_lock(
        self,
        key: str,
        callback: Callable[[], Any],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> Any:
        if self.refuses and key.endswith(self.refuses):
            raise H.HarnessError.session_locked(key, wait_seconds)
        return super().with_lock(key, callback, ttl_seconds, wait_seconds)


class _Tool:
    def __init__(self, name: str, ran: list[str]) -> None:
        self.name = name
        self._ran = ran

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._ran.append(self.name)
        return f"{self.name} done"


class _App:
    def __init__(self, folder: Path) -> None:
        self.ran: list[str] = []
        self.requests: list[H.LlmRequest] = []
        self.error: str | None = None
        self.default = "careful"
        self.calls = False
        self.while_answering: Callable[[], object] = lambda: None
        self.authorizer: H.ToolAuthorizer | None = None
        self.store = _Store(str(folder))
        self._harness = H.PrismHarness(
            drivers={"files": lambda: self.store},
            stores={"ephemeral": "files", "durable": "files"},
        )
        self.tools = H.ToolRegistry()
        for name in ("pay", "look", "wipe"):
            self.tools.register(_Tool(name, self.ran))

    def session(self) -> H.Session:
        """Resolved afresh, as another worker does."""
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def runtime(self) -> H.AgentRuntime:
        modes = {
            name: {**mode, "system_prompt": name, "max_steps": 9} for name, mode in _MODES.items()
        }
        return H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry({"default": self.default, "modes": modes}),
            tools=self.tools,
            authorizer=self.authorizer,
        )

    def send(
        self, session: H.Session, prompt: str, calls: bool = False, structured: bool = False
    ) -> list[H.PendingApproval]:
        """The questions a person is asked after this turn."""
        self.calls, self.error = calls, None
        try:
            if structured:
                response: H.AgentResponse = self.runtime().send_structured(
                    session, prompt, {"type": "object"}
                )
            else:
                response = self.runtime().send(session, prompt)
        except H.HarnessError as error:
            self.error = str(error.code)
            return []
        return list(response.pending_approvals)

    def used(self) -> tuple[str, list[str], object]:
        """The mode and the tools of the last model request, and the mode in the run record."""
        last = self.requests[-1]
        recorded = (self.session().run() or {}).get("mode")
        return str(last.system_prompt), [tool.name for tool in last.tools], recorded

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.requests.append(request)
        self.while_answering()
        if not self.calls:
            return H.LlmResponse(text="{}", finish_reason="stop", structured={})
        self.calls = False
        call = H.LlmToolCall(f"call_{len(self.requests)}", "pay", {})
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])


@pytest.fixture
def app(tmp_path: Path) -> _App:
    return _App(tmp_path)


def _another_worker(session: H.Session, change: str) -> None:
    if change == "forget":
        session.forget()
    elif change != "nothing":
        session.using_mode(change)


@pytest.mark.parametrize("structured", [False, True], ids=["send", "send_structured"])
@pytest.mark.parametrize(
    ("change", "ran", "asked", "mode"),
    [
        ("forget", [], ["pay"], "careful"),
        ("careful", [], ["pay"], "careful"),
        ("reader", [], [], "reader"),
        ("nothing", ["pay"], [], "free"),
    ],
    ids=["forgotten", "switched-to-ask", "switched-to-one-without-the-tool", "control"],
)
def test_the_next_turn_uses_the_stored_mode(
    app: _App, change: str, ran: list[str], asked: list[str], mode: str, structured: bool
) -> None:
    kept = app.session().using_mode("free")
    app.send(kept, "hello")
    _another_worker(app.session(), change)
    questions = app.send(kept, "go", calls=True, structured=structured)

    assert (app.ran, [one.tool for one in questions]) == (ran, asked)
    assert app.used() == (mode, _MODES[mode]["tools"], mode)


@pytest.mark.parametrize(
    ("change", "default", "ran", "mode"),
    [
        ("forget", "reader", [], "reader"),
        ("reader", "careful", [], "reader"),
        ("nothing", "reader", ["pay"], "careful"),
    ],
    ids=["forgotten", "switched", "control"],
)
def test_a_turn_that_answers_an_approval_uses_the_stored_mode(
    app: _App, change: str, default: str, ran: list[str], mode: str
) -> None:
    app.default = default
    kept = app.session().using_mode("careful")
    [question] = app.send(kept, "go", calls=True)
    H.record_approval(app.session(), question.id, True)
    _another_worker(app.session(), change)
    questions = app.send(kept, "")

    assert (app.ran, questions, app.error) == (ran, [], None)
    assert app.used() == (mode, _MODES[mode]["tools"], mode)


def test_the_next_turn_uses_the_stored_model_and_provider(app: _App) -> None:
    kept = app.session().using_model("old").using_provider("old")
    app.send(kept, "hello")
    app.session().using_model("new").using_provider("new")
    app.send(kept, "go")

    assert [(one.model, one.provider) for one in app.requests] == [("old", "old"), ("new", "new")]


def test_the_list_of_tools_is_that_of_the_stored_mode(app: _App) -> None:
    kept = app.session().using_mode("free")
    app.session().using_mode("reader")

    assert [tool["name"] for tool in app.runtime().effective_tools(kept)] == ["look"]


def _code(change: Callable[[], object]) -> str | None:
    try:
        change()
    except H.HarnessError as error:
        return str(error.code)
    return None


@pytest.mark.parametrize("field", ["model", "provider"])
def test_a_field_that_cannot_get_the_lock_is_not_changed(app: _App, field: str) -> None:
    getattr(app.session(), f"using_{field}")("old")
    app.store.refuses = ":mode"
    code = _code(lambda: getattr(app.session(), f"using_{field}")("new"))

    assert (code, getattr(app.session(), field)()) == ("session_locked", "old")


@pytest.mark.parametrize("change", ["using", "forget"])
def test_a_capability_that_cannot_get_the_lock_is_not_changed(app: _App, change: str) -> None:
    app.session().using_capability("search", {"index": "old"})
    app.store.refuses = ":durable"
    code = _code(
        lambda: (
            app.session().using_capability("search", {"index": "new"})
            if change == "using"
            else app.session().forget_capability("search")
        )
    )

    assert (code, app.session().capability("search")) == ("session_locked", {"index": "old"})


@pytest.mark.parametrize(
    ("policy", "ran", "error"),
    [("none", ["pay"], None), ("offer", [], None), ("call", [], "call_not_authorized")],
)
def test_a_tool_built_from_a_capability_stays_for_the_run(
    app: _App, policy: str, ran: list[str], error: str | None
) -> None:
    def tools(session: H.Session) -> list[H.HarnessTool]:
        """Only a session that may pay gets the tool."""
        names = ["look", "wipe", *(["pay"] if session.capability("may-pay") else [])]
        return [_Tool(name, app.ran) for name in names]

    def may_pay(session: H.Session, *_: object) -> bool:
        return session.capability("may-pay") is not None

    app.tools = H.ToolRegistry().register_provider(tools)
    if policy != "none":
        app.authorizer = H.ToolAuthorizer(
            enabled=True,
            offer=may_pay if policy == "offer" else None,
            call=may_pay if policy == "call" else None,
        )
    app.session().using_mode("free").using_capability("may-pay", {"on": True})
    app.while_answering = lambda: app.session().forget_capability("may-pay")
    app.send(app.session(), "go", calls=True)

    assert (app.ran, app.error) == (ran, error)
    assert [tool.name for tool in app.requests[-1].tools] == ["pay", "look", "wipe"]
