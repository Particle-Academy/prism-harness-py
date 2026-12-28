"""A run writes back only the session fields it changed itself.

What another worker or a tool stores in the session while the model answers
stands when the run has ended. The tools count their own runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H


class _App:
    """One application: every session is resolved afresh from the same stores."""

    def __init__(self, folder: Path) -> None:
        self.ran: list[str] = []
        self.requests = 0
        #: The tool each reply calls, by request number, and what another
        #: worker does while the model gives that reply.
        self.replies: dict[int, str] = {}
        self.meanwhile: dict[int, Callable[[], object]] = {}
        memory = H.MemorySessionStore()
        files = H.FileSessionStore(str(folder))
        self._harness = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: files},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        base = {"system_prompt": "x", "max_steps": 9}
        self._modes = H.ModeRegistry(
            {
                "default": "wide",
                "modes": {
                    "wide": {
                        **base,
                        "tools": ["pay", "wipe", "narrow"],
                        "requires_approval": ["pay"],
                    },
                    "narrow": {**base, "tools": ["pay"], "requires_approval": ["pay"]},
                    "narrower": {**base, "tools": ["narrow"], "requires_approval": []},
                },
            }
        )

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def send(self, prompt: str) -> H.AgentResponse:
        tools = H.ToolRegistry()
        for name in ("pay", "wipe", "narrow"):
            tools.register(_Tool(name, self))
        return H.AgentRuntime(client=self._client, modes=self._modes, tools=tools).send(
            self.session(), prompt
        )

    def _client(self, _request: Any) -> H.LlmResponse:
        number = self.requests
        self.requests += 1
        self.meanwhile.get(number, lambda: None)()
        name = self.replies.get(number)
        if name is None:
            return H.LlmResponse(text="done", finish_reason="stop")
        return H.LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[H.LlmToolCall(f"call_{number}", name, {})],
        )


class _Tool:
    def __init__(self, name: str, app: _App) -> None:
        self.name = name
        self._app = app

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._app.ran.append(self.name)
        if self.name == "narrow":
            self._app.session().using_mode("narrow")
        return "ok"


@pytest.fixture
def app(tmp_path: Path) -> _App:
    app = _App(tmp_path)
    app.session().using_mode("wide").using_provider("openai").using_model("m")
    return app


@pytest.mark.parametrize("switches", [True, False], ids=["switched", "not-switched"])
@pytest.mark.parametrize("resumes", [False, True], ids=["message", "resume"])
def test_keeps_fields_another_request_stores_while_the_model_answers(
    app: _App, resumes: bool, switches: bool
) -> None:
    if resumes:
        app.replies[0] = "pay"
        asked = app.send("start").pending_approvals[0]
        H.record_approval(app.session(), asked.id, True)
    switched: list[int] = []

    def meanwhile() -> None:
        switched.append(1)
        if switches:
            app.session().using_mode("narrow")

    app.meanwhile[app.requests] = meanwhile
    app.send("" if resumes else "go")
    app.replies[app.requests] = "wipe"
    if switches:
        with pytest.raises(H.HarnessError) as refused:
            app.send("next")
        assert refused.value.code == "tool_not_available"
    else:
        app.send("next")

    assert switched == [1]
    assert app.session().mode() == ("narrow" if switches else "wide")
    assert app.ran == [*(["pay"] if resumes else []), *([] if switches else ["wipe"])]


def test_keeps_the_last_value_written_to_a_field_during_one_run(app: _App) -> None:
    app.replies[0] = "wipe"
    app.meanwhile[0] = lambda: app.session().using_mode("narrow")
    app.meanwhile[1] = lambda: app.session().using_mode("narrower")
    app.send("go")

    assert app.requests == 2
    assert app.ran == []
    # The model reads why: the first switch took the tool away.
    assert [
        entry["result"]
        for row in app.session().thread().messages()
        if row.message["type"] == "tool_result"
        for entry in row.message["tool_results"]
    ] == ["Not run: wipe is not available to this run."]
    assert app.session().mode() == "narrower"


@pytest.mark.parametrize(
    ("later", "kept"),
    [(None, "narrow"), ("narrower", "narrower")],
    ids=["the-tool-alone", "another-worker-later"],
)
def test_keeps_a_field_a_tool_of_the_run_stored(app: _App, later: str | None, kept: str) -> None:
    app.replies[0] = "narrow"
    if later is not None:
        app.meanwhile[1] = lambda: app.session().using_mode(later)
    app.send("go")

    assert app.ran == ["narrow"]
    assert app.session().mode() == kept


def test_keeps_the_other_fields_stored_during_a_run_and_completes_the_run(app: _App) -> None:
    app.meanwhile[0] = lambda: app.session().using_provider("anthropic").using_model("other")
    app.send("go")
    after = app.session()
    run = after.run()

    assert (after.mode(), after.provider(), after.model()) == ("wide", "anthropic", "other")
    assert run is not None
    assert (run["status"], run["model"]) == ("completed", "m")


def test_does_not_bring_back_the_state_forgotten_during_a_run(app: _App) -> None:
    app.meanwhile[0] = lambda: app.session().forget()
    app.send("go")
    after = app.session()
    run = after.run()

    assert (after.mode(), after.provider(), after.model()) == (None, None, None)
    assert run is not None
    assert run["status"] == "completed"


def test_does_not_bring_back_an_earlier_run_when_a_session_read_before_it_sets_a_field(
    app: _App,
) -> None:
    before = app.session()
    assert before.run() is None
    app.send("go")
    before.using_mode("narrow")
    run = app.session().run()

    assert run is not None
    assert run["status"] == "completed"
    assert app.session().mode() == "narrow"
