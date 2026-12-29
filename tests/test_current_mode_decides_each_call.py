"""Right before each call, the mode the session has at that moment decides
whether the call runs and whether a person is asked, whoever set it and
whenever. The tools count their own runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

_NOT_AVAILABLE = "Not run: {} is not available to this run."
_NOW_ASKS = (
    "Not run: {} now needs a person's approval. Call the tool again if it is still needed, "
    "and the person will be asked."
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
    def __init__(self, folder: Path, chosen: bool = True) -> None:
        self.ran: list[str] = []
        self.while_running: dict[str, Callable[[], object]] = {}
        #: The tools each reply calls, and what another worker does meanwhile.
        self.replies: list[list[str]] = []
        self.while_answering: Callable[[], object] = lambda: None
        memory = H.MemorySessionStore()
        files = H.FileSessionStore(str(folder))
        self._harness = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: files},
            stores={"ephemeral": "memory", "durable": "files"},
        )

        def mode(tools: list[str], asks: list[str]) -> dict[str, Any]:
            return {"system_prompt": "x", "max_steps": 9, "tools": tools, "requires_approval": asks}

        self._modes = H.ModeRegistry(
            {
                "default": "wide",
                "modes": {
                    "wide": mode(["pay", "ship", "look", "wipe"], ["pay", "ship"]),
                    "without wipe": mode(["pay", "ship", "look"], ["pay", "ship"]),
                    "without pay": mode(["ship", "look", "wipe"], ["pay", "ship"]),
                    "without ship": mode(["pay", "look", "wipe"], ["pay", "ship"]),
                    "asks for wipe": mode(["pay", "ship", "look", "wipe"], ["pay", "ship", "wipe"]),
                    "asks for nothing": mode(["pay", "ship", "look", "wipe"], []),
                },
            }
        )
        session = self.session()
        if chosen:
            session.using_mode("wide")
        session.using_provider("openai").using_model("m")

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def switch(self, mode: str) -> Callable[[], object]:
        return lambda: self.session().using_mode(mode)

    def send(
        self,
        prompt: str,
        tool_names: list[str] | None = None,
        session: H.Session | None = None,
        widens: bool = False,
    ) -> H.AgentResponse:
        tools = H.ToolRegistry()
        for name in ("pay", "ship", "look", "wipe"):
            tools.register(_Tool(name, self))
        runtime = H.AgentRuntime(
            client=self._client,
            modes=self._modes,
            tools=tools,
            allow_legacy_tool_list_widening=widens,
        )
        return runtime.send(session or self.session(), prompt, tool_names)

    def _client(self, _request: Any) -> H.LlmResponse:
        self.while_answering()
        if not self.replies:
            return H.LlmResponse(text="done", finish_reason="stop")
        number = len(self.replies)
        calls = [
            H.LlmToolCall(f"call_{number}_{index}", name, {})
            for index, name in enumerate(self.replies.pop(0))
        ]
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

    def results(self) -> dict[str, str]:
        return {
            entry["tool_name"]: entry["result"]
            for row in self.session().thread().messages()
            if row.message["type"] == "tool_result"
            for entry in row.message["tool_results"]
        }

    def approved(self, *names: str) -> None:
        """Parks a step with these calls and records an approval for each."""
        self.replies = [list(names)]
        pending = self.send("start").pending_approvals
        assert [request.tool for request in pending] == list(names)
        for request in pending:
            H.record_approval(self.session(), request.id, True)

    def waiting_for_the_lock(self, meanwhile: Callable[[], object]) -> H.Session:
        """A session that has read its state, and then waits for the lock."""
        session = self.session()
        assert session.mode() == "wide"
        take = session.lock

        def lock(callback: Any, *args: Any, **kwargs: Any) -> Any:
            meanwhile()
            return take(callback, *args, **kwargs)

        session.lock = lock  # type: ignore[method-assign]
        return session


@pytest.fixture
def app(tmp_path: Path) -> _App:
    return _App(tmp_path)


@pytest.mark.parametrize(
    ("mode", "ran", "asked"),
    [("wide", ["wipe"], []), ("without wipe", [], []), ("asks for wipe", [], ["wipe"])],
)
def test_a_call_that_needs_nobody_follows_the_current_mode(
    app: _App, mode: str, ran: list[str], asked: list[str]
) -> None:
    app.replies = [["wipe"]]
    app.while_answering = app.switch(mode)
    response = app.send("go")

    assert app.ran == ran
    assert [request.tool for request in response.pending_approvals] == asked
    if mode == "without wipe":
        assert app.results() == {"wipe": _NOT_AVAILABLE.format("wipe")}


@pytest.mark.parametrize(
    ("mode", "ran", "results"),
    [
        ("wide", ["look", "wipe"], {"look": "look done", "wipe": "wipe done"}),
        ("without wipe", ["look"], {"look": "look done", "wipe": _NOT_AVAILABLE.format("wipe")}),
        (
            "asks for wipe",
            ["look"],
            {"look": "look done", "wipe": _NOW_ASKS.format("wipe")},
        ),
    ],
)
def test_each_call_of_a_step_follows_the_mode_current_when_it_runs(
    app: _App, mode: str, ran: list[str], results: dict[str, str]
) -> None:
    app.replies = [["look", "wipe"]]
    app.while_running["look"] = app.switch(mode)
    app.send("go")

    assert app.ran == ran
    assert app.results() == results


@pytest.mark.parametrize("during", [False, True], ids=["before", "while-waiting"])
@pytest.mark.parametrize(
    ("mode", "ran"),
    [
        ("wide", ["pay"]),
        ("without pay", []),
        ("asks for wipe", ["pay"]),
        ("asks for nothing", ["pay"]),
    ],
)
def test_an_approved_call_runs_when_the_mode_of_the_moment_has_its_tool(
    app: _App, mode: str, ran: list[str], during: bool
) -> None:
    app.approved("pay")
    if during:
        app.send("", session=app.waiting_for_the_lock(app.switch(mode)))
    else:
        app.switch(mode)()
        app.send("")

    assert app.ran == ran
    assert app.results() == {"pay": "pay done" if ran else _NOT_AVAILABLE.format("pay")}


@pytest.mark.parametrize("during", [False, True], ids=["before", "while-waiting"])
@pytest.mark.parametrize(
    ("mode", "ran", "asked"),
    [("wide", ["pay", "wipe"], []), ("asks for wipe", ["pay"], ["wipe"])],
)
def test_a_call_after_a_resume_asks_when_the_mode_of_the_moment_asks(
    app: _App, mode: str, ran: list[str], asked: list[str], during: bool
) -> None:
    app.approved("pay")
    app.replies = [["wipe"]]
    if during:
        response = app.send("", session=app.waiting_for_the_lock(app.switch(mode)))
    else:
        app.switch(mode)()
        response = app.send("")

    assert app.ran == ran
    assert [request.tool for request in response.pending_approvals] == asked


@pytest.mark.parametrize(("mode", "ran"), [("wide", ["pay", "ship"]), ("without ship", ["pay"])])
def test_each_approved_call_follows_the_mode_current_when_it_runs(
    app: _App, mode: str, ran: list[str]
) -> None:
    app.approved("pay", "ship")
    app.while_running["pay"] = app.switch(mode)
    app.send("")

    assert app.ran == ran
    assert app.results()["pay"] == "pay done"
    assert app.results()["ship"] == (
        "ship done" if "ship" in ran else _NOT_AVAILABLE.format("ship")
    )


@pytest.mark.parametrize("names", [None, ["wipe"]], ids=["the-mode's-tools", "the-host's-tools"])
@pytest.mark.parametrize("widens", [False, True], ids=["narrowing", "legacy-widening"])
def test_tools_the_host_names_ignore_the_mode_only_with_the_legacy_option(
    app: _App, names: list[str] | None, widens: bool
) -> None:
    app.replies = [["wipe"]]
    app.while_answering = app.switch("without wipe")
    app.send("go", names, widens=widens)

    runs = widens and names is not None
    assert app.ran == (["wipe"] if runs else [])
    # The model reads why the call did not run.
    assert app.results() == {"wipe": "wipe done" if runs else _NOT_AVAILABLE.format("wipe")}


@pytest.mark.parametrize("chosen", [True, False], ids=["chosen", "default"])
def test_a_mode_registered_again_under_its_name_counts_for_the_next_call(
    tmp_path: Path, chosen: bool
) -> None:
    app = _App(tmp_path, chosen)
    tools = ["pay", "ship", "look", "wipe"]
    changed = {"system_prompt": "x", "max_steps": 9, "tools": tools, "requires_approval": ["wipe"]}
    assert not app._modes.resolve("wide").needs_approval("wipe")
    app.replies = [["look", "wipe"]]
    app.while_running["look"] = lambda: app._modes.register("wide", changed)
    app.send("go")

    assert app._modes.resolve("wide").needs_approval("wipe")
    assert app.session().mode() == ("wide" if chosen else None)
    assert app.ran == ["look"]
    assert app.results() == {"look": "look done", "wipe": _NOW_ASKS.format("wipe")}


def test_a_default_mode_taken_away_during_the_run_stops_the_next_call(tmp_path: Path) -> None:
    app = _App(tmp_path, chosen=False)
    wide = {"system_prompt": "x", "max_steps": 9, "tools": ["look", "wipe"]}
    modes: dict[str, Any] = {"wide": wide}
    app._modes = H.ModeRegistry({"default": "wide", "modes": modes})
    app.replies = [["look", "wipe"]]
    app.while_running["look"] = lambda: modes.pop("wide")
    code = None
    try:
        app.send("go")
    except H.HarnessError as error:
        code = error.code

    assert app.session().mode() is None
    assert (code, app.ran) == ("mode_not_configured", ["look"])
    assert app.results() == {
        "look": "look done",
        "wipe": "Not run: the call could not be started.",
    }


def test_a_tool_the_default_mode_now_lets_run_asks_nobody(tmp_path: Path) -> None:
    app = _App(tmp_path, chosen=False)
    tools = ["pay", "ship", "look", "wipe"]
    changed = {"system_prompt": "x", "max_steps": 9, "tools": tools, "requires_approval": []}
    assert app._modes.resolve("wide").needs_approval("pay")
    app.replies = [["look"], ["pay"]]
    app.while_running["look"] = lambda: app._modes.register("wide", changed)
    response = app.send("go")

    assert app.session().mode() is None
    assert response.pending_approvals == []
    assert app.ran == ["look", "pay"]
    assert app.results() == {"look": "look done", "pay": "pay done"}
