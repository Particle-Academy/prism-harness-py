"""A named agent and a subagent see a switch another process made, also when only the kept copy
of the mode shows it. The process of the run has a short-lived store of its own. The tools
count their own runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_a_call_policy_is_asked_before_the_start import _NAMES, _Tool

import prism_harness as H

_MODES: dict[str, dict[str, Any]] = {
    "free": {"tools": _NAMES},
    "asks": {"tools": _NAMES, "requires_approval": ["*"]},
    "without-ship": {"tools": ["pay"]},
}
_USER = H.Participant("User", 1)


class _Team:
    def __init__(self, folder: Path, who: str, mode: str) -> None:
        self.ran: list[str] = []
        self.while_running: Callable[[], object] = lambda: None
        self._who, self._mode = who, mode
        self._requests = 0
        files = H.FileSessionStore(str(folder))
        self._here, self._elsewhere = self._process(files), self._process(files)

        agent = "support" if who == "named-agent" else None
        tools = H.ToolRegistry()
        for name in _NAMES:
            tools.for_agent(agent).register(_Tool(name, self.ran, self._meanwhile), agent)
        modes: dict[str, Any] = {"default": mode, "modes": _MODES}
        self.config: dict[str, Any] = (
            modes if agent is None else {"agents": {agent: {**modes, "owner": agent}}}
        )
        self.modes = H.ModeRegistry(self.config)
        self._runtime = H.AgentRuntime(
            client=self._client,
            tools=tools,
            modes=self.modes,
        )

    @staticmethod
    def _process(files: H.FileSessionStore) -> H.PrismHarness:
        memory = H.MemorySessionStore()
        return H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: files},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def _meanwhile(self, name: str) -> None:
        if name == "pay":
            self.while_running()

    def _client(self, _request: H.LlmRequest) -> H.LlmResponse:
        self._requests += 1
        if self._requests > 1:
            return H.LlmResponse(text="done", finish_reason="stop")
        calls = [H.LlmToolCall(f"call_{name}", name, {}) for name in _NAMES]
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

    def _subagent(self) -> H.Subagent:
        return H.Subagent("worker", "Worker", self._mode, H.RunBudget(4))

    def session(self, elsewhere: bool = False) -> H.Session:
        """The session whose mode decides: the named agent's, or the subagent's own."""
        harness = self._elsewhere if elsewhere else self._here
        if self._who == "named-agent":
            return harness.for_agent("support").for_(_USER).session("case")
        return harness.for_(_USER).session(self._subagent().scope_under("case"))

    def go(self, prompt: str) -> None:
        if self._who == "named-agent":
            self._runtime.send(self.session(), prompt)
            return
        parent = self._here.for_(_USER).session("case")
        context = H.RunContext.root("root", H.RunBudget(10))
        runner = H.SubagentRunner(self._here, self._runtime)
        runner.tool(self._subagent(), parent, context, "root").handle({"task": prompt or "go on"})

    def rows(self) -> list[dict[str, Any]]:
        return [entry.message for entry in self.session().thread().messages()]

    def results(self) -> dict[str, str]:
        return {e["tool_name"]: e["result"] for r in self.rows() for e in r.get("tool_results", [])}


@pytest.mark.parametrize("who", ["named-agent", "subagent"])
@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("switched", [True, False], ids=["switched", "control"])
def test_a_switch_in_another_process_counts_before_the_next_call(
    tmp_path: Path, who: str, asks: bool, switched: bool
) -> None:
    team = _Team(tmp_path, who, "asks" if asks else "free")
    if who == "named-agent":
        team.session().using_mode("asks" if asks else "free")
    if switched:
        team.while_running = lambda: team.session(elsewhere=True).using_mode("without-ship")
    team.go("go")
    if asks:
        assert team.ran == []
        requests = [
            request for row in team.rows() for request in row.get("tool_approval_requests") or []
        ]
        assert len(requests) == len(_NAMES)
        for request in requests:
            H.record_approval(team.session(), request["approval_id"], True)
        team.go("")

    done = {name: f"{name} done" for name in _NAMES}
    gone = {name: f"Not run: {name} is not available to this run." for name in ["ship", "mail"]}
    assert team.ran == (["pay"] if switched else _NAMES)
    assert team.results() == ({**done, **gone} if switched else done)


def _asked(team: _Team) -> int:
    return sum(len(row.get("tool_approval_requests") or []) for row in team.rows())


@pytest.mark.parametrize("used", [True, False], ids=["used-before", "control"])
def test_a_named_agent_keeps_the_modes_it_was_first_used_with(tmp_path: Path, used: bool) -> None:
    team = _Team(tmp_path, "named-agent", "free")
    if used:
        team.modes.for_agent("support")
    team.config["agents"]["support"]["modes"] = {**_MODES, "free": _MODES["asks"]}
    team.modes.register("free", _MODES["asks"])
    team.go("go")

    assert team.ran == (_NAMES if used else [])
    assert _asked(team) == (0 if used else len(_NAMES))


def test_a_mode_replaced_on_the_agents_own_modes_counts_for_the_next_call(tmp_path: Path) -> None:
    team = _Team(tmp_path, "named-agent", "free")
    own = team.modes.for_agent("support")
    team.while_running = lambda: own.replace("free", _MODES["asks"], "support", "support")
    team.go("go")

    assert team.session().mode() is None
    assert team.ran == ["pay"]
    assert all("now needs a person" in team.results()[name] for name in ["ship", "mail"])
