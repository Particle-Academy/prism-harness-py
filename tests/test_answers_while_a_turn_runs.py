"""What becomes of a person's answers while a turn of the session is running.

Entered where an application enters, on file stores. The other worker is a thread
with a context of its own, so it knows nothing of the turn that runs. What ran is
read first.
"""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_agent_plans import Rig, draft

import prism_harness as H
from prism_harness.resume_rows import pending_approval_ids

_FREE, _ASKING = "look", ["pay", "ship"]


class _Tool:
    def __init__(self, name: str, office: _Office) -> None:
        self.name = name
        self._office = office

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._office.ran.append(self.name)
        during = self._office.during.pop(self.name, None)
        if during is not None:
            during()
        return f"{self.name} done"


class _Office:
    """One reply with a call that needs nobody and two that ask a person."""

    def __init__(self, folder: Path) -> None:
        self.ran: list[str] = []
        #: What happens while a tool runs, once.
        self.during: dict[str, Callable[[], None]] = {}
        #: Each question to the call policy, with the starts stored by then.
        self.asked: list[tuple[str, list[str]]] = []
        self.requests: list[H.LlmRequest] = []
        memory, files = H.MemorySessionStore(), H.FileSessionStore(str(folder))
        self._harness = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: files},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        tools = H.ToolRegistry()
        for name in [_FREE, *_ASKING]:
            tools.register(_Tool(name, self))
        self.runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry(
                {
                    "default": "office",
                    "modes": {"office": {"tools": [_FREE, *_ASKING], "requires_approval": _ASKING}},
                }
            ),
            tools=tools,
            authorizer=H.ToolAuthorizer(enabled=True, call=self._policy),
        )

    def _policy(self, _session: H.Session, tool: Any, _arguments: dict[str, Any]) -> bool:
        self.asked.append((tool.name, self.started()))
        return True

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.requests.append(request)
        if len(self.requests) > 1:
            return H.LlmResponse(text="done", finish_reason="stop")
        calls = [H.LlmToolCall(f"call_{name}", name, {}) for name in [_FREE, *_ASKING]]
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def turn(self, prompt: str) -> str:
        """How the turn ended: its finish reason, or the code it was refused with."""
        try:
            return self.runtime.send(self.session(), prompt).finish_reason
        except H.HarnessError as error:
            return error.code

    def decide(self, name: str, approved: bool, reason: str | None = None) -> None:
        [request] = [
            asked["approval_id"]
            for row in self.rows()
            for asked in row.get("tool_approval_requests") or []
            if asked["tool_call_id"] == f"call_{name}"
        ]
        H.record_approval(self.session(), request, approved, reason)

    def rows(self) -> list[dict[str, Any]]:
        return [entry.message for entry in self.session().thread().messages()]

    def started(self) -> list[str]:
        marks = [row.get("harness_started") for row in self.rows()]
        return [mark["tool_name"] for mark in marks if mark]

    def results(self) -> dict[str, list[str]]:
        """The results by tool, each once: a later row of the step repeats the earlier ones."""
        entries: list[dict[str, Any]] = []
        for row in self.rows():
            entries += [e for e in row.get("tool_results") or [] if e not in entries]
        found: dict[str, list[str]] = {}
        for entry in entries:
            found.setdefault(entry["tool_name"], []).append(entry["result"])
        return found

    def approved(self) -> None:
        """Both questions have a yes, and only the free call ran."""
        assert self.turn("go") == "awaiting_approval"
        for name in _ASKING:
            self.decide(name, True)
        assert self.ran == [_FREE]


@pytest.fixture
def office(tmp_path: Path) -> _Office:
    return _Office(tmp_path)


def _elsewhere(act: Callable[[], None]) -> None:
    """``act`` as another worker does it."""
    failed: list[BaseException] = []

    def run() -> None:
        try:
            contextvars.Context().run(act)
        except BaseException as error:  # noqa: BLE001 - raised again below
            failed.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join(60)
    assert not worker.is_alive()
    if failed:
        raise failed[0]


def _here(act: Callable[[], None]) -> None:
    act()


BY = pytest.mark.parametrize("by", [_here, _elsewhere], ids=["the-tool", "another-worker"])


@BY
@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["no-message", "message"])
def test_a_no_between_two_approved_calls_stops_the_second(
    office: _Office, by: Callable[[Callable[[], None]], None], prompt: str
) -> None:
    office.approved()
    office.during["pay"] = lambda: by(lambda: office.decide("ship", False, "Stop."))

    assert office.turn(prompt) == "stop"

    assert office.ran == [_FREE, "pay"]
    assert office.results() == {"look": ["look done"], "pay": ["pay done"], "ship": ["Stop."]}
    assert office.turn("") == office.turn("next") == "stop"
    assert office.ran == office.started() == [_FREE, "pay"]


@pytest.mark.parametrize("prompt", ["", "Inner."], ids=["no-message", "message"])
@pytest.mark.parametrize("other", [True, False], ids=["another-yes", "no-other-yes"])
def test_a_turn_an_approved_call_starts_on_its_own_session_is_refused(
    office: _Office, prompt: str, other: bool
) -> None:
    office.approved()
    if not other:
        office.decide("ship", False, "Stop.")
    seen: list[tuple[str, bool]] = []

    def inner() -> None:
        before = office.rows()
        code = office.turn(prompt)
        seen.append((code, office.rows() == before))

    office.during["pay"] = inner

    assert office.turn("") == "stop"

    # The other approved call runs once, in the outer turn.
    assert office.ran == [_FREE, "pay", *(["ship"] if other else [])]
    assert seen == [("session_locked", True)]
    assert office.results()["ship"] == ["ship done" if other else "Stop."]
    assert office.turn("") == "stop"
    assert office.ran == office.started()


@pytest.mark.parametrize("prompt", ["", "Inner."], ids=["no-message", "message"])
def test_a_turn_a_free_call_starts_is_refused_while_a_yes_waits(
    office: _Office, prompt: str
) -> None:
    seen: list[tuple[str, bool]] = []

    def inner() -> None:
        office.decide("pay", True)
        before = office.rows()
        code = office.turn(prompt)
        seen.append((code, office.rows() == before))

    office.during[_FREE] = inner
    office.turn("go")

    assert office.ran == [_FREE]
    assert seen == [("session_locked", True)]
    office.decide("ship", False, "Stop.")
    for _ in range(2):
        assert office.turn("") == "stop"
        assert office.ran == office.started() == [_FREE, "pay"]


@pytest.mark.parametrize("prompt", ["", "Another worker."], ids=["no-message", "message"])
def test_beside_a_live_run_nothing_is_carried_out_and_the_yes_counts_later(
    office: _Office, prompt: str
) -> None:
    seen: list[tuple[str, bool, list[str]]] = []

    def beside() -> None:
        for name in _ASKING:
            office.decide(name, True)
        before = office.rows()
        code = office.turn(prompt)
        seen.append((code, office.rows() == before, list(office.ran)))

    office.during[_FREE] = lambda: _elsewhere(beside)
    office.turn("go")

    assert office.ran == [_FREE]
    assert seen == [("run_live", True, [_FREE])]
    assert pending_approval_ids(office.rows()) == []
    for _ in range(2):
        assert office.turn("") == "stop"
        assert office.ran == office.started() == [_FREE, *_ASKING]


@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["no-message", "message"])
def test_the_call_policy_is_asked_once_about_each_call_and_before_its_start(
    office: _Office, prompt: str
) -> None:
    office.approved()
    # A person is asked without it: it is asked about a call that is about to start.
    assert office.asked == [("look", [])]

    assert office.turn(prompt) == "stop"
    assert office.turn("") == "stop"

    assert office.ran == ["look", "pay", "ship"]
    assert office.asked == [("look", []), ("pay", ["look"]), ("ship", ["look", "pay"])]


@pytest.mark.parametrize("second", [True, False], ids=["allowed-again", "refused-since"])
def test_a_plan_tool_is_asked_about_at_the_question_and_before_the_start(second: bool) -> None:
    says = [True, second]
    asked: list[str] = []

    def policy(_session: H.Session, tool: Any, _arguments: dict[str, Any]) -> bool:
        asked.append(tool.name)
        return says[len(asked) - 1]

    rig = Rig(authorizer=H.ToolAuthorizer(enabled=True, call=policy))
    rig.calls(("plan_draft", draft()))
    [pending] = rig.send("Plan the trip").pending_approvals
    assert asked == ["plan_draft"]
    rig.text("Done.")

    rig.approve(pending.id)

    # Approving a plan makes it active: that is what the call does.
    assert (rig.plan().get("status") == "active") is second
    assert asked == ["plan_draft", "plan_draft"]
    refused = "Not run: this call to plan_draft is not authorized."
    assert (rig.outputs() == [refused]) is not second
