"""When an error ends a turn whose calls have begun, the application reads which.
The error and its message stay as they were raised, and no model and no stored row
holds the names.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H
from prism_harness.errors import _name_the_started_calls

_STARTED = "These tool calls of this turn were started before the error: "
_LIST = json.loads((Path(__file__).parent / "fixtures" / "started_calls.json").read_text("ascii"))
_DONE = H.LlmResponse(text="done", finish_reason="stop")
_ERRORS: dict[str, Callable[[], Exception]] = {
    "an-ordinary-error": lambda: OSError("it is down"),
    "an-error-of-the-harness": lambda: H.HarnessError.run_not_permitted("closed"),
    "a-held-lock": lambda: H.HarnessError.session_lock_owned(5, "running"),
    "a-stored-row-that-cannot-be-read": lambda: H.HarnessError.unmappable_content("a row"),
}
#: What the event of a failed turn says: the class and the code, never the error's own words.
_TOLD = {
    "an-ordinary-error": "OSError: the run failed.",
    "an-error-of-the-harness": "HarnessError (run_not_permitted): the run failed.",
    "a-held-lock": "HarnessError (session_locked): the run failed.",
    "a-stored-row-that-cannot-be-read": "HarnessError (unmappable_content): the run failed.",
}


def _reply(*calls: tuple[str, str]) -> H.LlmResponse:
    made = [H.LlmToolCall(call_id, name, {}) for name, call_id in calls]
    return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=made)


def _said(error: Exception | None) -> str:
    """The sentence beside the error, which is its note too where Python has notes."""
    said = getattr(error, "harness_started_calls", "")
    notes = [note for note in getattr(error, "__notes__", []) if note.startswith(_STARTED)]
    assert notes == ([said] if said and sys.version_info >= (3, 11) else [])
    assert _STARTED not in str(error) + repr(error)
    return str(said)


class _Store(H.FileSessionStore):
    error: Exception | None = None

    def get(self, key: str) -> dict[str, Any] | None:
        if self.error is not None:
            raise self.error
        return super().get(key)


class _Tool:
    def __init__(self, name: str, action: Callable[[], Any]) -> None:
        self.name = name
        self._action = action

    def handle(self, _arguments: dict[str, Any]) -> Any:
        return self._action()


class _App:
    """A conversation whose model gives the answers one after the other."""

    def __init__(
        self,
        folder: Path,
        *answers: H.LlmResponse | Exception,
        asks: bool = False,
        call: H.CallPolicy | None = None,
        **tools: Callable[[], Any],
    ) -> None:
        self.store = _Store(folder)
        self.requests: list[H.LlmRequest] = []
        self.failures: list[str] = []
        self._answers = list(answers)
        memory = H.MemorySessionStore()
        harness = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: self.store},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        actions = {"pay": lambda: "paid", "ship": lambda: "shipped", **tools}
        registry, events = H.ToolRegistry(), H.HarnessEvents()
        for name, action in actions.items():
            registry.register(_Tool(name, action))
        events.listen(self._told)
        mode = {"tools": ["*"], "requires_approval": ["*"] if asks else [], "max_steps": 9}
        self.runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry({"default": "build", "modes": {"build": mode}}),
            tools=registry,
            events=events,
            authorizer=H.ToolAuthorizer(enabled=True, call=call),
        )
        self.session = harness.for_(H.Participant("User", 1)).session("support")

    def _told(self, event: H.HarnessEvent) -> None:
        if isinstance(event, H.RunFailed):
            self.failures.append(event.failure)

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.requests.append(request)
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def turn(self) -> Exception | None:
        """One turn, every call that asks approved, and the error it ended with."""
        try:
            for pending in self.runtime.send(self.session, "go").pending_approvals:
                H.record_approval(self.session, pending.id, True)
            if self._answers:
                self.runtime.send(self.session, "")
        except Exception as error:  # noqa: BLE001 - which one it is, the rows compare
            return error
        return None

    def kept(self) -> str:
        """All that is stored of the conversation and all that a model was sent."""
        self.store.error = None
        rows = [entry.message for entry in self.session.thread().messages()]
        return json.dumps([rows, [request.messages for request in self.requests]])


@pytest.mark.parametrize("asks", [False, True], ids=["free", "approved"])
@pytest.mark.parametrize("kind", _ERRORS)
@pytest.mark.parametrize("source", ["model", "store"])
def test_the_error_stays_the_same_and_names_the_calls_beside_it(
    tmp_path: Path, source: str, kind: str, asks: bool
) -> None:
    error, cause = _ERRORS[kind](), ValueError("why")
    error.__cause__ = cause
    own = str(error)

    def ship() -> str:
        if source == "store":
            app.store.error = error
        return "shipped"

    app = _App(tmp_path, _reply(("pay", "c1"), ("ship", "c2")), error, asks=asks, ship=ship)

    assert app.turn() is error
    assert (str(error), error.__cause__, app.failures) == (own, cause, [_TOLD[kind]])
    assert _said(error) == _STARTED + "pay [c1], ship [c2]."
    assert _STARTED not in app.kept()


def test_every_call_whose_tool_was_entered_is_named_in_order(tmp_path: Path) -> None:
    def broken() -> Any:
        raise OSError("no")

    first = _reply(("broken", "c1"), ("pay", "c2"), ("pay", "c3"), ("ship", ""))
    error = OSError("it is down")
    app = _App(tmp_path, first, _reply(("ship", "c4")), error, broken=broken)
    assert app.turn() is error
    assert _said(error) == _STARTED + "broken [c1], pay [c2], pay [c3], ship [no id], ship [c4]."


@pytest.mark.parametrize("asks", [False, True], ids=["free", "approved"])
def test_a_call_that_was_not_reached_is_not_named(tmp_path: Path, asks: bool) -> None:
    error = OSError("it is down")

    def call(_session: H.Session, tool: Any, _arguments: dict[str, Any]) -> bool:
        if tool.name == "ship":
            raise error
        return True

    app = _App(tmp_path, _reply(("pay", "c1"), ("ship", "c2")), _DONE, asks=asks, call=call)
    assert app.turn() is error
    assert _said(error) == _STARTED + "pay [c1]."


@pytest.mark.parametrize("kind", _ERRORS)
def test_an_error_before_any_call_says_nothing_of_calls(tmp_path: Path, kind: str) -> None:
    error = _ERRORS[kind]()
    own = str(error)
    app = _App(tmp_path, error)
    assert app.turn() is error
    assert (_said(error), str(error), app.failures) == ("", own, [_TOLD[kind]])
    assert not hasattr(error, "__notes__")


@pytest.mark.parametrize("kind", _ERRORS)
def test_an_error_raised_again_names_the_calls_of_its_last_turn(tmp_path: Path, kind: str) -> None:
    error = _ERRORS[kind]()
    vars(error)["__notes__"] = ["from the application"]
    app = _App(tmp_path, _reply(("pay", "c1")), error, _reply(("ship", "c2")), error, error)

    said = []
    for _ in range(3):
        with pytest.raises(type(error)) as raised:
            app.runtime.send(app.session, "go")
        assert raised.value is error
        said.append(_said(error))
    assert said == [_STARTED + "pay [c1].", _STARTED + "ship [c2].", ""]
    assert vars(error)["__notes__"] == ["from the application"]


def test_an_error_that_refuses_new_attributes_is_raised_all_the_same(tmp_path: Path) -> None:
    class Sealed(Exception):
        def __setattr__(self, name: str, value: object) -> None:
            raise TypeError(name)

    error = Sealed("it is down")
    app = _App(tmp_path, _reply(("pay", "c1")), error)
    assert app.turn() is error
    assert _said(error) == _STARTED + "pay [c1]."


def test_a_failed_document_names_the_calls_beside_the_error(tmp_path: Path) -> None:
    answer = H.LlmResponse(text="no document", finish_reason="stop")
    app = _App(tmp_path, _reply(("pay", "c1")), answer)
    with pytest.raises(H.HarnessError) as raised:
        app.runtime.send_structured(app.session, "go", {"type": "object"})
    assert _said(raised.value) == _STARTED + "pay [c1]."
    assert app.failures == [raised.value.code] == ["structured_unreadable"]


@pytest.mark.parametrize("asks", [False, True], ids=["free", "approved"])
@pytest.mark.parametrize("kind", _ERRORS)
def test_the_calls_of_a_turn_inside_a_tool_are_not_told_to_the_model(
    tmp_path: Path, kind: str, asks: bool
) -> None:
    failed = _ERRORS[kind]()
    inner = _App(tmp_path / "inner", _reply(("pay", "k1")), failed)

    def ask() -> Any:
        raise inner.turn() or AssertionError("the turn did not fail")

    app = _App(tmp_path / "outer", _reply(("ask", "c1")), _DONE, asks=asks, ask=ask)
    assert app.turn() is None
    assert _said(failed) == _STARTED + "pay [k1]."
    assert f"The tool failed: {failed}" in app.kept()
    assert "k1" not in app.kept()


def test_a_failed_subagent_is_named_as_the_one_call_it_was(tmp_path: Path) -> None:
    failed, down = H.HarnessError.run_not_permitted("closed"), OSError("it is down")
    child = H.Subagent("researcher", "Pays.", "build", H.RunBudget(4))
    inner = _App(tmp_path / "inner", _reply(("pay", "k1")), failed)
    harness = H.PrismHarness(
        drivers={"memory": H.MemorySessionStore, "files": lambda: inner.store},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    context = H.RunContext.root("root", H.RunBudget(20))

    def ask() -> Any:
        runner = H.SubagentRunner(harness, inner.runtime)
        return runner.tool(child, app.session, context, "root").handle({"task": "Pay"})

    app = _App(tmp_path / "outer", _reply(("researcher", "c1")), down, researcher=ask)
    assert app.turn() is down
    # The application reads the calls of the subagent in the child's own thread.
    assert _said(down) == _STARTED + "researcher [c1]."
    assert inner.failures == [_TOLD["an-error-of-the-harness"]]
    assert "The [researcher] subagent failed. Calls it made may have run." in app.kept()
    assert "k1" not in app.kept()


@pytest.mark.parametrize("case", _LIST["cases"], ids=lambda case: case["case"])
def test_the_sentence_is_the_one_every_language_writes(case: dict[str, Any]) -> None:
    calls = []
    for call in case["calls"]:
        call_id = call.get("id")
        if "id_utf16" in call:
            units = bytes.fromhex("".join(call["id_utf16"]))
            call_id = units.decode("utf-16-be", "surrogatepass")
        calls.append((call["name"], call_id))
    error = OSError("it is down")
    _name_the_started_calls(error, calls)
    assert _said(error) == case["line"]


def test_a_held_lock_says_that_nothing_was_done_under_it() -> None:
    waited = "Could not acquire the session lock within 5s. "
    held = waited + "Another worker is holding it, so nothing was done under the lock."
    unproven = (
        waited + "Its owner cannot be proved dead, so it was not taken over and nothing was done "
        "under the lock."
    )
    assert str(H.HarnessError.session_locked("a key", 5)) == held
    assert str(H.HarnessError.session_lock_owned(5, "running")) == held
    assert str(H.HarnessError.session_lock_owned(5, "unproven")) == unproven
