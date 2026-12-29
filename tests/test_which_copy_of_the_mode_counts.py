"""The mode has a short-lived copy and a kept one. A switch counts wherever it was made: by
another process with a memory of its own, by a worker of an earlier version, or just before the
short-lived copy went. A damaged kept entry is no mode at all. The tools count their own runs.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_a_call_policy_is_asked_before_the_start import _DONE, _NAMES, _App

import prism_harness as H

_ASKS = pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
_DURING = pytest.mark.parametrize("during", ["the-first-call", "the-second-policy"])
#: Who switched the mode, and what the run's own process holds of it.
_HOW = pytest.mark.parametrize(
    "how",
    [
        "same-process",
        "same-process-state-lost",
        "same-process-state-without-a-mode",
        "other-process",
        "earlier-version",
        "earlier-version-after-this-one",
        "stopped-before-the-second-write",
    ],
)
#: A stored document whose mode cannot be read, and the code it is refused with.
_NO_OBJECT = "unmappable_content"
_NO_MODE = "mode_not_configured"
_DAMAGED = pytest.mark.parametrize(
    ("document", "code"),
    [
        pytest.param({}, _NO_OBJECT, id="no-payload"),
        pytest.param({"payload": None}, _NO_OBJECT, id="payload-null"),
        pytest.param({"payload": 7}, _NO_OBJECT, id="payload-number"),
        pytest.param({"payload": ["build"]}, _NO_OBJECT, id="payload-list"),
        pytest.param({"payload": {}}, _NO_MODE, id="no-mode"),
        pytest.param({"payload": {"mode": None}}, _NO_MODE, id="mode-null"),
        pytest.param({"payload": {"mode": None, "forgotten": 1}}, _NO_MODE, id="no-real-mark"),
        pytest.param({"payload": {"mode": 1}}, _NO_MODE, id="mode-number"),
        pytest.param({"payload": {"mode": True}}, _NO_MODE, id="mode-true"),
        pytest.param({"payload": {"mode": ["build"]}}, _NO_MODE, id="mode-list"),
    ],
)


class _Talk:
    """A process with a run, in the mode "build", and the other places a mode can come from."""

    def __init__(self, folder: Path, asks: bool, mode: str | None = "build") -> None:
        self.app = _App(folder, "send", asks)
        self.asks = asks
        self.files = H.FileSessionStore(str(folder))
        memory = H.MemorySessionStore()
        self._elsewhere = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: self.files},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        if mode is not None:
            self.app.session().using_mode(mode)

    def other_process(self) -> H.Session:
        return self._elsewhere.for_(H.Participant("User", 1)).session("support")

    def go(self) -> Exception | None:
        return self.app.turn("" if self.asks else "go")

    def state(self) -> dict[str, Any]:
        session = self.app.session()
        return session._ephemeral.get(session._ephemeral_key()) or {}

    def put_state(self, state: dict[str, Any] | None) -> None:
        session = self.app.session()
        if state is None:
            session._ephemeral.forget(session._ephemeral_key())
        else:
            session._ephemeral.put(session._ephemeral_key(), state)

    def kept(self) -> dict[str, Any] | None:
        return self.files.get(self.app.session()._mode_key())

    def keep(self, entry: dict[str, Any] | None) -> None:
        key = self.app.session()._mode_key()
        if entry is None:
            self.files.forget(key)
        else:
            self.files.put(key, entry)

    def damage(self, document: dict[str, Any]) -> None:
        """Puts the document in the place of the kept mode's file."""
        key = self.app.session()._mode_key()
        self.files._path_for(key).write_text(json.dumps(document), "utf-8")

    def without_a_mode(self) -> dict[str, Any]:
        gone = ("mode", "mode_kept")
        return {name: value for name, value in self.state().items() if name not in gone}

    def switch(self, mode: str, how: str) -> None:
        if how == "other-process":
            self.other_process().using_mode(mode)
        elif how == "earlier-version":
            # It knows no kept copy and no second field.
            self.keep(None)
            self.put_state({**self.without_a_mode(), "mode": mode})
        elif how == "earlier-version-after-this-one":
            self.put_state({**self.state(), "mode": mode})
        elif how == "stopped-before-the-second-write":
            self.keep({"mode": mode})
        else:
            self.app.session().using_mode(mode)
        if how == "same-process-state-lost":
            self.put_state(None)
        elif how == "same-process-state-without-a-mode":
            self.put_state(self.without_a_mode())

    def meanwhile(self, during: str, does: Callable[[], object]) -> None:
        """While the first call runs, or while a policy is asked about the second."""

        def running(name: str) -> None:
            if (name, during) == ("pay", "the-first-call"):
                does()

        def says(name: str) -> bool:
            if (name, during) == ("ship", "the-second-policy"):
                does()
            return True

        self.app.while_running, self.app.says = running, says


@_HOW
def test_a_switch_before_a_turn_counts_and_stays(tmp_path: Path, how: str) -> None:
    talk = _Talk(tmp_path, asks=False)
    talk.switch("asks-a-person", how)
    assert talk.app.session().mode() == "asks-a-person"

    assert talk.go() is None
    assert (talk.app.ran, list(talk.app.approvals)) == ([], _NAMES)
    # The turn did not put the old mode back, and the switch outlives the state.
    assert talk.kept() == {"mode": "asks-a-person"}
    talk.put_state(None)
    assert talk.app.session().mode() == "asks-a-person"
    assert talk.other_process().mode() == "asks-a-person"


@_ASKS
@_HOW
@_DURING
def test_a_call_whose_tool_the_new_mode_does_not_have_does_not_run(
    tmp_path: Path, during: str, how: str, asks: bool
) -> None:
    talk = _Talk(tmp_path, asks)
    app = talk.app
    talk.meanwhile(during, lambda: talk.switch("without-ship", how))
    assert talk.go() is None

    assert (app.ran, app.started()) == (["pay"], ["pay"])
    gone = {name: f"Not run: {name} is not available to this run." for name in ["ship", "mail"]}
    assert app.results() == app.read() == {"pay": "pay done", **gone}


@_HOW
@_DURING
def test_a_free_call_the_new_mode_asks_about_does_not_run(
    tmp_path: Path, during: str, how: str
) -> None:
    talk = _Talk(tmp_path, asks=False)
    app = talk.app
    talk.meanwhile(during, lambda: talk.switch("asks-a-person", how))
    assert talk.go() is None

    assert app.ran == ["pay"]
    waits = {
        name: f"Not run: {name} now needs a person's approval. Call the tool again if it is "
        "still needed, and the person will be asked."
        for name in ["ship", "mail"]
    }
    assert app.results() == app.read() == {"pay": "pay done", **waits}


def test_known_limit_a_mode_an_earlier_version_stored_here_replaces_a_newer_switch_once(
    tmp_path: Path,
) -> None:
    # Documented: after the update, each process sets the mode of its sessions again.
    talk = _Talk(tmp_path, asks=False, mode=None)
    talk.put_state({"mode": "build"})
    talk.other_process().using_mode("asks-a-person")
    assert talk.app.session().mode() == "build"

    assert talk.go() is None
    assert talk.app.ran == _NAMES
    assert talk.kept() == {"mode": "build"}
    # From here on both copies belong together, and the next switch elsewhere is seen.
    talk.other_process().using_mode("asks-a-person")
    assert talk.app.session().mode() == "asks-a-person"


def test_a_mode_set_again_after_the_update_counts_over_what_an_earlier_version_stored(
    tmp_path: Path,
) -> None:
    talk = _Talk(tmp_path, asks=False, mode=None)
    talk.put_state({"mode": "build"})
    talk.other_process().using_mode("asks-a-person")
    talk.app.session().using_mode("asks-a-person")

    assert talk.go() is None
    assert (talk.app.ran, list(talk.app.approvals)) == ([], _NAMES)
    assert talk.kept() == {"mode": "asks-a-person"}


def test_a_session_object_that_read_the_mode_before_a_switch_reads_the_new_one(
    tmp_path: Path,
) -> None:
    talk = _Talk(tmp_path, asks=False)
    session = talk.app.session()
    assert (session.mode(), session.model()) == ("build", None)
    talk.other_process().using_mode("asks-a-person")

    assert session.mode() == "asks-a-person"


@pytest.mark.parametrize("state", ["lost", "both-fields-equal"])
@pytest.mark.parametrize("where", ["same-process", "other-process"])
def test_a_forgotten_mode_is_the_default_from_the_next_turn(
    tmp_path: Path, where: str, state: str
) -> None:
    talk = _Talk(tmp_path, asks=False)
    app = talk.app
    app._runtime._modes.set_default("asks-a-person")
    held = talk.state()
    (app.session() if where == "same-process" else talk.other_process()).forget()
    talk.put_state(None if state == "lost" else held)
    assert (app.session().mode(), talk.kept()) == (None, {"mode": None, "forgotten": True})

    assert talk.go() is None
    assert (app.ran, list(app.approvals)) == ([], _NAMES)
    assert talk.kept() == {"mode": None, "forgotten": True}


@pytest.mark.parametrize("where", ["same-process", "other-process"])
def test_a_mode_set_after_it_was_forgotten_counts(tmp_path: Path, where: str) -> None:
    talk = _Talk(tmp_path, asks=False)
    talk.other_process().forget()
    set_in = talk.app.session() if where == "same-process" else talk.other_process()
    set_in.using_mode("asks-a-person")

    assert (talk.app.session().mode(), talk.kept()) == ("asks-a-person", {"mode": "asks-a-person"})
    assert talk.go() is None
    assert (talk.app.ran, list(talk.app.approvals)) == ([], _NAMES)


def test_forget_without_a_kept_mode_still_reaches_a_process_that_holds_one(tmp_path: Path) -> None:
    talk = _Talk(tmp_path, asks=False)
    talk.keep(None)
    talk.other_process().forget()

    assert talk.kept() == {"mode": None, "forgotten": True}
    assert talk.app.session().mode() is None


@pytest.mark.parametrize("during", ["the-start", "the-first-call", "the-second-policy"])
def test_a_kept_mode_that_is_lost_does_not_free_a_call(tmp_path: Path, during: str) -> None:
    talk = _Talk(tmp_path, asks=False)
    app = talk.app

    def switch_and_lose() -> None:
        app.session().using_mode("asks-a-person")
        talk.keep(None)

    if during == "the-start":
        switch_and_lose()
    else:
        talk.meanwhile(during, switch_and_lose)
    assert talk.go() is None
    assert app.ran == ([] if during == "the-start" else ["pay"])

    # The next turn puts the entry back.
    talk.meanwhile("nothing", lambda: None)
    assert app.turn("next") is None
    assert talk.kept() == {"mode": "asks-a-person"}


@_ASKS
@_DURING
@pytest.mark.parametrize(
    "what",
    [
        "state-lost",
        "state-lost-mode-never-set",
        "kept-mode-lost",
        "forgotten",
        "forgotten-in-another-process",
        "nothing",
    ],
)
def test_control_without_a_switch_the_run_keeps_its_mode(
    tmp_path: Path, what: str, during: str, asks: bool
) -> None:
    never_set = what == "state-lost-mode-never-set"
    talk = _Talk(tmp_path, asks, None if never_set else "build")
    app = talk.app
    if not never_set:
        # The default differs from the run's mode, and has only the first tool.
        app._runtime._modes.set_default("without-ship")
    does: dict[str, Callable[[], object]] = {
        "kept-mode-lost": lambda: talk.keep(None),
        "forgotten": lambda: app.session().forget(),
        "forgotten-in-another-process": lambda: talk.other_process().forget(),
        "nothing": lambda: None,
    }
    talk.meanwhile(during, does.get(what, lambda: talk.put_state(None)))
    assert talk.go() is None

    assert (app.ran, app.results()) == (_NAMES, _DONE)
    gone = never_set or what.startswith("forgotten")
    assert app.session().mode() == (None if gone else "build")


@_ASKS
@_DAMAGED
@pytest.mark.parametrize("state", ["lost", "both-fields-equal"])
@pytest.mark.parametrize("during", ["the-start", "the-first-call", "the-second-policy"])
def test_a_damaged_entry_is_refused_whatever_modes_the_application_has(
    tmp_path: Path, during: str, state: str, document: dict[str, Any], code: str, asks: bool
) -> None:
    talk = _Talk(tmp_path, asks)
    app = talk.app
    payload = document.get("payload")
    name = payload.get("mode") if isinstance(payload, dict) else payload
    app._runtime._modes.register(str(name), {"tools": _NAMES})

    def damage() -> None:
        talk.damage(document)
        if state == "lost":
            talk.put_state(None)

    talk.meanwhile(during, damage)
    if during == "the-start":
        damage()
    asked = len(app.requests)
    error = talk.go()

    assert isinstance(error, H.HarnessError)
    assert error.code == code
    done = [] if during == "the-start" else ["pay"]
    assert (app.ran, app.started()) == (done, done)
    # An approved call waits for the next turn, and a free one is over.
    over = [] if asks or during == "the-start" else ["ship", "mail"]
    not_started = dict.fromkeys(over, "Not run: the call could not be started.")
    assert app.results() == {**{name: _DONE[name] for name in done}, **not_started}
    # A free call comes from the one request before it; an approved one needs none.
    assert len(app.requests) == asked + (0 if asks or during == "the-start" else 1)

    # Once the mode is set again, the approvals still count.
    talk.meanwhile("nothing", lambda: None)
    app.session().using_mode("build")
    assert app.session().mode() == "build"
    if asks:
        assert app.turn("") is None
        assert (app.ran, app.results()) == (_NAMES, _DONE)


@_DAMAGED
def test_a_damaged_entry_beside_a_mode_of_an_earlier_version_is_written_anew(
    tmp_path: Path, document: dict[str, Any], code: str
) -> None:
    talk = _Talk(tmp_path, asks=False)
    talk.put_state({**talk.without_a_mode(), "mode": "asks-a-person"})
    talk.damage(document)

    assert talk.go() is None
    assert (talk.app.ran, list(talk.app.approvals)) == ([], _NAMES)
    assert talk.kept() == {"mode": "asks-a-person"}


@_DAMAGED
def test_the_mode_of_a_session_with_a_damaged_entry_can_be_forgotten(
    tmp_path: Path, document: dict[str, Any], code: str
) -> None:
    talk = _Talk(tmp_path, asks=False)
    talk.damage(document)
    with pytest.raises(H.HarnessError) as refused:
        talk.app.session().mode()
    assert refused.value.code == code

    talk.app.session().forget()
    assert talk.app.session().mode() is None
    assert talk.go() is None
    assert talk.app.ran == _NAMES


def test_control_a_broken_entry_that_is_no_mode_is_missing_as_before(tmp_path: Path) -> None:
    files = H.FileSessionStore(str(tmp_path))
    for key in ("a:mode", "a:thread"):
        files.put(key, {"x": 1})
        files._path_for(key).write_text(json.dumps({"payload": 7}), "utf-8")

    assert files.get("a:thread") is None
    assert files.get("never-put:mode") is None
    with pytest.raises(H.HarnessError):
        files.get("a:mode")
    files.put("a:mode", {"mode": "x"}, ttl_seconds=-1)
    assert files.get("a:mode") is None


@pytest.mark.parametrize("name", ["None", "1"])
def test_control_a_mode_with_such_a_name_is_kept(tmp_path: Path, name: str) -> None:
    talk = _Talk(tmp_path, asks=False)
    app = talk.app
    app._runtime._modes.register(name, {"tools": _NAMES})
    app._runtime._modes.set_default("without-ship")
    app.session().using_mode(name)
    talk.put_state(None)

    assert app.session().mode() == name
    assert talk.go() is None
    assert (app.ran, app.results()) == (_NAMES, _DONE)
