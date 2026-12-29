"""The mode of a subagent's session is the one it was started in until somebody switches it. A
switch counts from the next look before a call: made before the task of the start is stored or
after it, by a process that shares both stores or only the durable one, and also to a mode with
the name the session had before the start. The tools count their own runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_a_call_policy_is_asked_before_the_start import _NAMES
from test_a_mode_switched_elsewhere_for_other_agents import _Team

import prism_harness as H

_GONE = {name: f"Not run: {name} is not available to this run." for name in ["ship", "mail"]}


def _failing(*_: object, **__: object) -> Any:
    raise RuntimeError("closed")


def _started(team: _Team, before: str | None) -> None:
    """A start of the subagent, on a session that was in ``before``."""
    if before is not None:
        team.session().using_mode(before)
    team.go("go")


def _through(team: _Team, before: str | None) -> None:
    """The run, with a yes to each question it stops for."""
    _started(team, before)
    questions = [one for row in team.rows() for one in row.get("tool_approval_requests") or []]
    for question in questions:
        H.record_approval(team.session(), question["approval_id"], True)
    if questions:
        _started(team, before)


def _before_the_task(monkeypatch: pytest.MonkeyPatch, does: Any) -> None:
    original = H.AgentRuntime._record_task

    def record(self: Any, *given: Any, **named: Any) -> Any:
        does()
        return original(self, *given, **named)

    monkeypatch.setattr(H.AgentRuntime, "_record_task", record)


@pytest.mark.parametrize("before", [None, "without-ship"], ids=["no-mode-before", "same-name"])
@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("elsewhere", [True, False], ids=["durable-only", "both-stores"])
@pytest.mark.parametrize("when", ["before-the-task", "during-a-call", "mark-left"])
def test_a_switch_counts_from_the_next_look(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    elsewhere: bool,
    asks: bool,
    before: str | None,
) -> None:
    team = _Team(tmp_path, "subagent", "asks" if asks else "free")
    switched: list[str] = []

    def switch() -> None:
        switched.append("without-ship")
        team.session(elsewhere=elsewhere).using_mode("without-ship")

    if when == "before-the-task":
        _before_the_task(monkeypatch, switch)
    else:
        team.while_running = switch
    if when == "mark-left":
        monkeypatch.setattr(H.Session, "confirm_child_start", _failing)
    _through(team, before)

    assert switched != []
    assert team.ran == ["pay"]
    assert team.results() == {"pay": "pay done", **_GONE}


@pytest.mark.parametrize("before", [None, "without-ship"], ids=["no-mode-before", "mode-before"])
@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("confirmed", [True, False], ids=["control", "mark-left"])
def test_with_no_switch_every_call_runs_in_the_mode_of_the_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    confirmed: bool,
    asks: bool,
    before: str | None,
) -> None:
    mode = "asks" if asks else "free"
    team = _Team(tmp_path, "subagent", mode)
    if not confirmed:
        monkeypatch.setattr(H.Session, "confirm_child_start", _failing)
    _through(team, before)

    assert team.ran == _NAMES
    assert team.results() == {name: f"{name} done" for name in _NAMES}
    assert [team.session(elsewhere=one).mode() for one in (False, True)] == [mode, mode]


@pytest.mark.parametrize("before", [None, "without-ship"], ids=["no-mode-before", "mode-before"])
@pytest.mark.parametrize("undone", [True, False], ids=["undone", "mark-left"])
def test_a_start_whose_task_was_never_stored_changes_the_mode_for_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, undone: bool, before: str | None
) -> None:
    team = _Team(tmp_path, "subagent", "free")
    monkeypatch.setattr(H.AgentRuntime, "_record_task", _failing)
    if not undone:
        monkeypatch.setattr(H.Session, "undo_child_start", _failing)
    _started(team, before)

    assert team.ran == []
    assert [team.session(elsewhere=one).mode() for one in (False, True)] == [before, before]


@pytest.mark.parametrize("elsewhere", [True, False], ids=["durable-only", "both-stores"])
def test_a_failed_start_that_is_undone_leaves_a_switch_made_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, elsewhere: bool
) -> None:
    team = _Team(tmp_path, "subagent", "free")

    def switch_and_fail(*_: object, **__: object) -> Any:
        team.session(elsewhere=elsewhere).using_mode("without-ship")
        raise RuntimeError("closed")

    monkeypatch.setattr(H.AgentRuntime, "_record_task", switch_and_fail)
    _started(team, "asks")

    assert team.ran == []
    modes = [team.session(elsewhere=one).mode() for one in (False, True)]
    assert modes == ["without-ship", "without-ship"]
