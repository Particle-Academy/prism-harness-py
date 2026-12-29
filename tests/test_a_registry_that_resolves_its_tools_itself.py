"""An application's registry whose ``resolve_detailed`` takes the names and the session and no
keyword. It serves every run in which no tool has to be left out. Where one has to be, the
run ends before the model is asked and before any call.
"""

from __future__ import annotations

from typing import Any

import pytest
from delegating_desk import CHANGES, WORKER, Desk

import prism_harness as H


@pytest.fixture(autouse=True)
def own_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    original = H.ToolRegistry.resolve_detailed

    def own(self: H.ToolRegistry, names: Any, session: H.Session | None = None) -> Any:
        return original(self, names, session)

    monkeypatch.setattr(H.ToolRegistry, "resolve_detailed", own)


def test_it_serves_a_run_with_a_subagent_and_the_subagent_itself() -> None:
    desk = Desk(WORKER, CHANGES["not-declared"], calls=("turn", "research"))
    desk.switch = lambda: None  # type: ignore[method-assign]
    desk.ask_and_approve()
    desk.send("")

    assert desk.ran == ["turn", "look"]


def test_a_run_that_has_to_leave_a_subagent_out_ends_before_any_call() -> None:
    desk = Desk(WORKER, CHANGES["not-declared"], asks=False, calls=("look",))
    desk.switch()

    with pytest.raises(TypeError, match="absent"):
        desk.send("go")

    assert [desk.ran, desk.requests] == [[], []]


def test_it_serves_a_mode_that_names_only_other_tools() -> None:
    desk = Desk(WORKER, None, asks=False, calls=("look",), in_second={"tools": ["look"]})
    desk.switch()
    desk.send("go")

    assert desk.ran == ["look"]
