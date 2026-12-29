"""A yes to a call of a subagent is a yes to that subagent as it was declared when the person
was asked. In a turn whose mode declares another one under the name, or none, it starts
nothing. The tool of the subagent counts its own runs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from delegating_desk import AGENT, CHANGES, NOT_OFFERED, WORKER, Desk

import prism_harness as H

_KEY = "harness_asked_subagents"
_BOTH = pytest.mark.parametrize("agent", [None, AGENT], ids=["general", "named-agent"])


@_BOTH
@pytest.mark.parametrize("kind", ["factory", "fixed"])
@pytest.mark.parametrize("change", CHANGES)
def test_a_yes_starts_only_the_subagent_the_person_was_asked_about(
    change: str, kind: str, agent: str | None
) -> None:
    desk = Desk(WORKER, CHANGES[change], kind=kind, agent=agent)
    desk.ask_and_approve()
    desk.switch()

    assert desk.send("").text == "done"
    same = change == "same"
    assert desk.ran == (["look"] if same else [])
    assert (desk.results()["research"] == NOT_OFFERED) is not same
    # The call is ended: the conversation goes on, and going back starts nothing.
    assert desk.send("next").text == "done"
    desk.session().using_mode("first")
    assert desk.send("").text == "done"
    assert desk.ran == (["look"] if same else [])


@pytest.mark.parametrize("first", [WORKER, None], ids=["asked-for-a-subagent", "asked-for-a-tool"])
@pytest.mark.parametrize("second", [WORKER, None], ids=["now-a-subagent", "now-a-tool"])
def test_a_yes_to_a_tool_is_none_to_a_subagent_of_its_name(
    first: dict[str, Any] | None, second: dict[str, Any] | None
) -> None:
    desk = Desk(first, second, kind="tool")
    desk.ask_and_approve()
    desk.switch()
    desk.send("")

    assert desk.ran == (["research"] if first == second else [])
    assert desk.results()["research"] == ("research done" if first == second else NOT_OFFERED)


def test_the_step_stores_the_whole_declaration_of_what_it_asks_about() -> None:
    desk = Desk({**WORKER, "max_seconds": 1.5}, calls=("research", "look"))
    desk.ask_and_approve()
    step = desk.session().thread().rows()[1]
    assert step[_KEY] == [
        {
            "tool": "research",
            "subagent": {
                "description": "Looks something up.",
                "mode": "worker",
                "max_steps": 8,
                "max_cost_usd": None,
                "max_seconds": 1.5,
                "max_output_tokens_per_call": None,
                "max_tool_calls": None,
                "scope": "research",
                "provider": None,
                "model": None,
                "agent": None,
                "inherit_session_model": False,
            },
        },
        {"tool": "look", "subagent": None},
    ]
    # No model reads it.
    desk.send("")
    assert _KEY not in str([request.messages for request in desk.requests])


def _entry(change: Callable[[dict[str, Any]], object]) -> Callable[[list[Any]], object]:
    def changed(asked: list[Any]) -> object:
        change(asked[0])
        return asked

    return changed


_STORED: dict[str, tuple[Callable[[list[Any]], object], int]] = {
    "as-it-was": (lambda asked: asked, 1),
    "other-order": (_entry(lambda e: e.update(subagent=dict(reversed(e["subagent"].items())))), 1),
    "a-number-of-equal-value": (_entry(lambda e: e["subagent"].update(max_steps=8.0)), 1),
    "no-list": (lambda asked: {"research": asked[0]["subagent"]}, 0),
    "nothing": (lambda _: None, 0),
    "no-entry": (lambda _: [], 0),
    "an-entry-that-is-none": (lambda asked: [*asked, "look"], 0),
    "twice": (lambda asked: asked * 2, 0),
    "not-written": (_entry(lambda e: e.update(subagent=False)), 0),
    "no-subagent": (_entry(lambda e: e.update(subagent=None)), 0),
    "nothing-said": (_entry(lambda e: e.pop("subagent")), 0),
    "a-field-less": (_entry(lambda e: e["subagent"].pop("agent")), 0),
    "a-field-more": (_entry(lambda e: e["subagent"].update(more=None)), 0),
    "a-number-as-text": (_entry(lambda e: e["subagent"].update(max_steps="8")), 0),
    "a-number-for-a-bool": (_entry(lambda e: e["subagent"].update(inherit_session_model=0)), 0),
}


@pytest.mark.parametrize("stored", _STORED)
def test_what_was_asked_about_is_compared_as_data_and_must_be_readable(stored: str) -> None:
    change, runs = _STORED[stored]
    desk = Desk()
    desk.ask_and_approve()
    desk.change_the_step(lambda step: step.update({_KEY: change(step[_KEY])}))
    desk.send("")

    assert len(desk.ran) == runs
    assert (desk.results()["research"] == NOT_OFFERED) is (runs == 0)


@pytest.mark.parametrize(
    ("then", "runs"), [("same-mode", 1), ("switched", 0), ("run-forgotten", 0)]
)
def test_a_step_of_an_earlier_version_counts_only_in_the_mode_its_run_is_stored_with(
    then: str, runs: int
) -> None:
    desk = Desk()
    desk.ask_and_approve()
    desk.change_the_step(lambda step: step.pop(_KEY))
    if then == "switched":
        desk.switch()
    if then == "run-forgotten":
        desk.memory.forget(desk.session()._ephemeral_key())
    desk.send("")

    assert len(desk.ran) == runs
    assert (desk.results()["research"] == NOT_OFFERED) is (runs == 0)


@pytest.mark.parametrize("claimed", [False, True], ids=["plain", "with-a-claim"])
@pytest.mark.parametrize(("then", "runs"), [("same-mode", 1), ("switched", 0)])
def test_a_step_without_a_mark_counts_as_stored_without_the_declaration(
    then: str, runs: int, claimed: bool
) -> None:
    desk = Desk()
    desk.ask_and_approve()
    thread = desk.session().thread()
    stored = thread._store.get(thread.key)
    assert stored is not None
    for entry in stored["messages"]:
        if entry["message"].get("tool_approval_requests"):
            del entry["harness"]
            if not claimed:
                del entry["message"][_KEY]
    thread._store.put(thread.key, stored)
    if then == "switched":
        desk.switch()
    desk.send("")

    assert len(desk.ran) == runs


def test_a_tool_no_mode_has_a_subagent_for_runs_from_such_a_step_in_every_mode() -> None:
    desk = Desk(None, None, kind="tool")
    desk.ask_and_approve()
    desk.change_the_step(lambda step: step.pop(_KEY))
    desk.switch()
    desk.send("")
    assert desk.ran == ["research"]


@pytest.mark.parametrize("claimed", [False, True], ids=["plain", "with-a-claim"])
def test_a_yes_to_a_step_the_application_recorded_starts_as_before(claimed: bool) -> None:
    desk = Desk(WORKER, CHANGES["other-steps"])
    call = {"id": "call-1", "name": "research", "arguments": {"task": "Look."}}
    asked = {"approval_id": "apr_1", "tool_call_id": "call-1", "arguments_format": 1}
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": [call],
        "tool_approval_requests": [asked],
        **({_KEY: [{"tool": "research", "subagent": None}]} if claimed else {}),
    }
    desk.session().thread().record([{"type": "user", "content": "please"}, step])
    H.record_approval(desk.session(), "apr_1", True)
    desk.switch()
    desk.send("")
    assert desk.ran == ["look"]
