"""An approval decided into a run that ended failed never runs, and neither
does one whose run cannot be accounted for (the reference's final design).
Its run is the run that ASKED it (the runtime-written step's run id) or a run
that took up resolving it (``resolves`` on the resolver, ``resolved_by`` on the
asking run, recorded durably before its first approved call runs);
``ended: 'failed'`` is recorded on the run's durable record. Backstop: an
asking run with no record is refused unless the resuming run provably
continues it (``continues``, the run the slot held when that run had
stopped), and a run another run already took up is refused. The record merges
into a known run id and keeps ONE pinned failed resolver per parked asking
run, the newest. Top-level and child sessions alike; no tool_denied for either
refusal. Test names mirror the reference's ChildCallRevocationTest.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessEvents,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    SubagentRunner,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)

FAILED = "Not run: the run this call was approved in ended failed."
UNACCOUNTED = "Not run: the run this call was approved in cannot be accounted for."
NAMES = ["alpha", "bravo", "charlie"]


class FaultyStore(FileSessionStore):
    """A file store whose writes fail while ``fault`` matches their text."""

    fault: Callable[[str], bool] | None = None
    faults = 0

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if self.fault is not None and self.fault(json.dumps(payload)):
            self.faults += 1
            raise OSError("store fault")
        super().put(key, payload, ttl_seconds)


class _Probe:
    def __init__(self, name: str, handlers: dict[str, int]) -> None:
        self.name = name
        self._handlers = handlers

    def handle(self, args: dict[str, Any]) -> Any:
        self._handlers[self.name] += 1
        return "ran:" + self.name


@dataclass
class Rig:
    store: FaultyStore
    runtime: AgentRuntime
    session: Callable[[], Session]
    handlers: dict[str, int] = field(default_factory=lambda: dict.fromkeys(NAMES, 0))
    state: dict[str, Any] = field(default_factory=dict)
    seen: list[Any] = field(default_factory=list)

    def approvals(self) -> list[str]:
        rows = [entry.message for entry in self.session().thread().messages()]
        parked: dict[str, Any] = next(
            (row for row in reversed(rows) if row.get("tool_approval_requests")), {}
        )
        return [request["approval_id"] for request in parked.get("tool_approval_requests", [])]

    def approve_all(self) -> None:
        for approval in self.approvals():
            record_approval(self.session(), approval, True)

    def resume(self, prompt: str = "") -> BaseException | None:
        try:
            self.runtime.send(self.session(), prompt)
        except Exception as error:  # noqa: BLE001 - the fault or the refusal
            return error
        return None

    def key(self) -> str:
        return f"{self.session().key()}:run-trees"

    def records(self) -> dict[str, Any]:
        runs = (self.store.get(self.key()) or {}).get("runs")
        return runs if isinstance(runs, dict) else {}

    def results(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for entry in self.session().thread().messages():
            for result in entry.message.get("tool_results") or []:
                out.setdefault(result["tool_name"], []).append(result["result"])
        return out


def _rig(child: bool = True, revoked: str | None = "bravo") -> Rig:
    handlers = dict.fromkeys(NAMES, 0)
    state: dict[str, Any] = {"granted": True, "requests": 0}

    def client(_request: Any) -> LlmResponse:
        state["requests"] += 1
        if state["requests"] == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(f"c-{name}", name, {}) for name in NAMES],
            )
        return LlmResponse(text="done", finish_reason="stop")

    modes = ModeRegistry(
        {
            "default": "lead",
            "modes": {
                "lead": {
                    "system_prompt": "Lead.",
                    "tools": NAMES,
                    "max_steps": 40,
                    "requires_approval": NAMES,
                    "subagents": {"worker": {"mode": "work", "max_steps": 30}},
                },
                "work": {
                    "system_prompt": "Work.",
                    "tools": NAMES,
                    "max_steps": 30,
                    "requires_approval": NAMES,
                },
            },
        }
    )
    authorizer = ToolAuthorizer(
        enabled=True,
        offer=lambda session, tool: True,
        call=lambda session, tool, args: tool.name != revoked or bool(state["granted"]),
    )
    store = FaultyStore(tempfile.mkdtemp(prefix="g500w-"))
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: store},
        stores={"ephemeral": "files", "durable": "files"},
    )
    seen: list[Any] = []
    events = HarnessEvents()
    events.listen(seen.append)
    registry = ToolRegistry()
    for name in NAMES:
        registry.register(_Probe(name, handlers))
    runtime = AgentRuntime(
        client=client,
        modes=modes,
        tools=registry,
        authorizer=authorizer,
        events=events,
    )
    parent = harness.for_(Participant("User", 1)).session("support")
    parent.using_mode("lead").using_provider("anthropic").using_model("m")
    subagent = modes.resolve("lead").subagents["worker"]

    def session() -> Session:
        if not child:
            return harness.for_(parent.participant).session("support")
        return harness.for_(parent.participant).session(subagent.scope_under(parent.scope))

    if child:
        SubagentRunner(harness, runtime).run(
            subagent, parent, RunContext.root("root", RunBudget(40)), "root", "go"
        )
    else:
        runtime.send(parent, "go")
    return Rig(store, runtime, session, handlers, state, seen)


def _edit_record(rig: Rig, edit: Callable[[dict[str, Any]], dict[str, Any] | None]) -> None:
    """The run record, edited by ``edit`` (None removes it)."""
    stored = rig.store.get(rig.key()) or {}
    edited = edit(json.loads(json.dumps(stored)))
    if edited is None:
        rig.store.forget(rig.key())
    else:
        rig.store.put(rig.key(), edited)


def _failed(
    rig: Rig, resumes: int = 0, before_decide: Callable[[str], None] | None = None
) -> tuple[str, str]:
    """The child's refusal fails with its answers unrecorded (bravo revoked;
    alpha ran), then ``resumes`` more failing resumes. ``before_decide`` runs
    at the park. Returns the asking and the failed run ids."""
    asked = (rig.session().run() or {})["id"]
    if before_decide is not None:
        before_decide(asked)
    rig.state["granted"] = False
    rig.approve_all()
    rig.store.fault = lambda text: "Not run:" in text
    assert rig.resume() is not None
    run = rig.session().run() or {}
    assert run.get("status") == "failed"
    for _ in range(resumes):
        rig.resume()
    rig.store.fault = None
    return asked, run["id"]


def _last_results(rig: Rig) -> dict[str, str]:
    return {name: results[-1] for name, results in rig.results().items()}


def _continued(rig: Rig) -> list[Any]:
    """Continue once; the tool_denied events of that turn."""
    mark = len(rig.seen)
    rig.resume()
    return [event for event in rig.seen[mark:] if event.type == "tool_denied"]


@pytest.mark.parametrize("prompt", ["", "next"], ids=["continue", "new message"])
def test_never_runs_an_approval_decided_into_a_run_that_ended_failed_even_when_its_answers_were_not_recorded(
    prompt: str,
) -> None:
    rig = _rig()
    _failed(rig)
    rig.resume(prompt)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


def test_never_runs_an_approval_decided_into_a_failed_run_after_more_runs_than_the_run_record_keeps() -> (
    None
):
    rig = _rig()
    _failed(rig, 21)
    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert rig.approvals() != []
    rig.resume()

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


def _runs(stored: dict[str, Any]) -> dict[str, Any]:
    runs = stored.get("runs")
    assert isinstance(runs, dict)
    return runs


def _lost(stored: dict[str, Any], asked: str, failed: str) -> dict[str, Any] | None:
    return None


def _asked_and_failed_gone(stored: dict[str, Any], asked: str, failed: str) -> dict[str, Any]:
    _runs(stored).pop(asked, None)
    _runs(stored).pop(failed, None)
    return stored


def _failed_gone(stored: dict[str, Any], asked: str, failed: str) -> dict[str, Any]:
    _runs(stored).pop(failed, None)
    return stored


def _failed_mark_removed(stored: dict[str, Any], asked: str, failed: str) -> dict[str, Any]:
    _runs(stored)[failed].pop("ended", None)
    return stored


def _pre_upgrade(stored: dict[str, Any], asked: str, failed: str) -> dict[str, Any]:
    for entry in _runs(stored).values():
        entry.pop("ended", None)
        entry.pop("resolves", None)
    return stored


@pytest.mark.parametrize(
    "edit",
    [_lost, _asked_and_failed_gone, _failed_gone, _failed_mark_removed, _pre_upgrade],
    ids=[
        "lost record",  # Q2
        "trimmed: the asking and the failed run gone",
        "trimmed: the failed run gone",
        "removed failed mark",
        "pre-upgrade rows: no ended or resolves anywhere",  # Q1
    ],
)
def test_never_runs_an_approval_whose_run_record_was_lost_trimmed_or_edited(
    edit: Callable[[dict[str, Any], str, str], dict[str, Any] | None],
) -> None:
    rig = _rig()
    asked, failed = _failed(rig)
    _edit_record(rig, lambda stored: edit(stored, asked, failed))
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert _last_results(rig).get("charlie") in (FAILED, UNACCOUNTED)


def test_never_runs_an_approval_once_the_failed_run_id_is_begun_again_q3() -> None:
    rig = _rig()
    _asked, failed = _failed(rig)
    rig.session().begin_run(failed, "work", "anthropic", "m", "none", 0)

    # The entry is merged, never replaced: its marks survive.
    assert rig.records()[failed].get("ended") == "failed"
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


@pytest.mark.parametrize(
    "drop_all", [False, True], ids=["its own entry missing", "no record at all"]
)
def test_still_resumes_the_current_parked_run_when_it_never_had_a_run_record(
    drop_all: bool,
) -> None:
    rig = _rig(revoked=None)
    asked = (rig.session().run() or {})["id"]

    def edit(stored: dict[str, Any]) -> dict[str, Any] | None:
        # Written before the run record existed.
        if drop_all:
            return None
        _runs(stored).pop(asked, None)
        return stored

    _edit_record(rig, edit)
    rig.approve_all()

    assert rig.resume() is None
    assert rig.handlers == {"alpha": 1, "bravo": 1, "charlie": 1}


def test_refuses_a_parked_run_that_never_had_a_run_record_once_the_run_resuming_it_does_not_continue_it() -> (
    None
):
    rig = _rig()

    def drop(asked: str) -> None:
        def edit(stored: dict[str, Any]) -> dict[str, Any]:
            _runs(stored).pop(asked, None)
            return stored

        _edit_record(rig, edit)

    asked, failed = _failed(rig, 0, drop)
    _edit_record(rig, lambda stored: _asked_and_failed_gone(stored, asked, failed))
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert _last_results(rig).get("charlie") == UNACCOUNTED


def test_emits_no_tool_denied_for_a_call_it_ends_as_approved_into_a_failed_run() -> None:
    rig = _rig()
    _failed(rig)
    denied = _continued(rig)

    # Pinned, as the reference: the call reads FAILED_RUN_APPROVAL, and no
    # tool_denied is emitted for it.
    assert _last_results(rig).get("charlie") == FAILED
    assert denied == []


def test_keeps_the_pinned_runs_bounded_however_many_failed_resumes_follow() -> None:
    rig = _rig()
    asked, failed = _failed(rig, 25)
    runs = rig.records()
    resolvers = [run for run, entry in runs.items() if "resolves" in entry]

    # Refused resumes never become resolvers: the asking run and the one run
    # that took its approvals up are all that outlive the newest twenty.
    assert resolvers == [failed]
    assert len(runs) <= 22
    assert asked in runs


def test_keeps_one_pinned_failed_resolver_per_parked_run_under_a_forged_flood_q5() -> None:
    rig = _rig()
    asked, _failed_run = _failed(rig)
    for i in range(100):
        rig.session().begin_run(f"forge_{i}", "work", "anthropic", "m", "none", 0)
        rig.session().fail_run(f"forge_{i}", "x")
        rig.session().remember_resolving(f"forge_{i}", asked)
    rig.session().begin_run("run_after_forge", "work", "anthropic", "m", "none", 0)
    runs = rig.records()
    failed_resolvers = [
        entry for entry in runs.values() if entry.get("ended") == "failed" and "resolves" in entry
    ]
    old = [run for run in runs if not run.startswith("forge_") and run != "run_after_forge"]

    # The newest twenty, the parked asking run, and one pinned resolver.
    assert len(runs) <= 22
    assert asked in runs
    assert len(failed_resolvers) <= 21
    assert old == [asked]


def test_ends_a_top_level_approval_with_a_run_that_failed_resolving_it_q7() -> None:
    rig = _rig(child=False, revoked=None)
    rig.approve_all()
    # bravo's started row fails to record: alpha ran, and the resuming run
    # ends failed with bravo and charlie approved and open.
    rig.store.fault = lambda text: '"harness_started": {"tool_call_id": "c-bravo"' in text
    assert rig.resume() is not None
    rig.store.fault = None
    rig.resume()

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert _last_results(rig).get("charlie") == FAILED
