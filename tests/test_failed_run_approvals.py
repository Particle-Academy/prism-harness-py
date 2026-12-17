"""G-500, the widened design (PHP #181): an approval decided into a run that
ended failed never runs. Its run is the run that ASKED it (the step's run id)
or a run that took up resolving it (``resolves``, recorded durably before its
first approved call runs); ``ended: 'failed'`` is recorded on the run's durable
record. Fail closed: an asking run the record does not hold, and that is not
the current run, ends its approvals too. The record merges into a known run id
and keeps at most ONE pinned failed resolver per parked asking run. Top-level
and child sessions alike.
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
    ToolCallInput,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _record_in_run
from prism_harness.thread_rows import assistant_row

FAILED = "Not run: the run this call was approved in ended failed."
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
    registry = ToolRegistry()
    for name in NAMES:
        registry.register(_Probe(name, handlers))
    runtime = AgentRuntime(
        client=client,
        modes=modes,
        tools=registry,
        authorizer=authorizer,
        events=HarnessEvents(),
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
    return Rig(store, runtime, session, handlers, state)


def _failed_answers(rig: Rig) -> None:
    """bravo's grant is revoked, every call approved, and the write of the
    step's answers fails: alpha ran, and the run failed."""
    rig.state["granted"] = False
    rig.approve_all()
    rig.store.fault = lambda text: "Not run:" in text
    assert rig.resume() is not None
    rig.store.fault = None


def test_an_answers_write_that_fails_then_21_failing_resumes_then_recovery() -> None:
    rig = _rig()
    rig.state["granted"] = False
    rig.approve_all()
    rig.store.fault = lambda text: "Not run:" in text
    assert rig.resume() is not None
    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    for _ in range(21):
        rig.resume()
    assert rig.approvals() != []
    rig.store.fault = None
    rig.resume()

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert rig.results().get("charlie") == [FAILED]
    # Bounded: 20 kept, plus the parked asking run and its ONE failed resolver.
    assert len(rig.records()) <= 22


def test_a_top_level_run_that_failed_resolving_an_approval_ends_it_too() -> None:
    rig = _rig(child=False, revoked=None)
    rig.approve_all()
    # bravo's started row fails to record: alpha ran, the run fails, and bravo
    # and charlie are left approved and open.
    rig.store.fault = lambda text: '"harness_started": {"tool_call_id": "c-bravo"' in text
    assert rig.resume() is not None
    rig.store.fault = None
    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    rig.resume()

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert rig.results().get("charlie") == [FAILED]


def test_pre_upgrade_rows_a_step_naming_a_run_the_record_does_not_hold_is_refused() -> None:
    rig = _rig(revoked=None)
    # A later step, written in a run no record holds (an earlier release's).
    row = assistant_row(
        "",
        [ToolCallInput(id="u-alpha", name="alpha", arguments={})],
        {},
        [{"approval_id": "apr_old", "tool_call_id": "u-alpha", "arguments_format": 1}],
    )
    rig.resume("next")
    _record_in_run(rig.session().thread(), [row], "run-before-the-record")
    record_approval(rig.session(), "apr_old", True)
    before = rig.handlers["alpha"]
    rig.resume()

    assert rig.handlers["alpha"] == before
    assert FAILED in rig.results().get("alpha", [])


def test_a_lost_record_the_approvals_of_the_failed_run_still_never_run() -> None:
    rig = _rig()
    _failed_answers(rig)
    rig.store.forget(rig.key())
    rig.resume()

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


def test_a_removed_mark_the_failed_resolvers_started_rows_still_end_the_approvals() -> None:
    rig = _rig()
    _failed_answers(rig)
    stored = rig.store.get(rig.key()) or {}
    runs = {
        run: entry
        for run, entry in rig.records().items()
        if not (isinstance(entry, dict) and entry.get("ended") == "failed")
    }
    rig.store.put(rig.key(), {**stored, "runs": runs})
    rig.resume()

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


def test_a_new_run_reusing_the_failed_runs_id_keeps_its_failed_mark() -> None:
    rig = _rig()
    _failed_answers(rig)
    failed = next(
        run
        for run, entry in rig.records().items()
        if isinstance(entry, dict) and entry.get("ended") == "failed"
    )
    rig.session().begin_run(failed, "work", "anthropic", "m", "none", 0)

    assert rig.records()[failed].get("ended") == "failed"
    rig.resume()
    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


def test_a_forged_flood_of_failed_resolvers_stays_bounded() -> None:
    rig = _rig()
    stored = rig.store.get(rig.key()) or {}
    asked = next(iter(rig.records()))
    runs = dict(rig.records())
    for i in range(60):
        runs[f"forged-{i}"] = {
            "tree": "none",
            "depth": 0,
            "seq": 1,
            "ended": "failed",
            "resolves": asked,
        }
    rig.store.put(rig.key(), {"seq": int(stored.get("seq", 0)) + 1, "runs": runs})
    rig.session().begin_run("a-new-run", "work", "anthropic", "m", "none", 0)

    # The 20 newest runs, the parked asking run, and ONE pinned failed
    # resolver beyond them: never the 60.
    kept = rig.records()
    assert len(kept) <= 22
    assert asked in kept


@pytest.mark.skip(
    reason="PENDING on the reference (a3b10aa measures it): whether a call refused"
    " with FAILED_RUN_APPROVAL emits a tool_denied, and with which decided_by"
)
def test_failed_run_approval_emits_exactly_what_php_emits() -> None:
    raise AssertionError("pending the value from a3b10aa")
