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
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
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
from prism_harness.thread import ThreadMessage
from prism_harness.thread_rows import assistant_row, offer_digest, pending_approval_ids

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


PARK_MARK = "harness_park_mark"
UNSUPPLIED = "harness_unsupplied"


def _edit_step(
    rig: Rig, edit: Callable[[dict[str, Any]], dict[str, Any]], session: Session | None = None
) -> None:
    """Edit the stored payload of the paused step row in place."""
    key = f"{(session or rig.session()).key()}:thread"
    stored = rig.store.get(key) or {}
    entries = stored.get("messages") or []
    for entry in reversed(entries):
        if entry["message"].get("tool_approval_requests"):
            entry["message"] = edit(json.loads(json.dumps(entry["message"])))
            rig.store.put(key, stored)
            return
    raise AssertionError("No parked step row.")


def _legacy(message: dict[str, Any]) -> dict[str, Any]:
    """A step written before the park mark and its stamp existed."""
    message.pop(PARK_MARK, None)
    message.pop(UNSUPPLIED, None)
    return message


def _step_row(session: Session) -> ThreadMessage:
    for entry in reversed(session.thread().messages()):
        if entry.message.get("tool_approval_requests"):
            return entry
    raise AssertionError("No parked step row.")


def _assert_marked(store: FileSessionStore, session: Session) -> None:
    """A session's paused step carries a mark, and its parking run's record the same one."""
    step = _step_row(session)
    mark = step.message.get(PARK_MARK)
    runs = (store.get(f"{session.key()}:run-trees") or {}).get("runs") or {}

    assert step.written_by_harness
    assert isinstance(mark, str) and re.fullmatch("[0-9a-f]{32}", mark)
    assert step.run_id is not None
    assert runs[step.run_id].get("park_mark") == mark
    assert runs[step.run_id].get("park_offer") == offer_digest(step.message)


# Pinned against the PHP reference: the same input gives the same hex in every
# port (sorted object keys, no whitespace, slashes and non-ASCII unescaped,
# SHA-256 lowercase hex).
@pytest.mark.parametrize(
    ("message", "digest"),
    [
        (
            {
                "harness_unsupplied": [{"tool_call_id": "c1", "approval_id": None}],
                "harness_tool_names": ["alpha"],
            },
            "664d5ccb117b3c4f087ad0a40fa7d09298ec36952235b1749e48d8e75d69834b",
        ),
        ({}, "95cb9b4f84ceff132cc7a875d8c192bf4997016a939ee64141c1fd628c0e8738"),
        (
            {
                "harness_unsupplied": [{"tool_call_id": "c/2", "approval_id": "apr_1"}],
                "harness_tool_names": ["pr\u00e9/vue", "\u30c4\u30fc\u30eb"],
            },
            "83c50755d5661ab9c4ab59fcfe73cd4c4a0f9a4f466f381100c0af7828b686f8",
        ),
        # An empty object encodes as the reference's decoded array, and U+2028
        # stays escaped as PHP escapes it.
        (
            {"harness_unsupplied": {}, "harness_tool_names": ["a\u2028b"]},
            "10d050a79110920d27d8c128a83056d66aaa06206f410ea3bbe77f5e2feb3f1a",
        ),
        # A record PHP cannot encode (a lone surrogate) has no digest.
        ({"harness_tool_names": ["\ud800"]}, ""),
    ],
)
def test_the_offer_digest_matches_the_reference(message: dict[str, Any], digest: str) -> None:
    assert offer_digest(message) == digest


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
    # A stored step names the failed run: its id is never begun again, so its
    # record keeps its marks.
    with pytest.raises(HarnessError) as refused:
        rig.session().begin_run(failed, "work", "anthropic", "m", "none", 0)
    assert refused.value.code == "run_id_taken"
    assert rig.records()[failed].get("ended") == "failed"
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


@pytest.mark.parametrize(
    "drop_all", [False, True], ids=["its own entry missing", "no record at all"]
)
def test_still_resumes_a_legacy_parked_run_that_never_had_a_run_record(
    drop_all: bool,
) -> None:
    rig = _rig(revoked=None)
    asked = (rig.session().run() or {})["id"]
    # Written before the run record and the park mark existed.
    _edit_step(rig, _legacy)

    def edit(stored: dict[str, Any]) -> dict[str, Any] | None:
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
        # A legacy step: written before the park mark existed.
        _edit_step(rig, _legacy)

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


# The park mark. The run's own park carries a fresh mark in its step row and in
# the parking run's durable record. A step this build parked resumes only when
# the asking run's record carries the same mark.


def test_r5b_never_runs_a_consumed_approval_after_the_record_is_lost_and_the_asking_run_id_is_begun_again() -> (
    None
):
    rig = _rig()
    asked, _failed_run = _failed(rig)
    _edit_record(rig, lambda stored: None)

    # A run id a stored step names is never begun again.
    with pytest.raises(HarnessError) as refused:
        rig.session().begin_run(asked, "work", "anthropic", "m", "none", 0)
    assert refused.value.code == "run_id_taken"
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


@pytest.mark.parametrize(
    "entry",
    [
        {"tree": "none", "depth": 0, "seq": 1},
        {"tree": "none", "depth": 0, "seq": 1, "park_mark": "0" * 32},
    ],
    ids=["bare entry", "another mark"],
)
def test_r5b_never_runs_a_consumed_approval_from_an_asking_run_record_recreated_without_its_park_mark(
    entry: dict[str, Any],
) -> None:
    rig = _rig()
    asked, _failed_run = _failed(rig)
    # The store loses the record, and something writes the asking run's entry
    # back without the step's mark.
    _edit_record(rig, lambda stored: {"seq": 1, "runs": {asked: entry}})
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}
    assert _last_results(rig).get("charlie") == UNACCOUNTED


def test_r5b_never_recreates_a_lost_asking_run_record_from_the_step_mark() -> None:
    rig = _rig()
    asked, _failed_run = _failed(rig)
    mark = _step_row(rig.session()).message.get(PARK_MARK)
    assert isinstance(mark, str)
    _edit_record(rig, lambda stored: None)

    _caller_remembers(rig.session(), asked, mark, "")
    assert asked not in rig.records()
    _continued(rig)

    assert rig.handlers == {"alpha": 1, "bravo": 0, "charlie": 0}


def test_refuses_a_step_this_build_parked_once_the_asking_run_lost_its_record_even_when_the_resume_continues_it() -> (
    None
):
    rig = _rig(revoked=None)
    asked = (rig.session().run() or {})["id"]

    def edit(stored: dict[str, Any]) -> dict[str, Any]:
        _runs(stored).pop(asked, None)
        return stored

    _edit_record(rig, edit)
    rig.approve_all()
    rig.resume()

    assert rig.handlers == {"alpha": 0, "bravo": 0, "charlie": 0}
    assert _last_results(rig).get("alpha") == UNACCOUNTED


def _code(error: BaseException | None) -> str | None:
    if not isinstance(error, HarnessError):
        return None
    return str(getattr(error.code, "value", error.code))


def test_refuses_a_step_this_build_parked_whose_mark_was_removed_even_with_its_record_intact() -> (
    None
):
    rig = _rig(revoked=None)
    step = _step_row(rig.session())
    assert isinstance(step.message.get(UNSUPPLIED), list)
    # The stamp says this build parked it, so a missing mark is never legacy.
    _edit_step(rig, lambda message: {k: v for k, v in message.items() if k != PARK_MARK})
    rig.approve_all()
    rig.resume()

    assert rig.handlers == {"alpha": 0, "bravo": 0, "charlie": 0}
    assert _last_results(rig).get("alpha") == UNACCOUNTED


def test_refuses_a_marked_step_that_lost_its_stamp_as_tampered_never_as_legacy() -> None:
    rig = _rig(revoked=None)
    _edit_step(rig, lambda message: {k: v for k, v in message.items() if k != UNSUPPLIED})
    rig.approve_all()
    error = rig.resume()

    assert _code(error) == "offer_probe_required"
    assert rig.handlers == {"alpha": 0, "bravo": 0, "charlie": 0}


def test_refuses_a_marked_step_that_lost_its_stamp_and_its_park_record_writing_nothing() -> None:
    rig = _rig(revoked=None)
    _edit_step(rig, lambda message: {k: v for k, v in message.items() if k != UNSUPPLIED})
    # No park record left to compare the step against: only the step itself
    # says it was edited.
    _edit_record(rig, lambda stored: None)
    rig.approve_all()
    before = [entry.message for entry in rig.session().thread().messages()]
    error = rig.resume()

    assert _code(error) == "offer_probe_required"
    assert rig.handlers == {"alpha": 0, "bravo": 0, "charlie": 0}
    assert [entry.message for entry in rig.session().thread().messages()] == before


def test_refuses_a_marked_step_whose_offer_record_no_longer_matches_the_parking_write() -> None:
    rig = _rig(revoked=None)
    step = _step_row(rig.session())
    names = step.message.get("harness_tool_names")
    assert isinstance(names, list) and len(names) > 1
    # The offer record edited after the park; the mark and the stamp kept.
    _edit_step(rig, lambda message: {**message, "harness_tool_names": names[:1]})
    rig.approve_all()
    error = rig.resume()

    assert _code(error) == "offer_probe_required"
    assert rig.handlers == {"alpha": 0, "bravo": 0, "charlie": 0}


# No public method writes a park record from values a caller passes: the mark
# and the offer digest come only from the write that parked.


def _caller_remembers(session: Session, run_id: str, mark: str, offer: str) -> None:
    """A caller passing its own values to the park-record method."""
    remember: Callable[..., None] = session.remember_park_mark
    try:
        remember(run_id, mark, offer)
    except TypeError:
        pass


def test_d9_never_lets_a_caller_rewrite_the_offer_digest_of_a_run_it_continues() -> None:
    rig = _rig(revoked=None)
    step = _step_row(rig.session())
    asked = step.run_id
    assert asked is not None
    edited = {**step.message, "harness_tool_names": ["alpha"]}
    _edit_step(rig, lambda message: dict(edited))

    session = rig.session()
    session.begin_run(asked, "work", "anthropic", "m", "none", 0)
    _caller_remembers(session, asked, str(step.message[PARK_MARK]), offer_digest(edited))
    session.complete_run(asked, "tool_calls")

    assert rig.records()[asked].get("park_offer") != offer_digest(edited)
    assert rig.records()[asked].get("park_offer") == offer_digest(step.message)


def test_s7_never_lets_a_caller_restore_a_lost_park_record_with_the_rows_own_mark_and_digest() -> (
    None
):
    rig = _rig(revoked=None)
    step = _step_row(rig.session())
    asked = step.run_id
    assert asked is not None

    def drop(stored: dict[str, Any]) -> dict[str, Any]:
        _runs(stored).pop(asked, None)
        return stored

    _edit_record(rig, drop)
    session = rig.session()
    session.begin_run(asked, "work", "anthropic", "m", "none", 0)
    _caller_remembers(session, asked, str(step.message[PARK_MARK]), offer_digest(step.message))
    session.complete_run(asked, "tool_calls")
    rig.approve_all()
    rig.resume()

    assert rig.handlers == {"alpha": 0, "bravo": 0, "charlie": 0}
    assert rig.records()[asked].get("park_mark") is None


def test_never_lets_a_host_driven_begin_of_a_parked_run_change_its_park_record() -> None:
    rig = _rig(revoked=None)
    asked = _step_row(rig.session()).run_id
    assert asked is not None
    before = rig.records()[asked]
    _edit_step(rig, lambda message: {**message, "harness_tool_names": ["alpha"]})

    session = rig.session()
    session.begin_run(asked, "work", "anthropic", "m", "none", 0)
    session.complete_run(asked, "tool_calls")
    after = rig.records()[asked]

    assert [after.get("park_mark"), after.get("park_offer")] == [
        before.get("park_mark"),
        before.get("park_offer"),
    ]


def _top_rig(calls: Callable[[int], list[str]]) -> tuple[AgentRuntime, FileSessionStore, Session]:
    """A top-level session in mode ``top`` (alpha and bravo gated); request n asks ``calls(n)``."""
    count = {"n": 0}

    def client(_request: Any) -> LlmResponse:
        count["n"] += 1
        names = calls(count["n"])
        if not names:
            return LlmResponse(text="done", finish_reason="stop")
        return LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall(f"{name}_{count['n']}", name, {}) for name in names],
        )

    modes = ModeRegistry(
        {
            "default": "top",
            "modes": {
                "top": {
                    "system_prompt": "Top.",
                    "tools": ["alpha", "bravo"],
                    "max_steps": 30,
                    "requires_approval": ["alpha", "bravo"],
                }
            },
        }
    )
    registry = ToolRegistry()
    handlers = {"alpha": 0, "bravo": 0}
    for name in ("alpha", "bravo"):
        registry.register(_Probe(name, handlers))
    runtime = AgentRuntime(client=client, modes=modes, tools=registry)
    store = FileSessionStore(tempfile.mkdtemp(prefix="g500pm-"))
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: store},
        stores={"ephemeral": "files", "durable": "files"},
        # Registered, so a step the host records is stored with the record of
        # what the runtime supplies, and an approval on it can be resumed.
        runtime=runtime,
    )
    session = harness.for_(Participant("User", 2)).session("top").using_mode("top")
    return runtime, store, session


def _pending(session: Session) -> list[str]:
    return pending_approval_ids(session.thread().rows())


@pytest.mark.parametrize(
    "path",
    ["runtime park", "host-step park", "subagent child", "re-park after partial decisions"],
)
def test_writes_the_park_mark_on_every_park_path(path: str) -> None:
    if path == "subagent child":
        rig = _rig(revoked=None)
        _assert_marked(rig.store, rig.session())
        return
    runtime, store, session = _top_rig(
        (lambda n: ["alpha"])
        if path == "host-step park"
        else (lambda n: ["alpha", "bravo"] if n == 1 else ["bravo"])
    )
    if path == "host-step park":
        # A host step with a pending approval: the runtime's resume parks again.
        session.thread().record(
            [
                {"type": "user", "content": "hi"},
                assistant_row(
                    "",
                    [ToolCallInput(id="call_h", name="alpha", arguments={})],
                    {},
                    [{"approval_id": "apr_h", "tool_call_id": "call_h", "arguments_format": 1}],
                ),
            ]
        )
        record_approval(session, "apr_h", True)
        runtime.send(session, "")
        assert len(_pending(session)) == 1
        _assert_marked(store, session)
        return
    runtime.send(session, "go")
    _assert_marked(store, session)
    if path == "re-park after partial decisions":
        first = _pending(session)[0]
        # One of the two decided: the resume answers the other, and its own
        # model step parks again, under the resuming run.
        record_approval(session, first, True)
        runtime.send(session, "")
        assert len(_pending(session)) == 1
        _assert_marked(store, session)


def test_a_host_written_step_carries_no_park_mark_and_a_host_cannot_give_it_one() -> None:
    _runtime, _store, session = _top_rig(lambda n: [])
    row = assistant_row(
        "",
        [ToolCallInput(id="call_h", name="alpha", arguments={})],
        {},
        [{"approval_id": "apr_h", "tool_call_id": "call_h", "arguments_format": 1}],
    )
    row[PARK_MARK] = "f" * 32
    session.thread().record([{"type": "user", "content": "hi"}, row], "run_" + "1" * 24)

    step = _step_row(session)
    assert not step.written_by_harness
    assert PARK_MARK not in step.message
