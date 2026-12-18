"""A long-lived Session object judges the run slot as STORED, never as cached.

A worker may hold one ``Session`` for a long time while other workers begin,
fail and finish runs on the same session. Whether a run that begins continues
the run the slot holds (and so may take up the approvals that run parked), and
whether a run id a stored step names may be begun again, is decided from the
slot as stored at that moment: a copy this object cached earlier never lets an
approval run that the stored state refuses.

Entered at the real seams: a person's ``record_approval``, then
``AgentRuntime.send`` with an empty prompt; and a host's ``begin_run``. A
turn reads the session as stored once it holds the run lease: a mode another
worker set meanwhile governs it, never the one this object read before.
"""

from __future__ import annotations

import tempfile
from typing import Any

import pytest
from test_r18_upgrade_from_0_5_4 import MODES, PARKED_RUN, THREAD_V054, Tool, _session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.stores.file import FileSessionStore
from prism_harness.thread_rows import pending_approval_ids


def _runtime(ran: list[Any]) -> AgentRuntime:
    return AgentRuntime(
        client=lambda request: LlmResponse(text="After resume.", finish_reason="stop"),
        modes=ModeRegistry(MODES),
        tools=ToolRegistry().register(Tool("echo", ran)).register(Tool("lookup", ran)),
        config={"provider": "openai", "model": "m"},
    )


def _parked(directory: str, record: bool) -> Session:
    """A step parked by an older worker, whose run slot still holds the
    parking run (``record``: and whose run record is kept). Returns a worker's
    Session object whose cached run slot is that parked run."""
    seed = _session(directory)
    seed.begin_run(PARKED_RUN, "lead", "openai", "m")
    FileSessionStore(directory).put(seed.thread()._key, THREAD_V054)
    if not record:
        FileSessionStore(directory).forget(seed._run_trees_key())
    worker = _session(directory)
    [approval] = pending_approval_ids(worker.thread().rows())
    record_approval(worker, approval, True)
    assert (worker.state().get("run") or {}).get("id") == PARKED_RUN
    return worker


def _approval_after_a_failed_run(stale_reader: bool) -> list[Any]:
    directory = tempfile.mkdtemp(prefix="prism-stale-session-")
    worker = _parked(directory, record=False)
    # Another worker: a run that began (continuing the parked run) and failed
    # before it took the approvals up.
    other = _session(directory)
    other.begin_run("run-y", "lead", "openai", "m")
    other.fail_run("run-y", "boom")
    reader = worker if stale_reader else _session(directory)
    ran: list[Any] = []
    _runtime(ran).send(reader, "")
    return ran


@pytest.mark.parametrize("stale_reader", [False, True], ids=["fresh session", "held session"])
def test_never_runs_an_approval_the_stored_run_slot_refuses(stale_reader: bool) -> None:
    assert _approval_after_a_failed_run(stale_reader) == []


@pytest.mark.parametrize("stale_reader", [False, True], ids=["fresh session", "held session"])
def test_never_begins_a_parked_run_again_once_the_stored_slot_holds_another_run(
    stale_reader: bool,
) -> None:
    directory = tempfile.mkdtemp(prefix="prism-stale-session-")
    worker = _parked(directory, record=True)
    other = _session(directory)
    other.begin_run("run-y", "lead", "openai", "m")
    other.complete_run("run-y", "stop")
    reader = worker if stale_reader else _session(directory)

    with pytest.raises(HarnessError) as raised:
        reader.begin_run(PARKED_RUN, "lead", "openai", "m")

    assert str(getattr(raised.value.code, "value", raised.value.code)) == "run_id_taken"
    assert (_session(directory).state().get("run") or {}).get("id") == "run-y"


def test_a_turn_runs_under_the_mode_stored_when_it_takes_the_run_lease() -> None:
    directory = tempfile.mkdtemp(prefix="prism-stale-session-")
    config: dict[str, Any] = dict(MODES)
    lead: dict[str, Any] = config["modes"]["lead"]
    open_mode = {**lead, "requires_approval": []}
    modes = ModeRegistry({**config, "modes": {"lead": lead, "open": open_mode}})
    held = _session(directory).using_mode("open")
    assert held.mode() == "open"
    # Another worker puts the session under a mode that gates the tool.
    assert _session(directory).mode() == "lead"
    requests = {"n": 0}

    def client(request: Any) -> LlmResponse:
        requests["n"] += 1
        if requests["n"] == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "echo", {"n": 1})],
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    ran: list[Any] = []
    runtime = AgentRuntime(
        client=client,
        modes=modes,
        tools=ToolRegistry().register(Tool("echo", ran)).register(Tool("lookup", ran)),
        config={"provider": "openai", "model": "m"},
    )

    runtime.send(held, "go")

    assert ran == []
    assert len(pending_approval_ids(_session(directory).thread().rows())) == 1


def test_a_held_session_reads_a_run_stored_failed_since_it_cached_the_slot() -> None:
    # At the runtime seam this is read under the step's lock, which drops the
    # cache; pinned here for a Session whose cache holds a newer slot.
    directory = tempfile.mkdtemp(prefix="prism-stale-session-")
    held = _session(directory).begin_run("run-y", "lead", "openai", "m")
    assert (held.state().get("run") or {}).get("id") == "run-y"
    store = FileSessionStore(directory)
    key = f"{held.key()}:ephemeral"
    stored = store.get(key) or {}
    store.put(key, {**stored, "run": {**stored["run"], "id": "run-x", "status": "failed"}})

    assert held.approvals_ended_failed("run-x") is True
