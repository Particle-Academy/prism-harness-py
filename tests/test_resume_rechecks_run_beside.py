"""A resume after held tools settle never runs beside another turn.

A new message never runs beside a live turn: it is refused ``run_live``,
before the resume and during it. A resume that finds the session moved on
(by the time it would begin its run, or by the time it answers its step)
writes no run over another turn's, and leaves no internal name in a stored
value or an event.

Each condition the resume reads (the run's own rows, no call left without
an outcome, no earlier step left unanswered) is pinned twice: when it holds
before the resume takes the lease, and when it comes true after the resume
began. Store edits stand in for rows only an older writer leaves.

Entered where a host enters (send, complete_tool, cancel). Scripted fake
client, no network.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import pytest
from test_pending_tools import DOC, Script, World, Writer, calls, done
from test_resume_rechecks_run import _turns_entered

import prism_harness.runtime as runtime_module
from prism_harness import AgentRuntime, CancelOutcome
from prism_harness.attachments import admit_attachments
from prism_harness.events import RunFailed, RunStarted
from prism_harness.failures import harness_code

INTERNAL = "_ResumeMovedOn"


def _held(world: World, *script: Any) -> tuple[AgentRuntime, Writer, Script, str]:
    writer = Writer(deadline=1800)
    client = Script(calls(("c1", DOC)), *script)
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "write the doc")
    assert held.finish_reason == "awaiting_tool"
    return runtime, writer, client, held.run_id


def _stored_text(directory: str) -> str:
    found: list[str] = []
    for root, _, files in os.walk(directory):
        for name in files:
            with open(os.path.join(root, name), "rb") as handle:
                found.append(handle.read().decode("utf-8", "replace"))
    return "\n".join(found)


def _no_internal_name(world: World) -> None:
    assert INTERNAL not in _stored_text(world.directory)
    assert not any(INTERNAL in repr(event) for event in world.seen)


def _n1_holds_the_lease(
    world: World, runtime: AgentRuntime, monkeypatch: pytest.MonkeyPatch
) -> tuple[threading.Thread, threading.Event, dict[str, Any]]:
    """N1 takes the session's lease and is held inside its turn until
    released; it is then refused (a bad attachment) and drops the lease."""
    inside, go = threading.Event(), threading.Event()
    real = admit_attachments
    out: dict[str, Any] = {}

    def paused(prompt: str, content: Any) -> Any:
        if prompt == "n1":
            inside.set()
            assert go.wait(10)
            raise ValueError("refused attachment")
        return real(prompt, content)

    monkeypatch.setattr(runtime_module, "admit_attachments", paused)

    def n1() -> None:
        try:
            runtime.send(world.session, "n1")
        except Exception as failure:  # noqa: BLE001 - recorded for the assertion
            out["n1"] = failure

    worker = threading.Thread(target=n1)
    worker.start()
    assert inside.wait(10)
    return worker, go, out


def test_a_new_message_while_another_turn_holds_the_lease_never_runs_beside_the_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, done("resumed"))
    worker, go, out = _n1_holds_the_lease(world, runtime, monkeypatch)

    refused: list[BaseException] = []
    try:
        runtime.send(world.session, "n2 please echo")
    except Exception as failure:  # noqa: BLE001 - recorded for the assertion
        refused.append(failure)
    go.set()
    worker.join(10)
    assert isinstance(out["n1"], ValueError)
    assert len(refused) == 1 and harness_code(refused[0]) == "run_live"

    # With N1 gone and N2 refused, the settled run resumes as its own.
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")
    run = world.session.run()
    assert run is not None and run["status"] == "completed"
    assert not any(row.get("content") == "n2 please echo" for row in world.session.thread().rows())
    assert len(client.sent) == 2
    assert world.of(RunFailed) == []
    _no_internal_name(world)


def test_a_new_message_during_the_resume_never_runs_mid_resume() -> None:
    world = World("guarded")
    runtime, writer, _client, _ = _held(world, calls(("e2", "echo")), done("z"))
    original = runtime._resolve_approvals
    refused: list[BaseException] = []

    def hooked(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        if kwargs.get("resumes", args[10] if len(args) > 10 else None) is not None:
            other = threading.Thread(target=lambda: _send_into(runtime, world, refused))
            other.start()
            other.join(20)
        return out

    runtime._resolve_approvals = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert len(refused) == 1 and harness_code(refused[0]) == "run_live"
    assert world.results_for("e1") == []
    assert not any(row.get("content") == "n2 please echo" for row in world.session.thread().rows())
    assert world.of(RunFailed) == []
    _no_internal_name(world)


def _send_into(runtime: AgentRuntime, world: World, refused: list[BaseException]) -> None:
    try:
        runtime.send(world.session, "n2 please echo")
    except Exception as failure:  # noqa: BLE001 - recorded for the assertion
        refused.append(failure)


def test_a_turn_parked_inside_the_resumes_lease_keeps_its_run_slot() -> None:
    world = World("guarded")
    runtime, writer, _client, _ = _held(world, calls(("e1", "echo")), done("after"))
    original = runtime._run_turn
    parked: list[Any] = []

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        resume = args[4] if len(args) > 4 else kwargs.get("resume")
        if resume is not None and not parked:
            parked.append(runtime.send(world.session, "please echo"))
        return original(session, prompt, *args, **kwargs)

    runtime._run_turn = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    run = world.session.run()
    assert run is not None and run["id"] == parked[0].run_id
    assert [event.run_id for event in world.of(RunStarted)][-1] == parked[0].run_id
    assert world.of(RunFailed) == []
    _no_internal_name(world)
    assert runtime.cancel(world.session, parked[0].run_id) == CancelOutcome.OK


def test_a_resume_refused_once_it_began_names_only_a_public_code() -> None:
    world = World("chat")
    runtime, writer, client, held_run = _held(world, done("resumed"))
    original = runtime._resolve_approvals

    def hooked(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("resumes", args[10] if len(args) > 10 else None) is not None:
            world.session.thread().record(
                [{"type": "assistant", "content": "host text"}], run_id=held_run
            )
        return original(*args, **kwargs)

    runtime._resolve_approvals = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    failed = world.of(RunFailed)
    assert len(failed) == 1 and "run_live" in failed[0].failure
    assert len(client.sent) == 1
    _no_internal_name(world)


# -- each condition, before the lease and after the run began -----------------


def _thread_document(world: World) -> tuple[Any, str, dict[str, Any]]:
    thread = world.session.thread()
    store, key = thread._store, thread._key
    document = store.get(key)
    assert isinstance(document, dict)
    return store, key, json.loads(json.dumps(document))


def _open_call_in_the_held_step(world: World) -> None:
    """The held step's own row gains a gated call with no outcome."""
    store, key, document = _thread_document(world)
    for entry in document["messages"]:
        message = entry["message"]
        if message.get("type") == "assistant" and any(
            call.get("id") == "c1" for call in message.get("tool_calls") or []
        ):
            message["tool_calls"].append(
                {
                    "id": "x1",
                    "name": "echo",
                    "arguments": {"value": "x1"},
                    "result_id": None,
                    "reasoning_id": None,
                    "reasoning_summary": None,
                }
            )
    store.put(key, document)


def _earlier_step_left_open(world: World) -> None:
    """An earlier step of the run, before the held one, with a call that has
    no outcome: what the 0.5.x line could leave."""
    store, key, document = _thread_document(world)
    messages = document["messages"]
    first = messages[0]
    planted = {
        **first,
        "message": {
            "type": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "z1",
                    "name": "echo",
                    "arguments": {"value": "z1"},
                    "result_id": None,
                    "reasoning_id": None,
                    "reasoning_summary": None,
                }
            ],
            "additional_content": {},
            "tool_approval_requests": [],
        },
    }
    document["messages"] = [planted, *messages]
    store.put(key, document)


PLANTS = {"open_call": _open_call_in_the_held_step, "earlier_open": _earlier_step_left_open}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_a_condition_true_before_the_lease_keeps_the_resume_out(plant: str) -> None:
    world = World("guarded")
    runtime, writer, client, held_run = _held(world, calls(("e2", "echo")), done("resumed"))
    entered = _turns_entered(runtime)
    original = runtime._turn

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("resume") is not None:
            PLANTS[plant](world)
        return original(session, prompt, *args, **kwargs)

    runtime._turn = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert entered == []
    assert world.session.run_status(held_run) == "awaiting_tool"
    assert len(client.sent) == 1
    assert world.results_for("x1") == [] and world.results_for("z1") == []
    _no_internal_name(world)


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_a_condition_true_once_the_resume_began_answers_nothing(plant: str) -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, calls(("e2", "echo")), done("resumed"))
    original = runtime._resolve_approvals
    rows: list[int] = []

    def hooked(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("resumes", args[10] if len(args) > 10 else None) is not None:
            PLANTS[plant](world)
            rows.append(len(world.session.thread().rows()))
        return original(*args, **kwargs)

    runtime._resolve_approvals = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert len(world.session.thread().rows()) == rows[0]
    assert len(client.sent) == 1
    assert world.results_for("x1") == [] and world.results_for("z1") == []
    failed = world.of(RunFailed)
    assert len(failed) == 1 and harness_code_text(failed[0].failure) == "run_live"
    _no_internal_name(world)


def harness_code_text(failure: str) -> str | None:
    """The code a stored failure names, ``Class (code): ...``."""
    if "(" not in failure or ")" not in failure:
        return None
    return failure[failure.index("(") + 1 : failure.index(")")]


# -- the run begins only on the slot as stored -----------------------------------


def _run_trees(world: World) -> dict[str, Any]:
    session = world.session
    stored = session._durable.get(session._run_trees_key())
    runs = stored.get("runs") if isinstance(stored, dict) else None
    return dict(runs) if isinstance(runs, dict) else {}


def test_a_resume_that_moved_on_keeps_no_record_of_a_run_it_never_began() -> None:
    world = World("guarded")
    runtime, writer, _client, _ = _held(world, calls(("e1", "echo")), done("after"))
    original = runtime._run_turn
    trees: list[dict[str, Any]] = []

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        resume = args[4] if len(args) > 4 else kwargs.get("resume")
        if resume is not None and not trees:
            runtime.send(world.session, "please echo")
            trees.append(_run_trees(world))
        return original(session, prompt, *args, **kwargs)

    runtime._run_turn = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert _run_trees(world) == trees[0]


def test_a_slot_that_changes_as_the_resume_begins_is_never_written_over() -> None:
    world = World("guarded")
    runtime, writer, client, held_run = _held(world, done("resumed"))
    session = world.session
    remember = session._remember_run_tree
    failed: list[str] = []

    def remembered(run_id: str, member: dict[str, Any]) -> None:
        remember(run_id, member)
        if run_id != held_run and not failed:
            # After the resume read the slot, before its run is written:
            # another writer ends the held run.
            failed.append(run_id)
            session.fail_run(held_run, "reaped")

    session._remember_run_tree = remembered  # type: ignore[method-assign]
    runtime.complete_tool(session, writer.capabilities[0], "doc body")

    run = session.run()
    assert run is not None and run["id"] == held_run and run["status"] == "failed"
    assert world.of(RunStarted)[-1].run_id == held_run
    assert len(client.sent) == 1
    _no_internal_name(world)
