"""A resume after held tools settle never runs beside another turn.

A new message that entered beside another turn's live lease holds no lease
of its own. The resume of a settled step is refused while such a turn is in
flight, and a resume that finds the session moved on (by the time it would
begin its run, or by the time it answers its step) writes no run over
another turn's, and leaves no internal name in a stored value or an event.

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


class _TwoMessages:
    """N1 takes the lease and is held inside its turn; N2 enters beside it
    and is held too; N1 is then refused (a bad attachment) and drops the
    lease. N2 is released by ``release()``."""

    def __init__(self, world: World, runtime: AgentRuntime, monkeypatch: pytest.MonkeyPatch):
        self.world, self.runtime = world, runtime
        self.n1_in, self.n1_go, self.n2_in, self.n2_go = (threading.Event() for _ in range(4))
        self.result: dict[str, Any] = {}
        real = admit_attachments

        def paused(prompt: str, content: Any) -> Any:
            if prompt == "n1":
                self.n1_in.set()
                assert self.n1_go.wait(10)
                raise ValueError("refused attachment")
            if prompt == "n2 please echo":
                self.n2_in.set()
                assert self.n2_go.wait(10)
            return real(prompt, content)

        monkeypatch.setattr(runtime_module, "admit_attachments", paused)
        self.t1 = threading.Thread(target=self._send, args=("n1",))
        self.t2 = threading.Thread(target=self._send, args=("n2 please echo",))

    def _send(self, prompt: str) -> None:
        try:
            self.result[prompt] = self.runtime.send(self.world.session, prompt)
        except Exception as failure:  # noqa: BLE001 - recorded for the assertion
            self.result[prompt] = failure

    def start(self) -> None:
        self.t1.start()
        assert self.n1_in.wait(10)
        self.t2.start()
        assert self.n2_in.wait(10)
        self.n1_go.set()
        self.t1.join(10)

    def release(self) -> None:
        self.n2_go.set()
        self.t2.join(20)


def _assert_n2_stands(world: World, runtime: AgentRuntime, client: Script, n2: Any) -> None:
    assert n2.finish_reason == "awaiting_approval"
    run = world.session.run()
    assert run is not None and run["id"] == n2.run_id and run["status"] == "running"
    assert world.results_for("e1") == []
    assert [event.run_id for event in world.of(RunFailed)] == []
    # The held c1 step and N2's own step: no model step of a resume.
    assert len(client.sent) == 2
    _no_internal_name(world)
    assert runtime.cancel(world.session, n2.run_id) == CancelOutcome.OK


def test_a_new_message_waiting_beside_another_turn_keeps_the_resume_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, calls(("e1", "echo")), done("x"), done("y"))
    two = _TwoMessages(world, runtime, monkeypatch)
    two.start()
    original = runtime._run_turn

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        resume = args[4] if len(args) > 4 else kwargs.get("resume")
        if resume is not None and not two.n2_go.is_set():
            two.release()
        return original(session, prompt, *args, **kwargs)

    runtime._run_turn = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")
    two.release()

    assert isinstance(two.result["n1"], ValueError)
    _assert_n2_stands(world, runtime, client, two.result["n2 please echo"])


def test_a_new_message_waiting_beside_another_turn_never_runs_mid_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(
        world, calls(("e1", "echo")), calls(("e2", "echo")), done("z"), done("zz")
    )
    two = _TwoMessages(world, runtime, monkeypatch)
    two.start()
    original = runtime._resolve_approvals

    def hooked(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        if kwargs.get("resumes", args[10] if len(args) > 10 else None) is not None:
            two.release()
        return out

    runtime._resolve_approvals = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")
    two.release()

    assert world.results_for("e2") == []
    _assert_n2_stands(world, runtime, client, two.result["n2 please echo"])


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
