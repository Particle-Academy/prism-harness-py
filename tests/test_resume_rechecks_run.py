"""A resume after held tools settle acts only on the run it settled.

complete_tool (and expire_pending_tools) settle under the session lock and
then resume the turn. Between the two another turn on the session can run.
The resume reads the run again under the lock: when the session's run is no
longer the one that settled, still waiting on its tools, it does nothing,
with nothing written and no model step. The other turn's rows, its parked
approvals included, are left exactly as that turn left them.

Entered where a host enters (send, decide, complete_tool,
expire_pending_tools); the other turn is placed in the gap with a hook on
the runtime's turn entry. Scripted fake client, no network.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import pytest
from test_pending_tools import DOC, Script, World, Writer, calls, done

from prism_harness import AgentRuntime
from prism_harness.events import RunStarted
from prism_harness.failures import harness_code
from prism_harness.session import _cancel_tree


def _approval_id(world: World, call_id: str) -> str:
    for row in world.session.thread().rows():
        for request in row.get("tool_approval_requests", []) or []:
            if request.get("tool_call_id") == call_id:
                return str(request["approval_id"])
    raise AssertionError(f"no approval request for {call_id}")


def _in_the_gap(runtime: AgentRuntime, action: Any) -> list[Any]:
    """Run ``action`` once, after the settle and before the resume's turn."""
    original = runtime._turn
    fired: list[Any] = []

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("resume") is not None and not fired:
            fired.append(action())
        return original(session, prompt, *args, **kwargs)

    runtime._turn = hooked  # type: ignore[method-assign]
    return fired


def _held(world: World, *script: Any) -> tuple[AgentRuntime, Writer, Script, str]:
    writer = Writer(deadline=1800)
    client = Script(calls(("c1", DOC)), *script)
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "write the doc")
    assert held.finish_reason == "awaiting_tool"
    return runtime, writer, client, held.run_id


def _responses(world: World) -> list[Any]:
    return [
        response
        for row in world.session.thread().rows()
        for response in (row.get("tool_approval_responses") or [])
    ]


def test_a_stale_resume_leaves_another_turns_undecided_approval_alone() -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, calls(("e1", "echo")), done("after"))
    fired = _in_the_gap(runtime, lambda: runtime.send(world.session, "please echo"))

    assert runtime.complete_tool(world.session, writer.capabilities[0], "doc body").value == "ok"

    parked = fired[0]
    assert parked.finish_reason == "awaiting_approval"
    rows_after = world.session.thread().rows()
    # Nothing answered the parked call, and no decision was invented.
    assert world.results_for("e1") == []
    assert _responses(world) == []
    # The other turn's run is still the session's run, parked; no model step.
    run = world.session.run()
    assert run is not None and run["id"] == parked.run_id and run["status"] == "running"
    assert len(client.sent) == 2
    assert writer.calls == 1
    # The completion itself stays recorded.
    assert world.results_for("c1") == ["doc body"]

    # A person's decision then acts as it would have: the call runs once.
    runtime.decide(world.session, _approval_id(world, "e1"), True)
    resumed = runtime.send(world.session, "")
    assert resumed.finish_reason == "stop"
    assert world.results_for("e1") == ["echoed:e1"]
    assert len(world.session.thread().rows()) > len(rows_after)


def test_a_stale_resume_does_not_act_on_another_turns_decision() -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, calls(("e1", "echo")), done("after"))

    def other_turn() -> Any:
        parked = runtime.send(world.session, "please echo")
        runtime.decide(world.session, _approval_id(world, "e1"), True)
        return parked

    fired = _in_the_gap(runtime, other_turn)
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    # The decided call waits for the resume of ITS run, not the stale one.
    assert world.results_for("e1") == []
    run = world.session.run()
    assert run is not None and run["id"] == fired[0].run_id
    assert len(client.sent) == 2

    runtime.send(world.session, "")
    assert world.results_for("e1") == ["echoed:e1"]
    assert writer.calls == 1


def test_a_stale_resume_after_expiry_also_does_nothing() -> None:
    world = World("guarded")
    runtime, _writer, client, _ = _held(world, calls(("e1", "echo")), done("after"))
    fired = _in_the_gap(runtime, lambda: runtime.send(world.session, "please echo"))
    world.clock.now += 3600

    assert runtime.expire_pending_tools(world.session) == 1

    assert fired[0].finish_reason == "awaiting_approval"
    assert world.results_for("e1") == []
    assert _responses(world) == []
    run = world.session.run()
    assert run is not None and run["id"] == fired[0].run_id
    assert len(client.sent) == 2


def test_with_nothing_in_the_gap_the_settled_run_still_resumes() -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, done("the doc is ready"))
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")
    run = world.session.run()
    assert run is not None and run["status"] == "completed"
    assert len(client.sent) == 2
    assert world.results_for("c1") == ["doc body"]


# -- while the resume holds the run lease -------------------------------------


def _beside(runtime: AgentRuntime, action: Any, *, thread: bool) -> list[Any]:
    """Run ``action`` once, after the resume took its lease and read the run
    again, before its turn acts: from another thread (a new message beside
    the lease) or nested in the resume's own context (sharing its lease)."""
    original = runtime._run_turn
    out: list[Any] = []

    def run() -> None:
        try:
            out.append(action())
        except Exception as failure:  # noqa: BLE001 - recorded for the assertion
            out.append(failure)

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        resume = args[4] if len(args) > 4 else kwargs.get("resume")
        if resume is not None and not out:
            if thread:
                worker = threading.Thread(target=run)
                worker.start()
                worker.join(20)
            else:
                run()
        return original(session, prompt, *args, **kwargs)

    runtime._run_turn = hooked  # type: ignore[method-assign]
    return out


def test_a_new_message_while_the_resume_holds_the_lease_is_refused() -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, done("resumed"))
    out = _beside(runtime, lambda: runtime.send(world.session, "please echo"), thread=True)

    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert len(out) == 1 and harness_code(out[0]) == "run_live"
    assert world.results_for("e1") == []
    assert _responses(world) == []
    assert not any(row.get("content") == "please echo" for row in world.session.thread().rows())
    run = world.session.run()
    assert run is not None and run["status"] == "completed"
    assert len(client.sent) == 2


def test_a_new_message_while_the_resume_holds_the_lease_is_refused_in_chat() -> None:
    world = World("chat")
    runtime, writer, client, _ = _held(
        world, calls(("e1", "echo")), done("beside done"), calls(("e2", "echo")), done("x")
    )
    out = _beside(runtime, lambda: runtime.send(world.session, "please echo"), thread=True)

    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert len(out) == 1 and harness_code(out[0]) == "run_live"
    # Only the resume's own continuation: one step that calls e1, then done.
    assert len(client.sent) == 3
    assert world.results_for("e1") == ["echoed:e1"]
    assert world.results_for("e2") == []


def test_a_resume_whose_step_another_turn_parked_answers_nothing() -> None:
    world = World("guarded")
    runtime, writer, client, _ = _held(world, calls(("e1", "echo")), done("after"))
    out = _beside(runtime, lambda: runtime.send(world.session, "please echo"), thread=False)

    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert out[0].finish_reason == "awaiting_approval"
    assert world.results_for("e1") == []
    assert _responses(world) == []
    assert len(client.sent) == 2

    runtime.decide(world.session, _approval_id(world, "e1"), True)
    runtime.send(world.session, "")
    assert world.results_for("e1") == ["echoed:e1"]


def test_a_resume_after_another_turn_finished_takes_no_model_step() -> None:
    world = World("chat")
    runtime, writer, client, _ = _held(
        world, calls(("e1", "echo")), done("beside done"), calls(("e2", "echo")), done("x")
    )
    out = _beside(runtime, lambda: runtime.send(world.session, "please echo"), thread=False)

    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert out[0].finish_reason == "stop"
    assert len(client.sent) == 3
    assert world.results_for("e1") == ["echoed:e1"]
    assert world.results_for("e2") == []


# -- each condition the resume reads under the lock ---------------------------


def _turns_entered(runtime: AgentRuntime) -> list[str]:
    original = runtime._run_turn
    entered: list[str] = []

    def counted(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        entered.append(prompt)
        return original(session, prompt, *args, **kwargs)

    runtime._run_turn = counted  # type: ignore[method-assign]
    return entered


def test_a_run_tree_cancelled_from_another_session_is_not_resumed() -> None:
    world = World("guarded")
    runtime, writer, client, held_run = _held(world, done("resumed"))
    entered = _turns_entered(runtime)
    run = world.session.run()
    assert run is not None
    tree = run["tree"]

    def cancel_tree() -> None:
        other = world.other_session()
        _cancel_tree(other._durable, tree, "2026-01-01T00:00:00+00:00")

    _in_the_gap(runtime, cancel_tree)
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    # The status as stored is still the waiting one; the cancel alone stops it.
    assert world.session.run_status(held_run) == "awaiting_tool"
    assert entered == []
    assert len(client.sent) == 1


def test_a_run_marked_failed_in_the_slot_is_not_resumed() -> None:
    world = World("guarded")
    runtime, writer, client, held_run = _held(world, done("resumed"))
    entered = _turns_entered(runtime)
    _in_the_gap(runtime, lambda: world.session.fail_run(held_run, "reaped"))

    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert world.session.run_status(held_run) == "failed"
    assert entered == []
    assert len(client.sent) == 1


def test_a_held_step_recorded_since_the_settle_is_not_resumed() -> None:
    world = World("guarded")
    runtime, writer, client, held_run = _held(world, done("resumed"))
    entered = _turns_entered(runtime)
    record = world.stored_record()
    assert record is not None
    _in_the_gap(runtime, lambda: world.session.put_pending_tool_record(record))

    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert world.session.run_status(held_run) == "awaiting_tool"
    assert world.session.pending_tool_record() is not None
    assert entered == []
    assert len(client.sent) == 1


def _stored_bytes(directory: str) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, directory)] = handle.read()
    return found


def test_a_new_message_refused_during_the_resume_writes_nothing_and_never_runs() -> None:
    world = World("chat")
    runtime, writer, client, _ = _held(world, calls(("e1", "echo")), done("resumed"))
    original = runtime._run_turn
    seen: dict[str, Any] = {}

    def hooked(session: Any, prompt: str, *args: Any, **kwargs: Any) -> Any:
        resume = args[4] if len(args) > 4 else kwargs.get("resume")
        if resume is not None and "refused" not in seen:
            before = _stored_bytes(world.directory)
            sent, started = len(client.sent), len(world.of(RunStarted))

            def other() -> None:
                try:
                    runtime.send(world.session, "please echo")
                    seen["refused"] = None
                except Exception as failure:  # noqa: BLE001 - recorded for the assertion
                    seen["refused"] = failure

            worker = threading.Thread(target=other)
            worker.start()
            worker.join(20)
            seen["same"] = _stored_bytes(world.directory) == before
            seen["sent"] = len(client.sent) - sent
            seen["started"] = len(world.of(RunStarted)) - started
        return original(session, prompt, *args, **kwargs)

    runtime._run_turn = hooked  # type: ignore[method-assign]
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert harness_code(seen["refused"]) == "run_live"
    assert seen["same"] is True
    assert seen["sent"] == 0 and seen["started"] == 0
    assert not any(row.get("content") == "please echo" for row in world.session.thread().rows())
    # The resume itself then ran its own continuation.
    assert world.results_for("e1") == ["echoed:e1"]
    assert len(client.sent) == 3


# -- rows a host records after the settled step --------------------------------

#: Rows a host records claiming the settled run: its run id, the harness's
#: own marks. Only the store's record of who wrote a row decides whose it is.
HOST_ROWS: dict[str, dict[str, Any]] = {
    "tool_step": {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "f1", "name": "echo", "arguments": {"value": "f1"}}],
        "tool_approval_requests": [],
        "harness": True,
    },
    "text": {
        "type": "assistant",
        "content": "host text",
        "tool_calls": [],
        "tool_approval_requests": [],
        "harness": True,
    },
    "result": {
        "type": "tool_result",
        "tool_results": [
            {
                "tool_call_id": "c1",
                "tool_name": DOC,
                "args": {"value": "c1"},
                "result": "host result",
                "tool_call_result_id": None,
                "artifacts": [],
            }
        ],
        "tool_approval_responses": [],
        "harness": True,
    },
}


def _host_row_world() -> tuple[World, AgentRuntime, Writer, Script, str]:
    world = World("chat")
    runtime, writer, client, held_run = _held(world, done("resumed"))
    return world, runtime, writer, client, held_run


@pytest.mark.parametrize("kind", sorted(HOST_ROWS))
def test_a_host_row_after_the_settled_step_is_not_resumed(kind: str) -> None:
    world, runtime, writer, client, held_run = _host_row_world()
    entered = _turns_entered(runtime)
    rows: list[int] = []

    def host_writes() -> None:
        world.session.thread().record([HOST_ROWS[kind]], run_id=held_run)
        rows.append(len(world.session.thread().rows()))

    _in_the_gap(runtime, host_writes)
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert entered == []
    assert len(client.sent) == 1
    assert len(world.session.thread().rows()) == rows[0]
    assert world.session.run_status(held_run) == "awaiting_tool"
    assert world.results_for("f1") == []


@pytest.mark.parametrize("kind", sorted(HOST_ROWS))
def test_a_host_row_recorded_once_the_resume_holds_the_lease_is_not_resumed(kind: str) -> None:
    world, runtime, writer, client, held_run = _host_row_world()
    rows: list[int] = []

    def host_writes() -> None:
        world.session.thread().record([HOST_ROWS[kind]], run_id=held_run)
        rows.append(len(world.session.thread().rows()))

    _beside(runtime, host_writes, thread=False)
    runtime.complete_tool(world.session, writer.capabilities[0], "doc body")

    assert len(client.sent) == 1
    assert len(world.session.thread().rows()) == rows[0]
    assert world.results_for("f1") == []
