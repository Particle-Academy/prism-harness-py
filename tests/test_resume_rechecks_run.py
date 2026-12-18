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

from typing import Any

from test_pending_tools import DOC, Script, World, Writer, calls, done

from prism_harness import AgentRuntime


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
