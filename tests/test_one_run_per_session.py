"""One running turn per session.

A new message sent to a session while another turn on it is live (its run
lease unexpired) is refused ``run_live``: no row, no run, no model call, and
the store as it was. A turn nested inside the live run (a tool's own send on
the same session) shares that run's lease and is not refused; a send on
another session (a child's) is its own session's turn. Once the live turn
ends, a new message is taken as before.

Entered where a host enters (send, complete_tool). Scripted fake client, no
network.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from test_pending_tools import Echo, Script, World, Writer, calls, done

from prism_harness import AgentRuntime, LlmRequest, LlmResponse, ModeRegistry, ToolRegistry
from prism_harness.failures import harness_code

OPEN = ModeRegistry(
    {
        "default": "open",
        "modes": {"open": {"system_prompt": "", "tools": ["nested", "echo"], "max_steps": 6}},
    }
)


def _stored_bytes(directory: str) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, directory)] = handle.read()
    return found


class Paused:
    """A scripted client whose FIRST step waits until released."""

    def __init__(self, *responses: LlmResponse) -> None:
        self.script = Script(*responses)
        self.inside, self.go = threading.Event(), threading.Event()

    @property
    def sent(self) -> list[LlmRequest]:
        return self.script.sent

    def __call__(self, request: LlmRequest) -> LlmResponse:
        if not self.script.sent:
            self.inside.set()
            assert self.go.wait(10)
        return self.script(request)


def _live_turn(
    world: World, client: Paused
) -> tuple[AgentRuntime, threading.Thread, dict[str, Any]]:
    runtime = world.runtime(client, Writer())  # type: ignore[arg-type]
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["response"] = runtime.send(world.session, "first")
        except Exception as failure:  # noqa: BLE001 - recorded for the assertion
            out["error"] = failure

    worker = threading.Thread(target=run)
    worker.start()
    assert client.inside.wait(10)
    return runtime, worker, out


def test_a_new_message_while_a_turn_is_live_is_refused_and_writes_nothing() -> None:
    world = World("chat")
    client = Paused(done("first answer"), done("second answer"))
    runtime, worker, out = _live_turn(world, client)
    before = _stored_bytes(world.directory)
    started = len(world.seen)

    refused: list[BaseException] = []
    try:
        runtime.send(world.session, "second")
    except Exception as failure:  # noqa: BLE001 - recorded for the assertion
        refused.append(failure)

    assert len(refused) == 1 and harness_code(refused[0]) == "run_live"
    assert _stored_bytes(world.directory) == before
    assert len(world.seen) == started
    assert len(client.sent) == 0

    client.go.set()
    worker.join(20)
    assert out["response"].text == "first answer"
    assert not any(row.get("content") == "second" for row in world.session.thread().rows())
    assert len(client.sent) == 1


def test_a_new_message_from_another_runtime_while_a_turn_is_live_is_refused() -> None:
    world = World("chat")
    client = Paused(done("first answer"))
    _, worker, out = _live_turn(world, client)
    other = world.runtime(Script(done("other")), Writer())

    refused: list[BaseException] = []
    try:
        other.send(world.session, "second")
    except Exception as failure:  # noqa: BLE001 - recorded for the assertion
        refused.append(failure)

    client.go.set()
    worker.join(20)
    assert len(refused) == 1 and harness_code(refused[0]) == "run_live"
    assert out["response"].text == "first answer"


def test_once_the_live_turn_ends_a_new_message_is_taken() -> None:
    world = World("chat")
    client = Paused(done("first answer"), done("second answer"))
    runtime, worker, _ = _live_turn(world, client)
    client.go.set()
    worker.join(20)

    assert runtime.send(world.session, "second").text == "second answer"


class SendsOnItsSession:
    """A tool that sends on the session its run is on, from inside the run."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.runtime: AgentRuntime | None = None
        self.answers: list[str] = []

    @property
    def name(self) -> str:
        return "nested"

    def handle(self, args: dict[str, Any]) -> Any:
        assert self.runtime is not None
        self.answers.append(self.runtime.send(self.world.session, "from the tool").text)
        return "sent"


def test_a_send_nested_inside_the_live_run_shares_its_lease_and_is_taken() -> None:
    world = World("chat")
    tool = SendsOnItsSession(world)
    client = Script(calls(("n1", "nested")), done("inner answer"), done("outer answer"))
    registry = ToolRegistry().register(Echo()).register(tool)
    runtime = AgentRuntime(client=client, modes=OPEN, tools=registry, events=world.events)
    tool.runtime = runtime
    world.session.using_mode("open")

    response = runtime.send(world.session, "go")

    assert tool.answers == ["inner answer"]
    assert world.results_for("n1") == ["sent"]
    assert response.text == "outer answer"
