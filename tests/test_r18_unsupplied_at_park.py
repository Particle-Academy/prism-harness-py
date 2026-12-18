"""An approval binds to the tool supplied when its call was parked.

A call the runtime parked for a person's approval while nothing supplied its
tool (the mode lists every tool, and the model called one no source gave
it) never runs, not even once a person approves it and the tool is
registered later: the resume answers it "Tool call was not run because its
tool is not offered" and runs no handler. Whether a tool was supplied is
what the parked step's own stored offer says, written in the same leased
write as the step, and read only on a step the harness wrote. A new message
is accepted and supersedes the step, as for any parked step.

A step with no stored offer (an older worker's, or a host's) fails closed
only when the tool is not supplied at the resume; supplied, it keeps the
rule it had.

Entered at the real seams: ``AgentRuntime.send``, ``record_approval`` and
``thread().record`` as a host.
"""

from __future__ import annotations

import json
import tempfile
from typing import Any

import pytest
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)

NOT_OFFERED = "Tool call was not run because its tool is not offered"
SUPERSEDED = "Tool call was not run because a later step replaced it"

MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {"m": {"tools": ["*"], "max_steps": 4, "requires_approval": ["lookup"]}},
    }
)


class _World:
    def __init__(self) -> None:
        directory = tempfile.mkdtemp(prefix="prism-g493-")
        self.directory = directory
        self.harness = PrismHarness(
            drivers={"files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "files", "durable": "files"},
        )
        self.counts: dict[str, int] = {}

    def session(self) -> Any:
        return self.harness.for_(Participant("User", 1)).session("g493")

    def served(self, *names: str) -> Any:
        """The session as a host holds it through a harness that registers
        the runtime serving it (a parking write needs it, round 18)."""
        harness = PrismHarness(
            drivers={"files": lambda: FileSessionStore(self.directory)},
            stores={"ephemeral": "files", "durable": "files"},
            runtime=self.runtime(*names),
        )
        return harness.for_(Participant("User", 1)).session("g493")

    def runtime(self, *names: str, parks: bool = False) -> AgentRuntime:
        """``parks``: the model's first answer calls ``lookup``."""
        call = LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("c1", "lookup", {"q": 1})],
        )
        replies = iter(
            [*([call] if parks else []), *[LlmResponse(text="ok", finish_reason="stop")] * 4]
        )
        tools = ToolRegistry()
        for name in names:
            tools.register(CountingTool(name, self.counts))
        return AgentRuntime(client=lambda request: next(replies), modes=MODES, tools=tools)

    def park(self, *names: str) -> str:
        """The model calls ``lookup``; the run parks it for a person."""
        session = self.session().using_mode("m").using_provider("openai").using_model("x")
        response = self.runtime(*names, parks=True).send(session, "go")
        assert response.finish_reason == "awaiting_approval"
        return str(response.pending_approvals[0].id)

    def outcomes(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for row in self.session().thread().rows():
            if row.get("type") == "tool_result":
                for entry in row.get("tool_results", []):
                    found.setdefault(entry["tool_call_id"], []).append(entry["result"])
        return found


def test_a_call_parked_while_its_tool_was_unsupplied_never_runs_once_it_is_supplied() -> None:
    world = _World()
    approval = world.park("echo")
    record_approval(world.session(), approval, True)

    world.runtime("echo", "lookup").send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_OFFERED]}


def test_a_new_message_is_accepted_and_supersedes_the_unsupplied_call() -> None:
    world = _World()
    approval = world.park("echo")
    record_approval(world.session(), approval, True)

    response = world.runtime("echo", "lookup").send(world.session(), "Something else.")

    assert response.finish_reason == "stop"
    assert world.counts == {}
    assert world.outcomes() == {"c1": [SUPERSEDED]}


def test_a_host_row_claiming_the_tool_was_supplied_does_not_make_the_call_runnable() -> None:
    world = _World()
    approval = world.park("echo")
    parked = next(
        e.message for e in world.session().thread().messages() if e.message.get("tool_calls")
    )
    # A host copies the parked step, claiming an offer that includes lookup.
    world.served("echo", "lookup").thread().record(
        [{**json.loads(json.dumps(parked)), "harness_tool_names": ["echo", "lookup"]}]
    )
    record_approval(world.session(), approval, True)

    world.runtime("echo", "lookup").send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_OFFERED]}


def test_a_lapsed_parker_writes_no_step_and_so_no_offer() -> None:
    world = _World()
    session = world.session().using_mode("m").using_provider("openai").using_model("x")
    store = session.thread()._store
    lease_key = f"{session.key()}:lease"
    locks = session._lock_store
    fired: list[bool] = []

    for name in ("put", "put_if_lease"):
        real = getattr(store, name)

        def hooked(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            key, payload = args[0], args[1]
            parks = any(
                isinstance(entry, dict)
                and isinstance(entry.get("message"), dict)
                and entry["message"].get("tool_approval_requests")
                for entry in payload.get("messages", [])
            )
            if key.endswith(":thread") and parks and not fired:
                fired.append(True)
                locks.put(lease_key, {"token": "other-worker"})
            return _real(*args, **kwargs)

        setattr(store, name, hooked)

    with pytest.raises(HarnessError) as caught:
        world.runtime("echo", parks=True).send(session, "go")

    assert fired
    assert str(getattr(caught.value.code, "value", caught.value.code)) == "session_lock_lost"
    stored = [e.message for e in world.session().thread().messages()]
    assert not any(row.get("harness_tool_names") for row in stored)
    assert not any(row.get("tool_approval_requests") for row in stored)


def _without_offer(world: _World) -> None:
    """The parked step as an older worker wrote it: no stored offer and no
    unsupplied record."""
    session = world.session()
    store = session.thread()._store
    key = session.thread()._key
    document = store.get(key)
    for entry in document["messages"]:
        entry["message"].pop("harness_tool_names", None)
        entry["message"].pop("harness_unsupplied", None)
    store.put(key, document)


@pytest.mark.parametrize("supplied", [("echo", "lookup"), ("echo",)], ids=["supplied", "not"])
def test_a_step_with_no_stored_offer_and_no_names_refuses_the_resume(
    supplied: tuple[str, ...],
) -> None:
    """Neither a record nor recorded names: the step cannot be judged by what
    it recorded at the park, and the resuming runtime's offer never grants,
    so the resume is refused, whatever that runtime supplies."""
    world = _World()
    approval = world.park("echo")
    _without_offer(world)
    record_approval(world.session(), approval, True)

    with pytest.raises(HarnessError) as error:
        world.runtime(*supplied).send(world.session(), "")

    assert str(getattr(error.value.code, "value", error.value.code)) == "offer_probe_required"
    assert world.counts == {}


def test_a_step_with_no_record_but_its_names_resumes_within_them() -> None:
    world = _World()
    approval = world.park("echo")
    session = world.session()
    store = session.thread()._store
    key = session.thread()._key
    document = store.get(key)
    for entry in document["messages"]:
        # Written before the offer record and the park mark existed.
        entry["message"].pop("harness_unsupplied", None)
        entry["message"].pop("harness_park_mark", None)
    store.put(key, document)
    record_approval(world.session(), approval, True)

    world.runtime("echo", "lookup").send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_OFFERED]}


def test_a_parked_offer_record_edited_consistently_after_the_park_is_refused() -> None:
    world = _World()
    approval = world.park("echo")
    store = FileSessionStore(world.directory)
    key = world.session().thread()._key
    stored = store.get(key) or {}
    # The step's offer record rewritten as a whole after the park: the call's
    # tool now reads as supplied, and offered. Mark and stamp kept.
    for entry in stored["messages"]:
        message = entry["message"]
        if message.get("tool_approval_requests"):
            message["harness_unsupplied"] = []
            names = message.get("harness_tool_names")
            assert isinstance(names, list)
            if "lookup" not in names:
                message["harness_tool_names"] = [*names, "lookup"]
    store.put(key, stored)
    record_approval(world.session(), approval, True)

    with pytest.raises(HarnessError) as raised:
        world.runtime("echo", "lookup").send(world.session(), "")

    assert str(getattr(raised.value.code, "value", raised.value.code)) == "offer_probe_required"
    assert world.counts == {}
