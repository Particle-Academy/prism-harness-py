"""A step that parks records, with its own write, which of its calls no
source supplied: and a step whose parking write could not ask can only be
denied.

Whoever records a step that asks a person (the runtime, or a host through
``thread().record``), the harness reads the session's offer at that write
and stores, keyed by call id and approval id (never by position), each call
whose tool nothing supplied. Such a call never runs, even approved and
registered before the resume: the resume answers it "Tool call was not run
because its tool is not offered", and a new message supersedes it.

The offer is asked of the runtime the harness was given
(``PrismHarness(runtime=...)``), or of the runtime that serves the session.
A parking write with neither is recorded with no such record, and its step
can only be denied on resume: approving it is refused
``offer_probe_required``.

Entered at the real seams: ``thread().record``, ``record_approval`` and
``AgentRuntime.send``. Approving a call the offer does not hold is refused
when it is recorded (``offer_probe_required``), so a test of the resume
asserts that refusal and writes the approval past it
(:mod:`decision_written`): the resume is judged on its own.
"""

from __future__ import annotations

import tempfile
from typing import Any

import pytest
from decision_written import approval_past_the_offer
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    Durability,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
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
        "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["echo", "later"]}},
    }
)


class _HeldInMemory(MemorySessionStore):
    """A memory store declared durable, so the thread can live in it: the
    rows stay the objects the write stored, never a JSON round trip."""

    def durability(self) -> Durability:
        return Durability.DURABLE


class _World:
    """One harness, its runtime registered (or not), and the tools the
    runtime's registry holds, which can grow."""

    def __init__(self, register: bool = True, store: str = "files") -> None:
        directory = tempfile.mkdtemp(prefix="prism-offer-")
        memory = _HeldInMemory()
        self.counts: dict[str, int] = {}
        self.tools = ToolRegistry().register(CountingTool("free", self.counts))
        self.replies: list[LlmResponse] = []
        self.requests: list[LlmRequest] = []

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            return (
                self.replies.pop(0)
                if self.replies
                else LlmResponse(text="ok", finish_reason="stop")
            )

        self.runtime = AgentRuntime(client=client, modes=MODES, tools=self.tools)
        self.harness = PrismHarness(
            drivers={"files": lambda: FileSessionStore(directory), "memory": lambda: memory},
            stores={"ephemeral": store, "durable": store},
            runtime=self.runtime if register else None,
        )

    def session(self) -> Any:
        return (
            self.harness.for_(Participant("User", 1))
            .session("offer")
            .using_mode("m")
            .using_provider("openai")
            .using_model("x")
        )

    def outcomes(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for row in self.session().thread().rows():
            if row.get("type") == "tool_result":
                for entry in row.get("tool_results", []):
                    found.setdefault(entry["tool_call_id"], []).append(entry["result"])
        return found


def _host_step(calls: list[dict[str, Any]], asks: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": calls,
        "tool_approval_requests": [
            {"approval_id": approval, "tool_call_id": call, "arguments_format": 1}
            for call, approval in asks.items()
        ],
    }


def _park_on_host_step(world: _World) -> None:
    """The runtime's turn answers with text; a host records the step that
    asks for echo, which nothing supplies; a person approves it."""
    world.runtime.send(world.session(), "hi")
    world.session().thread().record(
        [_host_step([{"id": "c1", "name": "echo", "arguments": {"n": 1}}], {"c1": "apr_c1"})]
    )
    approval_past_the_offer(world.session(), "apr_c1")
    world.tools.register(CountingTool("echo", world.counts))


def test_a_host_parked_call_whose_tool_was_unsupplied_is_answered_not_offered() -> None:
    world = _World()
    _park_on_host_step(world)

    world.runtime.send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_OFFERED]}


def test_a_new_message_supersedes_a_host_parked_unsupplied_call() -> None:
    world = _World()
    _park_on_host_step(world)

    response = world.runtime.send(world.session(), "Something else.")

    assert response.finish_reason == "stop"
    assert world.counts == {}
    assert world.outcomes() == {"c1": [SUPERSEDED]}


def _stored_steps(world: _World) -> list[dict[str, Any]]:
    return [
        entry.message
        for entry in world.session().thread().messages()
        if entry.message.get("tool_approval_requests")
    ]


@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
def test_a_parking_write_with_no_offer_to_ask_is_recorded_and_can_only_be_denied(
    approved: bool,
) -> None:
    """A host's parking write with no runtime to ask is recorded with no
    record of what was supplied; its step can only be denied on resume."""
    world = _World(register=False)
    world.session().thread().record(
        [_host_step([{"id": "c1", "name": "echo", "arguments": {}}], {"c1": "apr_c1"})]
    )
    steps = _stored_steps(world)
    assert len(steps) == 1
    assert "harness_unsupplied" not in steps[0]
    world.tools.register(CountingTool("echo", world.counts))
    if approved:
        approval_past_the_offer(world.session(), "apr_c1")
    else:
        record_approval(world.session(), "apr_c1", False, "no")

    if approved:
        with pytest.raises(HarnessError) as caught:
            world.runtime.send(world.session(), "")
        assert str(getattr(caught.value.code, "value", caught.value.code)) == (
            "offer_probe_required"
        )
        assert world.outcomes() == {}
    else:
        world.runtime.send(world.session(), "")
        assert world.outcomes() == {"c1": ["no"]}
    assert world.counts == {}


def test_a_write_that_parks_nothing_needs_no_offer() -> None:
    world = _World(register=False)
    world.session().thread().record([{"type": "user", "content": "hello"}])
    assert len(world.session().thread().messages()) == 1


def test_a_session_the_runtime_serves_records_the_flag_without_a_registered_runtime() -> None:
    """The step parks its call to ``echo``; the call to ``later`` beside it,
    whose tool nothing supplies, is answered at once and recorded on the
    step with no approval."""
    world = _World(register=False)
    world.tools.register(CountingTool("echo", world.counts))
    world.replies.append(
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("e1", "echo", {}), LlmToolCall("m1", "later", {"x": 1})],
        )
    )
    session = world.session()
    response = world.runtime.send(session, "go")
    assert response.finish_reason == "awaiting_approval"

    step = next(e.message for e in session.thread().messages() if e.message.get("tool_calls"))
    assert [request["tool_call_id"] for request in step["tool_approval_requests"]] == ["e1"]
    assert step["harness_unsupplied"] == [{"tool_call_id": "m1", "approval_id": None}]

    # The same session object, served by the runtime, can park a host step.
    session.thread().record(
        [_host_step([{"id": "h1", "name": "free", "arguments": {}}], {"h1": "apr_h1"})]
    )


def test_a_copy_before_the_unsupplied_call_does_not_shift_it_into_a_supplied_slot() -> None:
    """A host step [an exact copy of an earlier answered call, later(x)
    asking apr_l]: the copy is dropped from every reading, so a flag kept by
    position would land on the wrong call. Keyed by call id, ``later`` still
    reads unsupplied, and never runs."""
    world = _World()
    world.replies.append(
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("f1", "free", {})],
        )
    )
    world.runtime.send(world.session(), "go")
    assert world.counts == {"free": 1}

    world.session().thread().record(
        [
            _host_step(
                [
                    {"id": "f1", "name": "free", "arguments": {}},
                    {"id": "l1", "name": "later", "arguments": {"x": 1}},
                ],
                {"l1": "apr_l"},
            )
        ]
    )
    world.tools.register(CountingTool("later", world.counts))
    approval_past_the_offer(world.session(), "apr_l")
    world.runtime.send(world.session(), "")

    assert world.counts == {"free": 1}
    assert world.outcomes()["l1"] == [NOT_OFFERED]


def test_a_host_cannot_pass_its_own_flag() -> None:
    world = _World()
    world.runtime.send(world.session(), "hi")
    forged = _host_step([{"id": "c1", "name": "echo", "arguments": {}}], {"c1": "apr_c1"})
    forged["harness_unsupplied"] = []
    world.session().thread().record([forged])

    step = next(
        e.message for e in world.session().thread().messages() if e.message.get("tool_calls")
    )
    assert step["harness_unsupplied"] == [{"tool_call_id": "c1", "approval_id": "apr_c1"}]


def _tampered(entries: Any, refused: tuple[str, ...] = ("apr_c1", "apr_c2")) -> _World:
    """Two gated echo calls parked while echo IS supplied (the record names
    neither), then the stored record replaced by ``entries``, as a store
    another writer touched would hold it; both approved, those in
    ``refused`` (the calls the replaced record leaves unsupplied) past the
    refusal of the approval itself."""
    world = _World()
    world.tools.register(CountingTool("echo", world.counts))
    world.runtime.send(world.session(), "hi")
    world.session().thread().record(
        [
            _host_step(
                [
                    {"id": "c1", "name": "echo", "arguments": {"n": 1}},
                    {"id": "c2", "name": "echo", "arguments": {"n": 2}},
                ],
                {"c1": "apr_c1", "c2": "apr_c2"},
            )
        ]
    )
    thread = world.session().thread()
    document = thread._store.get(thread._key)
    for entry in document["messages"]:
        if entry["message"].get("tool_calls"):
            assert entry["message"]["harness_unsupplied"] == []
            entry["message"]["harness_unsupplied"] = entries
    thread._store.put(thread._key, document)
    for approval in ("apr_c1", "apr_c2"):
        if approval in refused:
            approval_past_the_offer(world.session(), approval)
        else:
            record_approval(world.session(), approval, True)
    return world


@pytest.mark.parametrize(
    "entries",
    [
        [{"tool_call_id": "zz", "approval_id": None}],
        [{"tool_call_id": "c2"}],
        [{"tool_call_id": "c2", "approval_id": "apr_c1"}],
        [{"tool_call_id": "c2", "approval_id": "apr_unknown"}],
        "not a list",
    ],
    ids=[
        "names-no-call",
        "no-approval-key",
        "another-calls-approval",
        "unknown-approval",
        "not-a-list",
    ],
)
def test_a_record_entry_that_does_not_resolve_refuses_the_resume(
    entries: Any,
) -> None:
    """As the reference reads the record: an entry must name a call of the
    step as read and, when its approval is not null, an approval asked for
    that call. A record with one that does not cannot judge the step, so the
    resume is refused ``offer_probe_required``, nothing written, nothing
    run."""
    world = _tampered(entries)
    thread = world.session().thread()
    before = thread._store.get(thread._key)

    with pytest.raises(HarnessError) as error:
        world.runtime.send(world.session(), "")

    assert str(getattr(error.value.code, "value", error.value.code)) == "offer_probe_required"
    assert world.counts == {}
    assert thread._store.get(thread._key)["messages"] == before["messages"]


def test_a_resolving_entry_names_its_call_only() -> None:
    world = _tampered([{"tool_call_id": "c2", "approval_id": "apr_c2"}], refused=("apr_c2",))

    world.runtime.send(world.session(), "")

    assert world.counts == {"echo": 1}
    assert world.outcomes() == {"c1": ["echo:"], "c2": [NOT_OFFERED]}


def _shaped(step: dict[str, Any], shape: str) -> dict[str, Any]:
    """``step`` as a host might hand it over: its calls or its requests as a
    tuple, or its requests beside entries that are not objects."""
    if shape == "calls-tuple":
        return {**step, "tool_calls": tuple(step["tool_calls"])}
    if shape == "requests-tuple":
        return {**step, "tool_approval_requests": tuple(step["tool_approval_requests"])}
    junk = {"requests-junk-text": "junk", "requests-junk-none": None, "requests-junk-int": 7}
    return {**step, "tool_approval_requests": [*step["tool_approval_requests"], junk[shape]]}


SHAPES = [
    "calls-tuple",
    "requests-tuple",
    "requests-junk-text",
    "requests-junk-none",
    "requests-junk-int",
]


@pytest.mark.parametrize("store", ["files", "memory"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_host_step_of_any_container_shape_records_its_unsupplied_call(
    shape: str, store: str
) -> None:
    """However a host shapes the step it parks, the park write records the
    call whose tool nothing supplied, and the resume finds that record: the
    call never runs once its tool is registered and approved."""
    world = _World(store=store)
    world.runtime.send(world.session(), "hi")
    world.session().thread().record(
        [
            _shaped(
                _host_step([{"id": "c1", "name": "echo", "arguments": {"n": 1}}], {"c1": "apr_c1"}),
                shape,
            )
        ]
    )
    world.tools.register(CountingTool("echo", world.counts))
    approval_past_the_offer(world.session(), "apr_c1")

    world.runtime.send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_OFFERED]}


@pytest.mark.parametrize("store", ["files", "memory"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_host_step_of_any_container_shape_with_no_offer_to_ask_can_only_be_denied(
    shape: str, store: str
) -> None:
    world = _World(register=False, store=store)
    world.session().thread().record(
        [
            _shaped(
                _host_step([{"id": "c1", "name": "echo", "arguments": {}}], {"c1": "apr_c1"}),
                shape,
            )
        ]
    )
    steps = _stored_steps(world)
    assert len(steps) == 1
    assert "harness_unsupplied" not in steps[0]
    world.tools.register(CountingTool("echo", world.counts))
    approval_past_the_offer(world.session(), "apr_c1")

    with pytest.raises(HarnessError) as caught:
        world.runtime.send(world.session(), "")

    assert str(getattr(caught.value.code, "value", caught.value.code)) == "offer_probe_required"
    assert world.counts == {}


def test_a_later_exact_copy_of_the_step_never_stands_in_for_its_record() -> None:
    """A host copies the parked step exactly once the tool is supplied: the
    copy is no step, and its own record never replaces the step's."""
    world = _World()
    world.runtime.send(world.session(), "hi")
    step = _host_step([{"id": "c1", "name": "echo", "arguments": {"n": 1}}], {"c1": "apr_c1"})
    world.session().thread().record([step])
    world.tools.register(CountingTool("echo", world.counts))
    world.session().thread().record([dict(step)])
    approval_past_the_offer(world.session(), "apr_c1")

    world.runtime.send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_OFFERED]}
