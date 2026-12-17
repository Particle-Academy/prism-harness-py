"""The PHP round-18 review's defects, checked on this port (G-387 round 18).

- W2b: the run lease's check and the thread write it fences are ONE step:
  no worker can take the lease between them.
- W2a: taking, renewing and dropping the lease write only the lease record:
  a model change another worker makes while a turn runs survives it.
- E2: a host step's open call to a tool the mode does not offer is answered
  "Tool call was not run because its tool is not offered", recorded, and
  never runs, not even when a person approves a request for it.

Entered at the real seams: ``AgentRuntime.send``, ``thread().record`` and
``record_approval``.
"""

from __future__ import annotations

import tempfile
import threading
from typing import Any

from test_runtime import GUARDED, CountingTool, a_session, guarded_runtime

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)

NOT_OFFERED = "Tool call was not run because its tool is not offered"


def _sessions() -> tuple[Any, Any]:
    """Two workers' views of one session (shared stores)."""
    directory = tempfile.mkdtemp(prefix="prism-g472-")
    locks = MemorySessionStore()

    def open_session() -> Session:
        harness = PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        session = harness.for_(Participant("User", 1)).session("support")
        return session

    first = open_session().using_mode("guarded").using_provider("anthropic").using_model("m1")
    return first, open_session


def test_w2b_no_worker_takes_the_lease_between_the_check_and_the_write() -> None:
    """While the turn writes its tool's result row (the lease checked, the
    row not yet stored), another worker tries to take the session's lease. It
    can only get it once the write is done: at the moment the row is stored,
    the lease is still the turn's."""
    first, open_session = _sessions()
    lease_key = f"{first.key()}:lease"
    durable = first.thread()._store
    real_put = durable.put
    seen: list[Any] = []
    racer: list[threading.Thread] = []

    def put(key: str, payload: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        if key.endswith(":thread") and racer and not seen:
            racer[0].start()
            racer[0].join(timeout=0.5)  # time for a taker to get in, if it can
            seen.append(first._lock_store.get(lease_key))
        real_put(key, payload, *args, **kwargs)

    def take() -> None:
        other = open_session()
        store = other._lock_store

        def steal() -> None:
            store.put(lease_key, {"token": "other-worker"})

        store.with_lock(lease_key, steal, 10, 5)

    durable.put = put  # type: ignore[method-assign]

    class Racing(CountingTool):
        def handle(self, args: dict[str, Any]) -> Any:
            racer.append(threading.Thread(target=take))
            return super().handle(args)

    counts: dict[str, int] = {}
    replies = iter(
        [
            LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "shout", {})]
            ),
            LlmResponse(text="Done.", finish_reason="stop"),
        ]
    )
    runtime = AgentRuntime(
        client=lambda request: next(replies),
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(Racing("shout", counts)),
    )
    try:
        runtime.send(first, "go")
    except HarnessError as error:
        # The lease is lost after the write: the turn's NEXT write is refused.
        assert str(getattr(error.code, "value", error.code)) == "session_lock_lost"
    finally:
        if racer:
            racer[0].join(timeout=10)

    assert seen, "the racing worker never ran"
    held = seen[0]
    assert isinstance(held, dict) and held.get("token") != "other-worker"


def test_w2a_a_model_change_made_while_the_turn_runs_survives_the_lease() -> None:
    """Another worker changes the session's model while the turn's tool
    runs (after the lease was taken and renewed). Renewing and dropping the
    lease write only the lease record, so the change stands."""
    first, open_session = _sessions()

    class Switching(CountingTool):
        def handle(self, args: dict[str, Any]) -> Any:
            open_session().using_model("m2")
            return super().handle(args)

    counts: dict[str, int] = {}
    replies = iter(
        [
            LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "shout", {})]
            ),
            LlmResponse(text="Done.", finish_reason="stop"),
        ]
    )
    runtime = AgentRuntime(
        client=lambda request: next(replies),
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(Switching("shout", counts)),
    )
    runtime.send(first, "go")

    assert counts == {"shout": 1}
    assert open_session().model() == "m2"


def test_e2_an_unregistered_tool_on_a_host_step_is_answered_not_offered_and_never_runs() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, counts)
    runtime.send(session, "hi")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "h1", "name": "echo", "arguments": {"value": "x"}},
                    {"id": "h2", "name": "nope", "arguments": {}},
                    {"id": "h3", "name": "ghost", "arguments": {}},
                ],
                "tool_approval_requests": [
                    {"approval_id": "apr_h", "tool_call_id": "h1", "arguments_format": 1},
                    # A person may even approve a request for a tool nobody
                    # registered: it still never runs.
                    {"approval_id": "apr_g", "tool_call_id": "h3", "arguments_format": 1},
                ],
            }
        ]
    )
    record_approval(session, "apr_h", True)
    record_approval(session, "apr_g", True)
    response = runtime.send(session, "")

    assert counts == {"echo": 1}
    assert "ghost" not in response.tool_calls and "nope" not in response.tool_calls
    outcomes = {
        entry["tool_call_id"]: entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results", [])
    }
    assert outcomes["h2"] == NOT_OFFERED
    assert outcomes["h3"] == "Not run: ghost is not available to this run."
    # Recorded once, and sent as each call's one result.
    sent = [
        entry["result"]
        for message in requests[-1].messages
        if message["type"] == "tool_result"
        for entry in message["tool_results"]
        if entry["tool_call_id"] in ("h2", "h3")
    ]
    assert sorted(sent) == sorted([NOT_OFFERED, "Not run: ghost is not available to this run."])
