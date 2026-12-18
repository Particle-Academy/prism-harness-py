"""A run's lease is held only while it is the run's own AND unexpired.

The run lease (``<sessionKey>:lease``) lasts the agent's ``lock_ttl`` from its
last renewal, on the lease clock (``session.lease_now``, injected here). It is
renewed before each model step and each tool, and only while it is still the
turn's own and unexpired: there is no heartbeat. A lease that lapsed is never
brought back, whether or not another worker took the session since, so a
single model or tool call longer than ``lock_ttl`` loses the lease. A run that
lost it writes nothing more and fails ``session_lock_lost``.

Entered at the real seam (``AgentRuntime.send``), with the clock moved inside
the provider call or the tool.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from test_r18_g472 import _sessions
from test_runtime import GUARDED

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Session,
    ToolRegistry,
)
from prism_harness import session as session_module
from prism_harness.session import renew_turn_leases


def _code(error: BaseException | None) -> str | None:
    if not isinstance(error, HarnessError):
        return None
    return str(getattr(error.code, "value", error.code))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    now = [1_900_000_000]
    monkeypatch.setattr(session_module, "lease_now", lambda: now[0])
    yield now


class Slow:
    """A tool that takes ``seconds`` on the lease clock."""

    def __init__(self, name: str, clock: list[int], seconds: int, ran: list[str]) -> None:
        self.name = name
        self._clock = clock
        self._seconds = seconds
        self._ran = ran
        self.after: Callable[[], None] | None = None

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(self.name)
        self._clock[0] += self._seconds
        if self.after is not None:
            self.after()
        return "done"


def _calls(name: str, count: int) -> list[LlmResponse]:
    return [
        LlmResponse(
            text="", finish_reason="tool_calls", tool_calls=[LlmToolCall(f"c{n}", name, {})]
        )
        for n in range(count)
    ] + [LlmResponse(text="Finished.", finish_reason="stop")]


def _runtime(client: Callable[[LlmRequest], LlmResponse], tool: Slow) -> AgentRuntime:
    return AgentRuntime(client=client, modes=GUARDED, tools=ToolRegistry().register(tool))


def _stored(open_session: Callable[[], Session]) -> dict[str, Any]:
    """What a fresh worker reads: the thread rows and the run state."""
    session = open_session()
    return {"rows": session.thread().rows(), "run": session.state().get("run")}


def _take_over(session: Session) -> None:
    """Another worker takes the session's lease (its own thread, so its own
    context), with a lease of its own still well ahead."""

    def take() -> None:
        store = session._lock_store
        key = f"{session.key()}:lease"
        store.with_lock(
            key,
            lambda: store.put(
                key,
                {
                    "token": "another-worker",
                    "run_id": None,
                    "holder": "elsewhere",
                    "expires_at": session_module.lease_now() + 100_000,
                },
            ),
            10,
            5,
        )

    worker = threading.Thread(target=take)
    worker.start()
    worker.join(30)


# -- a healthy run keeps its lease by renewing it ---------------------------


def test_a_long_healthy_tool_completes_when_each_call_is_shorter_than_the_lease(
    clock: list[int],
) -> None:
    first, open_session = _sessions()
    ran: list[str] = []
    replies = iter(_calls("shout", 3))
    ttl = AgentRuntime(
        client=lambda r: next(replies), modes=GUARDED, tools=ToolRegistry()
    ).lock_ttl(first)
    tool = Slow("shout", clock, ttl - 1, ran)
    runtime = _runtime(lambda request: next(replies), tool)

    response = runtime.send(first, "go")

    # Three calls of ttl - 1 each: the run outlived its lease three times
    # over, renewing before every step and tool.
    assert response.finish_reason == "stop"
    assert ran == ["shout", "shout", "shout"]
    assert open_session().run()["status"] == "completed"


def test_a_run_living_longer_than_one_ttl_keeps_renewing_and_completes(
    clock: list[int],
) -> None:
    first, open_session = _sessions()
    ran: list[str] = []
    replies = iter(_calls("shout", 3))
    probe = AgentRuntime(client=lambda r: next(replies), modes=GUARDED, tools=ToolRegistry())
    ttl = probe.lock_ttl(first)

    def client(request: LlmRequest) -> LlmResponse:
        clock[0] += ttl - 1
        return next(replies)

    response = _runtime(client, Slow("shout", clock, 1, ran)).send(first, "go")

    assert response.finish_reason == "stop"
    assert len(ran) == 3
    assert open_session().run()["status"] == "completed"


# -- a lapsed lease is never renewed, and the run writes nothing more -------


def test_a_tool_that_outlives_the_lease_is_refused_and_writes_nothing(clock: list[int]) -> None:
    first, open_session = _sessions()
    ran: list[str] = []
    replies = iter(_calls("shout", 2))
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return next(replies)

    ttl = AgentRuntime(client=client, modes=GUARDED, tools=ToolRegistry()).lock_ttl(first)
    tool = Slow("shout", clock, ttl + 1, ran)
    seen: list[dict[str, Any]] = []
    # What is stored the moment the tool returns, past the lease's expiry,
    # with nobody else having taken the session.
    tool.after = lambda: seen.append(_stored(open_session))

    error: BaseException | None = None
    try:
        _runtime(client, tool).send(first, "go")
    except HarnessError as raised:
        error = raised

    assert _code(error) == "session_lock_lost"
    assert str(error) == "session_lock_lost: the harness run no longer owns the session lock."
    assert ran == ["shout"]
    assert len(requests) == 1, "the provider was asked again after the lease lapsed"
    # Not the tool's result, not the run's end: nothing after the lapse.
    assert _stored(open_session) == seen[0]


def test_a_lease_that_lapsed_during_a_model_call_is_not_renewed_and_no_tool_runs(
    clock: list[int],
) -> None:
    first, open_session = _sessions()
    ran: list[str] = []
    replies = iter(_calls("shout", 1))
    seen: list[dict[str, Any]] = []
    ttl = AgentRuntime(
        client=lambda r: next(replies), modes=GUARDED, tools=ToolRegistry()
    ).lock_ttl(first)

    def client(request: LlmRequest) -> LlmResponse:
        clock[0] += ttl + 1
        seen.append(_stored(open_session))
        return next(replies)

    error: BaseException | None = None
    try:
        _runtime(client, Slow("shout", clock, 1, ran)).send(first, "go")
    except HarnessError as raised:
        error = raised

    assert _code(error) == "session_lock_lost"
    assert ran == [], "a tool ran on a lease that had lapsed"
    assert _stored(open_session) == seen[0]


def test_a_run_whose_lease_another_holder_retook_writes_nothing_and_runs_no_tool(
    clock: list[int],
) -> None:
    first, open_session = _sessions()
    ran: list[str] = []
    replies = iter(_calls("shout", 1))
    seen: list[dict[str, Any]] = []
    ttl = AgentRuntime(
        client=lambda r: next(replies), modes=GUARDED, tools=ToolRegistry()
    ).lock_ttl(first)

    def client(request: LlmRequest) -> LlmResponse:
        clock[0] += ttl + 1
        _take_over(open_session())
        seen.append(_stored(open_session))
        return next(replies)

    error: BaseException | None = None
    try:
        _runtime(client, Slow("shout", clock, 1, ran)).send(first, "go")
    except HarnessError as raised:
        error = raised

    assert _code(error) == "session_lock_lost"
    assert ran == []
    assert _stored(open_session) == seen[0]
    lease = open_session()._lock_store.get(f"{first.key()}:lease")
    assert isinstance(lease, dict) and lease["token"] == "another-worker"


# -- renewal is conditional --------------------------------------------------


def test_renewing_a_lapsed_lease_raises_and_leaves_it_lapsed(clock: list[int]) -> None:
    first, _ = _sessions()
    key = f"{first.key()}:lease"
    with first.run_lease(60):
        clock[0] += 61
        before = first._lock_store.get(key)
        with pytest.raises(HarnessError) as raised:
            renew_turn_leases()
        assert _code(raised.value) == "session_lock_lost"
        assert first._lock_store.get(key) == before


def test_renewing_a_lease_another_holder_took_raises_and_changes_nothing(
    clock: list[int],
) -> None:
    first, open_session = _sessions()
    key = f"{first.key()}:lease"
    with first.run_lease(60):
        _take_over(open_session())
        before = first._lock_store.get(key)
        with pytest.raises(HarnessError) as raised:
            renew_turn_leases()
        assert _code(raised.value) == "session_lock_lost"
        assert first._lock_store.get(key) == before


def test_renewing_a_live_lease_extends_it_from_now(clock: list[int]) -> None:
    first, _ = _sessions()
    key = f"{first.key()}:lease"
    with first.run_lease(60):
        clock[0] += 59
        renew_turn_leases()
        record = first._lock_store.get(key)
        assert isinstance(record, dict) and record["expires_at"] == clock[0] + 60
