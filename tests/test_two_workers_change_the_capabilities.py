"""Two workers change the capabilities of one session at the same moment: both changes stand.

The other worker acts right before the first one writes: at once when nobody holds the lock,
else as soon as it is free. No threads and no waiting.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H


class _Store(H.FileSessionStore):
    """Both halves of the session, and what the other worker does to it."""

    def __init__(self, folder: Path) -> None:
        super().__init__(str(folder))
        self.other_worker: Callable[[], object] | None = None
        self._inside: list[str] = []
        self._later: Callable[[], object] | None = None

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        act = self.other_worker
        if act is not None and key.endswith(":durable"):
            self.other_worker = None
            if key in self._inside:
                self._later = act
            else:
                act()
        super().put(key, payload, ttl_seconds)

    def with_lock(
        self,
        key: str,
        callback: Callable[[], Any],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> Any:
        def run() -> Any:
            self._inside.append(key)
            try:
                return callback()
            finally:
                self._inside.remove(key)

        result = super().with_lock(key, run, ttl_seconds, wait_seconds)
        later = self._later
        if later is not None and key.endswith(":durable"):
            self._later = None
            later()
        return result


class _Pay:
    name = "pay"

    def __init__(self) -> None:
        self.ran = 0

    def handle(self, _arguments: dict[str, Any]) -> str:
        self.ran += 1
        return "paid"


@pytest.fixture
def store(tmp_path: Path) -> _Store:
    return _Store(tmp_path)


def _session(store: _Store) -> H.Session:
    harness = H.PrismHarness(
        drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
    )
    return harness.for_(H.Participant("User", 1)).session("support")


def _runs(store: _Store) -> int:
    """How often pay runs when the model calls it. The policy asks for the capability, and
    without it the turn ends with ``call_not_authorized``."""
    pay = _Pay()
    replies = [
        H.LlmResponse(text="done", finish_reason="stop"),
        H.LlmResponse(
            text="", finish_reason="tool_calls", tool_calls=[H.LlmToolCall("call_1", "pay", {})]
        ),
    ]
    runtime = H.AgentRuntime(
        client=lambda _request: replies.pop(),
        modes=H.ModeRegistry(
            {"default": "build", "modes": {"build": {"tools": ["pay"], "requires_approval": []}}}
        ),
        tools=H.ToolRegistry().register(pay),
        authorizer=H.ToolAuthorizer(
            enabled=True,
            offer=lambda _session, _tool: True,
            call=lambda session, _tool, _arguments: session.capability("may-pay") is not None,
        ),
    )
    code = None
    try:
        runtime.send(_session(store), "go")
    except H.HarnessError as refused:
        code = refused.code
    assert code == (None if pay.ran else "call_not_authorized")
    return pay.ran


@pytest.mark.parametrize("change", ["using", "forget"])
def test_a_capability_taken_away_meanwhile_stays_away(store: _Store, change: str) -> None:
    _session(store).using_capability("may-pay", {"on": True}).using_capability("old", {"on": True})
    store.other_worker = lambda: _session(store).forget_capability("may-pay")
    if change == "using":
        _session(store).using_capability("new", {"on": True})
    else:
        _session(store).forget_capability("old")
    after = _session(store)

    assert (after.capability("may-pay"), _runs(store)) == (None, 0)
    assert (after.capability("new") is None) == (change == "forget")
    assert (after.capability("old") is None) == (change == "forget")


def test_a_capability_given_meanwhile_is_kept(store: _Store) -> None:
    store.other_worker = lambda: _session(store).using_capability("may-pay", {"on": True})
    _session(store).using_capability("new", {"on": True})
    after = _session(store)

    assert (after.capability("may-pay"), after.capability("new")) == ({"on": True}, {"on": True})


@pytest.mark.parametrize("given", [True, False])
def test_control_without_another_worker(store: _Store, given: bool) -> None:
    if given:
        _session(store).using_capability("may-pay", {"on": True})

    assert _runs(store) == int(given)
