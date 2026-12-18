"""G-391.6 rebase checklist item 4 (G-391.5 reaper x R18 lease): the run
reaper changes the run lease's token, so it must do it THROUGH THE FENCE every
run-lease write goes through (under the ``<sessionKey>:lease`` key's lock, the
token it read re-checked in the same step, as ``put_if_lease`` does), never with
a plain put. Red until the rebase lands that.

The interleavings are forced with same-thread store hooks, never timing: the
memory store's guard is re-entrant, its key locks are not.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_run_reaper import LATE, WORKER_START, Durable, Registry, Rig, verdicts

from prism_harness import HarnessError, MemorySessionStore, PrismHarness, ProcessIdentity

B = "b" * 32


class HookedDurable(Durable):
    """Runs ``on_thread_put`` once, INSIDE the next put of a ``:thread`` key:
    for a conditioned write, after its lease check and before the row lands."""

    def __init__(self) -> None:
        super().__init__()
        self.on_thread_put: Any = None

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        hook = self.on_thread_put if key.endswith(":thread") else None
        if hook is not None:
            self.on_thread_put = None
            hook()
        super().put(key, payload, ttl_seconds)


class HookedEphemeral(MemorySessionStore):
    """Runs ``on_state_put`` once, INSIDE the next write of a ``:ephemeral`` key:
    for a conditioned write, just before its lease check (a check and its write
    are one step, so a takeover can land only before it)."""

    def __init__(self) -> None:
        super().__init__()
        self.on_state_put: Any = None

    def _fire(self, key: str) -> None:
        hook = self.on_state_put if key.endswith(":ephemeral") else None
        if hook is not None:
            self.on_state_put = None
            hook()

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._fire(key)
        super().put(key, payload, ttl_seconds)

    def put_if_lease(
        self,
        key: str,
        payload: dict[str, Any],
        lease: Any,
        ttl_seconds: float | None = None,
    ) -> bool:
        self._fire(key)
        return super().put_if_lease(key, payload, lease, ttl_seconds)


def rig(durable: MemorySessionStore, ephemeral: MemorySessionStore) -> Rig:
    r = Rig()
    r.durable, r.ephemeral = durable, ephemeral
    r.harness = PrismHarness(
        drivers={"e": lambda: ephemeral, "d": lambda: durable},
        stores={"ephemeral": "e", "durable": "d"},
        runtime=r.runtime,
        runs={
            "installation_id": "inst-a",
            "worker_id": "worker-1",
            "now": lambda: r.worker_now,
            "process": ProcessIdentity("host-a", 4242, WORKER_START),
        },
    )
    return r


def results(r: Rig, call_id: str) -> list[str]:
    out: list[str] = []
    for entry in r.session().thread().messages():
        message = entry.message if hasattr(entry, "message") else entry["message"]
        if message.get("type") == "tool_result":
            out += [
                str(row["result"])
                for row in message["tool_results"]
                if row.get("tool_call_id") == call_id
            ]
    return out


def test_the_reaper_never_ends_a_run_inside_its_conditioned_write() -> None:
    durable = HookedDurable()
    r = rig(durable, MemorySessionStore())
    reaped: list[list[str]] = []

    def reap_inside_the_write() -> None:
        # The run's result row passed its lease check; the reaper sweeps before it lands.
        reaped.append(verdicts(r.reaper(LATE, Registry("expired")).sweep()))

    r.during = lambda: setattr(durable, "on_thread_put", reap_inside_the_write)
    r.queue += [r.calls("search")]

    try:
        r.runtime.send(r.session(), "go")
        outcome = "ok"
    except HarnessError as error:
        outcome = error.code

    # The lease is the run's while its write is in flight: the reaper is shut
    # out (held), never ending the run under a row that then lands anyway.
    assert reaped == [["held:host_expired"]]
    assert outcome == "ok"
    run = r.run()
    assert (run["status"], run.get("reaped")) == ("completed", None)
    assert results(r, "c1") == ["Found it"]


def test_a_stale_reaper_whose_lease_was_taken_over_inside_its_own_write_writes_nothing() -> None:
    ephemeral = HookedEphemeral()
    r = rig(Durable(), ephemeral)
    r.crashed()
    key = r.session().key()

    def take_over() -> None:
        # Inside the reaper's write of the run's end, another holder takes the
        # lease (a new token), as a takeover writes it.
        current = ephemeral.get(f"{key}:lease") or {}
        ephemeral.put(f"{key}:lease", {**current, "token": B})

    ephemeral.on_state_put = take_over
    decisions = verdicts(r.reaper(LATE, Registry("expired")).sweep())

    run = r.run()
    assert (run["status"], run.get("reaped")) == ("running", None)
    assert (ephemeral.get(f"{key}:lease") or {}).get("token") == B
    assert r.durable.get(f"{key}:lease") is None
    assert "reaped:host_expired" not in decisions
    assert r.types() == []


@pytest.fixture(autouse=True)
def _quiet() -> None:
    return None
