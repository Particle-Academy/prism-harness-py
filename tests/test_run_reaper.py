"""G-391.5: the run reaper, the reference's shape (sandbox g391-5-READY).

Every clock is injected and nothing sleeps: the worker's clock and the
reaper's are separate. The worker is host-a; the reaper is host-b unless a
test says otherwise. No network, every store in memory, nothing real probed
or killed. The worker enters at ``AgentRuntime.send``; a killed worker is
``Session.begin_run`` (the real writer of the record) with no end.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar

import pytest

from prism_harness import (
    RUN_INDEX_KEY,
    RUN_INDEX_MAX,
    AgentRuntime,
    Durability,
    HarnessError,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    ProcessIdentity,
    ProcRunProbe,
    RunIndex,
    RunReaper,
    Session,
    StoreWorkerRegistry,
    ToolRegistry,
    decide_reap,
    hides_pids,
    record_approval,
)

T0 = 1_800_000_000
LATE = T0 + 300 + 31
WORKER_START = "linux:6b0c1f3e-1111-4222-8333-944455556666:pid:[4026531836]:777"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


_T = TypeVar("_T")


class RaceStore(MemorySessionStore):
    """Runs ``on_read`` once, AFTER the next read of a key ending ``:ephemeral`` and
    before that read is returned, so the reader holds a stale copy. Records
    which thread holds each lock, so a hook can tell whether it is shut out."""

    def __init__(self) -> None:
        super().__init__()
        self.on_read: Callable[[], None] | None = None
        self.holders: dict[str, int] = {}

    def get(self, key: str) -> Any:
        value = super().get(key)
        hook = self.on_read if key.endswith(":ephemeral") else None
        if hook is not None:
            self.on_read = None
            hook()
        return value

    def with_lock(
        self, key: str, callback: Callable[[], _T], ttl_seconds: float = 10, wait_seconds: float = 5
    ) -> _T:
        def held() -> _T:
            self.holders[key] = threading.get_ident()
            try:
                return callback()
            finally:
                self.holders.pop(key, None)

        return super().with_lock(key, held, ttl_seconds, wait_seconds)


class Durable(MemorySessionStore):
    def durability(self) -> Durability:
        return Durability.DURABLE


class Registry:
    def __init__(self, verdict: str) -> None:
        self._verdict = verdict

    def beat(self, installation_id: str, host: str) -> None:
        del installation_id, host

    def verdict(self, owner: Mapping[str, Any]) -> Any:
        del owner
        return self._verdict


class FixedProbe:
    def __init__(self, answer: str) -> None:
        self._answer = answer

    def status(self, owner: Mapping[str, Any]) -> Any:
        del owner
        return self._answer


def probe_of(table: dict[int, str], identity: str = WORKER_START) -> ProcRunProbe:
    return ProcRunProbe(lambda pid: table.get(pid), lambda: identity)


class Rig:
    def __init__(self, installation_id: str | None = "inst-a", gated: tuple[str, ...] = ()) -> None:
        self.worker_now = T0
        self.queue: list[LlmResponse] = []
        self.durable = Durable()
        self.ephemeral = MemorySessionStore()
        self.events = HarnessEvents()
        self.seen: list[Any] = []
        self.ran = {"search": 0, "weather": 0}
        self.during: Any = None
        self.requests = 0
        rig = self

        class Search:
            name = "search"

            def handle(self, args: dict[str, Any]) -> Any:
                del args
                rig.ran["search"] += 1
                hook, rig.during = rig.during, None
                if hook is not None:
                    hook()
                return "Found it"

        class Weather:
            name = "weather"

            def handle(self, args: dict[str, Any]) -> Any:
                del args
                rig.ran["weather"] += 1
                return "Sunny"

        kinds = {
            "run.reaped",
            "run.suspect",
            "run.cancelled",
            "run.finished",
            "run.failed",
            "run.index_overflowed",
        }
        self.events.listen(lambda event: self.seen.append(event) if event.type in kinds else None)
        self.runtime = AgentRuntime(
            client=self._client,
            modes=ModeRegistry(
                {
                    "default": "chat",
                    "modes": {
                        "chat": {
                            "system_prompt": "Chat.",
                            "tools": ["search", "weather"],
                            "requires_approval": list(gated),
                            "max_steps": 8,
                        }
                    },
                }
            ),
            tools=ToolRegistry().register(Search()).register(Weather()),
            events=self.events,
            config={"provider": "openai", "model": "m"},
        )
        durable, ephemeral = self.durable, self.ephemeral
        self.harness = PrismHarness(
            drivers={"e": lambda: ephemeral, "d": lambda: durable},
            stores={"ephemeral": "e", "durable": "d"},
            runtime=self.runtime,
            runs={
                "installation_id": installation_id,
                "worker_id": "worker-1",
                "now": lambda: self.worker_now,
                "process": ProcessIdentity("host-a", 4242, WORKER_START),
            },
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        del request
        self.requests += 1
        return self.queue.pop(0) if self.queue else LlmResponse(text="Done.", finish_reason="stop")

    def session(self) -> Session:
        return self.harness.for_(Participant("User", "ada")).session("chat")

    def reaper(
        self,
        at: int,
        registry: Any = None,
        host: str = "host-b",
        probe: Any = None,
        installation_id: str | None = "inst-a",
    ) -> RunReaper:
        return RunReaper(
            ephemeral=self.ephemeral,
            durable=self.durable,
            installation_id=installation_id,
            now=lambda: at,
            probe=probe if probe is not None else probe_of({}),
            registry=registry if registry is not None else Registry("unknown"),
            host=host,
            skew_margin=30,
            events=self.events,
        )

    def calls(self, *names: str) -> LlmResponse:
        return LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall(f"c{i + 1}", name, {"q": "x"}) for i, name in enumerate(names)],
        )

    def crashed(self) -> str:
        run_id = "run_" + "a" * 24
        self.session().begin_run(run_id, "chat", "openai", "gpt-4o", lease_seconds=300)
        return run_id

    def run(self) -> dict[str, Any]:
        run = self.session().run()
        assert run is not None
        return run

    def types(self) -> list[str]:
        return [event.type for event in self.seen]


def verdicts(decisions: list[Any]) -> list[str]:
    return [d.verdict + ("" if d.reason is None else f":{d.reason}") for d in decisions]


def test_records_the_owner_and_indexes_only_on_an_installation_that_reaps() -> None:
    r = Rig()
    seen: dict[str, Any] = {}

    def look() -> None:
        seen["owner"] = r.run()["owner"]
        seen["index"] = RunIndex.all(r.durable)

    r.during = look
    r.queue += [r.calls("search"), LlmResponse(text="Done.", finish_reason="stop")]
    r.runtime.send(r.session(), "go")

    owner = seen["owner"]
    assert {
        k: owner[k]
        for k in (
            "installation_id",
            "host",
            "pid",
            "process_started_at",
            "worker_id",
            "lease_until",
        )
    } == {
        "installation_id": "inst-a",
        "host": "host-a",
        "pid": 4242,
        "process_started_at": WORKER_START,
        "worker_id": "worker-1",
        "lease_until": T0 + 300,
    }
    assert len(owner["lease_id"]) == 32 and int(owner["lease_id"], 16) >= 0
    assert list(seen["index"]) == [r.session().key()]
    assert RunIndex.all(r.durable) == {}

    off = Rig(None)
    off.crashed()
    assert RunIndex.all(off.durable) == {}
    assert off.reaper(LATE, Registry("expired"), installation_id=None).sweep() == []
    assert off.run()["status"] == "running"


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        ("expired", "reaped:host_expired"),
        ("gone", "reaped:worker_gone"),
        ("live", "suspect:host_live"),
        ("unknown", "suspect:host_unknown"),
    ],
)
def test_another_hosts_dead_worker_run_is_reaped_only_on_a_positive_signal(
    verdict: str, expected: str
) -> None:
    r = Rig()
    run_id = r.crashed()
    assert verdicts(r.reaper(LATE, Registry(verdict)).sweep()) == [expected]
    run = r.run()
    if expected.startswith("reaped"):
        assert (run["status"], run["failure"], run["reaped"]["reason"]) == (
            "failed",
            "reaped",
            expected.split(":")[1],
        )
        assert r.types() == ["run.reaped"]
        assert (r.seen[0].run_id, r.seen[0].reason) == (run_id, expected.split(":")[1])
        assert RunIndex.all(r.durable) == {}
    else:
        assert run["status"] == "running"
        assert r.types() == ["run.suspect"]
        assert list(RunIndex.all(r.durable)) == [r.session().key()]


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ({4242: "999"}, "reaped:process_gone"),
        ({}, "reaped:process_gone"),
        ({4242: "777"}, "suspect:process_alive"),
    ],
    ids=["pid reused", "no such pid", "owner still running"],
)
def test_same_host_reaps_only_when_the_pid_and_start_are_gone(
    table: dict[int, str], expected: str
) -> None:
    r = Rig()
    r.crashed()
    assert verdicts(
        r.reaper(LATE, Registry("expired"), host="host-a", probe=probe_of(table)).sweep()
    ) == [expected]


def test_the_probe_answers_the_identity_questions_exactly() -> None:
    def owner(start: str | None) -> dict[str, Any]:
        return {
            "installation_id": "inst-a",
            "host": "host-a",
            "pid": 4242,
            "process_started_at": start,
        }

    boot = "6b0c1f3e-1111-4222-8333-944455556666"
    assert probe_of({4242: "777"}).status(owner(WORKER_START)) == "alive"
    assert probe_of({4242: "778"}).status(owner(WORKER_START)) == "gone"
    assert probe_of({}).status(owner(WORKER_START)) == "gone"
    rebooted = "linux:00000000-0000-4000-8000-000000000000:pid:[4026531836]:1"
    assert probe_of({4242: "777"}, rebooted).status(owner(WORKER_START)) == "gone"
    assert probe_of({}, f"linux:{boot}:pid:[4026532999]:1").status(owner(WORKER_START)) == "unknown"
    assert probe_of({}).status(owner(None)) == "unknown"
    assert ProcRunProbe(lambda pid: None, lambda: None).status(owner(WORKER_START)) == "unknown"
    assert probe_of({}).status(owner("darwin:something")) == "unknown"


def test_a_pid_hidden_by_hidepid_is_never_read_as_dead() -> None:
    owner = {
        "installation_id": "inst-a",
        "host": "host-a",
        "pid": 4242,
        "process_started_at": WORKER_START,
    }
    # Another user's live worker is invisible under hidepid: that is not a death signal.
    assert (
        ProcRunProbe(lambda pid: None, lambda: WORKER_START, lambda: True).status(owner)
        == "unknown"
    )
    # A reboot is still read from the boot id, which hidepid does not hide.
    rebooted = "linux:00000000-0000-4000-8000-000000000000:pid:[4026531836]:1"
    assert ProcRunProbe(lambda pid: None, lambda: rebooted, lambda: True).status(owner) == "gone"

    def line(point: str, kind: str, options: str) -> str:
        return f"22 26 0:21 / {point} rw,nosuid,nodev,noexec,relatime shared:12 - {kind} {kind} {options}"

    assert hides_pids(line("/proc", "proc", "rw")) is False
    assert hides_pids(line("/proc", "proc", "rw,hidepid=0")) is False
    assert hides_pids(line("/proc", "proc", "rw,hidepid=off")) is False
    assert hides_pids(line("/proc", "proc", "rw,hidepid=2")) is True
    assert hides_pids(line("/proc", "proc", "rw,hidepid=invisible")) is True
    assert hides_pids(line("/proc", "proc", "rw,hidepid=1")) is True
    # The last mount on /proc is the one a read sees.
    assert (
        hides_pids(line("/proc", "proc", "rw") + "\n" + line("/proc", "proc", "rw,hidepid=2"))
        is True
    )
    # Another file system or mount point never decides it; no /proc mount at all is unknown, so hidden.
    assert (
        hides_pids(line("/proc", "proc", "rw") + "\n" + line("/proc/sys", "proc", "rw,hidepid=2"))
        is False
    )
    assert hides_pids(line("/srv/proc", "proc", "rw")) is True
    assert hides_pids("") is True
    assert hides_pids("garbage\n- proc proc") is True


def test_never_touches_another_installations_run_or_a_malformed_owner() -> None:
    other = Rig("inst-other")
    other.crashed()
    assert verdicts(other.reaper(LATE, Registry("expired")).sweep()) == ["not_ours"]
    assert other.run()["status"] == "running"

    r = Rig()
    r.crashed()
    key = f"{r.session().key()}:ephemeral"
    state = r.ephemeral.get(key)
    assert state is not None
    state["run"]["owner"] = {
        "installation_id": "inst-a",
        "host": "host-a",
        "pid": "4242",
        "lease_id": "x",
        "lease_until": 0,
    }
    r.ephemeral.put(key, state)
    assert verdicts(r.reaper(LATE, Registry("expired")).sweep()) == ["not_ours"]
    assert r.seen == []


def test_clock_skew_and_a_slow_but_live_run_whose_real_result_is_accepted() -> None:
    r = Rig()
    seen: list[list[str]] = []

    def during() -> None:
        seen.append(verdicts(r.reaper(T0 - 3600, Registry("expired")).sweep()))
        seen.append(verdicts(r.reaper(T0 + 330, Registry("expired")).sweep()))
        for minute in (1, 2, 3):
            r.worker_now = T0 + 1200 + 60 * minute
            seen.append(verdicts(r.reaper(r.worker_now, Registry("live")).sweep()))

    r.during = during
    r.queue += [r.calls("search"), LlmResponse(text="All done.", finish_reason="stop")]
    response = r.runtime.send(r.session(), "go")

    assert seen == [
        ["live"],
        ["live"],
        ["suspect:host_live"],
        ["suspect:host_live"],
        ["suspect:host_live"],
    ]
    assert response.finish_reason == "stop"
    assert r.run()["status"] == "completed"
    assert r.types() == ["run.suspect", "run.suspect", "run.suspect", "run.finished"]


def test_a_worker_that_wakes_after_it_was_reaped_never_overwrites_the_end() -> None:
    r = Rig()
    reaped: list[list[str]] = []
    r.during = lambda: reaped.append(verdicts(r.reaper(LATE, Registry("expired")).sweep()))
    r.queue += [r.calls("search"), LlmResponse(text="Never kept.", finish_reason="stop")]

    with pytest.raises(HarnessError) as raised:
        r.runtime.send(r.session(), "go")

    assert raised.value.code == "session_lock_lost"
    assert (
        raised.value.message
        == "session_lock_lost: the harness run no longer owns the session lock."
    )
    assert reaped == [["reaped:host_expired"]]
    run = r.run()
    assert (run["status"], run["failure"]) == ("failed", "reaped")
    assert r.types() == ["run.reaped"]
    lease = r.ephemeral.get(f"{r.session().key()}:lease")
    assert lease is not None and len(lease["token"]) == 32


def test_a_worker_ending_its_run_while_the_reaper_sweeps_ends_it_exactly_once() -> None:
    r = Rig()
    race = RaceStore()
    r.ephemeral = race
    r.harness = PrismHarness(
        drivers={"e": lambda: race, "d": lambda: r.durable},
        stores={"ephemeral": "e", "durable": "d"},
        runtime=r.runtime,
        runs={
            "installation_id": "inst-a",
            "worker_id": "worker-1",
            "now": lambda: r.worker_now,
            "process": ProcessIdentity("host-a", 4242, WORKER_START),
        },
    )
    run_id = r.crashed()
    session = r.session()
    decisions: list[Any] = []
    sweeper = threading.Thread(
        target=lambda: decisions.extend(r.reaper(LATE, Registry("expired")).sweep())
    )
    cancel_lock = f"{session.key()}:cancel-lock"

    def sweep_between_read_and_write() -> None:
        # The reaper sweeps between the worker's read of its run and its write.
        sweeper.start()
        if race.holders.get(cancel_lock) != threading.get_ident():
            # Nothing keeps it out: it runs to its end before the worker writes.
            sweeper.join(5)

    race.on_read = sweep_between_read_and_write
    outcome = "completed"
    try:
        session.complete_run(run_id, "stop")
    except HarnessError as error:
        outcome = str(error.code)
    sweeper.join(5)

    run = r.run()
    # One end, written once: the worker's, and the reaper finds nothing left to end.
    assert {"outcome": outcome, "status": run["status"], "reaped": run.get("reaped")} == {
        "outcome": "completed",
        "status": "completed",
        "reaped": None,
    }
    assert verdicts(decisions) == ["gone"]
    assert r.types() == []


def test_a_resume_holding_the_session_is_never_reaped_under_it() -> None:
    r = Rig()
    run_id = r.crashed()
    inside: list[list[str]] = []
    r.session().lock(
        lambda _s: inside.append(verdicts(r.reaper(LATE, Registry("expired")).sweep())), 30, 0
    )
    assert inside == [["held:host_expired"]]
    assert r.run()["status"] == "running"

    assert verdicts(r.reaper(LATE, Registry("expired")).sweep()) == ["reaped:host_expired"]
    r.queue.append(LlmResponse(text="Fresh turn.", finish_reason="stop"))
    r.runtime.send(r.session(), "again")
    assert r.run()["status"] == "completed"
    assert r.run()["id"] != run_id
    assert r.reaper(LATE, Registry("expired")).sweep() == []


def test_is_not_fooled_by_a_host_row_claiming_a_heartbeat_or_a_lease() -> None:
    r = Rig()
    seen: list[list[str]] = []

    def during() -> None:
        run = r.run()
        forged = {
            "owner": {**run["owner"], "lease_until": 0, "host": "host-b"},
            "heartbeat": 0,
            "reaped": True,
        }
        r.session().thread().record([{"type": "user", "content": json.dumps(forged)}], run["id"])
        seen.append(verdicts(r.reaper(T0 + 10, Registry("expired")).sweep()))
        seen.append(verdicts(r.reaper(LATE, Registry("live")).sweep()))

    r.during = during
    r.queue += [r.calls("search"), LlmResponse(text="All done.", finish_reason="stop")]
    r.runtime.send(r.session(), "go")
    assert seen == [["live"], ["suspect:host_live"]]
    assert r.run()["status"] == "completed"


def test_never_reaps_a_parked_run_and_its_approval_still_needs_a_decision() -> None:
    r = Rig(gated=("weather",))
    r.queue.append(r.calls("weather"))
    parked = r.runtime.send(r.session(), "go")
    approval = parked.pending_approvals[0].id

    assert verdicts(r.reaper(LATE, Registry("expired")).sweep()) == ["parked"]
    assert r.ran["weather"] == 0
    assert "run.reaped" not in r.types()

    record_approval(r.session(), approval, True)
    r.queue.append(LlmResponse(text="Sunny it is.", finish_reason="stop"))
    r.runtime.send(r.session(), "")
    assert r.ran["weather"] == 1


def test_a_named_agents_run_is_reaped_through_the_same_fence_and_rules() -> None:
    r = Rig()

    def agent_session() -> Session:
        return r.harness.for_agent("scout").for_(Participant("User", "ada")).session("chat")

    agent_session().begin_run("run_" + "b" * 24, "chat", "openai", "gpt-4o", lease_seconds=300)
    assert verdicts(r.reaper(LATE, Registry("live")).sweep()) == ["suspect:host_live"]
    assert verdicts(r.reaper(LATE, Registry("expired")).sweep()) == ["reaped:host_expired"]
    run = agent_session().run()
    assert run is not None
    assert [run["status"], run["failure"]] == ["failed", "reaped"]
    assert r.types() == ["run.suspect", "run.reaped"]
    assert r.seen[1].harness_agent == "scout"


def test_a_run_on_its_own_stores_is_reaped_there_and_the_default_reaper_never_drops_it() -> None:
    r = Rig()
    durable, ephemeral = Durable(), MemorySessionStore()
    theirs = PrismHarness(
        drivers={"e": lambda: ephemeral, "d": lambda: durable},
        stores={"ephemeral": "e", "durable": "d"},
        runtime=r.runtime,
        runs={
            "installation_id": "inst-a",
            "now": lambda: T0,
            "process": ProcessIdentity("host-a", 4242, WORKER_START),
        },
    )

    def session() -> Session:
        return theirs.for_(Participant("User", "ada")).session("chat")

    session().begin_run("run_" + "c" * 24, "chat", "openai", "gpt-4o", lease_seconds=300)
    assert verdicts(r.reaper(LATE, Registry("expired")).sweep()) == []
    reaper = RunReaper(
        ephemeral=ephemeral,
        durable=durable,
        installation_id="inst-a",
        now=lambda: LATE,
        probe=probe_of({}),
        registry=Registry("expired"),
        host="host-b",
        skew_margin=30,
        events=r.events,
    )
    assert verdicts(reaper.sweep()) == ["reaped:host_expired"]
    run = session().run()
    assert run is not None and run["status"] == "failed"


def test_the_run_index_never_overflows_silently() -> None:
    r = Rig()
    full = {
        f"filler:{i}": {"run": f"run_filler_{i}", "thread": None, "agent": None}
        for i in range(RUN_INDEX_MAX)
    }
    r.durable.put(RUN_INDEX_KEY, full)
    # One more run crosses the cap: the oldest entry is dropped, and counted.
    run_id = r.crashed()
    reaper = r.reaper(LATE, Registry("expired"))

    reaper.sweep(dry_run=True)
    assert r.seen == []

    decisions = reaper.sweep()
    overflow = [event for event in r.seen if event.type == "run.index_overflowed"]
    assert [HarnessEvents.to_dict(event) for event in overflow] == [
        {
            "type": "run.index_overflowed",
            "session_key": RUN_INDEX_KEY,
            "dropped": 1,
            "max": RUN_INDEX_MAX,
        }
    ]
    # The newest run is the one kept, and it is still reaped.
    assert "reaped:host_expired" in verdicts(decisions)
    assert r.run()["id"] == run_id and r.run()["status"] == "failed"

    # Announced once: the next sweep has nothing new to say.
    r.seen.clear()
    reaper.sweep()
    assert [event for event in r.seen if event.type == "run.index_overflowed"] == []


def test_a_run_that_could_not_be_indexed_is_logged_under_one_stable_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Failing(Durable):
        def with_lock(
            self,
            key: str,
            callback: Callable[[], _T],
            ttl_seconds: float = 10,
            wait_seconds: float = 5,
        ) -> _T:
            if key == RUN_INDEX_KEY:
                raise LookupError("secret-looking detail sk-live-123")
            return super().with_lock(key, callback, ttl_seconds, wait_seconds)

    r = Rig()
    durable, ephemeral = Failing(), MemorySessionStore()
    theirs = PrismHarness(
        drivers={"e": lambda: ephemeral, "d": lambda: durable},
        stores={"ephemeral": "e", "durable": "d"},
        runtime=r.runtime,
        runs={
            "installation_id": "inst-a",
            "now": lambda: T0,
            "process": ProcessIdentity("host-a", 4242, WORKER_START),
        },
    )
    session = theirs.for_(Participant("User", "ada")).session("chat")
    run_id = "run_" + "d" * 24
    caplog.set_level("DEBUG", logger="prism_harness")
    # The run still begins: the index is a candidate list, never the run's state.
    session.begin_run(run_id, "chat", "openai", "gpt-4o", lease_seconds=300)

    run = session.run()
    assert run is not None and run["status"] == "running"
    logged = [
        (
            record.levelname,
            record.getMessage(),
            record.__dict__.get("session_key"),
            record.__dict__.get("run_id"),
            record.__dict__.get("error"),
        )
        for record in caplog.records
        if record.name == "prism_harness"
    ]
    assert logged == [
        ("WARNING", "prism-harness.run_index_write_failed", session.key(), run_id, "LookupError")
    ]


def test_a_dead_run_whose_cancel_was_requested_ends_cancelled() -> None:
    r = Rig()
    run_id = r.crashed()
    r.durable.put(f"{r.session().key()}:cancel", {"runs": {run_id: "2027-01-01T00:00:00+00:00"}})
    assert verdicts(r.reaper(LATE, Registry("expired")).sweep()) == ["reaped:host_expired"]
    run = r.run()
    assert (run["status"], run["failure"], run["ended_as"]) == ("cancelled", "cancelled", "reaped")
    assert r.types() == ["run.cancelled"]


def test_dry_run_acts_on_nothing_and_the_heartbeat_is_written_only_when_it_acts() -> None:
    r = Rig()
    r.crashed()
    reaper = r.reaper(LATE, Registry("expired"))
    assert verdicts(reaper.sweep(dry_run=True)) == ["reapable:host_expired"]
    assert r.run()["status"] == "running"
    assert r.seen == []
    assert reaper.heartbeat() is None
    reaper.sweep()
    assert reaper.heartbeat() == {"at": LATE}


def test_a_host_reads_expired_only_once_the_store_let_its_heartbeat_lapse() -> None:
    r = Rig()
    registry = StoreWorkerRegistry(r.durable, 90)
    owner = {"installation_id": "inst-a", "host": "host-a"}
    assert registry.verdict(owner) == "unknown"
    r.harness.beat_workers("host-a")
    assert registry.verdict(owner) == "live"
    assert registry.verdict({**owner, "installation_id": "inst-b"}) == "unknown"
    r.durable.forget(f"{StoreWorkerRegistry.key('inst-a', 'host-a')}:live")
    assert registry.verdict(owner) == "expired"
    with pytest.raises(ValueError, match="run reaper is off"):
        Rig(None).harness.beat_workers("host-a")


_BASE = {
    "installation_id": "inst-a",
    "host": "host-a",
    "pid": 4242,
    "process_started_at": None,
    "worker_id": None,
    "lease_id": "ab" * 16,
    "lease_until": 1_800_000_300,
}

CORPUS: list[tuple[str, dict[str, Any], tuple[str, str | None]]] = [
    ("R1", {"registry": "expired"}, ("dead", "host_expired")),
    ("R2", {"registry": "gone"}, ("dead", "worker_gone")),
    ("R3", {"registry": "live"}, ("suspect", "host_live")),
    ("R4", {"registry": "unknown"}, ("suspect", "host_unknown")),
    ("R5", {"host": "host-a", "probe": "gone"}, ("dead", "process_gone")),
    ("R6", {"host": "host-a", "probe": "alive"}, ("suspect", "process_alive")),
    ("R7", {"host": "host-a", "probe": "unknown"}, ("suspect", "process_unknown")),
    ("R8", {"now": 1_800_000_330, "registry": "expired"}, ("live", None)),
    ("R9", {"now": 1_799_996_400, "registry": "expired"}, ("live", None)),
    (
        "R10",
        {"owner": {"installation_id": "inst-other"}, "registry": "expired"},
        ("not_ours", None),
    ),
    ("R11", {"installation": None, "registry": "expired"}, ("not_ours", None)),
    ("R12", {"owner": {"pid": "4242"}, "registry": "expired"}, ("not_ours", None)),
    ("R13", {"parked": True, "registry": "expired"}, ("parked", None)),
    ("R14", {"status": "completed", "registry": "expired"}, ("gone", None)),
    ("R15", {"indexed": "run_" + "1" * 24, "registry": "expired"}, ("gone", None)),
]


@pytest.mark.parametrize(("name", "row", "expected"), CORPUS, ids=[c[0] for c in CORPUS])
def test_the_shared_decision_corpus(
    name: str, row: dict[str, Any], expected: tuple[str, str | None]
) -> None:
    del name
    run_id = "run_" + "0" * 24
    run = {
        "id": run_id,
        "status": row.get("status", "running"),
        "owner": {**_BASE, **row.get("owner", {})},
    }
    assert (
        decide_reap(
            run,
            row.get("indexed", run_id),
            row.get("installation", "inst-a"),
            row.get("host", "host-b"),
            row.get("now", 1_800_000_331),
            30,
            row.get("parked", False),
            FixedProbe(row.get("probe", "unknown")),
            Registry(row.get("registry", "unknown")),
        )
        == expected
    )
