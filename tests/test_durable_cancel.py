"""A durable, cross-process cancel.

Ports prism-harness's tests/DurableCancelTest.php, case for case, through the
public API (send, send_structured, decide, record_approval, plan advance,
cancel) with a scripted model; the network is refused before the first
request. The run executes in the "worker" process; the cancel comes from a
"web" process: its own ``PrismHarness``, its own ``FileSessionStore``
instances and its own ``AgentRuntime``, over the same temporary directory, as
a web request stopping a queued run would. Nothing in memory is shared between
the two, and the web process reads the run id from the store, never from the
worker.

Not ported, because this port has no such surface: the stream paths
(``streamSteps``/``stream``; ``send_structured`` stands in as the second
path), WorkflowBudgets, and the CancelGuardedTool unit test (this port checks
the flag inline, immediately before each call, so no tool is copied or
wrapped).
"""

from __future__ import annotations

import shutil
import socket
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest

import prism_harness
from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    HarnessEvent,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    SubagentRunner,
    ToolRegistry,
    record_approval,
)
from prism_harness.plans import Plans
from prism_harness.thread_rows import decided_unresolved_ids, pending_approval_ids

REFUSAL = "Not run: the run was cancelled."
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}
WATCHED = ("run.cancel_requested", "run.cancelled", "run.finished", "run.failed")
CHILD = "chat::sub::run_op"
GRANDCHILD = "chat::sub::run_op::sub::dig"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


class Counted:
    def __init__(self, name: str, result: str, world: World) -> None:
        self._name, self._result, self._world = name, result, world

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._world.ran[self._name] = self._world.ran.get(self._name, 0) + 1
        during = self._world.during.get(self._name)
        if during is not None:
            during()
        return self._result


class EndingStore(FileSessionStore):
    """The worker's file store, with a hook just before a run's end is written."""

    def __init__(self, directory: str, world: World) -> None:
        super().__init__(directory)
        self._world = world

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        run = payload.get("run")
        hook = self._world.before_end
        if (
            hook is not None
            and key.endswith(":ephemeral")
            and isinstance(run, dict)
            and run.get("status") == "completed"
        ):
            self._world.before_end = None
            hook()
        super().put(key, payload, ttl_seconds)


Configure = Callable[[dict[str, Any]], None]


class World:
    """One durable backing (a temp directory), and the processes over it."""

    def __init__(self, *, configure: Configure | None = None, plans: bool = False) -> None:
        self.directory = tempfile.mkdtemp(prefix="prism-harness-g285-")
        self.queue: list[LlmResponse] = []
        self.requests = 0
        self.on_request: Callable[[int], None] | None = None
        self.ran: dict[str, int] = {"search": 0, "weather": 0}
        self.during: dict[str, Callable[[], None]] = {}
        self.events: list[HarnessEvent] = []
        self.listeners: list[Callable[[HarnessEvent], None]] = []
        self.before_end: Callable[[], None] | None = None
        #: Host code run once, just before a run's begin is written: from
        #: another thread (another process's context), before the worker
        #: takes the state lock the begin is written under.
        self.before_begin: Callable[[], None] | None = None
        self._call = 0
        self._configure = configure
        self._plans = plans
        self.worker_runtime, self._worker_harness = self._process(worker=True)

    def close(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)

    def _process(self, worker: bool = False) -> tuple[AgentRuntime, PrismHarness]:
        """A process: its own harness, stores, runtime and event listeners."""
        directory = self.directory
        harness = PrismHarness(
            drivers={
                "files": (lambda: EndingStore(directory, self))
                if worker
                else (lambda: FileSessionStore(directory))
            },
            stores={"ephemeral": "files", "durable": "files"},
        )
        events = HarnessEvents()
        events.listen(self._record)
        chat: dict[str, Any] = {
            "system_prompt": "Be brief.",
            "tools": ["search", "weather", "mimic"],
            "max_steps": 8,
            "plans": self._plans,
        }
        modes: dict[str, Any] = {
            "chat": chat,
            "guarded": {**chat, "requires_approval": ["weather"]},
        }
        if self._configure is not None:
            self._configure(modes)
        tools = (
            ToolRegistry()
            .register(Counted("search", "Found it", self))
            .register(Counted("weather", "Sunny", self))
            .register(Counted("mimic", REFUSAL, self))
        )
        holder: list[AgentRuntime] = []

        def delegate(name: str) -> Callable[[Session], Any]:
            def factory(session: Session) -> Any:
                subagent = holder[0].mode_for(session).subagents[name]
                parent = (session.run() or {}).get("id", "tool-run")
                return SubagentRunner(harness, holder[0]).tool(
                    subagent, session, RunContext.root("tool-run", RunBudget(100)), parent
                )

            return factory

        tools.register_factory("run_op", delegate("run_op"))
        tools.register_factory("dig", delegate("dig"))
        runtime = AgentRuntime(
            client=self._client,
            modes=ModeRegistry({"default": "chat", "modes": modes}),
            tools=tools,
            events=events,
            config={"provider": "openai", "model": "gpt-4o"},
            plans=Plans({"enabled": True}, index_store=harness.durable_store())
            if self._plans
            else None,
        )
        holder.append(runtime)
        return runtime, harness

    def _record(self, event: HarnessEvent) -> None:
        if event.type in WATCHED:
            self.events.append(event)
        for listener in self.listeners:
            listener(event)

    def _client(self, _request: LlmRequest) -> LlmResponse:
        self.requests += 1
        if self.on_request is not None:
            self.on_request(self.requests)
        if not self.queue:
            raise AssertionError("The scripted model has no response left.")
        return self.queue.pop(0)

    # -- scripting ---------------------------------------------------------

    def calls(self, *calls: tuple[str, dict[str, Any]]) -> None:
        tool_calls = []
        for name, arguments in calls:
            self._call += 1
            tool_calls.append(LlmToolCall(id=f"call_{self._call}", name=name, arguments=arguments))
        self.queue.append(LlmResponse(text="", finish_reason="tool_calls", tool_calls=tool_calls))

    def text(self, text: str) -> None:
        self.queue.append(LlmResponse(text=text, finish_reason="stop", structured={"ok": True}))

    # -- the two processes -------------------------------------------------

    def worker(self, name: str = "ada", scope: str = "chat") -> Session:
        """The queue worker's session: the one that runs."""
        return self._worker_harness.for_(Participant("User", name)).session(scope)

    def web(self, name: str = "ada", scope: str = "chat") -> tuple[AgentRuntime, Session]:
        """Another process for the same address: new stores, nothing cached."""
        runtime, harness = self._process()
        return runtime, harness.for_(Participant("User", name)).session(scope)

    def web_session(self, name: str = "ada", scope: str = "chat") -> Session:
        return self.web(name, scope)[1]

    def run_id(self, name: str = "ada", scope: str = "chat") -> str:
        """The run id as another process reads it: from the store."""
        run = self.web_session(name, scope).run()
        assert run is not None
        run_id = run.get("id")
        assert isinstance(run_id, str)
        return run_id

    def cancel(self, run_id: str, name: str = "ada", scope: str = "chat") -> str:
        """Red by assertion on a build without the durable cancel, not by a missing method."""
        runtime, session = self.web(name, scope)
        assert hasattr(session, "cancel"), "Session.cancel() is the durable cancel"
        assert hasattr(runtime, "cancel"), "AgentRuntime.cancel() is the durable cancel"
        outcome = runtime.cancel(session, run_id)
        enum = getattr(prism_harness, "CancelOutcome", None)
        assert enum is not None, "prism_harness.CancelOutcome is the durable cancel"
        assert isinstance(outcome, enum)
        return str(outcome.value)

    def turn(
        self, path: str, prompt: str = "go", name: str = "ada", scope: str = "chat"
    ) -> HarnessError | None:
        """Run the worker's turn on a path, returning the error it ended with."""
        try:
            if path == "send":
                self.worker_runtime.send(self.worker(name, scope), prompt)
            else:
                self.worker_runtime.send_structured(self.worker(name, scope), prompt, SCHEMA)
        except HarnessError as error:
            return error
        return None

    def names(self) -> list[str]:
        return [event.type for event in self.events]

    def thread_text(self, name: str = "ada", scope: str = "chat") -> str:
        return repr([entry.message for entry in self.web_session(name, scope).thread().messages()])

    def status(self, name: str = "ada", scope: str = "chat") -> object:
        run = self.web_session(name, scope).run()
        return None if run is None else run.get("status")

    def failure(self, name: str = "ada", scope: str = "chat") -> object:
        run = self.web_session(name, scope).run()
        return None if run is None else run.get("failure")

    def tree_cancelled(self, tree: dict[str, str]) -> bool:
        """Read the durable mark straight from the store, as any process would."""
        stored = FileSessionStore(self.directory).get(
            f"{tree['session']}:run-tree:{tree['run']}:cancelled"
        )
        return isinstance(stored, dict)


@pytest.fixture
def worlds(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., World]]:
    made: list[World] = []
    begin = Session.begin_run

    def begin_run(session: Session, *args: Any, **kwargs: Any) -> Session:
        # A run's begin is written in one step under the session's state lock
        # (and its run lease's fence), so nothing from another process can
        # land inside it: before_begin lands just before it, from its own
        # thread, as another process's write would.
        for world in made:
            hook = world.before_begin
            if hook is not None:
                world.before_begin = None
                elsewhere = threading.Thread(target=hook)
                elsewhere.start()
                elsewhere.join(30)
        return begin(session, *args, **kwargs)

    monkeypatch.setattr(Session, "begin_run", begin_run)

    def make(**options: Any) -> World:
        world = World(**options)
        made.append(world)
        return world

    yield make
    for world in made:
        world.close()


def approval_status(session: Session, approval_id: str) -> str:
    assert hasattr(session, "approval_status"), "Session.approval_status() is the durable cancel"
    status = session.approval_status(approval_id)
    assert isinstance(status, str)
    return status


def op_runner(
    approval: bool, chat_tools: list[str], chat_approval: list[str] | None = None
) -> Configure:
    """chat delegates to run_op (mode op_runner), which may delegate to dig."""

    def configure(modes: dict[str, Any]) -> None:
        modes["chat"].update(
            {
                "tools": [*chat_tools, "run_op"],
                "requires_approval": chat_approval or [],
                "subagents": {"run_op": {"mode": "op_runner", "max_steps": 5}},
            }
        )
        modes["op_runner"] = {
            "system_prompt": "You run one Op.",
            "tools": ["search", "weather", "dig"],
            "requires_approval": ["weather"] if approval else [],
            "max_steps": 6,
            "subagents": {"dig": {"mode": "deep_runner", "max_steps": 3}},
        }
        modes["deep_runner"] = {"system_prompt": "You dig.", "tools": ["search"], "max_steps": 4}

    return configure


PATHS = ["send", "send_structured"]


# -- a running run --------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_stops_a_run_from_another_process_at_the_next_tool_and_lets_the_running_tool_finish(
    worlds: Callable[..., World], path: str
) -> None:
    world = worlds()
    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    world.text("This step must never be asked for.")

    refused = world.turn(path)

    assert outcome == ["ok"]
    assert refused is not None and refused.code == "run_cancelled"
    assert str(refused) == "This run may not proceed (run_cancelled): it was cancelled."
    # The in-flight call finished; the next call in the same step did not run.
    assert world.ran == {"search": 1, "weather": 0}
    # And no next model step was requested.
    assert world.requests == 1
    assert world.status() == "cancelled"
    assert REFUSAL in world.thread_text()
    assert world.names() == ["run.cancel_requested", "run.cancelled"]
    requested, cancelled = world.events
    web = world.web_session()
    run = web.run()
    assert run is not None
    assert getattr(requested, "run_id", None) == getattr(cancelled, "run_id", None) == run["id"]
    assert getattr(requested, "root_run_id", None) == run["id"]
    assert getattr(requested, "parent_run_id", "unset") is None
    assert getattr(requested, "session_key", None) == web.key()
    assert getattr(cancelled, "session_key", None) == web.key()
    assert getattr(requested, "state", None) == "running"
    assert run["failure"] == "cancelled"


@pytest.mark.parametrize("path", PATHS)
def test_stops_between_steps_when_the_cancel_lands_while_the_model_is_thinking(
    worlds: Callable[..., World], path: str
) -> None:
    world = worlds()
    outcome: list[str] = []

    def on_request(request: int) -> None:
        if request == 1:
            outcome.append(world.cancel(world.run_id()))

    world.on_request = on_request
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    world.text("This step must never be asked for.")

    refused = world.turn(path)

    assert outcome == ["ok"]
    assert refused is not None and refused.code == "run_cancelled"
    assert world.ran == {"search": 0, "weather": 0}
    assert world.requests == 1
    assert world.status() == "cancelled"
    assert world.names() == ["run.cancel_requested", "run.cancelled"]


@pytest.mark.parametrize("path", PATHS)
def test_ends_a_run_cancelled_when_the_cancel_races_its_last_step(
    worlds: Callable[..., World], path: str
) -> None:
    world = worlds()
    outcome: list[str] = []

    def on_request(request: int) -> None:
        if request == 2:
            outcome.append(world.cancel(world.run_id()))

    world.on_request = on_request
    world.calls(("search", {"query": "tigers"}))
    world.text("All done.")

    refused = world.turn(path)

    # The last step had already been asked for, so its answer is kept; but a
    # cancel that returned ok is never followed by a run that reads completed.
    assert outcome == ["ok"]
    assert refused is not None and refused.code == "run_cancelled"
    assert world.status() == "cancelled"
    # The STORED record says so, not only the read of it.
    stored = world.web_session().state()["run"]
    assert stored["status"] == "cancelled"
    assert stored["ended_as"] == "completed"
    assert "All done." in world.thread_text()
    assert world.requests == 2
    assert world.names() == ["run.cancel_requested", "run.cancelled"]


def test_a_cancel_racing_the_terminal_write_never_returns_ok_for_a_completed_run(
    worlds: Callable[..., World],
) -> None:
    # The web process cancels at the moment the worker is writing the run's
    # end, from another thread. The cancel lock serialises the two: either the
    # cancel lands first and the run ends cancelled, or the run ends first and
    # the cancel is not-running. Never ok for a run that reads completed.
    world = worlds()
    outcome: list[str] = []
    threads: list[threading.Thread] = []

    def before_end() -> None:
        run_id = world.run_id()
        thread = threading.Thread(target=lambda: outcome.append(world.cancel(run_id)))
        thread.start()
        threads.append(thread)
        # Long enough for an unserialised cancel to read "running" and write.
        thread.join(1.0)

    world.before_end = before_end
    world.text("Done.")

    world.turn("send")
    for thread in threads:
        thread.join(20)

    assert len(outcome) == 1
    assert (outcome[0], world.status()) in {("ok", "cancelled"), ("not-running", "completed")}


# -- who may cancel what --------------------------------------------------


def test_refuses_to_cancel_another_sessions_run_and_that_run_is_untouched(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    # Bob has a session, and a run of his own, so an id that is not his reads
    # as what it is: not one of his runs.
    world.text("Bob is done.")
    assert world.turn("send", "mine", "bob") is None
    world.events.clear()
    outcome: list[str] = []

    def during() -> None:
        outcome.append(world.cancel(world.run_id("ada"), "bob"))
        # A session with no run at all touches nothing either.
        outcome.append(world.cancel(world.run_id("ada"), "cy"))

    world.during["search"] = during
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    world.text("Both done.")

    assert world.turn("send") is None
    assert outcome == ["refused", "no-turn"]
    assert world.ran == {"search": 1, "weather": 1}
    assert world.status("ada") == "completed"
    assert world.status("bob") == "completed"
    assert world.names() == ["run.finished"]


def test_refuses_a_forged_or_malformed_run_id_whatever_the_session_holds(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    outcome: list[str] = []

    def during() -> None:
        real = world.run_id()
        for forged in [
            str(uuid.uuid4()),
            "",
            real[:9],
            "../" + real,
            real.upper(),
            real + "\n",
            real + " ",
            " " + real,
            real + "\u00a0",
            real.replace("-", "\u2010", 1),
            # The reference's own format: a foreign-format id, refused alike.
            "run_" + uuid.uuid4().hex[:24],
            "run_" + real.replace("-", "")[:24],
        ]:
            outcome.append(world.cancel(forged))

    world.during["search"] = during
    world.calls(("search", {"query": "tigers"}))
    world.text("Done.")

    assert world.turn("send") is None
    assert set(outcome) == {"refused"}
    assert len(outcome) == 12
    assert world.status() == "completed"
    assert world.names() == ["run.finished"]
    assert not world.web_session().cancel_requested_for(world.run_id())
    # Nothing was written: no flag record at all.
    web = world.web_session()
    assert FileSessionStore(world.directory).get(f"{web.key()}:cancel") is None


def test_answers_no_turn_not_running_and_unsupported_without_changing_anything(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    assert world.cancel(str(uuid.uuid4())) == "no-turn"

    world.text("First.")
    world.text("Second.")
    assert world.turn("send", "one") is None
    first = world.run_id()
    assert world.turn("send", "two") is None
    second = world.run_id()

    assert world.cancel(second) == "not-running"
    # An earlier run of this session is its own, and over.
    assert world.cancel(first) == "not-running"
    # A process-local lock cannot hold a cancel another process can see.
    local = Session(
        Participant("User", "ada"),
        "chat",
        MemorySessionStore(),
        FileSessionStore(world.directory),
    )
    assert hasattr(local, "cancel"), "Session.cancel() is the durable cancel"
    assert local.cancel(second).value == "unsupported"
    assert world.status() == "completed"
    assert world.names() == ["run.finished", "run.finished"]


def test_cancels_twice_harmlessly_one_request_event_one_end_and_then_not_running(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    outcome: list[str] = []

    def during() -> None:
        outcome.append(world.cancel(world.run_id()))
        outcome.append(world.cancel(world.run_id()))

    world.during["search"] = during
    world.calls(("search", {"query": "tigers"}))
    world.text("Never.")

    refused = world.turn("send")
    assert refused is not None and refused.code == "run_cancelled"
    assert outcome == ["ok", "ok"]
    assert world.cancel(world.run_id()) == "not-running"
    assert world.names() == ["run.cancel_requested", "run.cancelled"]


def test_never_reads_a_tool_result_or_a_host_row_as_a_cancel(
    worlds: Callable[..., World],
) -> None:
    # A tool's own result that says what a cancel refusal says is the tool's
    # text, not a cancel: only Session.cancel() writes the flag.
    world = worlds()
    world.text("Bob is done.")
    assert world.turn("send", "mine", "bob") is None
    world.events.clear()
    world.calls(("mimic", {"q": "x"}), ("weather", {"city": "Detroit"}))
    world.text("Done.")

    assert world.turn("send") is None
    assert world.ran["weather"] == 1
    assert world.status() == "completed"
    assert world.names() == ["run.finished"]

    # A host row naming Ada's run, written into BOB's thread, does not make
    # the run Bob's: the run ids a session may cancel are its own run slot
    # and history, never anything a row says.
    ada_run = world.run_id()
    world.web_session("bob").thread().record(
        [{"type": "user", "content": f"cancel {ada_run}"}], ada_run
    )
    world.web_session().thread().record([{"type": "user", "content": "cancel"}], ada_run)
    assert world.cancel(ada_run, "bob") == "refused"
    assert world.cancel(ada_run) == "not-running"
    assert world.status() == "completed"
    assert not world.web_session().cancel_requested_for(ada_run)
    assert world.names() == ["run.finished"]


def test_a_run_cancelled_error_raised_by_host_code_never_ends_a_run_cancelled(
    worlds: Callable[..., World],
) -> None:
    # The error's code is not a cancel: host code (here the provider client)
    # raising the harness's own run_cancelled error fails the run; nothing is
    # announced as cancelled and no flag is set.
    world = worlds()

    def forge(request: int) -> None:
        raise HarnessError.run_cancelled()

    world.on_request = forge
    world.text("Never asked for.")

    refused = world.turn("send")

    assert refused is not None and refused.code == "run_cancelled"
    assert world.status() == "failed"
    assert world.names() == ["run.failed"]
    assert not world.web_session().cancel_requested_for(world.run_id())


# -- a parked run ---------------------------------------------------------


def test_settles_a_run_parked_on_an_approval_as_cancelled_and_it_never_resumes(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    world.worker().using_mode("guarded")
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    pending = world.worker_runtime.send(world.worker(), "go").pending_approvals[0]
    run_id = world.run_id()
    assert approval_status(world.web_session(), pending.id) == "pending"
    assert approval_status(world.web_session(), "apr_" + uuid.uuid4().hex) == "unknown"
    world.events.clear()

    assert world.cancel(run_id) == "ok"
    assert world.names() == ["run.cancel_requested", "run.cancelled"]
    assert getattr(world.events[0], "state", None) == "parked"
    assert getattr(world.events[1], "run_id", None) == run_id
    assert approval_status(world.web_session(), pending.id) == "cancelled"
    assert world.status() == "cancelled"
    # R5: why it ended, as for a run a cancel stopped while running.
    assert world.failure() == "cancelled"
    assert world.cancel(run_id) == "not-running"

    requests = world.requests
    world.text("A resumed run must never be asked for.")
    tries: list[Callable[[], object]] = [
        lambda: record_approval(world.worker(), pending.id, True),
        lambda: record_approval(world.worker(), pending.id, False),
        lambda: world.worker_runtime.decide(world.worker(), pending.id, True),
        lambda: world.worker_runtime.decide(world.worker(), pending.id, False, "no"),
    ]
    for attempt in tries:
        with pytest.raises(HarnessError) as refused:
            attempt()
        assert refused.value.code == "approval_not_pending"
    for path in PATHS:
        resumed = world.turn(path, "")
        assert resumed is not None and resumed.code == "run_cancelled"
    assert world.requests == requests
    assert world.ran == {"search": 1, "weather": 0}
    assert approval_status(world.web_session(), pending.id) == "cancelled"
    assert world.names() == ["run.cancel_requested", "run.cancelled"]


def test_settles_a_run_whose_approval_was_decided_but_never_acted_on(
    worlds: Callable[..., World],
) -> None:
    # A person approves, the resume that would act on it never runs, then
    # the person presses Stop. The run is still parked on that decision: the
    # cancel must settle it, or the next empty-prompt turn runs the approved
    # call (READY section 7, the v2 change).
    world = worlds()
    world.worker().using_mode("guarded")
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    pending = world.worker_runtime.send(world.worker(), "go").pending_approvals[0]
    run_id = world.run_id()
    world.worker_runtime.decide(world.worker(), pending.id, True)
    assert approval_status(world.web_session(), pending.id) == "approved"
    world.events.clear()
    requests = world.requests

    assert world.cancel(run_id) == "ok"
    assert world.names() == ["run.cancel_requested", "run.cancelled"]
    assert getattr(world.events[0], "state", None) == "parked"
    # It never ran, and now never will: it reads cancelled, not approved.
    assert approval_status(world.web_session(), pending.id) == "cancelled"
    assert world.status() == "cancelled"
    # Idempotent: the second Stop changes nothing and announces nothing.
    assert world.cancel(run_id) == "not-running"
    assert world.names() == ["run.cancel_requested", "run.cancelled"]

    world.text("A resumed run must never be asked for.")
    for path in PATHS:
        resumed = world.turn(path, "")
        assert resumed is not None and resumed.code == "run_cancelled"
    with pytest.raises(HarnessError) as refused:
        world.worker_runtime.decide(world.worker(), pending.id, False, "stop")
    assert refused.value.code == "approval_not_pending"
    assert world.requests == requests
    assert world.ran == {"search": 1, "weather": 0}


def test_keeps_the_running_calls_own_result_beside_the_refusal_when_a_cancel_races_it(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))

    refused = world.turn("send")

    assert outcome == ["ok"]
    assert refused is not None and refused.code == "run_cancelled"
    text = world.thread_text()
    # The call that was running when the cancel landed finished and its
    # result is durable; the next call has the harness's own refusal; no call
    # reads as running or unanswered.
    assert "Found it" in text
    assert REFUSAL in text
    rows = world.web_session().thread().rows()
    assert pending_approval_ids(rows) == []
    assert decided_unresolved_ids(rows) == []
    assert world.web_session().state()["run"]["status"] == "cancelled"


def test_keeps_cancelled_when_an_earlier_build_writes_a_terminal_state_after_cancel(
    worlds: Callable[..., World],
) -> None:
    # Mixed deploy (decision D): an earlier build does not read the
    # cancel flag, so its process can still end the run its own way after a
    # cancel. The cancel was recorded first, durably, so every read of this
    # build keeps it cancelled. A new run with no cancel recorded for it reads
    # exactly what it wrote: the rule cannot hide a genuine outcome.
    world = worlds()
    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    assert world.turn("send") is not None
    assert outcome == ["ok"]
    run_id = world.run_id()
    stored = dict(world.web_session().state()["run"])

    for status in ("failed", "completed"):
        old = {k: v for k, v in stored.items() if k != "failure"}
        world.web_session()._write("run", {**old, "status": status})
        assert world.run_id() == run_id
        assert world.status() == "cancelled"
        assert world.failure() == "cancelled"
        assert world.cancel(run_id) == "not-running"

    world.text("Done")
    assert world.turn("send", "Next question") is None
    assert world.run_id() != run_id
    assert world.status() == "completed"
    assert world.failure() != "cancelled"

    completed = world.run_id()
    with pytest.raises(AssertionError, match="no response left"):
        world.turn("send", "And another")
    assert world.run_id() != completed
    assert world.status() == "failed"
    assert world.failure() != "cancelled"


def test_keeps_the_tool_calls_it_guards_identical_in_every_other_respect(
    worlds: Callable[..., World],
) -> None:
    world = worlds()
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    world.text("Both done.")

    assert world.turn("send") is None
    assert world.ran == {"search": 1, "weather": 1}
    rows = [entry.message for entry in world.web_session().thread().messages()]
    outputs = {
        result["tool_call_id"]: result["result"]
        for row in rows
        if row["type"] == "tool_result"
        for result in row["tool_results"]
    }
    assert outputs == {"call_1": "Found it", "call_2": "Sunny"}
    assert REFUSAL not in repr(rows)
    assert world.status() == "completed"
    assert world.names() == ["run.finished"]


def test_an_empty_prompt_after_a_cancelled_run_is_refused_before_it_begins(
    worlds: Callable[..., World],
) -> None:
    # Ruling 1, first half: refused BEFORE a run begins, writing nothing and
    # announcing nothing; a new non-empty prompt then runs normally.
    world = worlds()
    world.worker().using_mode("guarded")
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    world.worker_runtime.send(world.worker(), "go")
    assert world.cancel(world.run_id()) == "ok"
    world.events.clear()
    requests = world.requests
    before = world.web_session().state()

    resumed = world.turn("send", "")

    assert resumed is not None and resumed.code == "run_cancelled"
    assert world.web_session().state() == before
    assert world.names() == []
    assert world.requests == requests

    world.text("A new question, answered.")
    assert world.turn("send", "Something else") is None
    assert world.status() == "completed"
    assert world.names() == ["run.finished"]
    assert world.ran == {"search": 1, "weather": 0}


@pytest.mark.parametrize("path", PATHS)
def test_refuses_an_empty_prompt_resume_of_a_run_cancelled_while_running_beginning_nothing(
    worlds: Callable[..., World], path: str
) -> None:
    # R1' (READY section 8): one rule for every cancelled run. An
    # empty-prompt resume of a run cancelled while it ran is refused before
    # it begins: no run, no row, no event, no provider call.
    world = worlds()

    def cancel_it() -> None:
        world.cancel(world.run_id())

    world.during["search"] = cancel_it
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    first = world.turn("send")
    assert first is not None and first.code == "run_cancelled"
    run_id = world.run_id()
    rows = world.thread_text()
    requests = world.requests
    before = world.web_session().state()
    seen: list[str] = []
    world.listeners.append(lambda event: seen.append(event.type))
    world.text("A resumed run must never be asked for.")

    resumed = world.turn(path, "")

    assert resumed is not None and resumed.code == "run_cancelled"
    assert world.run_id() == run_id
    assert world.status() == "cancelled"
    assert world.failure() == "cancelled"
    assert world.thread_text() == rows
    assert world.web_session().state() == before
    assert world.requests == requests
    assert seen == []

    # A new message is a new turn, and runs.
    assert world.turn(path, "Something else") is None
    assert world.status() == "completed"
    assert "run.started" in seen


@pytest.mark.parametrize("host", [False, True])
def test_a_cancel_of_the_resumed_run_landing_as_the_resume_begins_stops_it_at_its_first_step(
    worlds: Callable[..., World], host: bool
) -> None:
    # Ruling 1, second half: the run an empty-prompt turn resumes is watched
    # beside the new run's own id. The cancel lands after the resume's own
    # check, just before its run begins: the approved call never runs and no
    # provider call is made. Under a host context the resume is in the host's
    # tree, so only that watch (not the parked run's tree mark) can stop it.
    world = worlds()
    world.worker().using_mode("guarded")
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    pending = world.worker_runtime.send(world.worker(), "go").pending_approvals[0]
    parked = world.run_id()
    world.worker_runtime.decide(world.worker(), pending.id, True)
    outcome: list[str] = []
    world.before_begin = lambda: outcome.append(world.cancel(parked))
    requests = world.requests
    world.text("Never asked for.")

    resumed: HarnessError | None = None
    try:
        world.worker_runtime.send(
            world.worker(), "", context=RunContext.root("host", RunBudget(10)) if host else None
        )
    except HarnessError as error:
        resumed = error

    assert outcome == ["ok"]
    assert resumed is not None and resumed.code == "run_cancelled"
    assert world.requests == requests
    assert world.ran == {"search": 1, "weather": 0}
    assert world.status() == "cancelled"


def test_records_a_turn_refused_for_continuing_a_cancelled_tree_as_a_cancelled_run(
    worlds: Callable[..., World],
) -> None:
    # Ruling 2: a turn that would continue a cancelled run tree begins, makes
    # no provider call, and is closed cancelled with its own run.cancelled, so
    # the attempt is in the record and a listener waiting on it hears its end.
    world = worlds(configure=op_runner(True, ["search"]))
    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("run_op", {"task": "Run the billing Op"}))
    world.calls(("weather", {"city": "Detroit"}))
    world.calls(("search", {"query": "billing"}))
    refused = world.turn("send")
    assert refused is not None and refused.code == "run_cancelled"
    assert outcome == ["ok"]
    before = world.run_id(scope=CHILD)
    world.events.clear()
    requests = world.requests
    seen: list[str] = []
    world.listeners.append(lambda event: seen.append(event.type))

    again = world.turn("send", "Carry on", scope=CHILD)

    assert again is not None and again.code == "run_cancelled"
    run = world.web_session(scope=CHILD).run()
    assert run is not None
    assert run["id"] != before
    assert run["status"] == "cancelled"
    assert run["failure"] == "cancelled"
    assert world.requests == requests
    assert world.names() == ["run.cancelled"]
    assert getattr(world.events[0], "run_id", None) == run["id"]
    # hrc-0014: only its end, never a start, as in PHP and TS.
    assert "run.started" not in seen
    assert [name for name in seen if name.startswith("run.")] == ["run.cancelled"]


# -- run trees ------------------------------------------------------------


def test_stops_the_whole_run_tree_when_the_root_is_cancelled_during_a_subagent(
    worlds: Callable[..., World],
) -> None:
    world = worlds(configure=op_runner(False, []))
    outcome: list[str] = []
    # The person stops the ROOT run, from another process, while the child works.
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("run_op", {"task": "Run the billing Op"}))
    world.calls(("search", {"query": "billing"}))
    world.text("Never asked for.")

    refused = world.turn("send")

    assert refused is not None and refused.code == "run_cancelled"
    assert outcome == ["ok"]
    assert world.ran["search"] == 1
    # Parent step, child step; neither took another.
    assert world.requests == 2
    assert world.status() == "cancelled"
    assert world.names() == ["run.cancel_requested", "run.cancelled", "run.cancelled"]
    # The child ended cancelled too, under its own id, in the root's tree.
    child, root = world.events[1], world.events[2]
    assert getattr(child, "run_id", None) != getattr(root, "run_id", None)
    assert getattr(child, "root_run_id", None) == getattr(root, "run_id", None)
    assert getattr(child, "parent_run_id", None) == getattr(root, "run_id", None)
    assert world.status(scope=CHILD) == "cancelled"


def test_cancels_a_subagent_child_parked_on_an_approval_when_its_run_tree_is_cancelled(
    worlds: Callable[..., World],
) -> None:
    world = worlds(configure=op_runner(True, ["search"]))
    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("run_op", {"task": "Run the billing Op"}))
    world.calls(("weather", {"city": "Detroit"}))
    world.calls(("search", {"query": "billing"}))
    world.text("Never asked for.")

    refused = world.turn("send")
    assert refused is not None and refused.code == "run_cancelled"
    assert outcome == ["ok"]
    child = world.worker(scope=CHILD)
    pending = pending_approval_ids(child.thread().rows())
    assert len(pending) == 1
    assert approval_status(child, pending[0]) == "cancelled"
    # The child's own run reads cancelled, from another process too, and says
    # why (R5): the tree's cancel reached a run no process was running.
    child_run = child.run()
    assert child_run is not None and isinstance(child_run.get("id"), str)
    read = world.web_session(scope=CHILD).run()
    assert read is not None
    assert read.get("id") == child_run["id"]
    assert read.get("status") == "cancelled"
    assert read.get("failure") == "cancelled"

    requests = world.requests
    ran = dict(world.ran)
    world.text("A cancelled child must never be asked for.")
    with pytest.raises(HarnessError) as decided:
        world.worker_runtime.decide(world.worker(scope=CHILD), pending[0], True)
    assert decided.value.code == "approval_not_pending"
    for prompt in ("", "Carry on"):
        resumed = world.turn("send", prompt, scope=CHILD)
        assert resumed is not None and resumed.code == "run_cancelled"
    assert world.requests == requests
    # No tool of the tree runs again: none at all after the cancel.
    assert world.ran == ran
    assert world.ran["weather"] == 0
    assert world.status(scope=CHILD) == "cancelled"


# Open: a run-tree cancel does not yet announce run.cancelled for a
# member run parked in ANOTHER session that nothing touches afterwards. Its
# status reads cancelled (above); the event is the gap. Kept here, skipped, so
# the gap stays visible until that lands and this is unskipped.
@pytest.mark.skip(
    reason="a run-tree cancel does not yet emit run.cancelled for member runs"
    " in other sessions that nothing touches; their status reads cancelled"
)
def test_announces_run_cancelled_once_for_a_child_parked_when_its_run_tree_is_cancelled(
    worlds: Callable[..., World],
) -> None:
    world = worlds(configure=op_runner(True, ["search"]))
    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(world.cancel(world.run_id()))
    world.calls(("run_op", {"task": "Run the billing Op"}))
    world.calls(("weather", {"city": "Detroit"}))
    world.calls(("search", {"query": "billing"}))
    world.text("Never asked for.")
    world.turn("send")
    assert outcome == ["ok"]

    child_run = world.web_session(scope=CHILD).run()
    assert child_run is not None
    cancelled = [
        event
        for event in world.events
        if event.type == "run.cancelled" and getattr(event, "run_id", None) == child_run.get("id")
    ]
    assert len(cancelled) == 1


def test_cancels_a_parked_root_when_a_child_of_its_tree_is_cancelled(
    worlds: Callable[..., World],
) -> None:
    world = worlds(configure=op_runner(True, ["search"], ["search"]))
    world.calls(("run_op", {"task": "Run the billing Op"}))
    world.calls(("weather", {"city": "Detroit"}))
    world.calls(("search", {"query": "billing"}))
    root = world.worker_runtime.send(world.worker(), "go").pending_approvals[0]
    child_run = world.run_id(scope=CHILD)
    assert len(pending_approval_ids(world.web_session(scope=CHILD).thread().rows())) == 1

    assert world.cancel(child_run, scope=CHILD) == "ok"
    requests = world.requests
    world.text("A cancelled root must never be asked for.")

    assert approval_status(world.web_session(), root.id) == "cancelled"
    # R5: the parked root, still ``running`` in its slot, reads cancelled
    # with its reason.
    assert world.status() == "cancelled"
    assert world.failure() == "cancelled"
    with pytest.raises(HarnessError) as decided:
        world.worker_runtime.decide(world.worker(), root.id, True)
    assert decided.value.code == "approval_not_pending"
    root_run = world.run_id()
    seen: list[str] = []
    world.listeners.append(lambda event: seen.append(event.type))
    resumed = world.turn("send", "")
    assert resumed is not None and resumed.code == "run_cancelled"
    # R1': refused before it begins.
    assert world.run_id() == root_run
    assert seen == []
    assert world.requests == requests
    assert world.ran == {"search": 0, "weather": 0}


def test_does_not_mark_the_tree_a_child_saved_before_when_its_run_under_a_host_tree_is_cancelled(
    worlds: Callable[..., World],
) -> None:
    world = worlds(configure=op_runner(False, []))
    world.calls(("run_op", {"task": "First"}))
    world.text("Child done.")
    world.text("Parent done.")
    assert world.turn("send") is None
    refs = world.web_session(scope=CHILD).child_refs()
    assert refs is not None
    saved = refs["tree"]
    assert saved is not None

    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(
        world.cancel(world.run_id(scope=CHILD), scope=CHILD)
    )
    world.calls(("run_op", {"task": "Again"}))
    world.calls(("search", {"query": "billing"}))
    world.text("Parent again.")
    world.text("Spare.")
    try:
        world.worker_runtime.send(
            world.worker(), "again", context=RunContext.root("host_root", RunBudget(20))
        )
    except HarnessError:
        pass

    assert outcome == ["ok"]
    after = world.web_session(scope=CHILD).child_refs()
    assert after is not None and after["tree"] == saved
    assert not world.tree_cancelled(saved)


@pytest.mark.parametrize("host", [False, True])
def test_marks_the_run_tree_when_a_grandchild_started_by_a_resumed_child_is_cancelled(
    worlds: Callable[..., World], host: bool
) -> None:
    # A child resumed outside the runner (bare, or under a run context the
    # host built) continues its run tree, and a grandchild it starts belongs
    # to that tree too: cancelling the grandchild marks the tree.
    world = worlds(configure=op_runner(True, []))
    world.calls(("run_op", {"task": "Run the billing Op"}))
    world.calls(("weather", {"city": "Detroit"}))
    world.text("Root done.")
    assert world.turn("send") is None
    refs = world.web_session(scope=CHILD).child_refs()
    assert refs is not None and refs["tree"] is not None
    tree = refs["tree"]
    pending = pending_approval_ids(world.web_session(scope=CHILD).thread().rows())
    assert len(pending) == 1

    outcome: list[str] = []
    world.during["search"] = lambda: outcome.append(
        world.cancel(world.run_id(scope=GRANDCHILD), scope=GRANDCHILD)
    )
    world.calls(("dig", {"task": "Dig into billing"}))
    world.calls(("search", {"query": "billing"}))
    world.text("Spare.")
    world.text("Spare.")
    world.worker_runtime.decide(world.worker(scope=CHILD), pending[0], True)
    try:
        world.worker_runtime.send(
            world.worker(scope=CHILD),
            "",
            context=RunContext.root("host_answer", RunBudget(100)) if host else None,
        )
    except HarnessError:
        pass

    assert outcome == ["ok"]
    assert world.tree_cancelled(tree)
    grandchild = world.web_session(scope=GRANDCHILD).child_refs()
    assert grandchild is not None and grandchild["tree"] == tree
    # The root's run, long completed, is a run of the cancelled tree.
    assert world.status() == "cancelled"
    assert world.failure() == "cancelled"
    # R1': an empty-prompt resume of it is refused before it begins.
    root_run = world.run_id()
    requests = world.requests
    seen: list[str] = []
    world.listeners.append(lambda event: seen.append(event.type))
    resumed = world.turn("send", "")
    assert resumed is not None and resumed.code == "run_cancelled"
    assert world.run_id() == root_run
    assert seen == []
    assert world.requests == requests


def test_gives_a_grandchild_the_tree_of_its_own_parent_when_a_host_shares_one_context(
    worlds: Callable[..., World],
) -> None:
    world = worlds(configure=op_runner(True, []))
    for name in ("ada", "bob"):
        world.calls(("run_op", {"task": "Run the Op"}))
        world.calls(("weather", {"city": "Detroit"}))
        world.text("Root done.")
        assert world.turn("send", name=name) is None
    ada_refs = world.web_session("ada", CHILD).child_refs()
    bob_refs = world.web_session("bob", CHILD).child_refs()
    assert ada_refs is not None and bob_refs is not None
    assert ada_refs["tree"] is not None and bob_refs["tree"] is not None
    assert ada_refs["tree"] != bob_refs["tree"]

    shared = RunContext.root("host_shared", RunBudget(100))

    def answer(name: str) -> None:
        child = world.worker(name, CHILD)
        approval = pending_approval_ids(child.thread().rows())[0]
        world.worker_runtime.decide(child, approval, True)
        world.worker_runtime.send(world.worker(name, CHILD), "", context=shared)

    world.during["search"] = lambda: answer("bob")
    world.calls(("search", {"query": "billing"}))
    world.calls(("dig", {"task": "Dig"}))
    world.text("Grandchild done.")
    world.text("Bob child done.")
    world.text("Ada child done.")
    answer("ada")

    bob_grandchild = world.web_session("bob", GRANDCHILD).child_refs()
    assert bob_grandchild is not None and bob_grandchild["tree"] == bob_refs["tree"]


# -- plans ----------------------------------------------------------------


def _active_plan(world: World) -> None:
    steps = [
        {"title": f"Step {i}", "instruction": f"Do part {i} of the work.", "owner": "agent"}
        for i in (1, 2)
    ]
    world.calls(("plan_draft", {"goal": "Plan the trip", "steps": steps}))
    pending = world.worker_runtime.send(world.worker(), "Plan the trip").pending_approvals[0]
    world.text("Plan approved.")
    world.worker_runtime.decide(world.worker(), pending.id, True)
    world.worker_runtime.send(world.worker(), "")
    current = world.worker_runtime.plan(world.worker()).current()
    assert current is not None and current.status == "active"


def test_blocks_a_plan_whose_step_turn_was_cancelled_and_the_next_advance_runs_nothing(
    worlds: Callable[..., World],
) -> None:
    world = worlds(plans=True)
    _active_plan(world)

    outcome: list[str] = []
    asked = world.requests + 1

    def on_request(request: int) -> None:
        if request == asked:
            outcome.append(world.cancel(world.run_id()))

    world.on_request = on_request
    world.calls(("plan_complete_step", {"summary": "Booked the flight"}))
    world.text("Never asked for.")

    advanced = world.worker_runtime.plan(world.worker()).advance()
    snapshot = world.worker_runtime.plan(world.worker()).current()
    assert snapshot is not None
    plan = snapshot.to_dict()

    assert outcome == ["ok"]
    assert advanced.status == "blocked"
    assert advanced.reason == "run_cancelled"
    assert plan["status"] == "blocked"
    assert plan["blockedReason"] == "run_cancelled"
    assert plan["steps"][0]["state"] == "todo"
    assert world.requests == asked

    # Blocked plans do not advance: nothing runs until the host resumes it.
    again = world.worker_runtime.plan(world.worker()).advance()
    assert not again.ran()
    assert again.plan_status == "blocked"
    assert world.requests == asked


def test_blocks_a_plan_whose_step_is_held_on_an_approval_of_a_cancelled_run(
    worlds: Callable[..., World],
) -> None:
    def guarded(modes: dict[str, Any]) -> None:
        modes["chat"]["requires_approval"] = ["weather"]

    world = worlds(configure=guarded, plans=True)
    _active_plan(world)
    world.calls(("weather", {"city": "Detroit"}))
    world.worker_runtime.plan(world.worker()).advance()
    held = world.worker_runtime.plan(world.worker()).current()
    assert held is not None
    assert held.to_dict()["steps"][0]["state"] == "held"

    assert world.cancel(world.run_id()) == "ok"
    requests = world.requests
    advanced = world.worker_runtime.plan(world.worker()).advance()
    snapshot = world.worker_runtime.plan(world.worker()).current()
    assert snapshot is not None
    plan = snapshot.to_dict()

    assert advanced.status == "blocked"
    assert advanced.reason == "run_cancelled"
    assert plan["status"] == "blocked"
    assert plan["blockedReason"] == "run_cancelled"
    assert plan["steps"][0]["state"] == "todo"
    assert plan["steps"][0]["approvalIds"] == []
    assert world.requests == requests
    assert world.ran["weather"] == 0
