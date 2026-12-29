"""A session is its key and its store. A turn on a session of the same key in another
store is a turn of its own: it holds that store's lease, and the outer one keeps its own.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import Context
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H
from prism_harness import session as session_module

_DONE = H.LlmResponse(text="done", finish_reason="stop")


def _reply(*names: str) -> H.LlmResponse:
    calls = [H.LlmToolCall(f"call-{name}", name, {}) for name in names]
    return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)


class _Tool:
    def __init__(self, name: str, action: Callable[[], Any]) -> None:
        self.name = name
        self._action = action

    def handle(self, _arguments: dict[str, Any]) -> Any:
        return self._action()


class _Remote:
    """A store of an application: two of these can stand on one database."""

    def __init__(self, database: H.MemorySessionStore) -> None:
        self._database = database

    def durability(self) -> H.Durability:
        return H.Durability.DURABLE

    def lock_scope(self) -> str:
        return "distributed"

    def sharing_scope(self) -> str:
        return "distributed"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._database, name)


class _App:
    """One conversation of one user in ``store``: every tool but ``look`` asks first."""

    def __init__(self, store: Any, *answers: Any, **tools: Callable[[], Any]) -> None:
        self.answers = list(answers)
        self.ran: list[str] = []
        self._harness = H.PrismHarness(
            drivers={"store": lambda: store}, stores={"ephemeral": "store", "durable": "store"}
        )
        registry = H.ToolRegistry()
        for name, action in tools.items():
            registry.register(_Tool(name, self._counted(name, action)))
        asks = [name for name in tools if name != "look"]
        mode = {"tools": ["*"], "requires_approval": asks, "max_steps": 20}
        self.runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry({"default": "build", "modes": {"build": mode}}),
            tools=registry,
        )

    def _counted(self, name: str, action: Callable[[], Any]) -> Callable[[], Any]:
        def run() -> Any:
            self.ran.append(name)
            return action()

        return run

    def _client(self, _request: H.LlmRequest) -> H.LlmResponse:
        answer = self.answers.pop(0)
        made = answer() if callable(answer) else answer
        assert isinstance(made, H.LlmResponse)
        return made

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def ask_and_approve(self) -> None:
        for pending in self.runtime.send(self.session(), "go").pending_approvals:
            H.record_approval(self.session(), pending.id, True)

    def send(self, prompt: str = "") -> str:
        """The code this turn is refused with, or that it was done."""
        try:
            self.runtime.send(self.session(), prompt)
        except H.HarnessError as error:
            return str(getattr(error.code, "value", error.code))
        return "done"

    def by_another_worker(self) -> str:
        return Context().run(self.send)

    def lease(self) -> Any:
        """The lease of a turn on the session, as its store has it."""
        return self.session()._lock_store.get(f"{self.session().key()}:lease")

    def lose_the_lease(self) -> None:
        """Another worker has taken the session since."""
        session = self.session()
        session._lock_store.put(f"{session.key()}:lease", {"token": "of-another-worker"})

    def rows(self) -> list[dict[str, Any]]:
        return self.session().thread().rows()


def _files(folder: Path) -> tuple[Any, Any]:
    return H.FileSessionStore(folder), H.FileSessionStore(folder)


def _databases(_folder: Path) -> tuple[Any, Any]:
    database = H.MemorySessionStore()
    return _Remote(database), _Remote(database)


def test_another_worker_is_refused_while_a_turn_runs_inside_a_call_of_another_store(
    tmp_path: Path,
) -> None:
    said: list[str] = []
    leases: list[Any] = []

    def pay() -> str:
        leases.extend([inner.lease(), outer.lease()])
        said.append(inner.by_another_worker())
        return "paid"

    inner = _App(
        H.FileSessionStore(tmp_path / "inner"),
        _reply("pay"),
        _DONE,
        pay=pay,
    )
    inner.ask_and_approve()
    outer = _App(
        H.FileSessionStore(tmp_path / "outer"),
        _reply("ask"),
        _DONE,
        ask=lambda: said.append(inner.send()),
    )
    outer.ask_and_approve()

    assert outer.send() == "done"
    assert said == ["run_live", "done"]
    assert inner.ran == ["pay"]
    assert outer.ran == ["ask"]
    # Each store held a lease of its own meanwhile, and holds none now.
    assert len({lease["token"] for lease in leases}) == 2
    assert [inner.lease(), outer.lease()] == [None, None]


@pytest.mark.parametrize("lost", ["inner", "outer"])
def test_a_lost_lease_ends_only_the_turn_in_its_store(tmp_path: Path, lost: str) -> None:
    said: list[str] = []
    apps: dict[str, _App] = {}

    def pay() -> str:
        apps[lost].lose_the_lease()
        return "paid"

    inner = _App(H.FileSessionStore(tmp_path / "inner"), _reply("pay"), _DONE, pay=pay)
    inner.ask_and_approve()
    outer = _App(
        H.FileSessionStore(tmp_path / "outer"),
        _reply("ask"),
        _DONE,
        ask=lambda: said.append(inner.send()),
    )
    outer.ask_and_approve()
    apps.update(inner=inner, outer=outer)

    said.append(outer.send())
    assert dict(zip(["inner", "outer"], said, strict=True)) == {
        "inner": "done",
        "outer": "done",
        lost: "session_lock_lost",
    }
    assert [inner.ran, outer.ran] == [["pay"], ["ask"]]


def test_a_call_of_that_turn_cannot_send_on_its_own_session(tmp_path: Path) -> None:
    said: list[Any] = []

    def pay() -> str:
        before = inner.rows()
        said.append(inner.send("again"))
        said.append(inner.rows() == before)
        return "paid"

    inner = _App(
        H.FileSessionStore(tmp_path / "inner"),
        _reply("pay", "ship"),
        _DONE,
        pay=pay,
        ship=lambda: "shipped",
    )
    inner.ask_and_approve()
    outer = _App(
        H.FileSessionStore(tmp_path / "outer"),
        _reply("ask"),
        _DONE,
        ask=lambda: said.append(inner.send()),
    )
    outer.ask_and_approve()

    assert outer.send() == "done"
    assert said == ["session_locked", True, "done"]
    # The yes to the second call was still there for the turn that carries it out.
    assert inner.ran == ["pay", "ship"]


@pytest.mark.parametrize("stores", [_files, _databases], ids=["files", "a-store-of-its-own"])
def test_two_objects_on_one_store_are_one_session(
    tmp_path: Path, stores: Callable[[Path], tuple[Any, Any]]
) -> None:
    one, two = stores(tmp_path)
    said: list[Any] = []

    def pay() -> str:
        before = twin.rows()
        said.append(twin.send("again"))
        said.append(twin.rows() == before)
        return "paid"

    twin = _App(two)
    app = _App(one, _reply("pay", "ship"), _DONE, pay=pay, ship=lambda: "shipped")
    app.ask_and_approve()

    assert app.send() == "done"
    assert said == ["session_locked", True]
    assert app.ran == ["pay", "ship"]


@pytest.mark.parametrize("stores", [_files, _databases], ids=["files", "a-store-of-its-own"])
def test_a_call_of_a_turn_that_lost_its_lease_is_not_carried_out_by_a_turn_inside_it(
    tmp_path: Path, stores: Callable[[Path], tuple[Any, Any]]
) -> None:
    one, two = stores(tmp_path)
    said: list[Any] = []

    def pay() -> str:
        app.lose_the_lease()
        before = twin.rows()
        said.append(twin.send())
        said.append(twin.rows() == before)
        return "paid"

    twin = _App(two, _DONE, pay=lambda: "paid", ship=lambda: "shipped")
    app = _App(one, _reply("pay", "ship"), _DONE, pay=pay, ship=lambda: "shipped")
    app.ask_and_approve()

    assert app.send() == "session_lock_lost"
    assert said == ["session_locked", True]
    assert app.ran + twin.ran == ["pay"]


def test_the_outer_turn_keeps_its_lease_through_a_longer_turn_in_another_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [session_module.lease_now()]
    monkeypatch.setattr(session_module, "lease_now", lambda: now[0])
    said: list[str] = []

    def later(answer: H.LlmResponse) -> Callable[[], H.LlmResponse]:
        def answered() -> H.LlmResponse:
            now[0] += half
            return answer

        return answered

    steps = [later(_reply("look")) for _ in range(5)]
    inner = _App(H.FileSessionStore(tmp_path / "inner"), *steps, _DONE, look=lambda: "seen")

    def ask() -> str:
        began = now[0]
        said.append(inner.send("go"))
        assert now[0] - began == 5 * half
        said.append(outer.by_another_worker())
        return "asked"

    outer = _App(H.FileSessionStore(tmp_path / "outer"), _reply("ask"), _DONE, ask=ask)
    half = outer.runtime.lock_ttl(outer.session()) // 2
    outer.ask_and_approve()

    assert outer.send() == "done"
    assert said == ["done", "run_live"]
    assert outer.ran == ["ask"]
