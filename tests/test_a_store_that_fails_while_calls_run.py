"""When the store fails while the calls of a reply run, the application gets the first
error. No finished call runs again, and the model reads its result where it could be stored."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_runtime import once

import prism_harness.session as session_module
from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)
from prism_harness.stores.file import FileSessionStore

TOOLS = {"system_prompt": "Be brief.", "tools": ["pay", "refusing"], "max_steps": 4}
MODES = ModeRegistry(
    {"default": "chat", "modes": {"chat": TOOLS, "asking": {**TOOLS, "requires_approval": ["pay"]}}}
)
ALWAYS = range(1, 99)
MODE_READ, REFUSED = "use 1 failed", "call_not_authorized"
KEPT, NOT_KNOWN = "paid 1", "it may have run"
NOT_STARTED = "Not run: the call could not be started."


class Store(FileSessionStore):
    """Counts how often it is used once it is ``watched``; the uses in ``failing`` fail.

    A row of a turn takes four uses: the lease, the conversation, the lease once more in
    the step that writes, and the write."""

    failing: frozenset[int] = frozenset()
    watched = False
    uses = 0

    def _use(self) -> None:
        if self.watched:
            self.uses += 1
            if self.uses in self.failing:
                raise OSError(f"use {self.uses} failed")

    def get(self, key: str) -> dict[str, Any] | None:
        self._use()
        return super().get(key)

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._use()
        super().put(key, payload, ttl_seconds)


@pytest.mark.parametrize(
    ("mode", "second", "failing", "error", "first"),
    [
        ("chat", "pay", {1}, MODE_READ, KEPT),
        ("chat", "pay", {1, 2}, MODE_READ, NOT_KNOWN),
        ("chat", "pay", {1, *range(6, 99)}, MODE_READ, KEPT),
        ("chat", "pay", ALWAYS, MODE_READ, NOT_KNOWN),
        ("chat", "refusing", {1}, REFUSED, NOT_KNOWN),
        ("chat", "refusing", range(5, 99), REFUSED, KEPT),
        ("chat", "refusing", ALWAYS, REFUSED, NOT_KNOWN),
        ("asking", "pay", {1}, MODE_READ, KEPT),
        ("asking", "pay", {1, 2}, MODE_READ, NOT_KNOWN),
        ("asking", "pay", {1, *range(6, 99)}, MODE_READ, KEPT),
        ("asking", "pay", ALWAYS, MODE_READ, NOT_KNOWN),
    ],
    ids=[
        "between-two-calls",
        "between-two-calls-and-storing-the-result",
        "between-two-calls-and-ending-the-run",
        "between-two-calls-and-from-then-on",
        "storing-the-result-after-the-error-of-a-tool",
        "ending-the-run-after-the-error-of-a-tool",
        "from-the-error-of-a-tool-on",
        "between-two-approved-calls",
        "between-two-approved-calls-and-storing-the-result",
        "between-two-approved-calls-and-ending-the-run",
        "between-two-approved-calls-and-from-then-on",
    ],
)
def test_the_first_error_is_raised_and_no_finished_call_runs_again(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    second: str,
    failing: Any,
    error: str,
    first: str,
) -> None:
    store, ran, requests = Store(tmp_path), list[int](), list[LlmRequest]()
    store.failing = frozenset(failing)

    class Pay:
        name = "pay"

        def handle(self, args: dict[str, Any]) -> Any:
            ran.append(args.get("n", -1))
            store.watched = store.watched or (args["n"] == 1 and second == "pay")
            return f"paid {args['n']}"

    class Refusing:
        name = "refusing"

        def handle(self, args: dict[str, Any]) -> Any:
            store.watched = True
            raise HarnessError.call_not_authorized("refusing")

    calls = [LlmToolCall("c1", "pay", {"n": 1}), LlmToolCall("c2", second, {"n": 2})]
    tools = ToolRegistry().register(Pay()).register(Refusing())
    runtime = AgentRuntime(client=once(calls, requests), modes=MODES, tools=tools)
    harness = PrismHarness(
        drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode(mode).using_provider("anthropic").using_model("claude-sonnet-5-5")

    with pytest.raises((HarnessError, OSError)) as raised:
        for pending in runtime.send(session, "go").pending_approvals:
            record_approval(session, pending.id, True)
        runtime.send(session, "")
    assert getattr(raised.value, "code", str(raised.value)) == error
    assert ran == [1]

    store.watched = False
    # The turn that failed may not have been able to give its lease back: it runs out.
    later = session_module.lease_now() + runtime.lock_ttl(session) + 1
    monkeypatch.setattr(session_module, "lease_now", lambda: later)
    runtime.send(session, "next")
    runtime.send(session, "more")
    results = [r for row in requests[-1].messages for r in row.get("tool_results", [])]
    read = {result["tool_call_id"]: result["result"] for result in results}
    assert read["c1"].endswith(first)
    if mode == "asking":  # The call that was not reached keeps its yes.
        assert (ran, read["c2"]) == ([1, 2], "paid 2")
    else:
        # Told only where its start was not tried and the store took that text.
        not_started = second == "pay" and first == KEPT
        assert ran == [1] and read["c2"].endswith(NOT_STARTED if not_started else NOT_KNOWN)
