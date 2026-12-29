"""A conversation that calls a subagent, in the mode ``first`` until it is switched to
``second``. The subagent uses one tool, which counts how often it ran.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import prism_harness as H
from prism_harness.plans.service import Plans

AGENT = "support"
WORKER = {"mode": "worker", "description": "Looks something up."}
#: What the mode ``second`` declares under the name the first one has ``WORKER`` under.
CHANGES: dict[str, dict[str, Any] | None] = {
    "same": WORKER,
    "other-steps": {**WORKER, "max_steps": 5},
    "other-description": {**WORKER, "description": "Buys something."},
    "not-declared": None,
}
_STEPS = [{"title": "Look", "instruction": "Look something up.", "owner": "agent"}]
_ARGUMENTS: dict[str, dict[str, Any]] = {"plan_draft": {"goal": "Look", "steps": _STEPS}}
NOT_OFFERED = "Tool call was not run because its tool is not offered"


class DurableMemory(H.MemorySessionStore):
    def durability(self) -> H.Durability:
        return H.Durability.DURABLE


class Counting:
    def __init__(self, name: str, desk: Desk) -> None:
        self.name = name
        self._desk = desk

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._desk.ran.append(self.name)
        if self.name == "turn":
            self._desk.switch()
        return f"{self.name} done"


class Desk:
    def __init__(
        self,
        first: dict[str, Any] | None = WORKER,
        second: dict[str, Any] | None = WORKER,
        *,
        kind: str = "factory",
        agent: str | None = None,
        asks: bool = True,
        calls: tuple[str, ...] = ("research",),
        in_first: dict[str, Any] | None = None,
        in_second: dict[str, Any] | None = None,
    ) -> None:
        self.ran: list[str] = []
        self.requests: list[H.LlmRequest] = []
        #: What happens while the model answers.
        self.while_answering: Callable[[], object] = lambda: None
        self._agent, self._calls = agent, calls
        self.memory, durable = H.MemorySessionStore(), DurableMemory()
        self.harness = H.PrismHarness(
            drivers={"memory": lambda: self.memory, "durable": lambda: durable},
            stores={"ephemeral": "memory", "durable": "durable"},
        )

        def mode(declared: dict[str, Any] | None, **more: Any) -> dict[str, Any]:
            made = {"tools": ["*"], "requires_approval": ["*"] if asks else [], **more}
            return made if declared is None else {**made, "subagents": {"research": declared}}

        worker = {"system_prompt": "Worker.", "tools": ["look"]}
        configured: dict[str, Any] = {
            "default": "first",
            "modes": {
                "first": mode(first, **(in_first or {})),
                "second": mode(second, **(in_second or {})),
                "worker": worker,
            },
        }
        self.modes = H.ModeRegistry(
            configured
            if agent is None
            else {"agents": {agent: {**configured, "owner": agent}}, **configured}
        )
        self.tools = H.ToolRegistry()
        registry = self.tools.for_agent(agent)
        for name in ("look", "turn"):
            registry.register(Counting(name, self), agent)
        self.runtime = H.AgentRuntime(
            client=self._client,
            modes=self.modes,
            tools=self.tools,
            plans=Plans({"enabled": True}, index_store=self.harness.durable_store()),
        )
        if kind == "factory":
            registry.register_factory("research", self._built, agent)
        elif kind == "fixed":
            registry.register(self._built(self.session()), agent)
        else:
            registry.register(Counting("research", self), agent)

    def session(self) -> H.Session:
        user = H.Participant("User", 1)
        if self._agent is None:
            return self.harness.for_(user).session("desk")
        return self.harness.for_agent(self._agent).for_(user).session("desk")

    def _built(self, session: H.Session) -> Any:
        subagent = self.runtime.mode_for(session).subagents["research"]
        context = H.RunContext.root("root", H.RunBudget(50))
        return H.SubagentRunner(self.harness, self.runtime).tool(subagent, session, context, "root")

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.requests.append(request)
        last = request.messages[-1]
        calls: tuple[str, ...] = ()
        if request.system_prompt.startswith("Worker."):
            calls = ("look",) if last["type"] == "user" else ()
        elif last["type"] == "user" and last["content"] == "go":
            calls = self._calls
        if not calls:
            return H.LlmResponse(text="done", finish_reason="stop")
        self.while_answering()
        made = [
            H.LlmToolCall(f"call-{name}", name, _ARGUMENTS.get(name, {"task": "Look."}))
            for name in calls
        ]
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=made)

    def switch(self) -> None:
        self.session().using_mode("second")

    def send(self, prompt: str) -> H.AgentResponse:
        return self.runtime.send(self.session(), prompt)

    def ask_and_approve(self) -> None:
        asked = self.send("go").pending_approvals
        assert [self.ran, len(asked)] == [[], len(self._calls)]
        for pending in asked:
            H.record_approval(self.session(), pending.id, True)

    def results(self) -> dict[str, str]:
        rows = self.session().thread().rows()
        return {e["tool_name"]: e["result"] for r in rows for e in r.get("tool_results", [])}

    def change_the_step(self, change: Callable[[dict[str, Any]], None]) -> None:
        """Change the stored step that asks, as another version left it."""
        thread = self.session().thread()
        stored = thread._store.get(thread.key)
        assert stored is not None
        for entry in stored["messages"]:
            if entry["message"].get("tool_approval_requests"):
                change(entry["message"])
        thread._store.put(thread.key, stored)
