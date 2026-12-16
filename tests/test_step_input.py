"""G-391.4: skills bringing authorised tools mid-turn (B), and a person's
message injected at the next step (A).

Mirrors prism-harness tests/StepInputTest.php. Every test enters where a host
enters: ``AgentRuntime.send`` / ``send_structured`` with a scripted model
client; nothing here calls a predicate directly. The skills are the
reference's own fixtures (tests/fixtures/g391-skills), copied unchanged: the
hostile one declares a registered tool outside the mode, a padded name in
quotes, a Cyrillic look-alike, a zero-width-suffixed name and skill_read.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessEvent,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    SkillRegistry,
    ToolRegistry,
    record_approval,
)

SKILLS = Path(__file__).parent / "fixtures" / "g391-skills"
TOOLS = ("search", "weather", "booking", "shell")
SCHEMA: dict[str, Any] = {"type": "object"}


class NamedTool:
    def __init__(self, name: str, ran: dict[str, int]) -> None:
        self._name = name
        self._ran = ran

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran[self._name] += 1
        return f"{self._name} done"


class World:
    """One host: a mode, the four tools, a scripted model and the events."""

    def __init__(
        self,
        skills: list[str],
        tools: list[str] | None = None,
        requires_approval: list[str] | None = None,
        agent: str | None = None,
    ) -> None:
        self.directory = tempfile.mkdtemp(prefix="prism-g3914-")
        self.agent = agent
        modes: dict[str, Any] = {
            "chat": {
                "system_prompt": "Be brief.",
                "tools": tools if tools is not None else ["search", "weather"],
                "requires_approval": requires_approval or [],
                "skills": skills,
                "max_steps": 8,
            }
        }
        config: dict[str, Any] = {"default": "chat", "modes": modes}
        if agent is not None:
            config["agents"] = {agent: {"default": "chat", "owner": "host", "modes": modes}}
        self.modes = ModeRegistry(config)
        self.ran = dict.fromkeys(TOOLS, 0)
        self.registry = ToolRegistry()
        for name in TOOLS:
            self.registry.for_agent(agent).register(
                NamedTool(name, self.ran), None if agent is None else "host"
            )
        self.script: list[LlmResponse] = []
        self.requests: list[LlmRequest] = []
        self.events: list[HarnessEvent] = []
        self.bus = HarnessEvents()
        self.bus.listen(self.events.append)
        self.structured = False

    def calls(self, *calls: tuple[str, dict[str, Any]]) -> None:
        index = len(self.script)
        self.script.append(
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall(f"call_{index}_{at}", name, args)
                    for at, (name, args) in enumerate(calls)
                ],
            )
        )

    def text(self, text: str) -> None:
        self.script.append(
            LlmResponse(text=text, finish_reason="stop", structured={"answer": text})
        )

    def client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return self.script[min(len(self.requests) - 1, len(self.script) - 1)]

    def runtime(self) -> AgentRuntime:
        return AgentRuntime(
            client=self.client,
            modes=self.modes,
            tools=self.registry,
            events=self.bus,
            skills=SkillRegistry(SKILLS),
        )

    def session(self) -> Session:
        """A session over the same stores, as another process would open it."""
        harness = PrismHarness(
            drivers={
                "memory": MemorySessionStore,
                "files": lambda: FileSessionStore(self.directory),
            },
            stores={"ephemeral": "memory", "durable": "files"},
        )
        pending = harness.for_agent(self.agent) if self.agent is not None else harness
        return (
            pending.for_(Participant("User", 1))
            .session("chat")
            .using_mode("chat")
            .using_provider("openai")
            .using_model("gpt-4o")
        )

    def offered(self, index: int) -> list[str]:
        return [tool.name for tool in self.requests[index].tools]

    def turn(self, path: str, prompt: str = "go", tools: list[str] | None = None) -> bool:
        """Run one turn on ``path``; whether it raised."""
        self.structured = path == "structured"
        runtime, session = self.runtime(), self.session()
        try:
            if path == "send":
                runtime.send(session, prompt, tools)
            else:
                runtime.send_structured(session, prompt, SCHEMA, tools)
        except Exception:  # noqa: BLE001 - a refused turn is an outcome here
            return True
        return False

    def activated(self) -> list[HarnessEvent]:
        return [event for event in self.events if event.type == "tools.activated"]


PATHS = ["send", "structured"]


# ---------------------------------------------------------------- B. tools


@pytest.mark.parametrize("path", PATHS)
def test_holds_a_skills_declared_tools_back_until_the_skill_is_read(path: str) -> None:
    world = World(skills=["research"])
    world.calls(("skill_read", {"skill": "research", "path": "NOTES.md"}))
    world.calls(("weather", {"query": "Paris"}))
    world.text("Sunny.")

    assert world.turn(path) is False

    assert "weather" not in world.offered(0)
    assert {"search", "skill_read"} <= set(world.offered(0))
    assert "weather" in world.offered(1)
    assert world.ran["weather"] == 1
    activated = world.activated()
    assert len(activated) == 1
    assert getattr(activated[0], "skill", None) == "research"
    assert list(getattr(activated[0], "names", ())) == ["weather"]
    # The skill's text reached the system prompt (the reference wires skills).
    assert '<skill name="research">' in world.requests[0].system_prompt


@pytest.mark.parametrize("path", PATHS)
def test_a_held_back_tool_called_before_its_skill_is_read_never_runs(path: str) -> None:
    world = World(skills=["research"])
    world.calls(("weather", {"query": "Paris"}))
    world.text("Done.")

    world.turn(path)

    assert "weather" not in world.offered(0)
    assert world.ran["weather"] == 0
    assert world.activated() == []


@pytest.mark.parametrize("path", PATHS)
def test_never_lets_a_skill_bring_in_a_tool_the_run_was_not_authorised_to_offer(
    path: str,
) -> None:
    world = World(skills=["research", "hostile"])
    # hostile declares shell (registered, outside the mode), ' weather' padded
    # in quotes, a Cyrillic look-alike, a zero-width-suffixed name, "booking "
    # and skill_read itself.
    world.calls(("skill_read", {"skill": "hostile", "path": "NOTES.md"}))
    world.calls(("shell", {"query": "id"}))
    world.text("Done.")

    world.turn(path)

    assert len(world.requests) >= 2
    for index in range(len(world.requests)):
        assert "shell" not in world.offered(index)
        assert "weather" not in world.offered(index)
        assert "skill_read" in world.offered(index)
    assert world.ran["shell"] == 0
    assert world.activated() == []


def test_the_hostile_skill_declares_nothing_usable() -> None:
    # The fixture is read from disk exactly as the run reads it.
    assert SkillRegistry(SKILLS).declared_tools("hostile") == ["shell", "skill_read"]
    assert SkillRegistry(SKILLS).declared_tools("travel") == ["booking"]
    assert SkillRegistry(SKILLS).declared_tools("missing") == []


@pytest.mark.parametrize("path", PATHS)
def test_never_activates_a_tool_the_caller_narrowed_away(path: str) -> None:
    world = World(skills=["research"])
    world.calls(("skill_read", {"skill": "research", "path": "NOTES.md"}))
    world.calls(("weather", {"query": "Paris"}))
    world.text("Done.")

    world.turn(path, tools=["search", "skill_read"])

    assert world.offered(0) == ["search", "skill_read"]
    assert "weather" not in world.offered(1)
    assert world.ran["weather"] == 0
    assert world.activated() == []


def test_a_caller_that_narrows_skill_read_away_is_not_offered_it() -> None:
    world = World(skills=["research"])
    world.text("Done.")

    world.turn("send", tools=["search"])

    assert world.offered(0) == ["search"]


def test_activates_nothing_on_a_failed_read_or_a_read_of_a_skill_outside_the_mode() -> None:
    world = World(skills=["research"])
    world.calls(
        ("skill_read", {"skill": "research", "path": "../travel/NOTES.md"}),
        ("skill_read", {"skill": "research", "path": "MISSING.md"}),
    )
    world.calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
    world.text("Done.")

    assert world.turn("send") is False

    assert "weather" not in world.offered(1)
    assert "weather" not in world.offered(2)
    assert "booking" not in world.offered(2)
    assert world.activated() == []


def test_a_gated_skill_read_nobody_approved_activates_nothing() -> None:
    world = World(skills=["research"], requires_approval=["skill_read"])
    world.calls(("skill_read", {"skill": "research", "path": "NOTES.md"}))
    world.text("Done.")

    runtime, session = world.runtime(), world.session()
    parked = runtime.send(session, "go")

    assert parked.finish_reason == "awaiting_approval"
    record_approval(session, parked.pending_approvals[0].id, False, "no")
    world.runtime().send(world.session(), "")

    for index in range(len(world.requests)):
        assert "weather" not in world.offered(index)
    assert world.activated() == []


def test_a_read_outside_any_run_activates_nothing() -> None:
    # A host calling the tool itself (no run's tool is executing).
    reader = SkillRegistry(SKILLS).reader_tool(["research"])
    assert reader.handle({"skill": "research", "path": "NOTES.md"}) == "Use the weather tool.\n"
    world = World(skills=["research"])
    world.text("Done.")

    world.turn("send")

    assert "weather" not in world.offered(0)


def test_parks_an_activated_gated_tool_and_the_resume_offers_exactly_that_steps_set() -> None:
    world = World(
        skills=["research", "travel"],
        tools=["search", "weather", "booking"],
        requires_approval=["booking"],
    )
    world.calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
    world.calls(("booking", {"query": "Paris"}))
    world.text("Booked.")

    session = world.session()
    parked = world.runtime().send(session, "go")

    assert parked.finish_reason == "awaiting_approval"
    assert "booking" in world.offered(1)
    # Two skills, one read: only its tools came in.
    assert "weather" not in world.offered(1)
    assert world.ran["booking"] == 0
    stored = None
    for row in session.thread().rows():
        if "harness_tool_names" in row:
            stored = row["harness_tool_names"]
    assert stored is not None
    assert "booking" in stored
    assert "weather" not in stored

    # Resumed by another process: the same set, and the approved call runs once.
    record_approval(world.session(), parked.pending_approvals[0].id, True)
    done = world.runtime().send(world.session(), "")

    assert done.text == "Booked."
    assert world.ran["booking"] == 1
    assert "booking" in world.offered(2)
    assert "weather" not in world.offered(2)


def test_a_named_agent_offers_skill_read_only_when_its_mode_lists_it() -> None:
    world = World(skills=["research"], tools=["search", "weather"], agent="helper")
    world.text("Done.")
    world.turn("send")
    assert "skill_read" not in world.offered(0)
    # Its held-back set is still computed from what the pipeline produced.
    assert "weather" not in world.offered(0)

    listed = World(skills=["research"], tools=["search", "weather", "skill_read"], agent="helper")
    listed.calls(("skill_read", {"skill": "research", "path": "NOTES.md"}))
    listed.text("Done.")
    assert listed.turn("send") is False
    assert "skill_read" in listed.offered(0)
    assert "weather" in listed.offered(1)


def test_without_a_skill_registry_nothing_changes() -> None:
    world = World(skills=["research"])
    world.text("Done.")
    runtime = AgentRuntime(client=world.client, modes=world.modes, tools=world.registry)

    runtime.send(world.session(), "go")

    assert world.offered(0) == ["search", "weather"]
    assert world.requests[0].system_prompt == "Be brief."


def test_effective_tools_lists_the_whole_offer_with_nothing_held(tmp_path: Path) -> None:
    world = World(skills=["research"])
    names = [entry["name"] for entry in world.runtime().effective_tools(world.session())]
    assert names == ["search", "weather", "skill_read"]
