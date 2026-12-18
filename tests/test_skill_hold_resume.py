"""A tool a mode's skill declares is held back until a skill read releases it,
on a resume as much as inside the run that read it.

Every test enters where a host enters (``AgentRuntime.send``, ``decide``,
``record_approval``, a host's ``thread().record``) and checks only OUTPUT:
the tools each model request offered, how often a handler ran, the results
and rows the thread stores.

- A resume releases a held tool only when the step it resumes records, in
  ``harness_skills_read``, a read of one of the EXECUTOR's own skills that
  declares it, with the digest of that skill's declaration then equal to
  the digest of its declaration now. What the parking runtime offered never
  releases it by itself; neither does a skill the executor does not declare
  for it, a host's row, or a skill whose declaration changed.
- The release is read from the rows the resume reads under the session lock.
- A held tool called before its skill is read is answered in the run that
  made the call, with the reference's bytes, and never parked.
- The reads that released a tool on a resume carry on to the step that run
  parks on next.

The declaration digest and the skill-held cases are prism-parity's, copied
byte-identical (see :data:`PARITY_COMMIT`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    SkillRegistry,
    SubagentRunner,
    ToolRegistry,
    record_approval,
)
from prism_harness.failures import harness_code
from prism_harness.thread_rows import declaration_digest

FIXTURES = Path(__file__).parent / "fixtures" / "harness-skill-held"
SKILLS = FIXTURES / "skills"
#: prism-parity, branch fix/harness-stored-row-shapes, where both corpora
#: were taken from (tools/harness-skill-held/).
PARITY_COMMIT = "cd22e5db9fe0a688bc152b02b2df99bdfba424b6"
#: sha256 of each copied file, as the blob stores it (LF line ends).
COPIED = {
    "declaration-digest-cases.json": (
        "fe3e80380695a66bc0e88ac6cd7fd1a35048d87c80ddca1329dabcb4f8380eb8"
    ),
    "skill-held-cases.json": "d2631fe63969a6c64325965726999cd36997b7d578960814d62205f2fbdd8d02",
    "skills/travel/SKILL.md": "afca73f074cc2ac06adcc37ea11e2ad649fb30a93ae69d5a694295d72a15f257",
    "skills/travel/NOTES.md": "675ee5f8b28aec48278b9b27b3df2796aa73d0c335d4f8f3f46947b2c989a084",
    "skills/other/SKILL.md": "ee4ecc6f8024f84c23f4fa6cf2d3e427f79b0ca135940a1eb2c16d7c2c3fda00",
    "skills/other/NOTES.md": "a469f23b2e67d181a00c47b1421deb347bade925401bca4206f44ab342b7f7d7",
}

NOT_FOUND = "Tool (booking) not found"
NOT_OFFERED = "Tool call was not run because its tool is not offered"


def _corpus(name: str) -> dict[str, Any]:
    loaded = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


@pytest.mark.parametrize("name", sorted(COPIED))
def test_the_copied_parity_files_are_the_ones_recorded(name: str) -> None:
    # A git checkout may write CRLF on Windows: the blob's own bytes are LF.
    data = (FIXTURES / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == COPIED[name], PARITY_COMMIT


# ------------------------------------------------------- declaration digest


DIGEST_CASES = _corpus("declaration-digest-cases.json")["cases"]


@pytest.mark.parametrize("case", DIGEST_CASES, ids=[case["id"] for case in DIGEST_CASES])
def test_the_declaration_digest_reproduces_every_reference_vector(case: dict[str, Any]) -> None:
    by_id = {entry["id"]: entry["tools"] for entry in DIGEST_CASES}
    digest = declaration_digest(case["tools"])

    assert digest == case["expected_by_language"]["php"]
    if "same_as" in case:
        assert digest == declaration_digest(by_id[case["same_as"]])
    if "differs_from" in case:
        assert digest != declaration_digest(by_id[case["differs_from"]])


def test_every_reference_digest_vector_is_checked() -> None:
    assert len(DIGEST_CASES) == 9
    assert all(isinstance(case["expected_by_language"]["php"], str) for case in DIGEST_CASES)


# --------------------------------------------------------------- the world


class Booking:
    def __init__(self, name: str, world: World) -> None:
        self._name = name
        self._world = world

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._world.ran[self._name] += 1
        return f"{self._name} done"


class World:
    """Tools search and booking; mode ``chat`` lists both, booking gated.
    Each runtime is a fresh process over the same file stores."""

    def __init__(self, skills_root: Path = SKILLS, gated: tuple[str, ...] = ("booking",)) -> None:
        self.directory = tempfile.mkdtemp(prefix="prism-skill-held-")
        self.skills_root = skills_root
        self.gated = list(gated)
        self.ran = {"search": 0, "booking": 0}
        self.script: list[LlmResponse] = []
        self.requests: list[LlmRequest] = []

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

    def client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        at = len(self.requests) - 1
        if at < len(self.script):
            return self.script[at]
        return LlmResponse(text="Done.", finish_reason="stop")

    def runtime(self, skills: list[str] | None) -> AgentRuntime:
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": "Be brief.",
                        "tools": ["search", "booking"],
                        "requires_approval": self.gated,
                        "skills": skills or [],
                        "max_steps": 8,
                    }
                },
            }
        )
        registry = ToolRegistry()
        for name in ("search", "booking"):
            registry.register(Booking(name, self))
        return AgentRuntime(
            client=self.client,
            modes=modes,
            tools=registry,
            skills=SkillRegistry(self.skills_root),
        )

    def session(self) -> Session:
        directory = self.directory
        harness = PrismHarness(
            drivers={"files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "files", "durable": "files"},
        )
        return (
            harness.for_(Participant("User", 1))
            .session("chat")
            .using_mode("chat")
            .using_provider("openai")
            .using_model("gpt-4o")
        )

    def offered(self, index: int) -> bool:
        return "booking" in [tool.name for tool in self.requests[index].tools]

    def results(self) -> list[str]:
        found: list[str] = []
        for row in self.session().thread().rows():
            if row.get("type") == "tool_result":
                for entry in row.get("tool_results", []):
                    if entry.get("tool_name") == "booking":
                        found.append(entry["result"])
        return found

    def pending(self) -> list[str]:
        from prism_harness.thread_rows import pending_approval_ids

        return pending_approval_ids(self.session().thread().rows())

    def parked_row(self) -> dict[str, Any]:
        rows = self.session().thread().rows()
        return next(
            row
            for row in reversed(rows)
            if row.get("type") == "assistant" and row.get("tool_approval_requests")
        )

    def document(self) -> Any:
        thread = self.session().thread()
        return copy.deepcopy(thread._store.get(thread._key))

    def put(self, document: Any) -> None:
        thread = self.session().thread()
        thread._store.put(thread._key, document)

    def host_step(self, extra: dict[str, Any] | None = None) -> None:
        self.session().thread().record(
            [
                {"type": "user", "content": "q"},
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "hb", "name": "booking", "arguments": {"query": "Rome"}}],
                    "tool_approval_requests": [
                        {"approval_id": "apr_hb", "tool_call_id": "hb", "arguments_format": 1}
                    ],
                    **(extra or {}),
                },
            ]
        )

    def execute(self, skills: list[str] | None) -> tuple[list[str], list[str]]:
        """The executor, in a fresh process: every pending approval approved,
        then one resume. The codes refused, decision and resume."""
        decided: list[str] = []
        for approval in self.pending():
            try:
                self.runtime(skills).decide(self.session(), approval, True)
            except HarnessError as refused:
                decided.append(harness_code(refused) or "")
        resumed: list[str] = []
        try:
            self.runtime(skills).send(self.session(), "")
        except HarnessError as refused:
            resumed.append(harness_code(refused) or "")
        return decided, resumed


# ------------------------------------------------------ the parity corpus


HELD_CASES = _corpus("skill-held-cases.json")["cases"]
#: Where this port's report differs from the reference's recording, by field.
#: A host's step has no offer record the harness can verify: the reference
#: refuses an APPROVAL of it when the decision is recorded; this port records
#: the decision and refuses the resume (both run nothing, store no result and
#: refuse the resume ``offer_probe_required``). Compared field by field below,
#: and pinned whole as an expected failure so the day it agrees is noticed.
DECISION_PATH_DIFFERS = {"host-step-held", "host-step-not-held"}


def _held_report(case: dict[str, Any]) -> dict[str, Any]:
    world = World()
    if case["host_step"]:
        world.host_step()
    else:
        for step in case["steps"]:
            world.calls(*[(name, args) for name, args in step])
        try:
            world.runtime(case["parker_skills"]).send(world.session(), "go")
        except HarnessError:
            pass

    decided, resumed = world.execute(case["executor_skills"])

    return {
        "offered": [world.offered(at) for at in range(len(world.requests))],
        "ran": world.ran["booking"],
        "results": world.results(),
        "decision_refusals": decided,
        "resume_refusals": resumed,
        "pending": len(world.pending()),
    }


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            id=case["id"],
            marks=[pytest.mark.xfail(strict=True, reason="decision path differs")]
            if case["id"] in DECISION_PATH_DIFFERS
            else [],
        )
        for case in HELD_CASES
    ],
)
def test_the_skill_held_corpus_reports_what_the_reference_recorded(case: dict[str, Any]) -> None:
    report = _held_report(case)

    assert report["ran"] == case["ruled_runs"]
    assert report == case["expected_by_language"]["php"]


@pytest.mark.parametrize("case", HELD_CASES, ids=[case["id"] for case in HELD_CASES])
def test_the_skill_held_corpus_agrees_on_what_ran_was_offered_and_was_stored(
    case: dict[str, Any],
) -> None:
    report = _held_report(case)
    expected = case["expected_by_language"]["php"]

    assert report["ran"] == case["ruled_runs"]
    for field in ("offered", "ran", "results", "resume_refusals"):
        assert report[field] == expected[field], field
    if case["id"] in DECISION_PATH_DIFFERS:
        assert report["decision_refusals"] == []
        assert report["pending"] == 0
    else:
        assert report["decision_refusals"] == expected["decision_refusals"]
        assert report["pending"] == expected["pending"]


# ---------------------------------------------- what a resume may release


def test_the_parked_step_records_each_skill_read_with_its_declaration_digest() -> None:
    world = World()
    world.calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
    world.calls(("booking", {"query": "Paris"}))

    parked = world.runtime(["travel"]).send(world.session(), "go")

    assert parked.finish_reason == "awaiting_approval"
    row = world.parked_row()
    assert row["harness_skills_read"] == [
        {"skill": "travel", "declaration": hashlib.sha256(b'["booking"]').hexdigest()}
    ]
    assert list(row["harness_skills_read"][0]) == ["skill", "declaration"]
    assert "booking" in row["harness_tool_names"]


def test_a_park_with_no_skill_read_records_no_skills_read() -> None:
    world = World(gated=("search", "booking"))
    world.calls(("search", {"query": "Paris"}))

    world.runtime(["travel"]).send(world.session(), "go")

    assert "harness_skills_read" not in world.parked_row()


def test_a_resume_never_releases_a_tool_the_parking_runtime_offered_unheld() -> None:
    # The parker has no skills: booking is offered, then parked on. The
    # executor holds booking behind travel, never read.
    world = World(gated=("search", "booking"))
    world.calls(("search", {"query": "x"}), ("booking", {"query": "Paris"}))
    world.calls(("booking", {"query": "Rome"}))
    world.runtime([]).send(world.session(), "go")
    assert world.offered(0)

    world.execute(["travel"])

    assert world.ran == {"search": 1, "booking": 0}
    assert world.results() == [NOT_OFFERED, NOT_FOUND]
    for index in range(1, len(world.requests)):
        assert not world.offered(index)


@pytest.mark.parametrize("change", ["a tool added", "unchanged"])
def test_a_skill_releases_only_with_the_declaration_it_had_when_read(change: str) -> None:
    root = Path(tempfile.mkdtemp(prefix="prism-held-skills-"))
    try:
        shutil.copytree(SKILLS / "travel", root / "travel")
        world = World(skills_root=root)
        world.calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
        world.calls(("booking", {"query": "Paris"}))
        world.runtime(["travel"]).send(world.session(), "go")
        assert world.offered(1)

        skill = (root / "travel" / "SKILL.md").read_text(encoding="utf-8")
        if change == "a tool added":
            skill = skill.replace("  - booking\n", "  - booking\n  - search\n")
        (root / "travel" / "SKILL.md").write_text(skill, encoding="utf-8", newline="")

        world.execute(["travel"])

        released = change == "unchanged"
        assert world.ran["booking"] == (1 if released else 0)
        assert world.results() == ["booking done" if released else NOT_OFFERED]
        assert world.offered(len(world.requests) - 1) is released
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_host_row_naming_a_skill_read_releases_nothing() -> None:
    # A host's step carries the mark as if travel had been read: a row the
    # harness did not write lends a resume none of its marks.
    world = World()
    world.host_step(
        {
            "harness_skills_read": [
                {"skill": "travel", "declaration": declaration_digest(["booking"])}
            ],
            "harness_tool_names": ["search", "booking"],
        }
    )
    record_approval(world.session(), "apr_hb", False, "no")

    world.runtime(["travel"]).send(world.session(), "")

    assert world.ran["booking"] == 0
    assert world.results() == [NOT_OFFERED]
    for index in range(len(world.requests)):
        assert not world.offered(index)


def test_a_release_is_read_under_the_session_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    # Another worker's resume of the same step finished while this one
    # waited for the lock: the step it read without the lock recorded travel
    # as read, and the rows it reads under the lock hold no paused step. It
    # continues with nothing released.
    world = World()
    world.calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
    world.calls(("booking", {"query": "Paris"}))
    parked = world.runtime(["travel"]).send(world.session(), "go")
    record_approval(world.session(), parked.pending_approvals[0].id, True)
    before = world.document()
    world.runtime(["travel"]).send(world.session(), "")
    assert world.ran["booking"] == 1
    after = world.document()
    world.put(before)
    world.ran["booking"] = 0
    first = len(world.requests)

    real_lock, real_resolve = Session.lock, AgentRuntime._resolve_approvals
    inside: list[bool] = []
    fired: list[bool] = []

    def resolve(self: AgentRuntime, *args: Any, **kwargs: Any) -> Any:
        inside.append(True)
        try:
            return real_resolve(self, *args, **kwargs)
        finally:
            inside.pop()

    def lock(self: Session, callback: Any, *args: Any, **kwargs: Any) -> Any:
        if inside and not fired:
            fired.append(True)
            world.put(after)
        return real_lock(self, callback, *args, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_resolve_approvals", resolve)
    monkeypatch.setattr(Session, "lock", lock)

    world.runtime(["travel"]).send(world.session(), "")

    assert fired
    assert world.ran["booking"] == 0
    assert len(world.requests) > first
    for index in range(first, len(world.requests)):
        assert not world.offered(index)


# ------------------------------------------------- answered in the run


@pytest.mark.parametrize("gated", [("booking",), ()])
def test_a_held_tool_called_before_its_skill_is_read_is_answered_in_the_run(
    gated: tuple[str, ...],
) -> None:
    world = World(gated=gated)
    world.calls(("booking", {"query": "Paris"}), ("search", {"query": "x"}))

    done = world.runtime(["travel"]).send(world.session(), "go")

    assert done.finish_reason == "stop"
    assert done.pending_approvals == []
    assert world.pending() == []
    assert world.ran == {"search": 1, "booking": 0}
    assert world.results() == [NOT_FOUND]
    # In the call's own place in the step's one result row.
    rows = world.session().thread().rows()
    answer = next(
        row for row in rows if row.get("type") == "tool_result" and row.get("tool_results")
    )
    assert [entry["result"] for entry in answer["tool_results"]] == [NOT_FOUND, "search done"]
    assert not any(world.offered(index) for index in range(len(world.requests)))


# ---------------------------------------------------- reads carried on


def test_the_reads_that_released_a_tool_carry_on_to_the_next_park() -> None:
    world = World()
    world.calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
    world.calls(("booking", {"query": "Paris"}))
    world.calls(("booking", {"query": "Rome"}))
    parked = world.runtime(["travel"]).send(world.session(), "go")
    record_approval(world.session(), parked.pending_approvals[0].id, True)

    again = world.runtime(["travel"]).send(world.session(), "")

    assert again.finish_reason == "awaiting_approval"
    assert world.ran["booking"] == 1
    assert world.parked_row()["harness_skills_read"] == [
        {"skill": "travel", "declaration": declaration_digest(["booking"])}
    ]
    record_approval(world.session(), again.pending_approvals[0].id, True)
    world.runtime(["travel"]).send(world.session(), "")

    assert world.ran["booking"] == 2
    assert world.results() == ["booking done", "booking done"]


def test_a_read_the_executor_does_not_declare_is_not_carried_on() -> None:
    # The parker reads other and parks on search; the executor declares only
    # travel, so the next step it parks on records no read.
    world = World(gated=("search", "booking"))
    world.calls(("skill_read", {"skill": "other", "path": "NOTES.md"}))
    world.calls(("search", {"query": "x"}))
    world.calls(("search", {"query": "y"}))
    parked = world.runtime(["other"]).send(world.session(), "go")
    assert world.parked_row()["harness_skills_read"] == [
        {"skill": "other", "declaration": declaration_digest(["booking"])}
    ]
    record_approval(world.session(), parked.pending_approvals[0].id, True)

    again = world.runtime(["travel"]).send(world.session(), "")

    assert again.finish_reason == "awaiting_approval"
    assert "harness_skills_read" not in world.parked_row()


# ------------------------------------------------------------- a child


def test_a_childs_skill_read_never_releases_its_parents_held_tool() -> None:
    directory = tempfile.mkdtemp(prefix="prism-skill-held-child-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    ran = {"search": 0, "booking": 0}
    requests: list[LlmRequest] = []
    script: list[LlmResponse] = []

    def calls(*made: tuple[str, dict[str, Any]]) -> None:
        index = len(script)
        script.append(
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall(f"c_{index}_{at}", name, args)
                    for at, (name, args) in enumerate(made)
                ],
            )
        )

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        at = len(requests) - 1
        return script[at] if at < len(script) else LlmResponse(text="Done.", finish_reason="stop")

    class Counting:
        def __init__(self, name: str) -> None:
            self.name = name

        def handle(self, args: dict[str, Any]) -> Any:
            ran[self.name] += 1
            return f"{self.name} done"

    modes = ModeRegistry(
        {
            "default": "chat",
            "modes": {
                "chat": {
                    "tools": ["search", "booking", "helper"],
                    "requires_approval": ["booking"],
                    "skills": ["travel"],
                    "max_steps": 8,
                    "subagents": {"helper": {"mode": "child"}},
                },
                "child": {
                    "tools": ["search", "booking"],
                    "requires_approval": ["booking"],
                    "skills": ["travel"],
                    "max_steps": 4,
                },
            },
        }
    )
    registry = ToolRegistry()
    registry.register(Counting("search"))
    registry.register(Counting("booking"))
    runtime_box: list[AgentRuntime] = []

    def helper(session: Session) -> Any:
        runtime = runtime_box[0]
        return SubagentRunner(harness, runtime).tool(
            runtime.mode_for(session).subagents["helper"],
            session,
            RunContext.root("tool-run", RunBudget(100)),
            "tool-run",
        )

    registry.register_factory("helper", helper)
    runtime = AgentRuntime(client=client, modes=modes, tools=registry, skills=SkillRegistry(SKILLS))
    runtime_box.append(runtime)
    # Parent: delegates; the child reads travel and ends; the parent then
    # calls booking, still held for it.
    calls(("helper", {"task": "read the travel notes"}))
    calls(("skill_read", {"skill": "travel", "path": "NOTES.md"}))
    script.append(LlmResponse(text="Read.", finish_reason="stop"))
    calls(("booking", {"query": "Paris"}))
    session = (
        harness.for_(Participant("User", 1))
        .session("chat")
        .using_mode("chat")
        .using_provider("openai")
        .using_model("gpt-4o")
    )

    done = runtime.send(session, "go")

    names = [[tool.name for tool in request.tools] for request in requests]
    assert "booking" in names[2], "the child's own read releases its own tool"
    assert done.pending_approvals == []
    assert ran["booking"] == 0
    stored = [
        entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results", [])
        if entry.get("tool_name") == "booking"
    ]
    assert stored == [NOT_FOUND]
    assert "booking" not in names[3]
    assert not any("harness_skills_read" in row for row in session.thread().rows())
