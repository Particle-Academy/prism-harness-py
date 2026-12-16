"""Skills a mode can load into its system prompt, read from disk."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, ClassVar

from prism_harness.errors import HarnessError

__all__ = ["TOOL_NAME", "SkillReader", "SkillRegistry"]

#: The exact form a declared tool name must have: the tool policy's name rule
#: (G-391.4). ASCII only, spelled out, never ``\w``.
TOOL_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}")
_BLOCK_ITEM = re.compile(r"[ \t]+-(.*)", re.DOTALL)

#: Who is told of a ``skill_read`` that returned the file: the run whose
#: offered tool is executing in this context, innermost (G-391.4). None outside
#: any run's tool -- a host or a workflow calling the reader -- so such a read
#: activates nothing.
_READS: ContextVar[Callable[[str], None] | None] = ContextVar(
    "prism_harness_skill_reads", default=None
)


@contextmanager
def skill_reads_to(hook: Callable[[str], None] | None) -> Iterator[None]:
    """Internal: while one of a run's offered tools executes, a successful
    ``skill_read`` inside it is that run's (``hook``); ``None`` attributes it
    to no run. Nested runs set their own, so the innermost wins."""
    token = _READS.set(hook)
    try:
        yield
    finally:
        _READS.reset(token)


class SkillReader:
    """The ``skill_read`` tool: reads a file from one of ``allowed`` skills.

    Guarded by :meth:`SkillRegistry.read`. After a read that RETURNED the file,
    the run whose tool is executing is told the skill (G-391.4): the tools the
    skill declares may enter that run's offer at its next step, if the run was
    already authorised for them when it started. A refused or failed read
    tells nobody.
    """

    description = (
        "Read a referenced file from a Harness-owned skill. Skill resources are "
        "capabilities, not project files."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "skill": {"type": "string", "description": "Registered skill name."},
            "path": {
                "type": "string",
                "description": (
                    "Path relative to that skill root, such as remotion-create/REFERENCE.md."
                ),
            },
        },
        "required": ["skill", "path"],
    }

    def __init__(self, registry: SkillRegistry, allowed: Sequence[str] | None) -> None:
        self._registry = registry
        self._allowed = None if allowed is None else list(allowed)

    @property
    def name(self) -> str:
        return "skill_read"

    def handle(self, args: dict[str, Any]) -> Any:
        skill, path = args.get("skill"), args.get("path")
        if not isinstance(skill, str) or not isinstance(path, str):
            raise HarnessError.skill_path_refused("skill and path must be strings")
        if self._allowed is not None and skill not in self._allowed:
            raise HarnessError.skill_path_refused(
                "this skill is not available in the active agent mode"
            )
        contents = self._registry.read(skill, path)
        hook = _READS.get()
        if hook is not None:
            hook(skill)
        return contents


_SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_TRAVERSAL = re.compile(r"(^|/)\.\.(/|$)")


class SkillRegistry:
    """The read is GUARDED, and that is the whole of it.

    A skill name and a path both arrive from configuration or, worse, from a
    model that was told it may fetch a referenced file. Reading either without
    checking is a path traversal with extra steps, and the file it would reach
    is on the machine running the agent.

    Three checks, in this order, each closing something the others do not:

    1. the NAME matches a strict pattern -- this is what stops ``../`` in the
       name itself, before it is ever joined to anything;
    2. the relative PATH is rejected lexically if it is absolute or contains a
       ``..`` segment;
    3. the resolved REAL path must still sit inside the skill's own real root,
       which is what catches a symlink pointing out of it -- the one thing the
       first two checks cannot see.

    The third is not redundant. A lexically innocent ``notes/link.md`` that is a
    symlink to ``/etc/passwd`` passes both earlier checks.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def augment_prompt(self, system_prompt: str, names: Sequence[str]) -> str:
        """The system prompt with each named skill appended as a tagged section.

        Returns the prompt UNCHANGED when no skills are named, rather than
        appending an empty preamble that would tell the model skills are
        available when none are.
        """
        sections = [
            f'<skill name="{name}">\n{self.read(name, "SKILL.md")}\n</skill>' for name in names
        ]

        if not sections:
            return system_prompt

        joined = "\n\n".join(sections)

        return (
            f"{system_prompt}\n\nThe following Harness-owned skills are available. Follow their "
            "routing instructions and use skill_read for referenced files. Do not copy skill "
            f"files into the project workspace.\n\n{joined}"
        ).strip()

    def reader_tool(self, allowed_skills: Sequence[str] | None = None) -> SkillReader:
        """The ``skill_read`` tool, limited to ``allowed_skills`` when given."""
        return SkillReader(self, allowed_skills)

    def declared_tools(self, name: str) -> list[str]:
        """The tools a skill declares in its SKILL.md front matter (G-391.4).

        A DECLARATION, never a grant: a declared tool reaches a run only when
        the run was already authorised to offer it (README, "Skills that bring
        tools"). An unreadable SKILL.md declares nothing.
        """
        try:
            contents = self.read(name, "SKILL.md")
        except Exception:  # noqa: BLE001 - unreadable declares nothing
            return []
        return self.parse_declared_tools(contents)

    @staticmethod
    def parse_declared_tools(contents: str) -> list[str]:
        """Pure, so the cross-language corpus drives it (harness-step-input).

        The front matter is the lines between a first line ``---`` and the next
        ``---``. The first column-0 ``tools:`` line wins: ``tools: [a, b]``
        (split on ``,``) or ``tools:`` followed by ``  - a`` lines. Items are
        stripped of ASCII spaces and tabs only, unquoted once, and kept only
        when EXACTLY a tool name (:data:`TOOL_NAME`); never normalised, so a
        padded or look-alike name never stands for a real tool.
        """
        lines = [line.removesuffix("\r") for line in contents.split("\n")]
        if lines[0] != "---":
            return []
        items: list[str] | None = None
        block = False
        for line in lines[1:]:
            if line == "---":
                break
            if block:
                match = _BLOCK_ITEM.fullmatch(line)
                if match is not None:
                    assert items is not None
                    items.append(match.group(1))
                    continue
                block = False
            if items is None and line.startswith("tools:"):
                rest = line[6:].strip(" \t")
                if rest == "":
                    items, block = [], True
                elif rest.startswith("[") and rest.endswith("]") and len(rest) >= 2:
                    items = rest[1:-1].split(",")
                else:
                    items = []
        else:
            # No closing ``---``: not front matter.
            return []
        names: list[str] = []
        for item in items or []:
            name = _unquote(item.strip(" \t"))
            if name and TOOL_NAME.fullmatch(name) is not None and name not in names:
                names.append(name)
        return names

    def read(self, name: str, path: str) -> str:
        """Read one file from inside a skill. See the class docstring for the guard."""
        if not _SKILL_NAME.match(name):
            raise HarnessError.skill_path_refused(f"the skill name [{name}] is not a valid name")

        relative = path.replace("\\", "/").strip()

        if not relative or relative.startswith("/") or _TRAVERSAL.search(relative):
            raise HarnessError.skill_path_refused(f"[{path}] must stay inside the skill")

        try:
            skill_root = (self.root / name).resolve(strict=True)
            file = (self.root / name).joinpath(*relative.split("/")).resolve(strict=True)
        except OSError as error:
            raise HarnessError.skill_path_refused(f"[{name}/{relative}] was not found") from error

        # The check the lexical ones cannot make: a symlink inside the skill
        # that points out of it is lexically innocent and resolves elsewhere.
        if not file.is_relative_to(skill_root) or file == skill_root or not file.is_file():
            raise HarnessError.skill_path_refused(f"[{name}/{relative}] resolves outside the skill")

        return file.read_text(encoding="utf-8")


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
        return value[1:-1]
    return value
