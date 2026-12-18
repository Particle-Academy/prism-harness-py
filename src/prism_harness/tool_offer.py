"""One run's tool offer, as it changes when a skill it reads brings tools in
(G-391.4). Internal.

NOT A GRANT. The run resolves its WHOLE offer once, at start, through the one
pipeline every tool goes through (mode ceiling, caller narrowing,
authorisation, approval scope, plan tools). The tools its mode's skills
declare are then HELD BACK from that offer, and a successful ``skill_read`` of
a skill brings that skill's held-back tools into the next request. Nothing
outside the resolved offer can ever be activated: a declared name is matched
EXACTLY against the names the pipeline produced, so a skill declaring a tool
the run was never authorised for, or a padded or look-alike name, activates
nothing.

A resume releases a held-back tool only when the step it resumes records a
read of one of THIS runtime's skills declaring it, with the declaration that
skill has now (:func:`held_names`, the rule the resume's answer applies too):
what the parking runtime offered never releases it by itself.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from prism_harness.tools import HarnessTool

__all__ = ["ToolOffer", "held_names"]

_READER = "skill_read"


def held_names(declared: Mapping[str, Sequence[str]], released: Collection[str]) -> frozenset[str]:
    """The ONE rule for what a runtime holds back, at a park and at an
    answer alike: every name one of its skills declares (``declared``, by
    skill), except ``skill_read`` and the names a ``released`` skill
    declares. A skill that is not in ``declared`` releases nothing."""
    held = {name for names in declared.values() for name in names if name != _READER}
    free = {name for skill in released if skill in declared for name in declared[skill]}
    return frozenset(held - free)


class ToolOffer:
    def __init__(self) -> None:
        #: The whole resolved offer, in pipeline order.
        self._all: list[HarnessTool] = []
        #: By the mode's skill: the names it declares that the offer holds.
        self._by_skill: dict[str, list[str]] = {}
        #: Skills whose tools the run offers now.
        self._released: set[str] = set()
        #: By skill: the digest of its declaration when it was read, for the
        #: reads in this run and those a resume released, in that order.
        self._reads: dict[str, str] = {}
        #: Skills read since the last boundary, in read order.
        self._read: dict[str, None] = {}

    def settle(
        self,
        resolved: Sequence[HarnessTool],
        declared: Mapping[str, Sequence[str]],
        released: Mapping[str, str],
    ) -> list[HarnessTool]:
        """Settle the offer once the pipeline has resolved it; what the first
        request offers. ``declared``: by the mode's skill, the names it
        declares. ``released``: by skill, the reads of the step a resume acts
        on that release here (one of ``declared``, with its declaration
        then); they carry on to the step this run parks on."""
        self._all = list(resolved)
        names = [tool.name for tool in resolved]
        self._by_skill = {
            skill: [name for name in dict.fromkeys(tools) if name != _READER and name in names]
            for skill, tools in declared.items()
        }
        for skill, declaration in released.items():
            if skill in self._by_skill:
                self._released.add(skill)
                self._reads[skill] = declaration
        return self.current()

    def read(self, skill: str, declaration: str) -> None:
        """A ``skill_read`` of ``skill`` returned the file inside this run;
        ``declaration`` is the digest of what the skill declares now. Only
        one of the mode's own skills counts."""
        if skill in self._by_skill:
            self._reads[skill] = declaration
            self._read[skill] = None

    def apply(self) -> dict[str, list[str]]:
        """Bring the tools of the skills read since the last boundary into the
        offer. What each newly activated, by skill; empty when nothing changed."""
        activated: dict[str, list[str]] = {}
        for skill in self._read:
            before = self.held()
            self._released.add(skill)
            after = self.held()
            new = [name for name in self._by_skill[skill] if name in before and name not in after]
            if new:
                activated[skill] = new
        self._read = {}
        return activated

    def held(self) -> frozenset[str]:
        """The names of the offer held back now (:func:`held_names`)."""
        return held_names(self._by_skill, self._released)

    def reads(self) -> list[dict[str, str]]:
        """What the step this run parks on records it read: by skill, sorted,
        each with the digest of its declaration when read."""
        return [
            {"skill": skill, "declaration": self._reads[skill]}
            for skill in sorted(self._reads, key=lambda name: name.encode("utf-8", "surrogatepass"))
        ]

    def current(self) -> list[HarnessTool]:
        """What the run offers now: the resolved offer without the held-back
        tools no skill read has released."""
        held = self.held()
        return [tool for tool in self._all if tool.name not in held]
