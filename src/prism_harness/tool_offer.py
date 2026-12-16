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

A held-back tool already in the stored offer of the step a resume acts on is
active from the start: the resume offers exactly what that step was offered
(the G-229.1 invariant), activations included.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from prism_harness.tools import HarnessTool

__all__ = ["ToolOffer"]

_READER = "skill_read"


class ToolOffer:
    def __init__(self) -> None:
        #: The whole resolved offer, in pipeline order.
        self._all: list[HarnessTool] = []
        #: By skill: the held-back names reading it activates.
        self._by_skill: dict[str, list[str]] = {}
        self._held: set[str] = set()
        #: Held-back names the run offers now.
        self._applied: set[str] = set()
        #: Skills read since the last boundary, in read order.
        self._read: dict[str, None] = {}

    def settle(
        self,
        resolved: Sequence[HarnessTool],
        declared: Mapping[str, Sequence[str]],
        resumed: bool,
    ) -> list[HarnessTool]:
        """Settle the offer once the pipeline has resolved it; what the first
        request offers. ``resumed``: the offer was scoped to a parked step's
        stored offer."""
        self._all = list(resolved)
        names = [tool.name for tool in resolved]
        for skill, tools in declared.items():
            # skill_read itself is never held back: it is how a skill is read.
            kept = [name for name in tools if name != _READER and name in names]
            if not kept:
                continue
            self._by_skill[skill] = kept
            for name in kept:
                self._held.add(name)
                if resumed:
                    self._applied.add(name)
        return self.current()

    def read(self, skill: str) -> None:
        """A ``skill_read`` of ``skill`` returned the file inside this run."""
        if skill in self._by_skill:
            self._read[skill] = None

    def apply(self) -> dict[str, list[str]]:
        """Bring the tools of the skills read since the last boundary into the
        offer. What each newly activated, by skill; empty when nothing changed."""
        activated: dict[str, list[str]] = {}
        for skill in self._read:
            new = [name for name in self._by_skill[skill] if name not in self._applied]
            self._applied.update(new)
            if new:
                activated[skill] = new
        self._read = {}
        return activated

    def current(self) -> list[HarnessTool]:
        """What the run offers now: the resolved offer without the held-back
        tools no skill read has activated."""
        return [
            tool for tool in self._all if tool.name not in self._held or tool.name in self._applied
        ]
