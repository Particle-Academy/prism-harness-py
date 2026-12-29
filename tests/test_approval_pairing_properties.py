"""Property tests for approval pairing.

Generated steps of one to six tool calls whose ids come from a small pool
(``a``, ``b``, ``c`` and the empty id) so that repeats are common, mixed gated
(``echo``) and ungated (``shout``) tools, per-call decisions (approve, deny,
none) recorded in shuffled order, and resumes through ``send`` and
``send_structured``, repeated, with late decisions in between.

Two ways a step reaches a resume, both through the public seam:

- ``live``: a scripted model asks for the calls and the harness issues the
  approval requests itself;
- ``stored``: the step is in the thread already, as another writer (an earlier
  release, another language's harness on a shared store) left it, so its
  approval requests can be shuffled, missing or duplicated, and some calls
  can already have a result.

The oracle below is a small, independent model of the rule, never a call into
the code under test:

- a live reply that gives two calls one id that is not empty is refused with
  ``DUPLICATE_ID``: none of its calls runs, the ungated ones included, nobody is asked,
  nothing of it is stored, and the next message is answered. No other case is refused;
- any other live step with more than one call without an id asks nobody and runs
  NONE of its gated calls; each gets ``again``;
- a stored step whose call ids repeat (the empty id counts), or whose approval ids
  repeat, runs NONE of its gated calls, whatever was decided; each gets the text of
  its own no or ``MAY_HAVE_RUN``;
- a call with an id of its own that several requests name never runs: it reads
  the reasons of every denial, or that it may have run when an answer gave none,
  or that nobody answered. The other calls of its step follow their own answers;
- otherwise a gated call runs only if its OWN request was approved; a denial
  is its reason; no decision is a refusal;
- of a step with several approved calls, a message or a later step with tool calls
  that the application stores while the first one runs stops the others: they do not
  run. The first keeps its own result;
- a call of a later step a host records, asked about by nobody, reads
  ``MAY_HAVE_RUN``: the host may have run it. No other text is stored for it;
- a call of a stored step or of a copy that nobody was asked about, and one of
  several calls without an id in a stored step, reads ``MAY_HAVE_RUN``;
- a deny that comes after an approve under the same approval id is refused once every
  call its questions name has a result, and nothing of it is stored, except when a
  question under another approval id asks about the same call: then it is refused or
  stored. Any other deny is stored;
- a call that already has a result is done and never runs again;
- a call of a stored step that an earlier step holds, with the same id that is not
  empty, the same tool and the same arguments, is a copy and no call: the step is as if
  it held neither the call nor its question. An answer to that question is refused and
  stores nothing, and the earlier call keeps its own question and its one outcome.

A copy is generated only where it is plain which question goes with it: it has no result
of its own, no other call of the step has its id, one question names it, and the step
holds another call. Elsewhere the earlier call gets other arguments, and is another call
under the same id. A step of copies alone, a copy with a result and one among several
calls under its id have tests of their own, written out.

Beside it, ``texts_in_place`` knows nothing of the rule: it looks only at which
text stands under which call of every request.

Every call carries a unique token in its arguments, so the test can tell which
call ran even when ids repeat.

``PRISM_PROPERTY_EXAMPLES`` sets the example count, ``PRISM_PROPERTY_BASE_SEED``
the first seed of the sequence, and ``PRISM_PROPERTY_SEED`` replays one seed.
Each, when set, must be a whole number >= 1; anything else is refused.
Every seed is run. A failure prints each kind of broken rule with all its seeds, and
for the first five kinds the smallest failing case found by dropping calls and
requests. No third-party generator: the PRNG is the standard
library's ``random.Random``, seeded per example.
"""

from __future__ import annotations

import functools
import json
import os
import random
import re
import socket
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PendingApproval,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)

#: The code of a refused reply.
DUPLICATE_ID = "duplicate_tool_call_id"
#: Read only in a step that an earlier version stored, which no case here holds.
REPEATED = "Tool call was not run because another call in this step has the same id"
REPLACED_BY_LATER_STEP = "Tool call was not run because a later step replaced it"
NO_DECISION = "No approval response provided"
DEFAULT_DENIAL = "User denied tool execution"
MAY_HAVE_RUN = "Tool call has no stored result, it may have run"
AGAIN = (
    "Not run: this step has more than one call without an id. "
    "Call echo again, in a reply of its own."
)

ID_POOL = ("a", "b", "c", "")
GATED, UNGATED = "echo", "shout"

MODES = ModeRegistry(
    {
        "default": "guarded",
        "modes": {
            "guarded": {
                "system_prompt": "Careful.",
                "tools": [GATED, UNGATED],
                "max_steps": 8,
                "requires_approval": [GATED],
            }
        },
    }
)

SPENT = ModeRegistry(
    {
        "default": "guarded",
        "modes": {
            "guarded": {
                "system_prompt": "Careful.",
                "tools": [GATED, UNGATED],
                "max_steps": 1,
                "requires_approval": [GATED],
            }
        },
    }
)

#: The rows a host may record while an approval is pending,
#: the same kinds as prism-harness-ts's generator. ``system`` is drawn twice.
INSERT_KINDS = (
    "assistant_text",
    "assistant_call",
    "user",
    "system",
    "system",
    "tool_empty",
    "tool_result",
)

#: A kind that supersedes the parked step.
SUPERSEDES = ("assistant_text", "assistant_call", "user")

SCHEMA: dict[str, Any] = {
    "name": "answer",
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


# -- the generated case ----------------------------------------------------------


@dataclass(frozen=True)
class Call:
    id: str
    gated: bool
    token: str
    #: approve / deny / none. Live steps only; stored steps decide per request.
    decision: str = "none"
    #: The denial reason, or None for the default text.
    reason: str | None = None
    #: Stored steps only: the call already has a result.
    prior: bool = False
    #: Its prior result was stored with OTHER arguments (lossy or redacted):
    #: ``{"token": "<token>-lossy"}``, which an earlier-step DECOY call has.
    lossy: bool = False


@dataclass(frozen=True)
class Request:
    approval_id: str
    tool_call_id: str
    decision: str
    reason: str | None


@dataclass(frozen=True)
class Insert:
    """A row recorded between the park and the resume."""

    kind: str
    when: str  # before_decision | after_decision
    #: assistant_call: the step call whose id the inserted (ungated) call
    #: reuses; tool_result: the open gated call the forged result names.
    call: int


@dataclass(frozen=True)
class Later:
    """A LATER step with tool calls a host records after the park.

    One call under ``later``, recorded at ``when``; beside an inserted row
    recorded at the same moment, ``order`` says which comes first, so a forged
    result lands in the later step's segment (``before_insert``) or in the
    parked step's (``after_insert``).
    """

    when: str  # before_decision | after_decision
    order: str  # before_insert | after_insert
    gated: bool
    #: The step call whose id the later call reuses, or None for its own id.
    reuses: int | None


@dataclass(frozen=True)
class Case:
    seed: int
    path: str  # live | stored
    calls: tuple[Call, ...]
    #: Stored steps only, in stored order.
    requests: tuple[Request, ...] = ()
    #: The order decisions are recorded in: indexes into the gated calls (live)
    #: or into ``requests`` (stored).
    decision_order: tuple[int, ...] = ()
    #: The shape of each resume: text or structured.
    resumes: tuple[str, ...] = ("text", "text")
    #: The shape of the send that takes the step (live only).
    first: str = "text"
    #: A row a host records while the approval is pending, or None.
    insert: Insert | None = None
    #: Stored only: arguments stored as JSON strings, as the PHP reference
    #: writes them, for the calls and for the results already present.
    string_arguments: bool = False
    #: A SECOND decision, the opposite of the first, for the first approval
    #: decided; with ``second_after_failure``, recorded after a turn
    #: that failed before acting on any decision. The first decision stands.
    second: bool = False
    second_after_failure: bool = False
    #: The second decision written straight onto the thread, as another
    #: writer would, rather than through ``record_approval``.
    second_direct: bool = False
    #: A later step with tool calls a host records after the park, or None.
    later: Later | None = None
    #: Stored only: an EARLIER parked step the case's step followed. Each of its
    #: gated calls is asked about under ``old_<token>`` and decided by its own
    #: ``decision``; none of them may ever run.
    earlier: tuple[Call, ...] = ()
    #: The mode allows one step (live only): the step that parks is the run's
    #: last, so a resume takes no model step.
    spent: bool = False
    #: A row written WHILE the first approved call runs (``user``, or
    #: ``tool_step``: a step with an ungated call reusing that call's id), or
    #: None. The approved calls after that one do not run; it must change no other
    #: call's outcome.
    during: str | None = None
    #: Which call's run the ``during`` row is written in: the first approved
    #: call (``gated``), or the step's first ungated call as the step is taken
    #: (``ungated``, live only), which then replaces the step being taken.
    during_on: str = "gated"
    #: A host's COPY of the paused step that keeps its approval requests and
    #: holds NEW calls under the gated calls' ids (``mixed``: after a call that
    #: is not an object; ``new-only``), recorded at ``copy_when``, or None. An
    #: approval belongs to the step that first asked for it.
    copy: str | None = None
    copy_when: str = "before_decision"
    #: After the first resume, a later row in the SAME segment holds a result
    #: under this call's id and tool with OTHER arguments (index of the call,
    #: or None). It ends nothing and replaces nothing. Every call has its own result
    #: by then, except one that may have run (``left_open_by_the_stray``).
    stray: int | None = None

    def describe(self) -> str:
        return json.dumps(
            {
                "seed": self.seed,
                "path": self.path,
                "first": self.first,
                "resumes": list(self.resumes),
                "calls": [
                    {
                        "id": c.id,
                        "tool": GATED if c.gated else UNGATED,
                        "token": c.token,
                        **({"decision": c.decision} if self.path == "live" and c.gated else {}),
                        **({"reason": c.reason} if c.reason is not None else {}),
                        **({"prior_result": True} if c.prior else {}),
                        **({"lossy_result_arguments": True} if c.lossy else {}),
                    }
                    for c in self.calls
                ],
                **(
                    {
                        "requests": [
                            {
                                "approval_id": r.approval_id,
                                "tool_call_id": r.tool_call_id,
                                "decision": r.decision,
                                **({"reason": r.reason} if r.reason is not None else {}),
                            }
                            for r in self.requests
                        ]
                    }
                    if self.path == "stored"
                    else {}
                ),
                "decision_order": list(self.decision_order),
                **(
                    {
                        "insert": {
                            "kind": self.insert.kind,
                            "when": self.insert.when,
                            "call": self.insert.call,
                        }
                    }
                    if self.insert is not None
                    else {}
                ),
                **(
                    {
                        "later": {
                            "when": self.later.when,
                            "order": self.later.order,
                            "tool": GATED if self.later.gated else UNGATED,
                            "reuses": self.later.reuses,
                        }
                    }
                    if self.later is not None
                    else {}
                ),
                **(
                    {
                        "earlier": [
                            {
                                "id": c.id,
                                "tool": GATED if c.gated else UNGATED,
                                "token": c.token,
                                **({"decision": c.decision} if c.gated else {}),
                                **({"prior_result": True} if c.prior else {}),
                            }
                            for c in self.earlier
                        ]
                    }
                    if self.earlier
                    else {}
                ),
                **({"spent": True} if self.spent else {}),
                **({"stray": self.stray} if self.stray is not None else {}),
                **(
                    {"during": self.during, "during_on": self.during_on}
                    if self.during is not None
                    else {}
                ),
                **(
                    {"copy": self.copy, "copy_when": self.copy_when}
                    if self.copy is not None
                    else {}
                ),
                **({"string_arguments": True} if self.string_arguments else {}),
                **(
                    {
                        "second_decision": "after-failed-turn"
                        if self.second_after_failure
                        else "batch",
                        **({"second_direct": True} if self.second_direct else {}),
                    }
                    if self.second
                    else {}
                ),
            }
        )


def insertion(seed: int, calls: list[Call]) -> Insert | None:
    """The inserted row, from a stream of its own, so the seed's other draws
    are unchanged (as in prism-harness-ts)."""
    rng = random.Random(seed ^ 0x397397)
    if rng.random() >= 0.6:
        return None
    kind = rng.choice(INSERT_KINDS)
    # A forged result names a gated call that has none yet.
    open_calls = [
        i
        for i, c in enumerate(calls)
        if c.gated and not c.prior and sum(d.token == c.token for d in calls) == 1
    ]
    if kind == "tool_result" and not open_calls:
        kind = "system"
    when = rng.choice(("before_decision", "after_decision"))
    call = rng.choice(open_calls) if kind == "tool_result" else rng.randrange(len(calls))
    return Insert(kind, when, call)


def later_step(seed: int, calls: list[Call], insert: Insert | None) -> Later | None:
    """The later step, from a stream of its own (the other draws are unchanged)."""
    rng = random.Random(seed ^ 0x392392)
    if rng.random() >= 0.4:
        return None
    when = insert.when if insert is not None else rng.choice(("before_decision", "after_decision"))
    return Later(
        when=when,
        order=rng.choice(("before_insert", "after_insert")),
        gated=rng.random() < 0.5,
        reuses=rng.randrange(len(calls)) if rng.random() < 0.6 else None,
    )


def later_row(case: Case) -> dict[str, Any]:
    assert case.later is not None
    reuses = case.later.reuses
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": case.calls[reuses].id if reuses is not None else "later",
                "name": GATED if case.later.gated else UNGATED,
                "arguments": {"token": "later"},
            }
        ],
        "tool_approval_requests": [],
    }


def a_copy(seed: int, path: str, calls: list[Call], insert: Insert | None) -> str | None:
    """The copy of the paused step, from a stream of its own, or None. Only
    beside no other inserted row, so the oracle stays a few lines."""
    rng = random.Random(seed ^ 0x408408)
    if insert is not None or not any(c.gated for c in calls) or rng.random() >= 0.2:
        return None
    return rng.choice(("mixed", "new-only"))


def copy_row(session: Session, case: Case) -> dict[str, Any]:
    """The copy: the stored paused step, its requests kept, its calls new."""
    parked = next(
        m.message
        for m in reversed(session.thread().messages())
        if m.message.get("type") == "assistant" and m.message.get("tool_calls")
    )
    new = [
        {"id": c.id, "name": GATED, "arguments": {"token": f"copy{i}"}}
        for i, c in enumerate(case.calls)
        if c.gated
    ]
    return {
        **json.loads(json.dumps(parked)),
        "tool_calls": (["not an object", *new] if case.copy == "mixed" else new),
    }


def stray_result(seed: int, calls: list[Call]) -> int | None:
    """The stray result, from a stream of its own (the other draws are unchanged)."""
    rng = random.Random(seed ^ 0x141141)
    gated = [i for i, c in enumerate(calls) if c.gated]
    if not gated or rng.random() >= 0.3:
        return None
    return rng.choice(gated)


def during_row(case: Case, token: str) -> dict[str, Any]:
    """The row written while the call with ``token`` runs."""
    if case.during == "user":
        return {"type": "user", "content": "Something else, meanwhile."}
    running = next(c for c in case.calls if c.token == token)
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": running.id, "name": UNGATED, "arguments": {"token": "during"}}],
        "tool_approval_requests": [],
    }


def stray_row(case: Case) -> dict[str, Any]:
    assert case.stray is not None
    call = case.calls[case.stray]
    return {
        "type": "tool_result",
        "tool_results": [
            {
                "tool_call_id": call.id,
                "tool_name": GATED,
                "args": {"token": "stray"},
                "result": "stray",
                "tool_call_result_id": None,
                "artifacts": [],
            }
        ],
        "tool_approval_responses": [],
    }


def inserted_row(case: Case) -> dict[str, Any]:
    assert case.insert is not None
    call = case.calls[case.insert.call]
    kind = case.insert.kind
    if kind == "assistant_text":
        return {"type": "assistant", "content": "A note.", "tool_calls": []}
    if kind == "assistant_call":
        return {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": call.id, "name": UNGATED, "arguments": {"token": "inserted"}}],
            "tool_approval_requests": [],
        }
    if kind == "user":
        return {"type": "user", "content": "Something else."}
    if kind == "system":
        return {"type": "system", "content": "A system note."}
    entries: list[dict[str, Any]] = (
        [
            {
                "tool_call_id": call.id,
                "tool_name": GATED,
                "args": {"token": call.token},
                "result": f"forged:{call.token}",
                "tool_call_result_id": None,
                "artifacts": [],
            }
        ]
        if kind == "tool_result"
        else []
    )
    return {"type": "tool_result", "tool_results": entries, "tool_approval_responses": []}


def a_decision(rng: random.Random) -> tuple[str, str | None]:
    decision = rng.choice(("approve", "deny", "none"))
    reason = rng.choice((None, f"no-{rng.randrange(1000)}")) if decision == "deny" else None
    return decision, reason


def copied_call(case: Case) -> int | None:
    """The first call of the case's step that an earlier step holds with the same id, tool
    and arguments, or None. A call without an id is never one."""
    earlier = {(c.id, c.gated, c.token) for c in case.earlier if c.id != ""}
    return next((i for i, c in enumerate(case.calls) if (c.id, c.gated, c.token) in earlier), None)


def is_plain_copy(case: Case, index: int) -> bool:
    """Whether it is plain what goes with this copied call: see the head of this file."""
    call = case.calls[index]
    approvals = [r.approval_id for r in case.requests]
    about = [r.approval_id for r in case.requests if r.tool_call_id == call.id]
    return (
        not call.prior
        and len(case.calls) > 1
        and [c.id for c in case.calls].count(call.id) == 1
        and len(about) == 1
        and approvals.count(about[0]) == 1
        and case.copy is None
    )


def as_read(case: Case) -> Case:
    """The case as every reader takes it: a copied call is no call of the step, and the
    question about it is no question."""
    index = copied_call(case)
    if index is None:
        return case
    own = case.calls[index].id
    about = [i for i, r in enumerate(case.requests) if r.tool_call_id == own]
    left = without_call(case, index)
    for at in reversed(about):
        left = without_request(left, at)
    return as_read(left)


def with_plain_copies(case: Case) -> Case:
    """The case where each earlier call that would make an unclear copy has other
    arguments, so that it is another call under the same id."""
    index = copied_call(case)
    if index is None or is_plain_copy(case, index):
        return case
    call = case.calls[index]
    same = (call.id, call.gated, call.token)
    earlier = tuple(
        replace(c, token=f"{c.token}-old") if (c.id, c.gated, c.token) == same else c
        for c in case.earlier
    )
    return with_plain_copies(replace(case, earlier=earlier))


def generate(seed: int) -> Case:
    rng = random.Random(seed)
    path = rng.choice(("live", "stored"))
    calls: list[Call] = []
    for index in range(rng.randint(1, 6)):
        gated = rng.random() < 0.65
        decision, reason = a_decision(rng)
        calls.append(
            Call(
                id=rng.choice(ID_POOL),
                gated=gated,
                token=f"t{index}",
                decision=decision if gated and path == "live" else "none",
                reason=reason if gated and path == "live" else None,
                # A stored step's ungated calls ran when the step was taken.
                prior=path == "stored" and (not gated or rng.random() < 0.2),
            )
        )

    # An IDENTICAL duplicate (same id, tool and arguments) of a gated call,
    # from a stream of its own: one tool asked twice with the same arguments.
    duplicates = random.Random(seed ^ 0x777777)
    open_gated = [c for c in calls if c.gated and not c.prior]
    if open_gated and duplicates.random() < 0.2:
        original = duplicates.choice(open_gated)
        decision, reason = a_decision(duplicates)
        calls.append(
            replace(
                original,
                decision=decision if path == "live" else "none",
                reason=reason if path == "live" else None,
            )
        )

    requests: list[Request] = []
    if path == "stored":
        counter = 0
        for call in calls:
            if not call.gated or rng.random() < 0.12:
                continue  # an ungated call is asked about by nobody; else MISSING
            copies = 2 if rng.random() < 0.12 else 1  # a DUPLICATED request
            for _ in range(copies):
                counter += 1
                decision, reason = a_decision(rng)
                requests.append(Request(f"apr_{counter}", call.id, decision, reason))
        if len(requests) >= 2 and rng.random() < 0.12:
            # A REPEATED APPROVAL id: two requests under one approval id.
            source, target = rng.sample(range(len(requests)), 2)
            requests[target] = replace(requests[target], approval_id=requests[source].approval_id)
        if rng.random() < 0.5:
            rng.shuffle(requests)

    earlier: list[Call] = []
    if path == "stored" and rng.random() < 0.3:
        for index in range(rng.randint(1, 3)):
            gated = rng.random() < 0.65
            decision, reason = a_decision(rng)
            earlier.append(
                Call(
                    id=rng.choice(ID_POOL),
                    gated=gated,
                    token=f"e{index}",
                    decision=decision if gated else "none",
                    reason=reason if gated else None,
                    prior=not gated or rng.random() < 0.25,
                )
            )
    if path == "stored":
        # Only where its call is the one call with that id and tool, so the
        # step's own fallback (id and tool) can only mean that call.
        lossy = [
            i
            for i, c in enumerate(calls)
            if c.gated
            and c.prior
            and sum(1 for d in calls if d.id == c.id and d.gated == c.gated) == 1
        ]
        if lossy and rng.random() < 0.3:
            index = rng.choice(lossy)
            calls[index] = replace(calls[index], lossy=True)
            decision, reason = a_decision(rng)
            # The DECOY: an earlier call with the same id and tool whose
            # arguments are the ones the lossy result was stored with.
            earlier.append(
                Call(
                    id=calls[index].id,
                    gated=True,
                    token=f"{calls[index].token}-lossy",
                    decision=decision,
                    reason=reason,
                    prior=False,
                )
            )
    if earlier:
        current = [c for c in calls if c.gated and sum(d.token == c.token for d in calls) == 1]
        if current and rng.random() < 0.4:
            # A TWIN: the same id and arguments as a call of the current step,
            # so only the segment a result sits in says which call it answers.
            twin = rng.choice(current)
            decision, reason = a_decision(rng)
            earlier.append(
                Call(
                    id=twin.id,
                    gated=True,
                    token=twin.token,
                    decision=decision,
                    reason=reason,
                    prior=rng.random() < 0.6,
                )
            )

    decidable = (
        [i for i, c in enumerate([c for c in calls if c.gated])]
        if path == "live"
        else list(range(len(requests)))
    )
    rng.shuffle(decidable)
    resumes = tuple(rng.choice(("text", "structured")) for _ in range(2))
    case = Case(
        seed=seed,
        path=path,
        calls=tuple(calls),
        requests=tuple(requests),
        decision_order=tuple(decidable),
        resumes=resumes,
        first=rng.choice(("text", "structured")),
        insert=(insert := insertion(seed, calls)),
        stray=stray_result(seed, calls),
        copy=a_copy(seed, path, calls, insert),
        copy_when=random.Random(seed ^ 0x408409).choice(("before_decision", "after_decision")),
        during=(
            random.Random(seed ^ 0x404404).choice(("user", "tool_step"))
            if random.Random(seed ^ 0x404405).random() < 0.25
            else None
        ),
        during_on=(
            "ungated"
            if path == "live"
            and any(not c.gated for c in calls)
            and random.Random(seed ^ 0x412412).random() < 0.4
            else "gated"
        ),
        later=later_step(seed, calls, insert),
        second=(second := random.Random(seed ^ 0x401401).random() < 0.35),
        second_after_failure=second and random.Random(seed ^ 0x401402).random() < 0.5,
        second_direct=second and random.Random(seed ^ 0x401403).random() < 0.4,
        earlier=tuple(earlier),
        string_arguments=path == "stored" and rng.random() < 0.3,
        spent=path == "live" and rng.random() < 0.8,
    )
    return with_plain_copies(case)


# -- the oracle: an independent model of the rule ----------------------------------


@dataclass
class Expected:
    #: Tokens of the gated calls that run on the first resume.
    runs: list[str] = field(default_factory=list)
    #: Each gated call's one outcome text, by token.
    outcomes: dict[str, str] = field(default_factory=dict)
    #: Texts stored under a token that are ANOTHER call's outcome: a result
    #: recorded with that token's arguments in a later step's segment.
    extras: dict[str, set[str]] = field(default_factory=dict)
    #: The later step's call was ended by a result in its segment.
    later_credited: bool = False
    repeated: bool = False
    #: The live reply gives two calls one id, so it is refused.
    refused: bool = False
    #: Nobody is asked: the step ends as it is taken.
    unasked: bool = False
    #: Tokens of the approved calls that a row stored while the first one ran stopped.
    stopped: list[str] = field(default_factory=list)


def during_ungated(case: Case) -> bool:
    """Whether a row is written while the step's ungated call runs, as the
    step is taken: it replaces that step."""
    return (
        case.during is not None
        and case.during_on == "ungated"
        and case.path == "live"
        and any(not c.gated for c in case.calls)
    )


def copied(case: Case) -> bool:
    """Whether the case records a copy of the paused step."""
    return case.copy is not None and case.later is None


#: Which of two decisions for one approval stands: ``first`` (the
#: first recorded) or ``deny`` (any deny is final).
DECISION_RULE = "deny"


def second_decided(case: Case) -> str | None:
    """The approval the case records a second, opposite decision for: its key
    (a call token, live; a request index, stored), or None."""
    if not case.second:
        return None
    if case.path == "live":
        gated = [c for c in case.calls if c.gated]
        for index in case.decision_order:
            if gated[index].decision != "none":
                return gated[index].token
        return None
    for index in case.decision_order:
        if case.requests[index].decision != "none":
            return case.requests[index].approval_id
    return None


def standing(case: Case, key: str, decision: str, reason: str | None) -> tuple[str, str | None]:
    """The decision that stands for one approval, given the rule."""
    if second_decided(case) != key or DECISION_RULE == "first" or decision == "deny":
        return decision, reason
    # Denial wins: the second decision, a deny, revokes the approve.
    return "deny", "second"


def may_have_run(case: Case, call: Call) -> bool:
    """Whether the application may have run this call of its own stored step:
    nobody was asked about it, or which one was asked about cannot be told."""
    if case.path == "live":
        return False
    if call.id == "" and sum(c.id == "" for c in case.calls) > 1:
        return True
    questions = sum(r.tool_call_id == call.id for r in case.requests)
    sharing = [c for c in case.calls if c.id == call.id]
    open_calls = [c for c in sharing if not c.prior]
    return questions < (len(open_calls) if len(sharing) > 1 else 1)


def unclear_answer(case: Case, call: Call) -> str | None:
    """What the model reads for a call that several requests name, once a person
    answered one of them: the reasons of every no, else that it may have run.
    None when that is not the call's case."""
    asked = {r.approval_id for r in case.requests if r.tool_call_id == call.id}
    names = [r.tool_call_id for r in case.requests].count(call.id)
    if case.path == "live" or names < 2 or [c.id for c in case.calls].count(call.id) > 1:
        return None
    answered = [case.requests[index] for index in case.decision_order]
    given = [r for r in answered if r.approval_id in asked and r.decision != "none"]
    if not given:
        return None
    reasons: list[str] = []
    for approval in dict.fromkeys(r.approval_id for r in case.requests if r.approval_id in asked):
        no = next((r for r in given if r.approval_id == approval and r.decision == "deny"), None)
        if no is not None:
            reasons.append(no.reason or "")
        elif second_decided(case) == approval:
            reasons.append("second")
    return "; ".join(dict.fromkeys(filter(None, reasons))) or MAY_HAVE_RUN


def refused_because(case: Case, call: Call) -> str | None:
    """What the no of the person who refused this call of a stored step says: any
    deny is final, and the first one stands. None where no question is this
    call's alone."""
    own = [r.approval_id for r in case.requests if r.tool_call_id == call.id]
    if len(own) != 1 or [c.id for c in case.calls].count(call.id) != 1:
        return None
    for request in (case.requests[index] for index in case.decision_order):
        if request.approval_id == own[0] and request.decision == "deny":
            return request.reason or DEFAULT_DENIAL
    return "second" if second_decided(case) == own[0] else None


def oracle(case: Case) -> Expected:
    case = as_read(case)
    ids = [c.id for c in case.calls]
    if case.path == "live":
        # The harness issues one request per gated call, under the call's id.
        asked = [c.id for c in case.calls if c.gated]
        named = [one for one in ids if one != ""]
        if len(set(named)) != len(named):
            return Expected(repeated=True, refused=True)
        if ids.count("") > 1:
            gated = [c.token for c in case.calls if c.gated]
            return Expected(outcomes=dict.fromkeys(gated, AGAIN), repeated=True, unasked=True)
    else:
        asked = [r.tool_call_id for r in case.requests]
    approvals = [r.approval_id for r in case.requests]
    repeated = len(set(ids)) != len(ids) or len(set(approvals)) != len(approvals)
    expected = Expected(repeated=repeated)
    # A user row or an assistant row after the park supersedes the step: each
    # open gated call gets one outcome, and nothing runs, whatever was decided
    # before or after: a step the harness recorded was replaced, and the calls of
    # one the application recorded may have run, unless a person said why not. A forged result is its call's only
    # outcome. Any other row changes nothing.
    superseded = (
        (case.insert is not None and case.insert.kind in SUPERSEDES)
        or case.later is not None
        or copied(case)
        or during_ungated(case)
    )
    if copied(case):
        # The copy's calls have no request of their own: the requests it
        # repeats belong to the paused step, and nobody was asked about these.
        for i, c in enumerate(case.calls):
            if c.gated:
                expected.outcomes[f"copy{i}"] = MAY_HAVE_RUN
    # A host recorded the later step and nobody was asked about its call.
    if case.later is not None and case.later.gated:
        expected.outcomes["later"] = MAY_HAVE_RUN
    forged = (
        case.insert.call if case.insert is not None and case.insert.kind == "tool_result" else -1
    )
    # A result counts ONLY for the step whose segment it sits in. Recorded
    # after a later step, the forged result is the later step's: it ends the
    # later call when that call has its id, and never the parked call.
    if forged >= 0 and case.later is not None and case.later.order == "before_insert":
        token = case.calls[forged].token
        expected.extras[token] = {f"forged:{token}"}
        later_id = case.calls[case.later.reuses].id if case.later.reuses is not None else "later"
        expected.later_credited = later_id == case.calls[forged].id
        forged = -1
    elif forged >= 0 and during_ungated(case) and case.during == "tool_step":
        # The step written while the ungated call ran is a later step: the
        # forged result lands in ITS segment, never the parked call's.
        token = case.calls[forged].token
        expected.extras[token] = {f"forged:{token}"}
        forged = -1

    # A later step replaced the earlier one: its gated calls never run, and
    # each one with no result gets one denial.
    current = {c.token for c in case.calls}
    for call in case.earlier:
        if call.gated:
            key = f"{call.token}#earlier" if call.token in current else call.token
            alone = sum(c.id == call.id for c in case.earlier) == 1
            because = (call.reason or DEFAULT_DENIAL) if call.decision == "deny" and alone else None
            expected.outcomes[key] = (
                f"prior:{call.token}" if call.prior else because or MAY_HAVE_RUN
            )

    for index, call in enumerate(case.calls):
        if not call.gated:
            continue
        if call.prior:
            expected.outcomes[call.token] = f"prior:{call.token}"
            continue
        if index == forged:
            expected.outcomes[call.token] = f"forged:{call.token}"
            continue
        said = unclear_answer(case, call)
        if said is not None:
            expected.outcomes[call.token] = said
            continue
        if superseded and case.path == "stored":
            expected.outcomes[call.token] = refused_because(case, call) or MAY_HAVE_RUN
            continue
        if may_have_run(case, call):
            expected.outcomes[call.token] = MAY_HAVE_RUN
            continue
        if superseded:
            expected.outcomes[call.token] = REPLACED_BY_LATER_STEP
            continue
        if ids.count(call.id) == 1 and asked.count(call.id) > 1:
            expected.outcomes[call.token] = NO_DECISION
            continue
        if repeated:
            expected.outcomes[call.token] = refused_because(case, call) or MAY_HAVE_RUN
            continue
        if case.path == "live":
            decision, reason = standing(case, call.token, call.decision, call.reason)
        else:
            own = [r for r in case.requests if r.tool_call_id == call.id]
            decision, reason = (
                standing(case, own[0].approval_id, own[0].decision, own[0].reason)
                if own
                else ("none", None)
            )
        if decision == "approve":
            expected.runs.append(call.token)
            expected.outcomes[call.token] = f"{GATED}:{call.token}"
        elif decision == "deny":
            expected.outcomes[call.token] = reason or DEFAULT_DENIAL
        else:
            expected.outcomes[call.token] = NO_DECISION
    if case.during is not None and len(expected.runs) > 1:
        # The application stores the row while the first approved call runs: the
        # others do not start. The first one ran, and keeps its own result.
        instead = MAY_HAVE_RUN if case.path == "stored" else REPLACED_BY_LATER_STEP
        expected.stopped = expected.runs[1:]
        expected.runs = expected.runs[:1]
        expected.outcomes.update(dict.fromkeys(expected.stopped, instead))
    return expected


# -- driving the harness through its public seam --------------------------------------


class TokenTool:
    def __init__(self, name: str, ran: list[tuple[str, str]]) -> None:
        self._name = name
        self._ran = ran
        #: Called with the call's token while it runs, before it returns.
        self.during: Callable[[str, str], None] | None = None

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        token = str(args.get("token", ""))
        self._ran.append((self._name, token))
        if self.during is not None:
            self.during(self._name, token)
        return f"{self._name}:{token}"


def a_session(directory: str) -> Session:
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode("guarded").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return session


def a_model(
    case: Case, requests: list[LlmRequest] | None = None
) -> Callable[[LlmRequest], LlmResponse]:
    """Asks for the case's calls once (live), then only ever answers."""
    state = {"asked": case.path == "stored"}

    def client(request: LlmRequest) -> LlmResponse:
        if requests is not None:
            requests.append(request)
        if not state["asked"]:
            state["asked"] = True
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall(c.id, GATED if c.gated else UNGATED, {"token": c.token})
                    for c in case.calls
                ],
            )
        if request.schema is not None:
            return LlmResponse(text='{"ok": true}', finish_reason="stop", structured={"ok": True})
        return LlmResponse(text="Done.", finish_reason="stop")

    return client


def a_send(runtime: AgentRuntime, session: Session, shape: str, prompt: str) -> AgentResponse:
    if shape == "structured":
        return runtime.send_structured(session, prompt, SCHEMA)
    return runtime.send(session, prompt)


def stored_rows(
    calls: tuple[Call, ...], requests: list[tuple[str, str]], strings: bool = False
) -> list[dict[str, Any]]:
    """One step as another writer left it: the assistant row and its results."""

    def arguments(call: Call) -> Any:
        value = {"token": call.token}
        return json.dumps(value) if strings else value

    def lossy_arguments(call: Call) -> Any:
        value = {"token": f"{call.token}-lossy"}
        return json.dumps(value) if strings else value

    rows: list[dict[str, Any]] = [
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c.id,
                    "name": GATED if c.gated else UNGATED,
                    "arguments": arguments(c),
                    "result_id": None,
                    "reasoning_id": None,
                    "reasoning_summary": None,
                }
                for c in calls
            ],
            "additional_content": {},
            "tool_approval_requests": [
                {"approval_id": approval, "tool_call_id": call_id, "arguments_format": 1}
                for approval, call_id in requests
            ],
            "harness_tool_names": [GATED, UNGATED],
        },
    ]
    priors = [c for c in calls if c.prior]
    if priors:
        rows.append(
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": c.id,
                        "tool_name": GATED if c.gated else UNGATED,
                        "args": lossy_arguments(c) if c.lossy else arguments(c),
                        "result": f"prior:{c.token}",
                        "tool_call_result_id": None,
                        "artifacts": [],
                    }
                    for c in priors
                ],
                "tool_approval_responses": [],
            }
        )
    return rows


def store_step(session: Session, case: Case) -> None:
    """The step (and any earlier parked step) as another writer left them."""
    rows: list[dict[str, Any]] = [{"type": "user", "content": "go"}]
    if case.earlier:
        rows += stored_rows(
            case.earlier,
            [(f"old_{c.token}", c.id) for c in case.earlier if c.gated],
            case.string_arguments,
        )
    rows += stored_rows(
        case.calls,
        [(r.approval_id, r.tool_call_id) for r in case.requests],
        case.string_arguments,
    )
    session.thread().record(rows)


def insert_between(session: Session, case: Case, when: str) -> None:
    rows: list[dict[str, Any]] = []
    if case.insert is not None and case.insert.when == when:
        rows.append(inserted_row(case))
    if case.later is not None and case.later.when == when:
        if case.later.order == "before_insert":
            rows.insert(0, later_row(case))
        else:
            rows.append(later_row(case))
    if case.copy is not None and case.copy_when == when and case.later is None:
        rows.append(copy_row(session, case))
    if rows:
        session.thread().record(rows)


def outcomes_by_token(session: Session) -> dict[str, list[str]]:
    """Every stored result, by the token of the call it answers, as STORED (never
    the provider view, which folds results by call id). A resume row restates
    the results it found, so one outcome may be stored more than once; what may
    not happen is two DIFFERENT outcomes, or none."""
    found: dict[str, list[str]] = {}
    for entry in session.thread().messages():
        row = entry.message
        if row.get("type") != "tool_result":
            continue
        for result in row.get("tool_results", []):
            args = result.get("args")
            if isinstance(args, str):
                args = json.loads(args)
            token = str((args or {}).get("token", ""))
            text = str(result.get("result"))
            # A result the test recorded names its call in its text; its
            # stored arguments may be another call's (lossy).
            for kind in ("prior:", "forged:"):
                if text.startswith(kind):
                    token = text[len(kind) :]
            found.setdefault(token, []).append(str(result.get("result")))
    return found


def _entries(session: Session) -> list[list[tuple[str, str]]]:
    """Each tool result row's results as (token, text), row by row."""
    rows: list[list[tuple[str, str]]] = []
    for entry in session.thread().messages():
        row = entry.message
        if row.get("type") != "tool_result":
            continue
        found: list[tuple[str, str]] = []
        for result in row.get("tool_results", []):
            args = result.get("args")
            if isinstance(args, str):
                args = json.loads(args)
            token = str((args or {}).get("token", ""))
            text = str(result.get("result"))
            for kind in ("prior:", "forged:"):
                if text.startswith(kind):
                    token = text[len(kind) :]
            found.append((token, text))
        rows.append(found)
    return rows


def recorded_for(session: Session, tokens: set[str]) -> int:
    """How many results are stored for calls with these tokens, without the text
    for a call that may have run: that one is stored once the step is over."""
    return sum(
        1
        for row in _entries(session)
        for token, text in row
        if token in tokens and text != MAY_HAVE_RUN
    )


def most_per_row(session: Session) -> dict[tuple[str, str], int]:
    """The most results any one row holds, per (token, outcome)."""
    most: dict[tuple[str, str], int] = {}
    for row in _entries(session):
        counts: dict[tuple[str, str], int] = {}
        for key in row:
            counts[key] = counts.get(key, 0) + 1
        for key, n in counts.items():
            most[key] = max(most.get(key, 0), n)
    return most


def late(session: Session, approval: str) -> None:
    """Approve once the step is settled. Refusing the decision is as good as
    ignoring it; running the call is not."""
    try:
        record_approval(session, approval, True)
    except HarnessError as error:
        if error.code != "approval_not_pending":
            raise


def already_answered(session: Session, approval: str) -> bool:
    """Whether the thread holds a result for each call this approval was asked
    for: in the first step that asked, before the next step with calls. Of calls
    under one id, one has a result when its own token is there often enough, or
    when there is a result for every one of them."""
    rows = [entry.message for entry in session.thread().messages()]
    at = next(
        i
        for i, row in enumerate(rows)
        if any(r["approval_id"] == approval for r in row.get("tool_approval_requests") or [])
    )
    held: list[tuple[str, str]] = []
    for row in rows[at + 1 :]:
        if row["type"] == "assistant" and row.get("tool_calls"):
            break
        for result in row.get("tool_results") or []:
            text, args = str(result["result"]), result["args"]
            args = json.loads(args) if isinstance(args, str) else args
            prefix, _, token = text.partition(":")
            token = token if prefix in ("prior", "forged") else str(args["token"])
            held.append((result["tool_call_id"], token))
    calls: dict[str, list[str]] = {}
    for call in rows[at]["tool_calls"]:
        given = call["arguments"]
        given = json.loads(given) if isinstance(given, str) else given
        calls.setdefault(call["id"], []).append(str(given["token"]))
    seen: dict[str, int] = {}
    answered: list[bool] = []
    for request in rows[at]["tool_approval_requests"]:
        own = request["tool_call_id"]
        place = seen[own] = seen.get(own, -1) + 1
        if request["approval_id"] != approval:
            continue
        tokens = calls.get(own, [])
        if place >= len(tokens):
            answered.append(False)
            continue
        token = tokens[place]
        answered.append(
            held.count((own, token)) > tokens[:place].count(token)
            or sum(one == own for one, _ in held) >= len(tokens)
        )
    return bool(answered) and all(answered)


def first_approve(session: Session, approval: str, reason: str | None) -> list[str]:
    """A first approve is refused only when its call has a result already."""
    answered = already_answered(session, approval)
    try:
        record_approval(session, approval, True, reason)
    except HarnessError as error:
        if error.code != "approval_not_pending" or not answered:
            return [f"8: the first approve for {approval} gave {error.code}, answered: {answered}"]
    return []


def approve_refused(session: Session, approval: str) -> list[str]:
    """An approve after a deny for the same approval is refused and stores nothing."""
    before = [entry.message for entry in session.thread().messages()]
    code = None
    try:
        record_approval(session, approval, True, "second")
    except HarnessError as error:
        code = error.code
    if code != "approval_not_pending":
        return [f"8: an approve after a deny for {approval} gave {code}"]
    if [entry.message for entry in session.thread().messages()] != before:
        return [f"8: the refused approve for {approval} stored a row"]
    return []


def copy_not_pending(session: Session, request: Request) -> list[str]:
    """An answer to the question about a copied call is refused and stores nothing."""
    before = [entry.message for entry in session.thread().messages()]
    code = None
    try:
        record_approval(session, request.approval_id, request.decision == "approve")
    except HarnessError as error:
        code = error.code
    if code != "approval_not_pending":
        return [f"8: a {request.decision} for the copied call's {request.approval_id} gave {code}"]
    if [entry.message for entry in session.thread().messages()] != before:
        return [f"8: the refused {request.decision} for {request.approval_id} stored a row"]
    return []


def every_call_has_a_result(case: Case, approval: str) -> bool:
    """Whether each call the questions under this approval id name has a result while the
    decisions are given, known from the case alone: a result stored with the step, or one
    recorded behind it before the decisions."""
    done = {at for at, call in enumerate(case.calls) if call.prior}
    if (
        case.insert is not None
        and case.insert.kind == "tool_result"
        and case.insert.when == "before_decision"
        and (case.later is None or case.later.order == "after_insert")
    ):
        done.add(case.insert.call)
    named = [
        {at for at, call in enumerate(case.calls) if call.id == request.tool_call_id}
        for request in case.requests
        if request.approval_id == approval
    ]
    return bool(named) and all(calls and calls <= done for calls in named)


def another_id_asks_too(case: Case, approval: str) -> bool:
    """Whether a question under another approval id names a call that a question under
    this one names."""
    named = {request.tool_call_id for request in case.requests if request.approval_id == approval}
    return any(
        request.tool_call_id in named and request.approval_id != approval
        for request in case.requests
    )


def answers(session: Session, approval: str) -> set[bool]:
    """The answers stored under this approval id."""
    return {
        answer["approved"]
        for entry in session.thread().messages()
        for answer in entry.message.get("tool_approval_responses") or []
        if answer["approval_id"] == approval
    }


def deny(session: Session, case: Case, approval: str, reason: str | None) -> list[str]:
    """A deny comes too late only after an approve alone under the same approval id, when
    every call its questions name has a result: it is refused and stores nothing, except
    when a question under another approval id asks about the same call: then it is refused
    or stored. Any other deny is stored. Both ways round the opposite is broken."""
    too_late = answers(session, approval) == {True} and every_call_has_a_result(case, approval)
    # Known: with a second question about the same call the late deny can be stored
    # instead of refused. Nothing runs either way.
    either = too_late and another_id_asks_too(case, approval)
    before = [entry.message for entry in session.thread().messages()]
    code = None
    try:
        record_approval(session, approval, False, reason)
    except HarnessError as error:
        code = error.code
    if code != ("approval_not_pending" if too_late else None) and not (either and code is None):
        return [f"8: a deny for {approval} gave {code}, too late: {too_late}"]
    if code is not None and [entry.message for entry in session.thread().messages()] != before:
        return [f"8: the refused deny for {approval} stored a row"]
    if code is None and False not in answers(session, approval):
        return [f"8: the deny for {approval} is not stored"]
    return []


def check(case: Case) -> list[str]:
    """Run one case and return every invariant it breaks. The step is stored with its
    copied call, and judged as it is read, without it."""
    as_stored, case = case, as_read(case)
    expected = oracle(case)
    ran: list[tuple[str, str]] = []
    gated_tool = TokenTool(GATED, ran)
    ungated_tool = TokenTool(UNGATED, ran)
    tools = ToolRegistry().register(gated_tool).register(ungated_tool)
    requests: list[LlmRequest] = []
    runtime = AgentRuntime(
        client=a_model(case, requests), modes=SPENT if case.spent else MODES, tools=tools
    )
    with tempfile.TemporaryDirectory(
        prefix="prism-harness-pairing-", ignore_cleanup_errors=True
    ) as directory:
        session = a_session(directory)
        fired: list[str] = []

        def during(name: str, token: str) -> None:
            # Once, while the first approved (or, ``during_on`` ungated, the
            # first ungated) call runs. The host writes
            # it (no run id); a tool-call step could equally be another run's.
            wanted = GATED if case.during_on == "gated" or not during_ungated(case) else UNGATED
            if case.during is not None and not fired and name == wanted:
                fired.append(token)
                session.thread().record([during_row(case, token)])

        gated_tool.during = during
        ungated_tool.during = during
        broken = (
            _check(case, as_stored, session, runtime, ran, expected, requests)
            + later_call_read(case, session, runtime, ran, requests, expected)
            + replayed_twice(requests)
            + answered_right_after(requests)
            + texts_in_place(
                case,
                held_steps(session),
                outcomes_by_token(session),
                what_was_refused(session),
                requests,
            )
            + changed_texts(case, held_steps(session), outcomes_by_token(session), requests)
        )
        # The step budget holds across every send of the case, empty resumes
        # included: within one turn (since its user row) the model is never
        # asked more often than max_steps.
        limit = 1 if case.spent else 8
        for number, request in enumerate(requests):
            taken = 0
            for message in reversed(request.messages):
                if message.get("type") == "user":
                    break
                taken += message.get("type") == "assistant"
            if taken >= limit:
                broken.append(
                    f"budget: request {number} is step {taken + 1} of a turn, max_steps is {limit}"
                )
        return broken


#: The tokens of ungated calls only a host's own step holds, which nobody runs
#: and so nobody answers: a host step's malformed history is its own.
HOST_ONLY = ("later", "inserted", "during")


def answered_right_after(requests: list[LlmRequest]) -> list[str]:
    """Replay invariant: every request answers each step's tool calls
    in the turn right after the step, as providers require."""
    broken: list[str] = []
    for number, request in enumerate(requests):
        messages = request.messages
        for index, message in enumerate(messages):
            if message.get("type") != "assistant" or not message.get("tool_calls"):
                continue
            after = messages[index + 1] if index + 1 < len(messages) else {}
            answered = (
                {str(e.get("tool_call_id")) for e in after.get("tool_results", [])}
                if after.get("type") == "tool_result"
                else set()
            )
            missing = [
                str(call.get("id"))
                for call in message["tool_calls"]
                if str(call.get("id")) not in answered
                and not (
                    call.get("name") == UNGATED
                    and str((call.get("arguments") or {}).get("token", "")) in HOST_ONLY
                )
            ]
            if missing:
                broken.append(
                    f"replay: request {number} leaves {missing} unanswered right after their step"
                )
    return broken


def later_call_read(
    case: Case,
    session: Session,
    runtime: AgentRuntime,
    ran: list[tuple[str, str]],
    requests: list[LlmRequest],
    expected: Expected,
) -> list[str]:
    """What the model reads of the later step's call once the user writes again.

    Nobody was asked about it, so it says that the call may have run, or shows
    the stray result where a case holds one. The call never runs.
    """
    recorded = any(token == "later" for step in held_steps(session) for _, _, token in step)
    if case.later is None or not case.later.gated or expected.later_credited or not recorded:
        return []
    before = len(ran)
    a_send(runtime, session, "text", "next")
    messages = requests[-1].messages
    texts = [
        [
            str(entry["result"])
            for entry in after.get("tool_results") or []
            if entry["tool_call_id"] == call["id"]
        ]
        for message, after in zip(messages, [*messages[1:], {}], strict=True)
        for call in message.get("tool_calls") or []
        if call["arguments"] == {"token": "later"}
    ]
    right = [[[MAY_HAVE_RUN]], *([[["stray"]]] if case.stray is not None else [])]
    broken = [] if texts in right else [f"text: the later step's call reads {texts}"]
    if any(token == "later" for _, token in ran):
        broken.append("1: the later step's call ran, and nobody was asked about it")
    if ran[before:]:
        broken.append(f"3: a later resume or a later decision ran {ran[before:]}")
    return broken


#: One call as (id, tool, token).
Held = tuple[str, str, str]


def held_steps(session: Session) -> list[list[Held]]:
    """The calls of each stored step, in order, without the copied ones: a call of a row
    the application stored that an earlier step holds, unless it has no id."""
    steps: list[list[Held]] = []
    seen: set[Held] = set()
    for entry in session.thread().messages():
        if entry.message.get("type") != "assistant":
            continue
        calls: list[Held] = []
        for call in entry.message.get("tool_calls") or []:
            if isinstance(call, dict):
                arguments = call.get("arguments")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                token = str((arguments or {}).get("token", ""))
                held = (str(call.get("id")), str(call.get("name")), token)
                if entry.harness or held[0] == "" or held not in seen:
                    calls.append(held)
        seen.update(calls)
        if calls:
            steps.append(calls)
    return steps


def refusals(case: Case) -> dict[str, set[str]]:
    """What a person's no may say of each call, by its token."""
    second = second_decided(case)
    said: dict[str, set[str]] = {}
    for call in (*case.calls, *case.earlier):
        if call.decision == "deny":
            said.setdefault(call.token, set()).add(call.reason or DEFAULT_DENIAL)
        if case.path == "live" and call.token == second and call.decision == "approve":
            said.setdefault(call.token, set()).add("second")
    for request in case.requests:
        for call in case.calls:
            if call.id != request.tool_call_id:
                continue
            if request.decision == "deny":
                said.setdefault(call.token, set()).add(request.reason or DEFAULT_DENIAL)
            if request.approval_id == second:
                said.setdefault(call.token, set()).add("second")
    return said


def what_was_refused(session: Session) -> tuple[set[str], set[str]]:
    """The calls a person refused that the harness never recorded as started, by token,
    and those of them whose own result was recorded after that no. Read from the
    stored rows alone: the questions, the answers, the start entries, and their
    order. Without the calls that share an id or a question within their step."""
    token_of: dict[str, str] = {}
    refused: set[str] = set()
    started: set[str] = set()
    late: set[str] = set()
    for entry in session.thread().messages():
        row = entry.message
        requests = row.get("tool_approval_requests") or []
        asked = [request["tool_call_id"] for request in requests]
        for request in requests:
            call_id = request["tool_call_id"]
            own = [
                call["arguments"]
                for call in row["tool_calls"]
                if isinstance(call, dict) and call["id"] == call_id
            ]
            if len(own) == 1 and asked.count(call_id) == 1:
                given = json.loads(own[0]) if isinstance(own[0], str) else own[0]
                token_of.setdefault(request["approval_id"], given["token"])
            token_of.setdefault(request["approval_id"], "")
        if mark := row.get("harness_started"):
            started.add(token_of.get(mark["approval_id"], ""))
        for answer in row.get("tool_approval_responses") or []:
            if answer["approved"] is not True:
                refused.add(token_of.get(answer["approval_id"], ""))
        for result in row.get("tool_results") or []:
            kind, _, token = str(result["result"]).partition(":")
            if kind == "forged" and not entry.harness and token in refused - started:
                late.add(token)
    return refused - started - {""}, late


#: The text of a result: how it came about, and the token of its call.
A_RESULT = re.compile(rf"(?:{GATED}|{UNGATED}|prior|forged):(\S+)")

#: What the checks let through for a case with a stray result, and how often.
EARLIER_NO = "a call behind an earlier no reads the stray result"
TWO_QUESTIONS = "a call with two questions reads the stray result in the place of the no"
TOGETHER = "the calls under one id judged together"
LATER_CALL = "the later step's call behind refused calls reads the stray result"
REFUSED_TWIN = "a call whose earlier twin a person refused"
UNEXPLAINED = "a call with two questions reads a no that gives no reason"
#: Told by the inputs of the case, not by the text: ``reads_a_no`` and ``why_it_changes``.
SAME_QUESTION = "a no under an approval id used twice in the place of the application's result"
NO_ID = "a call without an id and with two questions reads the stray result"
SHARED_LOST = "a no under a shared id in the place of the application's result"
TWO_LOST = "the no to one of two questions in the place of the application's result"
LATER_SAME_ID = "a no in the place of a result stored behind a later call with its id"
GIVES_WAY = "the application's result gives way to a no under a shared id"
MOVES = "a text under an id that does not say whose no it is changes"
#: Ordinary behaviour, no fault: a result is read from the request after it was stored.
NEW_RESULT = "a call that did not run reads the stray result once it is stored"
#: Ordinary behaviour too: before the next step the application's result takes the place.
RAN_FIRST = "a call that ran reads the stray result, and no later step stands behind it"
IN_DOUBT = "a call may have run once the stray result could be its own"
TWO_RESULTS = "a call with two results under other arguments may have run"
LET_THROUGH = (
    "an id of its own, reads the stray result",
    "a shared id, reads the stray result",
    "a shared id, may have run",
    "no id, reads the stray result",
    "no id, may have run",
    TOGETHER,
    TWO_QUESTIONS,
    EARLIER_NO,
    LATER_CALL,
    REFUSED_TWIN,
    UNEXPLAINED,
    SAME_QUESTION,
    NO_ID,
    SHARED_LOST,
    TWO_LOST,
    LATER_SAME_ID,
    GIVES_WAY,
    MOVES,
    NEW_RESULT,
    RAN_FIRST,
    IN_DOUBT,
    TWO_RESULTS,
)
ALLOWED: Counter[str] = Counter()

#: Gated calls of the cases' own steps (``calls``), those whose ids do not say without doubt
#: what is theirs (``unclear``), and how often the exact rule gave way to ``may_read`` (``used``).
LOOSE: Counter[str] = Counter()

#: In how many of 1000 generated cases the exact rule gives way to ``may_read``: about 23 of
#: 65500, estimated from the 22 of 262 rounds of 250 cases in which it did. A higher rate means
#: that the exact rule holds for less than it did: find out why before this number changes.
GAVE_WAY_PER_1000 = 0.35


def unclear_ids(case: Case, where: str) -> set[str]:
    """The call ids that do not say without doubt which answer or result belongs to a call,
    told from the case alone. ``where``: ``earlier``, ``step`` for the case's own step, or
    ``behind`` for a step the application stored after it.

    An id is one of them when it is empty, when calls of the step share it, when the step
    asks twice about it, or when a question about it has the approval id of another one."""
    earlier = [c.id for c in case.earlier]
    found = {one for one in earlier if one == "" or earlier.count(one) > 1}
    if where == "earlier":
        return found
    ids = [c.id for c in case.calls]
    asked = [r.tool_call_id for r in case.requests]
    approvals = [r.approval_id for r in case.requests]
    here = {one for one in ids if one == "" or ids.count(one) > 1 or asked.count(one) > 1}
    here |= {r.tool_call_id for r in case.requests if approvals.count(r.approval_id) > 1}
    return here if where == "step" else here | found


def may_read(case: Case, own: str, where: str, text: str) -> bool:
    """Whether a call with an unclear id that did not run may read this text: that it may have
    run, that nobody answered, a no given in its step under its id or its question, or a
    result the application stored under its id. Never what a tool gave, never the no of
    another step, and never a text about another id."""
    if own not in unclear_ids(case, where):
        return False
    noes: set[str] = set()
    calls: tuple[Call, ...] = ()
    if where == "earlier":
        calls = case.earlier
    elif where == "step":
        calls = case.calls
        for approval in {r.approval_id for r in case.requests if r.tool_call_id == own}:
            noes |= noes_under(case, approval)
        if case.path == "live" and any(
            c.id == own and c.token == second_decided(case) and c.decision == "approve"
            for c in calls
        ):
            noes.add("second")
    noes |= {c.reason or DEFAULT_DENIAL for c in calls if c.id == own and c.decision == "deny"}
    if set(text.split("; ")) <= noes:
        return True
    texts = {MAY_HAVE_RUN}
    if where == "step":
        texts.add(NO_DECISION)
        if case.path == "live":
            texts.add(REPLACED_BY_LATER_STEP)
    texts |= {f"prior:{c.token}" for c in calls if c.prior and c.gated and c.id == own}
    if case.insert is not None and case.insert.kind == "tool_result" and where != "earlier":
        forged = case.calls[case.insert.call]
        if forged.gated and forged.id == own:
            texts.add(f"forged:{forged.token}")
    # Which call the stray result means is open only where a person refused one with its id:
    # else a call that could be meant beside another one never reads it. The harness then
    # takes it for a call without an id too.
    if case.stray is not None and own in (stray_id := case.calls[case.stray].id, ""):
        refused = any(c.id == stray_id and c.decision == "deny" for c in case.calls + case.earlier)
        if refused or any(
            r.tool_call_id == stray_id and noes_under(case, r.approval_id) for r in case.requests
        ):
            texts.add("stray")
    return text in texts


def step_of(case: Case, number: int) -> str:
    """Which step of the case the stored step with this number is."""
    first = 1 if case.earlier else 0
    return "earlier" if number < first else "step" if number == first else "behind"


def every_call_refused(case: Case, own: str) -> bool:
    """Whether a person said no to as many questions under this id as the case's step has
    calls of the tool with it."""
    second = second_decided(case)
    noes = {
        r.approval_id
        for r in case.requests
        if r.tool_call_id == own and (r.decision == "deny" or r.approval_id == second)
    }
    return len(noes) >= sum(c.gated and c.id == own for c in case.calls)


def ran_here(outcomes: set[str]) -> bool:
    """Whether the harness ran the call: what the tool gave is stored for it."""
    return any(text.startswith((f"{GATED}:", f"{UNGATED}:")) for text in outcomes)


def noes_under(case: Case, approval: str) -> set[str]:
    """What the noes given under this approval id say, whichever question they were for."""
    said = {
        request.reason or DEFAULT_DENIAL
        for request in case.requests
        if request.approval_id == approval and request.decision == "deny"
    }
    return said | ({"second"} if second_decided(case) == approval else set())


def reads_a_no(case: Case, at: int, text: str, outcomes: set[str]) -> str | None:
    """The kind of case in which a call of the case's step can read this text, a no, in the
    place of a result the application stored for it, or None. Not asked about a call the
    harness ran.

    - Its approval id is used for two questions and got a no, and the result came after the
      no, or holds the arguments of another call, or is the stray one under its id.
    - The result came after the no, and the call shares its id, or has two questions and the
      first one got a no.
    - The result stands behind a later call with the same id and tool.
    """
    call, insert, later = case.calls[at], case.insert, case.later
    forged = insert is not None and insert.kind == "tool_result" and insert.call == at
    after = forged and insert is not None and insert.when == "after_decision"
    approvals = [r.approval_id for r in case.requests]
    asked = [r.approval_id for r in case.requests if r.tool_call_id == call.id]
    strayed = case.stray is not None and case.calls[case.stray].id == call.id
    if (call.lossy or after or strayed) and any(
        approvals.count(each) > 1 and text in noes_under(case, each) for each in asked
    ):
        return SAME_QUESTION
    said = refusals(case).get(call.token, set())
    if not forged or not said:
        return None
    # Behind another step the result does not keep a text from being stored for the call.
    apart = (later is not None and later.order == "before_insert") or (
        during_ungated(case) and case.during == "tool_step"
    )
    kept = {one for one in outcomes if apart and A_RESULT.fullmatch(one) is None}
    if text not in said | kept:
        return None
    if (
        later is not None
        and later.gated
        and later.order == "before_insert"
        and later.reuses is not None
        and case.calls[later.reuses].id == call.id
    ):
        return LATER_SAME_ID
    if after and sum(one.id == call.id for one in case.calls) > 1:
        return SHARED_LOST
    if after and len(asked) > 1 and (apart or noes_under(case, asked[0])):
        return TWO_LOST
    return None


def why_it_moves(
    case: Case, at: int, was: Sequence[str] | None, then: Sequence[str] | None
) -> str | None:
    """The kind of case in which the text under a call of the case's step changes between
    two requests, or None. The application stored the step and the stray result, nothing went
    on behind the step, and a no was given under an id that does not say whose it is: calls
    share it, or the call has two questions. Not asked about a call the harness ran.

    - A result of its own, stored after the no or with the step, gives way to the no.
    - Without one: from "may have run" to the no, and from the no or the stray result to "may
      have run" where the first send stored the outcome of another call. There also from the
      stray result to the no, where calls share the id and one approval id asks twice about it.
    """
    call, insert = case.calls[at], case.insert
    approvals = [r.approval_id for r in case.requests]
    asked = [r.approval_id for r in case.requests if r.tool_call_id == call.id]
    said = (
        refusals(case)
        .get(call.token, set())
        .union(*(noes_under(case, each) for each in asked if approvals.count(each) > 1))
    )
    shared = sum(one.id == call.id for one in case.calls) > 1
    if (
        case.stray is None
        or case.path != "stored"
        or case.later is not None
        or copied(case)
        or (insert is not None and insert.kind in SUPERSEDES)
        or not said
        or not (shared or sum(r.tool_call_id == call.id for r in case.requests) > 1)
        or call.id not in (case.calls[case.stray].id, "")
        or was is None
        or then is None
        or len(was) != 1
        or len(then) != 1
    ):
        return None
    if call.prior:
        gives_way = shared and was[0] == f"prior:{call.token}" and then[0] in said
        return GIVES_WAY if gives_way else None
    if insert is not None and insert.kind == "tool_result" and insert.call == at:
        gives_way = (
            insert.when == "after_decision"
            and shared
            and call.id == case.calls[case.stray].id
            and was[0] == f"forged:{call.token}"
            and then[0] in said
        )
        return GIVES_WAY if gives_way else None
    if was[0] == MAY_HAVE_RUN and then[0] in said:
        return MOVES
    rule = oracle(case).outcomes
    settled = any(
        one.gated and not rule[one.token].startswith((MAY_HAVE_RUN, "prior:", "forged:"))
        for one in case.calls
    )
    if settled and then[0] == MAY_HAVE_RUN and was[0] in said | {"stray"}:
        return MOVES
    asked_twice = shared and len(set(asked)) < len(asked)
    if settled and asked_twice and was[0] == "stray" and then[0] in said:
        return MOVES
    return None


def why_it_changes(
    case: Case,
    call: Held,
    at: int | None,
    was: str,
    then: str,
    *,
    ran: bool,
    shown: bool,
    last: bool,
) -> str | None:
    """The kind of case in which the text under a call changes from one request to the next,
    or None. ``at``: its place in the case's step. ``ran``: the harness ran it. ``shown``: an
    earlier request holds the stray result already. ``last``: no step stands behind its own."""
    if case.stray is None or call[1] != GATED:
        return None
    stray_id = case.calls[case.stray].id
    if then == "stray" and not shown:
        # Which call may read it is for ``texts_in_place`` to say.
        if ran:
            return RAN_FIRST if last and call[0] == stray_id else None
        return NEW_RESULT if call[0] == stray_id or "" in (stray_id, call[0]) else None
    if ran:
        return None
    if then == MAY_HAVE_RUN and call[0] == stray_id:
        if was in (REPLACED_BY_LATER_STEP, NO_DECISION):
            return IN_DOUBT
        if at is not None and case.calls[at].lossy and was == f"prior:{call[2]}":
            return TWO_RESULTS
        # The later step's call had the result stored behind it, with another call's arguments.
        insert, later = case.insert, case.later
        if (
            call[2] == "later"
            and later is not None
            and later.order == "before_insert"
            and insert is not None
            and insert.kind == "tool_result"
            and was == f"forged:{case.calls[insert.call].token}"
        ):
            return TWO_RESULTS
    return why_it_moves(case, at, [was], [then]) if at is not None else None


def changed_texts(
    case: Case, held: list[list[Held]], stored: dict[str, list[str]], requests: list[LlmRequest]
) -> list[str]:
    """Every text under a call that is another one than in the request before, unless
    ``why_it_changes`` names the kind. Also where no call is left without an outcome."""
    broken: list[str] = []
    named: set[str] = set()
    before: dict[Place, list[str]] = {}
    shown = False
    for number, request in enumerate(requests):
        now = read_by_place(request, held)
        for (step, at), then in now.items():
            was = before.get((step, at), then)
            if was == then:
                continue
            call = held[step][at]
            kind: str | None = None
            if len(was) == 1 and len(then) == 1:
                kind = why_it_changes(
                    case,
                    call,
                    at if step == (1 if case.earlier else 0) else None,
                    was[0],
                    then[0],
                    ran=ran_here(set(stored.get(call[2], []))),
                    shown=shown,
                    last=step == len(held) - 1,
                )
            if kind is not None:
                named.add(kind)
            elif (
                call[1] == GATED
                and len(then) == 1
                and not ran_here(set(stored.get(call[2], [])))
                and may_read(case, call[0], step_of(case, step), then[0])
            ):
                LOOSE["used"] += 1
            else:
                broken.append(f"change: {call} reads {was}, then {then} in request {number}")
        before.update(now)
        shown = shown or ["stray"] in now.values()
    ALLOWED.update(named)
    return broken


def texts_in_place(
    case: Case,
    held: list[list[Held]],
    stored: dict[str, list[str]],
    refused: tuple[set[str], set[str]],
    requests: list[LlmRequest],
) -> list[str]:
    """Output only: which text stands under each call of each request.

    - Every call has one text.
    - A result that names a call stands under that call. Two exceptions: one
      stored with exactly the arguments of an earlier call with the same id
      stands under that one (``lossy``), unless a person refused it; and one that
      names a call a person refused, recorded after a later call with its id, may
      stand under that later call (``forged``).
    - The stray result names no call. It stands under the only call with its id,
      or else under a call with its id (or one without an id), once, and only
      where no other call it could mean reads that it may have run.
      A call with an id of its own and two questions can read it in the place of a no.
      So can a call of the case's step, or the later step's, where the other calls it
      could mean share an id in their step and a person refused them. ``ALLOWED``
      counts each, and a call whose earlier twin a person refused.
    - Any other text is one stored for the call, or what a person's no says of
      it, or that it may have run.
    - A call whose stored outcome is a person's no reads that no.
    - A call a person refused that never started (``never``) reads neither the stray
      result nor that a later step replaced it. One whose own result was recorded
      after the no (``late``) reads what the harness stored for it, or the no.
    - The last request does not lose the result of a call, except to the stray result where
      no later step stands behind the call, and to a no where ``reads_a_no`` names the kind.
    """
    broken: list[str] = []
    said_no = refusals(case)
    never, late = refused
    decoys = {f"{c.token}-lossy": c.token for c in case.calls if c.lossy}
    tokens = [token for step in held for _, _, token in step]
    refused_id = {t: call_id for step in held for call_id, _, t in step if t in said_no}
    stray_id = case.calls[case.stray].id if case.stray is not None else None
    ids = [call_id for step in held for call_id, _, _ in step]
    only = bool(stray_id) and ids.count(str(stray_id)) == 1
    # The calls of an earlier step that share an id and that a person refused.
    passed = [
        held[0][at]
        for at, old in enumerate(case.earlier)
        if stray_id
        and old.gated
        and old.decision == "deny"
        and not old.prior
        and old.id in (stray_id, "")
        and sum(other.id == old.id for other in case.earlier) > 1
    ]
    # The same for the case's own step, where the call of a later one, or of a copy, is the
    # reader. A call with an id of its own is among them when two questions name it.
    passed_here = [
        held[1 if case.earlier else 0][at]
        for at, c in enumerate(case.calls)
        if stray_id
        and c.gated
        and not c.prior
        and c.id in (stray_id, "")
        and (
            sum(other.id == c.id for other in case.calls) > 1
            or sum(r.tool_call_id == c.id for r in case.requests) > 1
        )
        and every_call_refused(case, c.id)
    ]
    first = 1 if case.earlier else 0
    the_step = held[first] if len(held) > first else []
    only_tool_call = sum(tool == GATED for step in held for _, tool, _ in step) == 1
    rule = oracle(case).outcomes
    let_through: set[str] = set()
    for number, request in enumerate(requests):
        read: list[tuple[Held, str]] = []
        messages = request.messages
        at = [i for i, m in enumerate(messages) if m.get("tool_calls")]
        for index, step in zip(at, held, strict=False):
            after = messages[index + 1] if index + 1 < len(messages) else {}
            for sent, call in zip(messages[index]["tool_calls"], step, strict=True):
                texts = [
                    str(entry["result"])
                    for entry in after.get("tool_results") or []
                    if entry["tool_call_id"] == sent["id"]
                ]
                if len(texts) != 1:
                    broken.append(f"text: request {number} says {texts} of {call}")
                    continue
                read.append((call, texts[0]))
        for call, text in read:
            _, _, token = call
            named = A_RESULT.fullmatch(text)
            no = said_no.get(token, set())
            outcomes = set(stored.get(token, []))
            # Its place in the case's step, where an earlier step stands before that.
            own_step = held[1] if case.earlier else []
            place = next((at for at, one in enumerate(own_step) if one is call), None)
            if named is not None:
                right = named[1] in (token, decoys.get(token))
                if token == "later" and text.startswith("forged:"):
                    # Never in the place of what the tool gave for the later call.
                    right = refused_id.get(named[1]) == call[0] and not any(
                        A_RESULT.fullmatch(outcome) for outcome in outcomes
                    )
            elif text == "stray":
                others = [
                    other
                    for other in read
                    if other[0] is not call
                    and other[0][1] == GATED
                    and (stray_id == "" or other[0][0] in (stray_id, ""))
                ]
                if only:
                    right = call[0] == stray_id
                else:
                    right = call[0] in (stray_id, "") or stray_id == ""
                    doubt = [(o, t) for o, t in others if t in ("stray", MAY_HAVE_RUN)]
                    behind_it = token == "later" or (copied(case) and token.startswith("copy"))
                    later = behind_it and call[1] == GATED
                    behind = passed + passed_here if later else passed
                    over = [o for o, t in doubt if t != "stray" and any(o is p for p in behind)]
                    if over and len(over) == len(doubt) and call[0] == stray_id:
                        # Never in the place of a no, or of what a tool gave.
                        right = not any(A_RESULT.fullmatch(o) for o in outcomes)
                        if later:
                            right = right and not any(t.startswith(f"{GATED}:") for _, t in others)
                        else:
                            right = right and place is not None
                            right = right and not every_call_refused(case, call[0])
                        if right:
                            let_through.add(LATER_CALL if later else EARLIER_NO)
                    else:
                        right = right and not doubt
            else:
                right = text in outcomes | no | {MAY_HAVE_RUN}
            alone = tokens.count(token) == 1
            if token in late and alone:
                # A person refused it: nothing else says why it did not run.
                right = text in no | {o for o in outcomes if o.startswith("prior:")}
            if token in never and alone and text in ("stray", REPLACED_BY_LATER_STEP):
                right = False
            own_place = next((at for at, one in enumerate(the_step) if one is call), None)
            known: str | None = None
            if own_place is not None and not ran_here(outcomes):
                known = reads_a_no(case, own_place, text, outcomes)
            if known == SAME_QUESTION and not right:
                right = True
                let_through.add(SAME_QUESTION)
            two_questions = (
                text == "stray"
                and only
                and len({r.approval_id for r in case.requests if r.tool_call_id == call[0]}) > 1
                and bool(no and outcomes)
                and not any(o == MAY_HAVE_RUN or A_RESULT.fullmatch(o) for o in outcomes)
            )
            without_id = (
                text == "stray"
                and stray_id == call[0] == ""
                and only_tool_call
                and own_place is not None
                and len({r.approval_id for r in case.requests if r.tool_call_id == ""}) > 1
                and bool(no and outcomes)
                and not any(o == MAY_HAVE_RUN or A_RESULT.fullmatch(o) for o in outcomes)
            )
            # The no of an earlier call with its id and arguments is not this one's.
            refused_twin = (
                text in ("stray", MAY_HAVE_RUN)
                and call[0] == stray_id
                and place is not None
                and rule.get(token) == MAY_HAVE_RUN
                and bool(outcomes)
                and outcomes <= no
                and any(o.token == token and o.decision == "deny" for o in case.earlier)
                and (text != "stray" or not every_call_refused(case, call[0]))
            )
            if right and two_questions:
                let_through.add(TWO_QUESTIONS)
            elif right and without_id:
                let_through.add(NO_ID)
            elif right and refused_twin:
                let_through.add(REFUSED_TWIN)
            elif outcomes and outcomes <= no and text not in no:
                right = False
            if (
                number == len(requests) - 1
                and tokens.count(token) == 1
                and token not in {*decoys, *decoys.values()}
                and any(A_RESULT.fullmatch(outcome) for outcome in outcomes)
                and named is None
                # Without a later step the application's result is read in its place.
                and not (text == "stray" and call in held[-1])
                # Recorded after a no that is about this call alone: the call keeps the no.
                and not (token in said_no and token in late)
            ):
                if known is None:
                    right = False
                else:
                    let_through.add(known)
            if not right and call[1] == GATED and not ran_here(outcomes):
                step_number = next(
                    n for n, step in enumerate(held) if any(one is call for one in step)
                )
                if may_read(case, call[0], step_of(case, step_number), text):
                    LOOSE["used"] += 1
                    right = True
            if not right:
                broken.append(f"text: request {number} says {text!r} of {call}")
        strays = sum(text == "stray" for _, text in read)
        if strays > 1:
            broken.append(f"text: request {number} shows the one stray result {strays} times")
    ALLOWED.update(let_through)
    return broken


def replayed_twice(requests: list[LlmRequest]) -> list[str]:
    """Replay invariant: no result occurrence (call id, tool, arguments and
    text) is sent to the model more often, within a step's segment, than the
    step has calls with that id, tool and arguments, in any request. The text
    is part of the key because the view reads arguments stored as a JSON string
    as none, so two calls' results can share the rest."""
    broken: list[str] = []
    for number, request in enumerate(requests):
        seen: dict[tuple[int, str, str, str, str], int] = {}
        calls: dict[tuple[int, str, str, str], int] = {}
        segment = 0
        for message in request.messages:
            if message.get("type") == "assistant" and message.get("tool_calls"):
                segment += 1
                for call in message["tool_calls"]:
                    same = (
                        segment,
                        str(call.get("id")),
                        str(call.get("name")),
                        json.dumps(call.get("arguments"), sort_keys=True),
                    )
                    calls[same] = calls.get(same, 0) + 1
            if message.get("type") != "tool_result":
                continue
            for entry in message.get("tool_results", []):
                key = (
                    segment,
                    str(entry.get("tool_call_id")),
                    str(entry.get("tool_name")),
                    json.dumps(entry.get("args"), sort_keys=True),
                    str(entry.get("result")),
                )
                seen[key] = seen.get(key, 0) + 1
        twice = sorted(key for key, n in seen.items() if n > max(1, calls.get(key[:4], 0)))
        if twice:
            broken.append(f"replay: request {number} sends {twice} more than once")
    return broken


def _refused_whole(
    case: Case,
    session: Session,
    runtime: AgentRuntime,
    ran: list[tuple[str, str]],
    requests: list[LlmRequest],
) -> list[str]:
    """What a reply that gives two calls one id leaves: the turn ends with that error,
    nothing of the reply runs, asks or is stored, and the next messages are answered."""
    broken: list[str] = []
    code = None
    try:
        a_send(runtime, session, case.first, "go")
    except HarnessError as error:
        code = error.code
    if code != DUPLICATE_ID:
        return [f"9: a reply with two calls under one id gave {code}"]
    rows = [
        (entry.message["type"], entry.message.get("content"))
        for entry in session.thread().messages()
    ]
    if rows != [("user", "go")]:
        broken.append(f"9: a refused reply left {rows}")
    for shape in case.resumes:
        pending = a_send(runtime, session, shape, "next").pending_approvals
        if pending:
            broken.append(f"9: after a refused reply somebody was asked {pending}")
    if len(requests) != 1 + len(case.resumes):
        broken.append(f"9: the model was asked {len(requests)} times")
    kinds = [entry.message["type"] for entry in session.thread().messages()]
    if kinds != ["user", *["user", "assistant"] * len(case.resumes)] or any(
        entry.message.get("tool_calls") for entry in session.thread().messages()
    ):
        broken.append(f"9: the messages after a refused reply left {kinds}")
    if ran:
        broken.append(f"9: a refused reply ran {ran}")
    return broken


def _settled_unasked(
    session: Session,
    ran: list[tuple[str, str]],
    gated: list[Call],
    ungated: int,
    pending: Sequence[PendingApproval],
) -> list[str]:
    """What a step that asks nobody leaves: each gated call has its one
    outcome, stored once, no approval request is stored, and nothing of it
    runs."""
    broken: list[str] = []
    stored = outcomes_by_token(session)
    asked = [
        request
        for entry in session.thread().messages()
        for request in entry.message.get("tool_approval_requests") or []
    ]
    if pending or asked:
        broken.append(f"7: a step with several calls without an id asked {pending} {asked}")
    for token in {c.token for c in gated}:
        wanted = [AGAIN] * sum(c.token == token for c in gated)
        if stored.get(token) != wanted:
            broken.append(f"7: {token} is recorded as {stored.get(token)}, not {wanted}")
    if len(ran) != ungated:
        broken.append(f"7: the step ran {ran}, not its {ungated} ungated calls")
    return broken


def noes_in(session: Session) -> list[tuple[str, str]]:
    """Every no in the thread, in stored order: the approval it names, and what it says."""
    return [
        (answer["approval_id"], answer.get("reason") or DEFAULT_DENIAL)
        for entry in session.thread().messages()
        for answer in entry.message.get("tool_approval_responses") or []
        if answer["approved"] is not True
    ]


#: The number of a step and the place of a call in it.
Place = tuple[int, int]


def read_by_place(request: LlmRequest, held: list[list[Held]]) -> dict[Place, list[str]]:
    """The texts under each call of a request."""
    messages = request.messages
    at = [i for i, m in enumerate(messages) if m.get("tool_calls")]
    read: dict[Place, list[str]] = {}
    for number, (index, step) in enumerate(zip(at, held, strict=False)):
        after = messages[index + 1] if index + 1 < len(messages) else {}
        for place, (sent, _) in enumerate(zip(messages[index]["tool_calls"], step, strict=True)):
            read[number, place] = [
                str(entry["result"])
                for entry in after.get("tool_results") or []
                if entry["tool_call_id"] == sent["id"]
            ]
    return read


def without_an_outcome(case: Case, session: Session, expected: Expected, own: str) -> str | None:
    """The token of the one call under this id that has no stored outcome, or None. An
    earlier call with the same token has an outcome of its own."""
    per_row = most_per_row(session)
    found: list[str] = []
    for token in {c.token for c in case.calls if c.gated and c.id == own}:
        stored = {text: n for (t, text), n in per_row.items() if t == token}
        earlier = expected.outcomes.get(f"{token}#earlier")
        if earlier is None:
            calls_with = sum(c.token == token for c in case.calls)
            lacks = set(stored) <= {MAY_HAVE_RUN} and sum(stored.values()) == calls_with - 1
        else:
            lacks = set(stored) == {earlier} and earlier not in (
                MAY_HAVE_RUN,
                expected.outcomes[token],
            )
        if lacks:
            found.append(token)
    return found[0] if len(found) == 1 else None


def _left_open_at(
    case: Case,
    session: Session,
    ran: list[tuple[str, str]],
    requests: list[LlmRequest],
    expected: Expected,
    before: int,
    noes: list[tuple[str, str]],
    at: int,
) -> tuple[str, str] | None:
    """The token of the one call that needs no stored outcome and the kind it is let
    through as, judged by the request ``at`` after the stray result, or None.

    ``MAY_HAVE_RUN`` is stored for a call of a step the application recorded only
    once the step is over. The stray result is taken for the call's own by then, so
    nothing is stored beside it. ``before`` and ``noes`` are the number of requests and
    the noes there were when that result was recorded. Only when all of this holds:

    - the harness recorded no step with calls, the call did not run, and the rule says
      ``MAY_HAVE_RUN``;
    - each request before the stray result reads exactly that under the call, once;
    - each request after it reads the same as the others after it, under every call, except
      where ``why_it_moves`` names the change, and the stray result at most once;
    - every no is still stored;
    - the text after it is the right one, and no other call reads another text than
      before.

    The right one is the stray result when the call is the only one it can mean, else
    ``MAY_HAVE_RUN``. It can mean the only call with its id; or each call of the tool with
    its id or without one, except those that read a person's no; and without an id each
    call of the tool.

    Where a person said no to a question under an id that does not tell which call it is
    about, the calls under that id are judged together: one at most reads such a no, or as
    many as one approval id has questions about them, one at most reads the stray result,
    and only when every other call it can mean was refused; all others read
    ``MAY_HAVE_RUN``. A call with an id of its own and two
    questions can read a no that gives no reason instead of the stray result.
    """
    entries = session.thread().messages()
    if (
        case.stray is None
        or not 0 < before < len(requests)
        or any(entry.harness and entry.message.get("tool_calls") for entry in entries)
        or noes_in(session)[: len(noes)] != noes
    ):
        return None
    own = case.calls[case.stray].id
    token = without_an_outcome(case, session, expected, own)
    if token is None or expected.outcomes[token] != MAY_HAVE_RUN:
        return None
    held = held_steps(session)
    read = [read_by_place(request, held) for request in requests]
    last, now = read[before - 1], read[at]
    step = 1 if case.earlier else 0
    under_it = [(step, at) for at, c in enumerate(case.calls) if c.gated and c.id == own]
    mine = [place for place in under_it if case.calls[place[1]].token == token]
    strays = [
        sum(e["result"] == "stray" for m in request.messages for e in m.get("tool_results") or [])
        for request in requests
    ]

    def unnamed(was: dict[Place, list[str]], then: dict[Place, list[str]]) -> set[Place]:
        """The places with another text than before, where no kind names the change."""
        return {
            place
            for place in was.keys() | then.keys()
            if was.get(place) != then.get(place)
            and not (
                place[0] == step and why_it_moves(case, place[1], was.get(place), then.get(place))
            )
        }

    if (
        any(t == token for _, t in ran)
        or any(one.get(place) != [MAY_HAVE_RUN] for one in read[:before] for place in mine)
        or any(unnamed(*two) for two in zip(read[before:], read[before + 1 :], strict=False))
        or max(strays) > 1
    ):
        return None

    alone = own != "" and [call_id for calls in held for call_id, _, _ in calls].count(own) == 1
    could = [
        (number, at)
        for number, calls in enumerate(held)
        for at, (call_id, tool, _) in enumerate(calls)
        if not alone and tool == GATED and (own == "" or call_id in (own, ""))
    ]
    said_no = refusals(case)
    # Refused in an earlier step, where nobody can tell which call the no is about.
    passed = {
        (0, at)
        for at, old in enumerate(case.earlier)
        if own != ""
        and (0, at) in could
        and old.decision == "deny"
        and not old.prior
        and sum(other.id == old.id for other in case.earlier) > 1
        and now.get((0, at)) == [MAY_HAVE_RUN]
    }
    refused = passed | {
        (number, at)
        for number, at in could
        if own != "" and said_no.get(held[number][at][2], set()) & set(now.get((number, at), []))
    }
    # The first no under an approval id stands.
    standing = dict(reversed(noes))
    asked = [r.approval_id for r in case.requests if r.tool_call_id == own]
    own_noes = {standing[approval] for approval in asked if approval in standing}

    def can_mean_only(reader: Place) -> bool:
        return all(place == reader or place in refused for place in could)

    if (own_noes or passed) and not alone:
        kind = TOGETHER
        judged = [place for place in under_it if last.get(place) == [MAY_HAVE_RUN]]
        allowed = [[MAY_HAVE_RUN], ["stray"], *([no] for no in own_noes)]
        most = max([1, *Counter(asked).values()])
        right = (
            all(now.get(place) in allowed for place in judged)
            and sum(bool(own_noes & set(now.get(place, []))) for place in under_it) <= most
            and all(can_mean_only(place) for place in judged if now.get(place) == ["stray"])
        )
        # Once every call under the id reads a no, the stray result can mean a call without one.
        judged += [
            place
            for place in could
            if held[place[0]][place[1]][0] == ""
            and last.get(place) == [MAY_HAVE_RUN]
            and now.get(place) == ["stray"]
            and can_mean_only(place)
        ]
    elif (
        alone
        and len(asked) > 1
        and asked[0] in standing
        and not any(
            (e.message.get("harness_started") or {}).get("approval_id") in asked for e in entries
        )
        and own_noes == {DEFAULT_DENIAL}
        and now.get(mine[0]) == [DEFAULT_DENIAL]
    ):
        # The first of the two was refused, and nothing says why.
        kind, judged, right = UNEXPLAINED, mine, True
    else:
        judged = mine
        reads_it = can_mean_only(mine[0])
        whose = "no id" if own == "" else "an id of its own" if alone else "a shared id"
        kind = f"{whose}, {'reads the stray result' if reads_it else 'may have run'}"
        right = all(now.get(p) == ["stray" if reads_it else MAY_HAVE_RUN] for p in mine)
    if not right or unnamed(last, now) - set(judged):
        return None
    return token, kind


def left_open_by_the_stray(
    case: Case,
    session: Session,
    ran: list[tuple[str, str]],
    requests: list[LlmRequest],
    expected: Expected,
    before: int,
    noes: list[tuple[str, str]],
) -> str | None:
    """The token of the one call that needs no stored outcome, or None. Every request after
    the stray result has to allow it."""
    found: list[tuple[str, str]] = []
    for at in range(before, max(len(requests), before + 1)):
        one = _left_open_at(case, session, ran, requests, expected, before, noes, at)
        if one is None:
            return None
        found.append(one)
    ALLOWED.update({kind for _, kind in found})
    return found[0][0]


def _check(
    case: Case,
    as_stored: Case,
    session: Session,
    runtime: AgentRuntime,
    ran: list[tuple[str, str]],
    expected: Expected,
    requests: list[LlmRequest],
) -> list[str]:
    gated = [c for c in case.calls if c.gated]
    ungated = [c for c in case.calls if not c.gated]
    broken: list[str] = []

    if expected.refused:
        return _refused_whole(case, session, runtime, ran, requests)

    # Which approval belongs to which call, in this case's own terms.
    approval_of: dict[str, str | None] = {}
    decided: dict[str, tuple[str, str | None]] = {}

    if case.path == "live":
        first = a_send(runtime, session, case.first, "go")
        # A row stored while the first ungated call runs replaces the step: the
        # ungated calls behind it do not start, and the turn lists no question.
        instead = during_ungated(case)
        took = ungated[:1] if instead else ungated
        if ran != [(UNGATED, c.token) for c in took]:
            broken.append(f"6: the first step ran {ran}, not exactly the ungated calls")
        pending = first.pending_approvals
        if expected.unasked:
            return broken + _settled_unasked(session, ran, gated, len(took), pending)
        questions = [(p.id, p.tool_call_id) for p in pending]
        if instead and gated:
            if pending or first.finish_reason != "replaced":
                broken.append(f"6: a replaced step ended {first.finish_reason}, asking {pending}")
            questions = [
                (request["approval_id"], request["tool_call_id"])
                for entry in session.thread().messages()
                for request in entry.message.get("tool_approval_requests") or []
            ]
        elif [p.arguments.get("token") for p in pending] != [c.token for c in gated]:
            broken.append(f"6: pending approvals {pending} do not name the gated calls")
            return broken
        if [call_id for _, call_id in questions] != [c.id for c in gated]:
            broken.append(f"6: the questions {questions} do not name the gated calls")
            return broken
        if len(dict(questions)) != len(questions):
            broken.append("2: two pending approvals share an approval id")
        if first.tool_calls != [UNGATED] * len(took):
            broken.append(f"6: the first step reported tool_calls {first.tool_calls}")
        for call, (own_id, _) in zip(gated, questions, strict=True):
            approval_of[call.token] = own_id
        insert_between(session, case, "before_decision")
        for index in case.decision_order:
            call = gated[index]
            if call.decision == "none":
                continue
            # Equal calls share a token, but each has an approval id of its own.
            approval: str | None = questions[index][0]
            assert approval is not None
            if call.decision == "approve":
                broken += first_approve(session, approval, call.reason)
            else:
                broken += deny(session, case, approval, call.reason)
            decided.setdefault(approval, (call.decision, call.reason))
    else:
        store_step(session, as_stored)
        for old in case.earlier:
            if old.gated and old.decision != "none":
                if old.decision == "approve":
                    broken += first_approve(session, f"old_{old.token}", old.reason)
                else:
                    broken += deny(session, case, f"old_{old.token}", old.reason)
        insert_between(session, case, "before_decision")
        about_copies = [r for r in as_stored.requests if r not in case.requests]
        for request in about_copies:
            if request.decision != "none":
                broken += copy_not_pending(session, request)
        refused: set[str] = set()
        for index in case.decision_order:
            request = case.requests[index]
            if request.decision == "none":
                continue
            approve = request.decision == "approve"
            if approve and request.approval_id in refused:
                broken += approve_refused(session, request.approval_id)
            elif approve:
                broken += first_approve(session, request.approval_id, request.reason)
            else:
                broken += deny(session, case, request.approval_id, request.reason)
            if not approve:
                refused.add(request.approval_id)
            decided.setdefault(request.approval_id, (request.decision, request.reason))
        for call in gated:
            own = [r.approval_id for r in case.requests if r.tool_call_id == call.id]
            approval_of[call.token] = own[0] if len(own) == 1 else None

    denied: set[str] = set()
    if case.second and decided:
        # The opposite of the first decision recorded, for the same approval.
        # Any deny is final; an approve after a deny records nothing.
        approval, (verdict, _) = next(iter(decided.items()))
        if case.second_after_failure:
            try:
                runtime.send(session, "", ["not-a-tool"])
            except HarnessError as error:
                if error.code != "tool_not_available":
                    raise
            else:
                broken.append("a turn asking for an unknown tool did not fail")
        if verdict == "approve":
            denied.add(approval)
        if case.second_direct:
            session.thread().record(
                [
                    {
                        "type": "tool_result",
                        "tool_results": [],
                        "tool_approval_responses": [
                            {
                                "approval_id": approval,
                                "approved": verdict != "approve",
                                "reason": "second",
                            }
                        ],
                    }
                ]
            )
        elif verdict == "approve":
            broken += deny(session, case, approval, "second")
        else:
            broken += approve_refused(session, approval)
    insert_between(session, case, "after_decision")
    before = len(ran)
    resumed = a_send(runtime, session, case.resumes[0], "")
    ran_now = [token for name, token in ran[before:] if name == GATED]

    # Full equality first: what ran is what the rule says runs.
    if sorted(ran_now) != sorted(expected.runs):
        broken.append(f"equality: ran {sorted(ran_now)}, the rule runs {sorted(expected.runs)}")
    if any(name == UNGATED for name, _ in ran[before:]):
        broken.append("3: a resume ran an ungated call the step had already run")
    # 1. A denied call never runs: with no exemption, a call ran under an
    # approval for which ANY deny was recorded is broken.
    denied.update(a for a, (verdict, _) in decided.items() if verdict == "deny")
    for call in gated:
        approval = approval_of.get(call.token)
        if call.token in ran_now and (
            approval is None or decided.get(approval, ("none",))[0] != "approve"
        ):
            broken.append(f"1: {call.token} ran without its own approve")
        if call.token in ran_now and approval in denied:
            broken.append(f"1: {call.token} ran though a deny was recorded for its approval")
    # 2. One decision decides at most one call.
    used = [approval_of.get(t) for t in ran_now]
    if None in used or len(set(used)) != len(used):
        broken.append(f"2: the calls that ran {ran_now} are not matched to distinct approves")
    # 4. A step with repeated ids runs none of its gated calls.
    if expected.repeated and ran_now:
        broken.append(f"4: a step with a repeated id ran {ran_now}")
    # 6. The run reports what ran.
    if resumed.tool_calls != [GATED] * len(ran_now):
        broken.append(f"6: the resume reported tool_calls {resumed.tool_calls}, ran {ran_now}")
    run = session.run()
    if run is None or run.get("tool_calls") != [GATED] * len(ran_now):
        broken.append(f"6: the run record says {run and run.get('tool_calls')}, ran {ran_now}")

    # 3. Nothing runs twice: resume again, decide everything late, resume again.
    settled = recorded_for(session, {c.token for c in gated})
    before_stray = len(requests)
    noes = noes_in(session)
    if case.stray is not None:
        session.thread().record([stray_row(case)])
    after = len(ran)
    a_send(runtime, session, case.resumes[1], "")
    for approval in (
        [a for a in approval_of.values() if a is not None]
        + [r.approval_id for r in as_stored.requests]
        + [f"old_{c.token}" for c in case.earlier if c.gated]
    ):
        late(session, approval)
    a_send(runtime, session, case.resumes[0], "")
    if ran[after:]:
        broken.append(f"3: a later resume or a later decision ran {ran[after:]}")
    counts: dict[str, int] = {}
    for _, token in ran:
        counts[token] = counts.get(token, 0) + 1
    twice = sorted(t for t, n in counts.items() if n > 1)
    if twice:
        broken.append(f"3: {twice} ran more than once")
    # A call that such a row stopped did not run, so no start is stored for it, also
    # where the text it reads leaves that open.
    marks = [entry.message.get("harness_started") or {} for entry in session.thread().messages()]
    begun = {mark.get("approval_id") for mark in marks}
    for token in expected.stopped:
        if approval_of[token] in begun:
            broken.append(f"1: {token} did not run, and its start is stored")

    # 5 and 6. Every gated call has exactly one outcome, and the thread says what ran.
    # Once the first resume has settled the step, no further result for its
    # gated calls is written, by any later resume or decision.
    final = recorded_for(session, {c.token for c in gated})
    if final != settled:
        broken.append(f"5: results written after the step settled: {final - settled} more")
    left_open = left_open_by_the_stray(case, session, ran, requests, expected, before_stray, noes)
    # COUNTED per call: the most results one row holds for a token and an
    # outcome is the number of calls with that token (a restating row repeats
    # them, never adds to them).
    per_row = most_per_row(session)
    # The calls that did not run, by the rule, and whose ids are unclear.
    unclear = unclear_ids(case, "step")
    loose = {c.token for c in gated if c.id in unclear and c.token not in expected.runs}
    LOOSE["calls"] += len(gated)
    LOOSE["unclear"] += sum(c.token in loose for c in gated)
    for token in {c.token for c in gated}:
        calls_with = sum(1 for c in gated if c.token == token)
        twin = any(c.token == token and c.gated for c in case.earlier)
        counted = {
            text: n
            for (t, text), n in per_row.items()
            if t == token and text not in expected.extras.get(token, set())
        }
        if token in loose and sum(counted.values()) < calls_with:
            # Nothing is stored beside a result that can be its own: what it reads counts.
            LOOSE["used"] += not twin and token != left_open
        elif not twin and token != left_open and sum(counted.values()) != calls_with:
            broken.append(
                f"5: {token} ({calls_with} call(s)) is recorded as {counted}, one outcome each"
            )
    stored = outcomes_by_token(session)
    current_tokens = {c.token for c in case.calls}
    for i, c in enumerate(case.calls):
        if copied(case) and c.gated:
            token = f"copy{i}"
            texts = set(stored.get(token, []))
            # A call with no stored result is judged by what it reads.
            if (texts and texts != {expected.outcomes[token]}) or counts.get(token):
                broken.append(
                    f"1/5: the copy's call {token} ran {counts.get(token, 0)}x and is recorded "
                    f"as {sorted(texts)}, the rule says once {expected.outcomes[token]!r}"
                )
    if case.later is not None and case.later.gated:
        later = set(stored.get("later", []))
        # With no stored result it is judged by what it reads (later_call_read).
        wanted_later = set() if expected.later_credited else {expected.outcomes["later"]}
        if not later <= wanted_later or counts.get("later"):
            broken.append(
                f"1/5: the later step's call ran {counts.get('later', 0)}x and is recorded as "
                f"{sorted(later)}, the rule says once {expected.outcomes['later']!r}"
            )
    twins = {c.token: c for c in case.earlier if c.gated and c.token in current_tokens}
    for call in [c for c in case.earlier if c.gated and c.token not in twins]:
        recorded = stored.get(call.token, [])
        if recorded != [expected.outcomes[call.token]] or counts.get(call.token):
            broken.append(
                f"1/5: earlier-step call {call.token} ran {counts.get(call.token, 0)}x and is "
                f"recorded as {recorded}, the rule says once {expected.outcomes[call.token]!r}"
            )
    for call in gated:
        if call.token == left_open:
            # It is judged by what it reads, and it did not run.
            continue
        texts = set(stored.get(call.token, []))
        texts -= expected.extras.get(call.token, set())
        exact = {expected.outcomes[call.token]}
        if call.token in twins:
            exact.add(expected.outcomes[f"{call.token}#earlier"])
        if call.token in loose and texts != exact:
            LOOSE["used"] += 1
            wrong = sorted(t for t in texts - exact if not may_read(case, call.id, "step", t))
            if wrong:
                broken.append(f"5: {call.token} did not run and is recorded as {wrong}")
            if counts.get(call.token, 0):
                broken.append(f"6: {call.token} ran, and the rule does not run it")
            continue
        if call.token in twins:
            # Two calls share this token, one per step: each has its own outcome.
            wanted = {expected.outcomes[call.token], expected.outcomes[f"{call.token}#earlier"]}
            if texts != wanted:
                broken.append(
                    f"5: {call.token} and its earlier twin are recorded as {sorted(texts)}, "
                    f"the rule says {sorted(wanted)}"
                )
            texts = {expected.outcomes[call.token]} if texts == wanted else texts
        if len(texts) != 1:
            broken.append(f"5: {call.token} has {len(texts)} recorded outcomes {sorted(texts)}")
            continue
        [text] = texts
        if text != expected.outcomes[call.token]:
            broken.append(
                f"6: {call.token} is recorded as {text!r}, the rule says "
                f"{expected.outcomes[call.token]!r}"
            )
        says_ran = text == f"{GATED}:{call.token}"
        if says_ran != (counts.get(call.token, 0) == 1):
            broken.append(f"6: the thread says {call.token} ran={says_ran}, it ran={not says_ran}")
    return broken


# -- shrinking and the property ---------------------------------------------------------


def without_call(case: Case, index: int) -> Case:
    gone = case.calls[index]
    calls = case.calls[:index] + case.calls[index + 1 :]
    insert = case.insert
    if insert is not None:
        insert = (
            None
            if insert.call == index
            else replace(insert, call=insert.call - (insert.call > index))
        )
    later = case.later
    if later is not None and later.reuses is not None:
        later = replace(
            later,
            reuses=None if later.reuses == index else later.reuses - (later.reuses > index),
        )
    stray = case.stray
    if stray is not None:
        stray = None if stray == index else stray - (stray > index)
    case = replace(case, insert=insert, later=later, stray=stray)
    if case.path == "live":
        gated_before = [i for i, c in enumerate(case.calls) if c.gated]
        order = case.decision_order
        if gone.gated:
            position = gated_before.index(index)
            order = tuple(i - (i > position) for i in order if i != position)
        return replace(case, calls=calls, decision_order=order)
    # Stored: the call's requests stay (they may now name nothing, or still repeat).
    return replace(case, calls=calls)


def without_request(case: Case, index: int) -> Case:
    requests = case.requests[:index] + case.requests[index + 1 :]
    order = tuple(i - (i > index) for i in case.decision_order if i != index)
    return replace(case, requests=requests, decision_order=order)


def safe_check(case: Case) -> list[str]:
    """``check``, with a raise reported as a broken case rather than losing the seed."""
    try:
        return check(case)
    except Exception as error:  # noqa: BLE001 - any raise is a failure to report
        return [f"raised {type(error).__name__}: {error}"]


def without_earlier(case: Case, index: int) -> Case:
    return replace(case, earlier=case.earlier[:index] + case.earlier[index + 1 :])


def names_no_call(case: Case) -> bool:
    """Whether a request is about no call of the step. No case is generated like that, and the
    harness treats it in another way, so a smaller case must not become one."""
    ids = {c.id for c in case.calls}
    return any(r.tool_call_id not in ids for r in case.requests)


def broken_kind(text: str) -> str:
    """The kind of a broken rule: what ``check`` says without the values of its case."""
    rule, _, said = text.partition(": ")
    said = re.sub(r"[\[{(].*[\]})]", "...", said, flags=re.DOTALL)
    said = re.sub(r"(?<!\w)'[^']*'", "...", said)
    said = re.sub(r"\b(?:apr|old)_\S+|\S*\d\S*", "...", said)
    return f"{rule}: {said}"


#: For how many kinds of broken rule a run shrinks a case.
KINDS_SHRUNK = 5


def report_of(failed: dict[str, tuple[list[int], list[str]]]) -> str:
    """Each kind of broken rule with its seeds, and a case for the first ones. ``failed``
    holds the seeds of each kind, and all that the first of them broke."""
    parts: list[str] = []
    for number, (kind, (found, there)) in enumerate(failed.items()):
        lines = [f"broken rule: {kind}", f"seeds ({len(found)}): {', '.join(map(str, found))}"]
        if number < KINDS_SHRUNK:
            case = generate(found[0])
            smallest, why = shrink(case, kind)
            lines += [
                f"seed {found[0]} breaks it (replay with PRISM_PROPERTY_SEED={found[0]}).",
                f"generated case: {case.describe()}",
                f"broken there: {'; '.join(there)}",
                f"smallest failing case: {smallest.describe()}",
                f"broken: {'; '.join(why)}",
            ]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def shrink(case: Case, kind: str) -> tuple[Case, list[str]]:
    """The smallest case that still breaks the rule in this way."""
    broken = safe_check(case)
    progress = True
    while progress:
        progress = False
        candidates = (
            [without_call(case, i) for i in range(len(case.calls))]
            + [without_request(case, i) for i in range(len(case.requests))]
            + [without_earlier(case, i) for i in range(len(case.earlier))]
        )
        for candidate in candidates:
            copied_at = copied_call(candidate)
            unclear = copied_at is not None and not is_plain_copy(candidate, copied_at)
            if not candidate.calls or names_no_call(candidate) or unclear:
                continue
            found = safe_check(candidate)
            if kind in map(broken_kind, found):
                case, broken, progress = candidate, found, True
                break
    return case, broken


#: The fast set the normal test run uses: a fixed base seed and few enough
#: examples to stay well under a minute on every CI runner.
DEFAULT_EXAMPLES = 50
DEFAULT_BASE_SEED = 0x392


def setting(name: str, default: int | None) -> int | None:
    """A whole number >= 1 from the environment, or the default when UNSET.

    Set but not a whole number >= 1 is refused, never read as the default: a
    property run that quietly examined nothing (``0``) or the wrong count
    would pass without testing anything.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = raw.strip()
    if not text.isascii() or not text.isdigit() or int(text) < 1:
        raise ValueError(f"{name} must be a whole number >= 1, got {raw!r}.")
    return int(text)


def seeds() -> list[int]:
    replay = setting("PRISM_PROPERTY_SEED", None)
    base = setting("PRISM_PROPERTY_BASE_SEED", DEFAULT_BASE_SEED)
    count = setting("PRISM_PROPERTY_EXAMPLES", DEFAULT_EXAMPLES)
    if replay is not None:
        return [replay]
    assert base is not None and count is not None
    return seeds_for(base, count)


def seeds_for(base: int, count: int) -> list[int]:
    """The run's seeds: ``count`` from ``base``, then every shape's seed."""
    run = [base + i for i in range(count)]
    return run + sorted(set(shape_seeds().values()) - set(run))


@pytest.mark.parametrize("value", ["0", "-3", "", " ", "1.5", "ten", "0x10", "١"])
@pytest.mark.parametrize(
    "name", ["PRISM_PROPERTY_EXAMPLES", "PRISM_PROPERTY_SEED", "PRISM_PROPERTY_BASE_SEED"]
)
def test_a_property_setting_that_is_set_must_be_a_whole_number_of_at_least_one(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^{name} must be a whole number >= 1"):
        seeds()


def test_unset_property_settings_use_the_fast_fixed_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PRISM_PROPERTY_EXAMPLES", "PRISM_PROPERTY_SEED", "PRISM_PROPERTY_BASE_SEED"):
        monkeypatch.delenv(name, raising=False)
    assert seeds() == seeds_for(DEFAULT_BASE_SEED, DEFAULT_EXAMPLES)
    assert seeds()[:DEFAULT_EXAMPLES] == [DEFAULT_BASE_SEED + i for i in range(DEFAULT_EXAMPLES)]
    monkeypatch.setenv("PRISM_PROPERTY_SEED", "929")
    assert seeds() == [929]


def a_request(*said: tuple[str, str]) -> LlmRequest:
    """A request with one step of these calls: each token and the text under it."""
    calls = [
        {"id": f"sent-{token}", "name": GATED, "arguments": {"token": token}} for token, _ in said
    ]
    entries = [{"tool_call_id": f"sent-{token}", "result": text} for token, text in said]
    return LlmRequest(
        system_prompt="",
        messages=[
            {"type": "assistant", "content": "", "tool_calls": calls},
            {"type": "tool_result", "tool_results": entries},
        ],
        tools=[],
        provider="test",
        model="test",
    )


@pytest.mark.parametrize(
    ("stray", "right", "wrong"),
    [
        (None, ("echo:t0", "no-1"), ("echo:t1", "no-1")),
        (None, ("echo:t0", "no-1"), ("echo:t0", "echo:t0")),
        (None, ("echo:t0", "no-1"), (MAY_HAVE_RUN, "no-1")),
        (None, ("echo:t0", "no-1"), ("echo:t0", MAY_HAVE_RUN)),
        (0, ("echo:t0", "no-1"), ("echo:t0", "stray")),
        (0, ("echo:t0", "no-1"), ("echo:t0", REPEATED)),
    ],
    ids=[
        "another-calls-result",
        "one-result-twice",
        "a-lost-result",
        "a-lost-no",
        "a-result-under-a-refused-call",
        "a-text-nobody-stored",
    ],
)
def test_the_text_check_sees_a_text_under_the_wrong_call(
    stray: int | None, right: tuple[str, str], wrong: tuple[str, str]
) -> None:
    calls = (
        Call("a", True, "t0", decision="approve"),
        Call("b", True, "t1", decision="deny", reason="no-1"),
    )
    case = Case(seed=0, path="live", calls=calls, stray=stray)
    held = [[("a", GATED, "t0"), ("b", GATED, "t1")]]
    stored = {"t0": ["echo:t0"], "t1": ["no-1"]}
    refused: tuple[set[str], set[str]] = {"t1"}, set()

    def found(texts: tuple[str, str]) -> list[str]:
        request = a_request(("t0", texts[0]), ("t1", texts[1]))
        return texts_in_place(case, held, stored, refused, [request])

    assert found(right) == []
    assert len(found(wrong)) == 1


def test_the_text_check_sees_a_result_that_could_mean_two_calls() -> None:
    calls = (Call("a", True, "t0"), Call("a", True, "t1"))
    case = Case(seed=0, path="stored", calls=calls, stray=0)
    held = [[("a", GATED, "t0"), ("a", GATED, "t1")]]

    def found(first: str, second: str) -> list[str]:
        request = a_request(("t0", first), ("t1", second))
        return texts_in_place(case, held, {}, (set(), set()), [request])

    assert found(MAY_HAVE_RUN, MAY_HAVE_RUN) == []
    assert len(found("stray", MAY_HAVE_RUN)) == 1


@pytest.mark.parametrize("prior", [False, True], ids=["waiting", "answered"])
def test_the_approve_check_sees_a_waiting_call_that_is_refused(
    monkeypatch: pytest.MonkeyPatch, prior: bool
) -> None:
    def refuses(_session: Session, approval: str, *_rest: object) -> None:
        raise HarnessError.approval_answered(approval)

    session = a_session(tempfile.mkdtemp(prefix="prism-harness-approve-check-"))
    calls = (Call("a", True, "t0", prior=prior), Call("b", True, "t1", prior=True))
    session.thread().record(stored_rows(calls, [("apr_1", "a"), ("apr_2", "b")], False))
    monkeypatch.setitem(globals(), "record_approval", refuses)

    assert first_approve(session, "apr_2", None) == []
    assert len(first_approve(session, "apr_1", None)) == (0 if prior else 1)


def one_id_asked_twice(prior: bool) -> Case:
    """A call with two questions under one approval id: the first answer approves it,
    the second denies it."""
    return Case(
        seed=0,
        path="stored",
        calls=(Call("a", True, "t0", prior=prior),),
        requests=(
            Request("apr_1", "a", "approve", None),
            Request("apr_1", "a", "deny", "no-1"),
        ),
        decision_order=(0, 1),
    )


@pytest.mark.parametrize("prior", [False, True], ids=["waiting", "answered"])
def test_the_deny_check_sees_a_wrong_refusal_and_a_missing_one(
    monkeypatch: pytest.MonkeyPatch, prior: bool
) -> None:
    def refuses(_session: Session, approval: str, *_rest: object) -> None:
        raise HarnessError.approval_started(approval)

    def stores(session: Session, approval: str, approved: bool, reason: str | None) -> None:
        answer = {"approval_id": approval, "approved": approved, "reason": reason}
        row = {"type": "tool_result", "tool_results": [], "tool_approval_responses": [answer]}
        session.thread().record([row])

    case = one_id_asked_twice(prior)
    session = a_session(tempfile.mkdtemp(prefix="prism-harness-deny-check-"))
    store_step(session, case)
    record_approval(session, "apr_1", True)
    monkeypatch.setitem(globals(), "record_approval", refuses)
    assert len(deny(session, case, "apr_1", "no-1")) == (0 if prior else 1)
    monkeypatch.setitem(globals(), "record_approval", stores)
    assert len(deny(session, case, "apr_1", "no-1")) == (1 if prior else 0)


def test_a_deny_after_an_approve_is_refused_when_the_call_has_a_result() -> None:
    assert [safe_check(one_id_asked_twice(prior)) for prior in (False, True)] == [[], []]
    case = one_id_asked_twice(prior=True)
    ran: list[tuple[str, str]] = []
    requests: list[LlmRequest] = []
    tools = ToolRegistry().register(TokenTool(GATED, ran)).register(TokenTool(UNGATED, ran))
    runtime = AgentRuntime(client=a_model(case, requests), modes=MODES, tools=tools)
    session = a_session(tempfile.mkdtemp(prefix="prism-harness-late-deny-"))
    store_step(session, case)
    record_approval(session, "apr_1", True)
    stored = [entry.message for entry in session.thread().messages()]
    with pytest.raises(HarnessError) as refused:
        record_approval(session, "apr_1", False, "no-1")
    assert refused.value.code == "approval_not_pending"
    assert [entry.message for entry in session.thread().messages()] == stored
    for prompt in ("", "next"):
        runtime.send(session, prompt)
    assert ran == []
    assert outcomes_by_token(session) == {"t0": ["prior:t0"]}
    assert [
        entry["result"]
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
    ] == ["prior:t0"]


def two_ids_ask_about_one_call() -> Case:
    """A call with a result and a question under each of two approval ids: the second
    one is approved, then denied."""
    # Rests on the yes being accepted today; changes once a late first yes is refused here too.
    return Case(
        seed=0,
        path="stored",
        calls=(Call("a", True, "t0", prior=True),),
        requests=(Request("apr_1", "a", "none", None), Request("apr_2", "a", "approve", None)),
        decision_order=(0, 1),
        second=True,
    )


@pytest.mark.parametrize(
    ("case", "lost", "loud"),
    [
        (one_id_asked_twice(False), "is not stored", "too late: False"),
        (one_id_asked_twice(True), "too late: True", "stored a row"),
        (two_ids_ask_about_one_call(), "is not stored", "stored a row"),
    ],
    ids=["waiting", "answered", "two-ids"],
)
def test_the_deny_check_sees_a_lost_deny_and_a_refusal_that_stores_a_row(
    monkeypatch: pytest.MonkeyPatch, case: Case, lost: str, loud: str
) -> None:
    def loses(*_arguments: object) -> None:
        return None

    def stores_and_refuses(
        session: Session, approval: str, approved: bool, reason: str | None
    ) -> None:
        answer = {"approval_id": approval, "approved": approved, "reason": reason}
        row = {"type": "tool_result", "tool_results": [], "tool_approval_responses": [answer]}
        session.thread().record([row])
        raise HarnessError.approval_started(approval)

    approval = case.requests[-1].approval_id
    session = a_session(tempfile.mkdtemp(prefix="prism-harness-lost-deny-"))
    store_step(session, case)
    record_approval(session, approval, True)
    monkeypatch.setitem(globals(), "record_approval", loses)
    [said] = deny(session, case, approval, "no-1")
    assert lost in said
    monkeypatch.setitem(globals(), "record_approval", stores_and_refuses)
    [said] = deny(session, case, approval, "no-1")
    assert loud in said


def test_the_deny_check_allows_a_refusal_when_two_ids_ask_about_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuses(_session: Session, approval: str, *_rest: object) -> None:
        raise HarnessError.approval_started(approval)

    case = two_ids_ask_about_one_call()
    session = a_session(tempfile.mkdtemp(prefix="prism-harness-two-ids-check-"))
    store_step(session, case)
    record_approval(session, "apr_2", True)
    monkeypatch.setitem(globals(), "record_approval", refuses)
    assert deny(session, case, "apr_2", "no-1") == []


@pytest.mark.parametrize("denied", [False, True], ids=["yes", "yes-then-no"])
def test_a_late_decision_runs_nothing_when_two_ids_ask_about_the_call(denied: bool) -> None:
    case = two_ids_ask_about_one_call()
    if denied:
        assert safe_check(case) == []
    ran: list[tuple[str, str]] = []
    requests: list[LlmRequest] = []
    tools = ToolRegistry().register(TokenTool(GATED, ran)).register(TokenTool(UNGATED, ran))
    runtime = AgentRuntime(client=a_model(case, requests), modes=MODES, tools=tools)
    session = a_session(tempfile.mkdtemp(prefix="prism-harness-two-ids-"))
    store_step(session, case)
    record_approval(session, "apr_2", True)
    if denied:
        assert deny(session, case, "apr_2", "no-1") == []
    for prompt in ("", "next"):
        runtime.send(session, prompt)
    assert ran == []
    assert outcomes_by_token(session) == {"t0": ["prior:t0"]}
    assert [
        entry["result"]
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
    ] == ["prior:t0"]


@pytest.mark.parametrize("during", ["user", "tool_step"])
@pytest.mark.parametrize("path", ["live", "stored"])
def test_the_check_sees_both_sides_of_a_row_stored_while_the_first_call_runs(
    monkeypatch: pytest.MonkeyPatch, path: str, during: str
) -> None:
    calls = tuple(Call(i, True, t, decision="approve") for i, t in (("a", "t0"), ("b", "t1")))
    case = Case(
        seed=0,
        path=path,
        calls=calls,
        requests=(
            (Request("apr_1", "a", "approve", None), Request("apr_2", "b", "approve", None))
            if path == "stored"
            else ()
        ),
        decision_order=(0, 1),
        during=during,
    )
    assert safe_check(case) == []
    right = oracle(case)
    assert (right.runs, right.stopped) == (["t0"], ["t1"])
    starts = replace(right, runs=["t0", "t1"], outcomes={**right.outcomes, "t1": "echo:t1"})
    loses = replace(right, outcomes={**right.outcomes, "t0": right.outcomes["t1"]})
    for wrong, words in ((starts, "equality: ran"), (loses, "6: t0 is recorded as")):
        # As if the second call had to run, or the first one's result had to be gone.
        monkeypatch.setitem(globals(), "oracle", lambda _case, said=wrong: said)
        assert any(words in one for one in safe_check(case))


#: Live calls, and whether the reply is refused for an id that two of them share.
REPLIES: dict[str, tuple[bool, tuple[Call, ...]]] = {
    "two-that-ask": (True, (Call("c", True, "t0", "deny"), Call("c", True, "t1"))),
    "two-that-ask-nobody": (True, (Call("b", False, "t0"), Call("b", False, "t1"))),
    "beside-others-and-calls-without-an-id": (
        True,
        (
            Call("a", False, "t0"),
            Call("b", False, "t1"),
            Call("b", True, "t2", "approve"),
            Call("", True, "t3", "approve"),
            Call("", True, "t3"),
        ),
    ),
    "only-calls-without-an-id": (
        False,
        (Call("a", False, "t0"), Call("", True, "t1", "approve"), Call("", True, "t2")),
    ),
    "each-its-own": (False, (Call("a", True, "t0", "approve"), Call("b", True, "t1", "deny"))),
}


@pytest.mark.parametrize("name", list(REPLIES))
def test_the_check_takes_a_refused_reply_only_for_an_id_of_two_calls(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    refused, calls = REPLIES[name]
    order = tuple(range(sum(c.gated for c in calls)))
    case = Case(seed=0, path="live", calls=calls, decision_order=order)
    right = oracle(case)
    assert right.refused is refused
    assert safe_check(case) == []
    # As if the reply had to be taken, or had to be refused.
    wrong = Expected() if refused else Expected(repeated=True, refused=True)
    monkeypatch.setitem(globals(), "oracle", lambda _case: wrong)
    words = "raised HarnessError" if refused else "9: a reply with two calls under one id gave None"
    assert any(words in one for one in safe_check(case))


#: The cases of a shape that the generator reaches too rarely for ``shape_seeds`` to find
#: a seed: fixed, and played in every run beside the seeds.
FIXED_CASES: dict[str, Case] = {
    "user stops later approved calls, stored": Case(
        seed=0,
        path="stored",
        calls=(Call("a", True, "t0"), Call("b", True, "t1")),
        requests=(
            Request("apr_1", "a", "approve", None),
            Request("apr_2", "b", "approve", None),
        ),
        decision_order=(0, 1),
        during="user",
    ),
}


#: Cases with a shared, empty or twice used id and a result the application stored, each with
#: the kind that has to name it. Written out, so that they stay when the generator changes.
KNOWN_CASES: dict[str, tuple[str, Case]] = {
    "one-approval-id-for-two-calls": (
        SAME_QUESTION,
        Case(
            seed=612280009,
            path="stored",
            calls=(
                Call("a", True, "t0"),
                Call("", True, "t1", prior=True, lossy=True),
                Call("c", False, "t2", prior=True),
                Call("a", True, "t3", prior=True),
                Call("c", True, "t4"),
                Call("", False, "t5", prior=True),
            ),
            requests=(
                Request("apr_1", "a", "deny", "no-216"),
                Request("apr_1", "", "approve", None),
                Request("apr_3", "a", "deny", None),
                Request("apr_4", "c", "none", None),
            ),
            decision_order=(0, 2, 1, 3),
            resumes=("structured", "structured"),
            insert=Insert("system", "after_decision", 3),
            later=Later("after_decision", "before_insert", True, 5),
            earlier=(
                Call("", True, "t1-lossy", decision="approve"),
                Call("a", True, "t0-old", decision="deny"),
            ),
            second=True,
            second_after_failure=True,
            second_direct=True,
        ),
    ),
    "one-approval-id-for-two-calls-with-results": (
        SAME_QUESTION,
        Case(
            seed=612280595,
            path="stored",
            calls=(
                Call("b", True, "t0", prior=True),
                Call("", True, "t1", prior=True, lossy=True),
            ),
            requests=(
                Request("apr_2", "", "none", None),
                Request("apr_2", "b", "deny", None),
            ),
            decision_order=(0, 1),
            resumes=("structured", "structured"),
            insert=Insert("user", "before_decision", 1),
            earlier=(
                Call("a", True, "e0"),
                Call("", True, "t1-lossy"),
                Call("", True, "t1", prior=True),
            ),
            string_arguments=True,
            second=True,
            stray=0,
        ),
    ),
    "a-result-gives-way-to-a-no": (
        GIVES_WAY,
        Case(
            seed=612280386,
            path="stored",
            calls=(
                Call("a", True, "t0"),
                Call("c", False, "t1", prior=True),
                Call("b", True, "t2"),
                Call("b", True, "t3"),
                Call("a", True, "t4"),
                Call("", False, "t5", prior=True),
            ),
            requests=(
                Request("apr_2", "a", "approve", None),
                Request("apr_3", "b", "approve", None),
                Request("apr_5", "a", "none", None),
                Request("apr_1", "a", "approve", None),
                Request("apr_4", "b", "deny", "no-213"),
            ),
            decision_order=(3, 4, 1, 0, 2),
            resumes=("structured", "text"),
            insert=Insert("tool_result", "after_decision", 3),
            string_arguments=True,
            second=True,
            second_direct=True,
            during="tool_step",
            stray=3,
        ),
    ),
    "a-no-comes-and-goes": (
        MOVES,
        Case(
            seed=612280358,
            path="stored",
            calls=(
                Call("b", True, "t0"),
                Call("a", False, "t1", prior=True),
                Call("b", True, "t2"),
                Call("b", False, "t3", prior=True),
                Call("", True, "t4"),
                Call("b", True, "t5"),
                Call("b", True, "t5"),
            ),
            requests=(
                Request("apr_3", "", "deny", "no-47"),
                Request("apr_2", "b", "none", None),
                Request("apr_5", "b", "deny", None),
                Request("apr_4", "b", "none", None),
                Request("apr_1", "b", "deny", None),
            ),
            decision_order=(1, 2, 4, 3, 0),
            resumes=("text", "structured"),
            stray=6,
        ),
    ),
    "two-questions-and-no-id": (
        NO_ID,
        Case(
            seed=612280644,
            path="stored",
            calls=(Call("", True, "t0"),),
            requests=(
                Request("apr_1", "", "none", None),
                Request("apr_2", "", "deny", "no-712"),
            ),
            decision_order=(0, 1),
            stray=0,
        ),
    ),
    "one-approval-id-for-two-questions-about-one-call": (
        UNEXPLAINED,
        Case(
            seed=1568664431,
            path="stored",
            first="structured",
            calls=(Call("b", True, "t2"),),
            requests=(
                Request("apr_3", "b", "deny", "no-205"),
                Request("apr_3", "b", "deny", None),
            ),
            decision_order=(1, 0),
            resumes=("text", "structured"),
            stray=0,
        ),
    ),
    "a-call-with-a-result-and-an-earlier-one-like-it": (
        "a shared id, may have run",
        Case(
            seed=1568666224,
            path="stored",
            first="structured",
            calls=(Call("b", True, "t0"), Call("b", True, "t1", prior=True)),
            requests=(
                Request("apr_2", "b", "approve", None),
                Request("apr_2", "b", "none", None),
            ),
            decision_order=(1, 0),
            resumes=("text", "structured"),
            earlier=(
                Call("b", True, "e0", decision="approve"),
                Call("c", True, "e1", prior=True, decision="approve"),
                Call("a", True, "e2", decision="deny"),
                Call("b", True, "t1-old", prior=True, decision="approve"),
            ),
            string_arguments=True,
            stray=1,
        ),
    ),
}


@pytest.mark.parametrize("name", list(KNOWN_CASES))
def test_a_known_case_is_named_by_its_kind(name: str) -> None:
    kind, case = KNOWN_CASES[name]
    ALLOWED.clear()
    assert safe_check(case) == []
    assert ALLOWED[kind] == 1, dict(ALLOWED)


def test_a_call_with_an_unclear_id_reads_no_text_that_is_not_its_own() -> None:
    case = Case(
        seed=0,
        path="stored",
        calls=(
            Call("a", True, "t0"),
            Call("a", True, "t1", prior=True),
            Call("b", True, "t2", prior=True),
        ),
        requests=(
            Request("apr_1", "a", "deny", "no-1"),
            Request("apr_2", "b", "deny", "no-2"),
        ),
        decision_order=(0, 1),
        earlier=(Call("a", True, "e0", decision="deny", reason="no-3"),),
        stray=0,
    )
    for text in ("no-1", MAY_HAVE_RUN, NO_DECISION, "prior:t1", "stray"):
        assert may_read(case, "a", "step", text), text
    for text in ("no-2", "no-3", "no-1; no-2", "prior:t2", f"{GATED}:t0", f"{GATED}:t1", ""):
        assert not may_read(case, "a", "step", text), text
    # An id of its own with one question: the exact rule alone.
    assert not may_read(case, "b", "step", MAY_HAVE_RUN)
    assert not may_read(case, "a", "earlier", MAY_HAVE_RUN)


def test_the_check_sees_a_text_that_changes_between_two_requests() -> None:
    calls = (
        Call("a", True, "t0", decision="approve"),
        Call("b", True, "t1", decision="deny", reason="no-1"),
    )
    case = Case(seed=0, path="live", calls=calls)
    held = [[("a", GATED, "t0"), ("b", GATED, "t1")]]
    stored = {"t0": ["echo:t0"], "t1": ["no-1"]}

    def found(first: str, second: str) -> list[str]:
        requests = [
            a_request(("t0", "echo:t0"), ("t1", "no-1")),
            a_request(("t0", first), ("t1", second)),
        ]
        return changed_texts(case, held, stored, requests)

    assert found("echo:t0", "no-1") == []
    [lost] = found("no-1", "no-1")
    assert "'t0'" in lost and "echo:t0" in lost and "no-1" in lost
    [gone] = found("echo:t0", MAY_HAVE_RUN)
    assert "'t1'" in gone and "no-1" in gone and MAY_HAVE_RUN in gone


def test_every_generated_step_obeys_the_approval_pairing_rule() -> None:
    examined = seeds()
    print(f"approval pairing properties: {len(examined)} examples from seed {examined[0]}")
    ALLOWED.clear()
    LOOSE.clear()
    for name, fixed in FIXED_CASES.items():
        assert safe_check(fixed) == [], name
    gave_way = 0
    # Every seed is run: the first failure hides no other.
    failed: dict[str, tuple[list[int], list[str]]] = {}
    for seed in examined:
        case = generate(seed)
        used = LOOSE["used"]
        broken = safe_check(case)
        gave_way += LOOSE["used"] > used
        for kind in dict.fromkeys(map(broken_kind, broken)):
            failed.setdefault(kind, ([], broken))[0].append(seed)
    if failed:
        pytest.fail(report_of(failed), pytrace=False)
    print("let through:", {kind: ALLOWED[kind] for kind in LET_THROUGH})
    share = 100 * LOOSE["unclear"] / max(LOOSE["calls"], 1)
    print(
        f"calls with unclear ids that did not run: {LOOSE['unclear']} of {LOOSE['calls']} "
        f"({share:.1f}%), the exact rule gave way {LOOSE['used']} times in {gave_way} cases"
    )
    if examined == seeds_for(DEFAULT_BASE_SEED, DEFAULT_EXAMPLES):
        assert LOOSE["used"] == 0, "the fixed set needs the exact rule alone"
    # Counted in cases, since one case can give way at several texts. The fixed set gives none.
    drawn = len(set(examined) - set(seeds_for(DEFAULT_BASE_SEED, DEFAULT_EXAMPLES)))
    mean = GAVE_WAY_PER_1000 * drawn / 1000
    most = mean + 5 * mean**0.5 + 2
    assert gave_way <= most, f"gave way in {gave_way} of {drawn} cases, at most {most:.1f}"


Shape = Callable[[Case, Expected], bool]


def _inserted(k: Case, e: Expected, *, kind: str, when: str) -> bool:
    return k.insert is not None and k.insert.kind == kind and k.insert.when == when


def _inserted_with_later(k: Case, e: Expected, *, kind: str, when: str, order: str) -> bool:
    return _inserted(k, e, kind=kind, when=when) and k.later is not None and k.later.order == order


def _forged_with_later(k: Case, e: Expected, *, order: str, gated_later: bool) -> bool:
    return (
        k.insert is not None
        and k.insert.kind == "tool_result"
        and k.later is not None
        and k.later.order == order
        and k.later.gated == gated_later
    )


def _forged_in_later_segment(k: Case, e: Expected, *, credited: bool) -> bool:
    return (
        k.insert is not None
        and k.insert.kind == "tool_result"
        and k.later is not None
        and k.later.order == "before_insert"
        and e.later_credited == credited
    )


def _twin_across_steps(k: Case, e: Expected, *, prior: bool, strings: bool) -> bool:
    return k.string_arguments == strings and any(
        c.prior == prior and c.token in {d.token for d in k.calls} for c in k.earlier
    )


def _second_decision(k: Case, e: Expected, *, path: str, failure: bool) -> bool:
    """A second decision that, if it counted wrongly, would run a denied call."""
    return (
        k.path == path
        and k.second
        and k.second_after_failure == failure
        and not e.repeated
        and k.insert is None
        and k.later is None
        and (
            any(c.gated and c.decision == "deny" for c in k.calls)
            or any(r.decision == "deny" for r in k.requests)
        )
    )


def _deny_after_approve(k: Case, e: Expected, *, path: str) -> bool:
    """A second decision, a deny, after an approve that would otherwise run."""
    if not (k.path == path and k.second and not e.repeated and k.insert is None):
        return False
    if k.later is not None:
        return False
    if path == "live":
        gated = [c for c in k.calls if c.gated]
        first = next((gated[i] for i in k.decision_order if gated[i].decision != "none"), None)
        return first is not None and first.decision == "approve"
    request = next(
        (k.requests[i] for i in k.decision_order if k.requests[i].decision != "none"), None
    )
    return request is not None and request.decision == "approve"


def _second_direct(k: Case, e: Expected, *, direct: bool) -> bool:
    return k.second and k.second_direct == direct


def _stopped(k: Case, e: Expected, *, during: str, path: str) -> bool:
    """Approved calls that a row stored while the first one ran stopped."""
    return bool(e.stopped) and k.during == during and k.path == path


#: The one shape of a refused reply: it reaches no other.
REFUSED = "a reply with two calls under one id"


def _shapes() -> dict[str, Shape]:
    """Every shape the property claims to reach. The normal CI run includes,
    beside its fixed seeds, the first seed that reaches each one, or its case in
    ``FIXED_CASES``, so each is RUN on every push, not only proven reachable."""
    shapes: dict[str, Shape] = {
        REFUSED: lambda k, e: e.refused,
        "repeated id, gated": lambda k, e: e.repeated and any(c.gated for c in k.calls),
        "a call runs beside one with several requests": lambda k, e: (
            bool(e.runs) and any(c.gated and unclear_answer(k, c) is not None for c in k.calls)
        ),
        "distinct ids, a call runs": lambda k, e: not e.repeated and bool(e.runs),
        "empty id": lambda k, e: any(c.id == "" for c in k.calls),
        "two requests name one call": lambda k, e: (
            len({r.tool_call_id for r in k.requests}) != len(k.requests)
        ),
        "repeated approval id": lambda k, e: (
            len({r.approval_id for r in k.requests}) != len(k.requests)
        ),
        "stored prior result": lambda k, e: (
            k.path == "stored" and any(c.gated and c.prior for c in k.calls)
        ),
        "missing request": lambda k, e: (
            k.path == "stored"
            and any(
                c.gated and not any(r.tool_call_id == c.id for r in k.requests) for c in k.calls
            )
        ),
        "structured resume": lambda k, e: "structured" in k.resumes,
        "structured first step": lambda k, e: k.path == "live" and k.first == "structured",
        "identical duplicate calls": lambda k, e: any(
            c.gated and sum(d.token == c.token for d in k.calls) > 1 for c in k.calls
        ),
        "user row while a call runs": lambda k, e: k.during == "user" and bool(e.runs),
        "outcome: denied with the default reason": lambda k, e: (
            DEFAULT_DENIAL in e.outcomes.values()
        ),
        "outcome: no decision": lambda k, e: NO_DECISION in e.outcomes.values(),
        "outcome: several requests for one call": lambda k, e: any(
            c.gated and unclear_answer(k, c) == e.outcomes.get(c.token) for c in k.calls
        ),
        "outcome: replaced": lambda k, e: REPLACED_BY_LATER_STEP in e.outcomes.values(),
        "copy of the paused step, mixed, before the decision": lambda k, e: (
            copied(k) and k.copy == "mixed" and k.copy_when == "before_decision"
        ),
        "copy of the paused step, mixed, after the decision": lambda k, e: (
            copied(k) and k.copy == "mixed" and k.copy_when == "after_decision"
        ),
        "copy of the paused step, new calls only, before the decision": lambda k, e: (
            copied(k) and k.copy == "new-only" and k.copy_when == "before_decision"
        ),
        "copy of the paused step, an approved call": lambda k, e: (
            copied(k)
            and (
                any(c.gated and c.decision == "approve" for c in k.calls)
                if k.path == "live"
                else any(r.decision == "approve" for r in k.requests)
            )
        ),
        "outcome: forged result": lambda k, e: any(
            text.startswith("forged:") for text in e.outcomes.values()
        ),
        "a row while an ungated call runs, user": lambda k, e: (
            during_ungated(k) and k.during == "user"
        ),
        "a row while an ungated call runs, tool step": lambda k, e: (
            during_ungated(k) and k.during == "tool_step"
        ),
        # The step written while the call runs reuses the running call's id.
        "tool step while a call runs": lambda k, e: k.during == "tool_step" and bool(e.runs),
        "later step, no insert": lambda k, e: k.later is not None and k.insert is None,
        "lossy result arguments": lambda k, e: any(c.lossy for c in k.calls),
        "lossy, string arguments": lambda k, e: (
            any(c.lossy for c in k.calls) and k.string_arguments
        ),
        "stray result, repeated": lambda k, e: k.stray is not None and e.repeated,
        "stray result, runs": lambda k, e: k.stray is not None and bool(e.runs),
        "string arguments, earlier step": lambda k, e: k.string_arguments and bool(k.earlier),
        "earlier id reused, other args": lambda k, e: any(
            c.id in {d.id for d in k.calls} and c.token not in {d.token for d in k.calls}
            for c in k.earlier
        ),
        "earlier open gated call": lambda k, e: any(c.gated and not c.prior for c in k.earlier),
        "a row after the decision that does not supersede, steps spent": lambda k, e: (
            k.spent
            and k.insert is not None
            and k.insert.kind in ("system", "tool_empty")
            and k.insert.when == "after_decision"
            and bool(e.runs)
        ),
    }
    for kind in sorted(set(INSERT_KINDS)):
        for when in ("before_decision", "after_decision"):
            shapes[f"insert {kind} {when}"] = functools.partial(_inserted, kind=kind, when=when)
            for order in ("before_insert", "after_insert"):
                shapes[f"later step + insert {kind} {when} {order}"] = functools.partial(
                    _inserted_with_later, kind=kind, when=when, order=order
                )
    for order in ("before_insert", "after_insert"):
        for gated_later in (True, False):
            shapes[f"forged result, later {order}, gated={gated_later}"] = functools.partial(
                _forged_with_later, order=order, gated_later=gated_later
            )
    for credited in (True, False):
        shapes[f"forged in later segment, credited={credited}"] = functools.partial(
            _forged_in_later_segment, credited=credited
        )
    for path in ("live", "stored"):
        for failure in (False, True):
            shapes[f"second decision, {path}, after a failed turn={failure}"] = functools.partial(
                _second_decision, path=path, failure=failure
            )
    for path in ("live", "stored"):
        shapes[f"second decision, a deny after an approve, {path}"] = functools.partial(
            _deny_after_approve, path=path
        )
    for direct in (True, False):
        shapes[f"second decision, written directly={direct}"] = functools.partial(
            _second_direct, direct=direct
        )
    for path in ("live", "stored"):
        for during in ("user", "tool_step"):
            shapes[f"{during} stops later approved calls, {path}"] = functools.partial(
                _stopped, during=during, path=path
            )
    for prior in (True, False):
        for strings in (True, False):
            shapes[f"twin across steps, prior={prior}, strings={strings}"] = functools.partial(
                _twin_across_steps, prior=prior, strings=strings
            )
    return shapes


@functools.lru_cache(maxsize=1)
def shape_seeds() -> dict[str, int]:
    """The first seed from the default base that reaches each shape."""
    found: dict[str, int] = {}
    shapes = {name: reaches for name, reaches in _shapes().items() if name not in FIXED_CASES}
    for seed in range(DEFAULT_BASE_SEED, DEFAULT_BASE_SEED + 20000):
        case = generate(seed)
        expected = oracle(case)
        if expected.unasked:
            continue
        for name, reaches in shapes.items():
            own = expected.refused == (name == REFUSED)
            if name not in found and own and reaches(case, expected):
                found[name] = seed
        if len(found) == len(shapes):
            break
    return found


def test_the_ci_set_runs_every_shape_the_property_claims() -> None:
    # A property that never generates the hard case passes vacuously, and
    # one only the long run reaches is not checked on every push.
    for name, case in FIXED_CASES.items():
        assert _shapes()[name](case, oracle(case)), name
    missing = sorted(set(_shapes()) - set(shape_seeds()) - set(FIXED_CASES))
    assert not missing, missing
    ci = set(seeds_for(DEFAULT_BASE_SEED, DEFAULT_EXAMPLES))
    assert set(shape_seeds().values()) <= ci
    outcomes = {text for seed in sorted(ci) for text in oracle(generate(seed)).outcomes.values()}
    assert {NO_DECISION, DEFAULT_DENIAL, REPLACED_BY_LATER_STEP} <= outcomes
    assert any(text.startswith("forged:") for text in outcomes)
