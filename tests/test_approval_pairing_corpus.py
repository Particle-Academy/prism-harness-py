"""The cross-language approval-pairing corpus (harness-approval-pairing, G-392).

Mirrors prism-harness-ts/test/approval-pairing-corpus.test.ts. Every row's
``expected`` was written by hand before any language ran. This runner drives
the real runtime offline with a fake model client: the first reply is the
row's calls, each under the row's id, and every later reply is the text
``done``. ``echo`` is gated by mode and ``free`` is not. Python has no batch
decision call, so each round records the listed decisions one by one with
``record_approval`` and then resumes once with an empty prompt; a decision the
harness refuses (``approval_not_pending``) is swallowed. ``decided`` (0.2.0)
is what the thread recorded for each approval, read from the stored rows.
"""

from __future__ import annotations

import contextlib
import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from prism.providers.openai.maps import map_messages as responses_map
from prism.value_objects.messages import message_from_dict

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolCallInput,
    ToolRegistry,
    assistant_row,
    record_approval,
    tool_result_entry,
    tool_result_row,
)
from prism_harness.events import HarnessEvents, ToolApprovalAsked
from prism_harness.thread_rows import (
    ARGUMENTS_AS_SENT,
    pending_approval_ids,
    standing_decisions,
)

CORPUS = json.loads(
    (Path(__file__).parent / "fixtures" / "harness-approval-pairing.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


class Echo:
    name = "echo"

    def __init__(self, ran: list[int]) -> None:
        self.ran = ran
        #: Host code run once, inside the next call of this tool (0.6.0).
        self.during: list[Any] = []

    def handle(self, args: dict[str, Any]) -> Any:
        self.ran.append(int(args["n"]))
        while self.during:
            self.during.pop(0)()
        return "ok"


def answers_every_call(requests: list[LlmRequest]) -> bool:
    """0.6.0 (G-387 round 17): whether every request answers every call of
    every step it carries, exactly once, in that step's own result run (the
    tool result rows directly after it; the multiset of ids)."""
    for request in requests:
        messages = list(request.messages)
        at = 0
        while at < len(messages):
            message = messages[at]
            at += 1
            if message.get("type") != "assistant" or not message.get("tool_calls"):
                continue
            needed = sorted(str(call.get("id")) for call in message["tool_calls"])
            got: list[str] = []
            while at < len(messages) and messages[at].get("type") == "tool_result":
                got.extend(str(e.get("tool_call_id")) for e in messages[at].get("tool_results", []))
                at += 1
            if sorted(got) != needed:
                return False
    return True


class Free:
    name = "free"

    def __init__(self) -> None:
        self.count = 0

    def handle(self, args: dict[str, Any]) -> Any:
        self.count += 1
        return "free ok"


def wire_answer(sent: list[LlmRequest], call_id: str) -> str | None:
    """0.9.0 (G-493): the answer the model was SENT for ``call_id``: its
    ``function_call_output`` in the last request carrying one, read from the
    OpenAI Responses body, or None."""
    answer: str | None = None
    for request in sent:
        items = responses_map([message_from_dict(m) for m in request.messages])
        outputs = [
            item
            for item in json.loads(json.dumps(items, default=str))
            if isinstance(item, dict)
            and item.get("type") == "function_call_output"
            and item.get("call_id") == call_id
        ]
        if outputs:
            answer = str(outputs[-1]["output"])
    return answer


#: How a case's decisions enter (``approval_route``, REQUIRED): ``decision``
#: through the harness's decision API, ``host_row`` as a row the host records
#: itself through the session's thread. A case with no route, or any other
#: value, is refused, so a route is never guessed.
ROUTES = ("decision", "host_row")


def decider(
    row: dict[str, Any], record_refusals: list[str]
) -> Callable[[Session, str, bool], None]:
    """The one way ``row``'s decisions enter: its ``approval_route``.

    On the ``decision`` route, a decision the API refuses at record time
    with ``offer_probe_required`` must have stored nothing; its code is kept
    in ``record_refusals`` (read into the case's ``refusals`` outcome) and
    the case goes on. Any other refusal propagates."""
    if "approval_route" not in row:
        raise AssertionError(f"{row.get('id')}: approval_route is required")
    route = row["approval_route"]
    if route not in ROUTES:
        raise AssertionError(f"{row.get('id')}: unknown approval_route {route!r}")
    if route == "decision":

        def decision(session: Session, approval_id: str, approved: bool) -> None:
            before = session.thread().rows()
            try:
                record_approval(session, approval_id, approved)
            except HarnessError as error:
                if error.code != "offer_probe_required":
                    raise
                assert session.thread().rows() == before, "a refused decision stored a row"
                record_refusals.append(str(error.code))

        return decision

    def host_row(session: Session, approval_id: str, approved: bool) -> None:
        session.thread().record(
            [
                tool_result_row(
                    [], [{"approval_id": approval_id, "approved": approved, "reason": None}]
                )
            ]
        )

    return host_row


def record(row: dict[str, Any], directory: Path) -> dict[str, Any]:
    record_refusals: list[str] = []
    decide = decider(row, record_refusals)
    ran: list[int] = []
    free = Free()
    echo = Echo(ran)
    # 0.9.0 (G-493): no source supplies echo when the step parks; it is
    # registered only after the step's approvals are decided.
    supersede = row.get("supersede")
    after_copy = supersede == "unsupplied_after_copy_resume"
    unsupplied = after_copy or supersede in (
        "unsupplied_at_park_resume",
        "unsupplied_at_park_new_message",
    )
    tools = ToolRegistry().register(free)
    if not unsupplied:
        tools.register(echo)
    sent: list[LlmRequest] = []
    modes = ModeRegistry(
        {
            "default": "guarded",
            "modes": {
                "guarded": {
                    "system_prompt": "Careful.",
                    "tools": ["echo", "free"],
                    "max_steps": 6,
                    "requires_approval": ["echo"],
                }
            },
        }
    )
    steps = [0]

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        steps[0] += 1
        if steps[0] == 1 and not unsupplied:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall(call["id"], call["name"], call["args"]) for call in row["calls"]
                ],
            )
        if steps[0] == 2 and row.get("supersede") == "new_message_failed":
            raise RuntimeError("provider down")
        return LlmResponse(text="done", finish_reason="stop")

    events = HarnessEvents()
    runtime = AgentRuntime(client=client, modes=modes, tools=tools, events=events)
    # The runtime serving the session is registered: a step a host parks
    # records what it supplies (G-493).
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(str(directory))},
        stores={"ephemeral": "memory", "durable": "files"},
        runtime=runtime,
    )
    session = harness.for_(Participant("User", 1)).session("corpus")
    # 0.7.0 (G-387 round 18, A20): a host records the decision of every
    # pending approval while the parking send stops, before it returns. A
    # parking turn here emits no RunFinished (the reference's hook), so the
    # window is its ToolApprovalAsked, emitted once the step is written.
    window = {"approved_in_window": True, "denied_in_window": False}.get(str(row.get("supersede")))
    if window is not None:
        decided: list[bool] = []

        def in_window(event: object) -> None:
            if isinstance(event, ToolApprovalAsked) and not decided:
                decided.append(True)
                ids = pending_approval_ids(session.thread().rows())
                # AFTER the step is written: its requests are pending.
                assert ids, "the window opened before the step was written"
                for approval_id in ids:
                    decide(session, approval_id, window)

        events.listen(in_window)

    parked = runtime.send(session, "go")
    pending: list[Any] = list(parked.pending_approvals)
    # 0.9.0 (G-493): a host records the step through the session's thread,
    # one approval request per call (``apr_<call id>``). apr-0035: first an
    # answered call to ``free`` (f1, no arguments), and the step carries an
    # EXACT COPY of it first, which every reader drops.
    copied = ToolCallInput("f1", "free", {}, result_id="f1")
    if after_copy:
        session.thread().record(
            [
                {"type": "user", "content": "Free first."},
                assistant_row("", [copied]),
                tool_result_row([tool_result_entry(copied, "free ok")]),
                {"type": "user", "content": "Now echo."},
            ]
        )
    if unsupplied:
        session.thread().record(
            [
                assistant_row(
                    "",
                    [
                        *([copied] if after_copy else []),
                        *(
                            ToolCallInput(
                                call["id"], call["name"], call["args"], result_id=call["id"]
                            )
                            for call in row["calls"]
                        ),
                    ],
                    approval_requests=[
                        {
                            "approval_id": f"apr_{call['id']}",
                            "tool_call_id": call["id"],
                            "arguments_format": ARGUMENTS_AS_SENT,
                        }
                        for call in row["calls"]
                    ],
                )
            ]
        )
        pending = [
            SimpleNamespace(id=f"apr_{call['id']}", tool_call_id=call["id"])
            for call in row["calls"]
        ]
    if window is not None:
        # BEFORE the turn's post-batch re-read: the decision is in the thread
        # by the time send() returns, and the turn read it (it lists nothing
        # undecided of its own step).
        assert decided, "no decision was recorded in the window"
        assert pending_approval_ids(session.thread().rows()) == []
    turn = (
        {}
        if parked is None
        else {
            "awaiting_approval": parked.finish_reason == "awaiting_approval",
            "pending": len(pending),
            "decided_awaiting_resume": parked.decided_awaiting_resume,
            "stopped_because": parked.stopped_because,
        }
    )
    if window is not None:
        # The approvals the step issued, read from the thread: the turn lists
        # none (every one was decided in the window).
        issued = [
            request["approval_id"]
            for message in session.thread().rows()
            if message.get("type") == "assistant"
            for request in message.get("tool_approval_requests") or []
        ]
        runtime.send(session, "")
    # DECISION B (0.2.0): a row that supersedes the parked step, recorded by a
    # host (outside the run that owns the step), or a new message.
    if supersede == "assistant_tool_step":
        session.thread().record([assistant_row("", [ToolCallInput("later", "free", {})])])
    elif supersede == "assistant_text":
        session.thread().record([assistant_row("A later answer.", [])])
    elif supersede == "user":
        session.thread().record([{"type": "user", "content": "A later message."}])
    elif supersede == "user_owning_run_id":
        # A caller passing the parked step's OWN run id: still outside.
        assert parked is not None
        session.thread().record([{"type": "user", "content": "A later message."}], parked.run_id)
    elif supersede == "new_message":
        runtime.send(session, "Something else.")
    elif supersede == "new_message_failed":
        # G-404 (0.3.0): the new message's turn fails at the provider; its
        # denials and its row are one write before the request, so they stand.
        with contextlib.suppress(RuntimeError):
            runtime.send(session, "Something else.")
    elif supersede in ("altered_copy", "altered_copy_after_approval"):
        # 0.4.0 (G-387 round 15): a host records a COPY of the parked step
        # that alters each call's arguments (n + 100) and keeps the SAME
        # approval requests: an approval belongs only to the step that first
        # asked for it, so the copy asks for nothing. After the approval
        # (every pending one approved first, no resume) or before it.
        if supersede == "altered_copy_after_approval":
            for approval in pending:
                decide(session, approval.id, True)
        copy = assistant_row(
            "",
            [
                ToolCallInput(
                    call["id"], call["name"], {**call["args"], "n": call["args"]["n"] + 100}
                )
                for call in row["calls"]
            ],
            approval_requests=[
                {
                    "approval_id": approval.id,
                    "tool_call_id": approval.tool_call_id,
                    "arguments_format": ARGUMENTS_AS_SENT,
                }
                for approval in pending
            ],
        )
        copy["harness_tool_names"] = ["echo", "free"]
        session.thread().record([copy])
        if supersede == "altered_copy_after_approval":
            runtime.send(session, "")
    elif supersede in ("concurrent_user", "concurrent_text"):
        # 0.6.0 (G-387 round 17, item 1): every pending approval recorded
        # approved; WHILE the resume runs the call a host records a user row
        # (or an assistant text row); then one more turn, ``later``.
        for approval in pending:
            decide(session, approval.id, True)
        host_row: dict[str, Any] = (
            {"type": "user", "content": "A host row while the call runs."}
            if supersede == "concurrent_user"
            else assistant_row("A host note while the call runs.", [])
        )
        echo.during.append(lambda: session.thread().record([host_row]))
        runtime.send(session, "")
        runtime.send(session, "later")
    elif supersede == "host_result":
        # 0.5.0 (G-387 round 16): a host records a result for the first echo
        # call right after the park: its call has an outcome, so its approval
        # is no longer pending and a decision on it is refused.
        first = next(call for call in row["calls"] if call["name"] == "echo")
        session.thread().record(
            [
                tool_result_row(
                    [tool_result_entry(ToolCallInput(first["id"], "echo", first["args"]), "host")]
                )
            ]
        )
    elif supersede == "denied_before_run":
        # 0.8.0 (denial wins): every pending approval approved through the
        # decision path with no resume, then denied through it, still before
        # any resume; then one resume acts on the decision that stands.
        for approval in pending:
            decide(session, approval.id, True)
        for approval in pending:
            decide(session, approval.id, False)
        runtime.send(session, "")
    elif supersede == "denial_after_run":
        # 0.5.0 (G-387 round 16): every pending approval approved, one resume
        # (the calls run), then a host's raw denial of each: recorded after
        # the call ran, it is not the decision that stood.
        for approval in pending:
            decide(session, approval.id, True)
        runtime.send(session, "")
        session.thread().record(
            [
                tool_result_row(
                    [],
                    [
                        {"approval_id": approval.id, "approved": False, "reason": "Too late."}
                        for approval in pending
                    ],
                )
            ]
        )
    if unsupplied:
        # 0.9.0 (G-493): every pending approval recorded approved through the
        # decision path with no resume, echo registered, then one resume or a
        # new message.
        for approval in pending:
            decide(session, approval.id, True)
        tools.register(echo)
        runtime.send(
            session, "Something else." if supersede == "unsupplied_at_park_new_message" else ""
        )
    # SEGMENT OWNERSHIP (0.2.0, G-387 round 13b): a later step a host records
    # after the park, each echo call asking its own approval
    # (``apr_later_<k>``, k counting the step's echo calls), then ONE result
    # row a host records right after it.
    later = row.get("later")
    later_ids: list[str] = []
    if later is not None:
        requests: list[dict[str, Any]] = []
        for call in later["calls"]:
            if call["name"] == "echo":
                approval_id = f"apr_later_{len(later_ids)}"
                later_ids.append(approval_id)
                requests.append(
                    {
                        "approval_id": approval_id,
                        "tool_call_id": call["id"],
                        "arguments_format": ARGUMENTS_AS_SENT,
                    }
                )
        session.thread().record(
            [
                assistant_row(
                    "",
                    [
                        ToolCallInput(call["id"], call["name"], call["args"])
                        for call in later["calls"]
                    ],
                    approval_requests=requests,
                )
            ]
        )
        result = later["result"]
        session.thread().record(
            [
                tool_result_row(
                    [
                        tool_result_entry(
                            ToolCallInput(result["id"], result["name"], result["args"]),
                            result["result"],
                        )
                    ],
                    [
                        {"approval_id": later_ids[k], "approved": True, "reason": None}
                        for k in result["approved"]
                    ],
                )
            ]
        )
    # The later step's rounds first, while its approvals are pending, then the
    # row's rounds on the first step's approvals.
    rounds: list[tuple[list[Any], list[str]]] = [
        *((round_, later_ids) for round_ in (later or {}).get("rounds", [])),
        *((round_, [approval.id for approval in pending]) for round_ in row["rounds"]),
    ]
    refusals: list[str | None] = []
    for round_, ids in rounds:
        refused: str | None = None
        for index, approved in round_:
            kept = len(record_refusals)
            try:
                decide(session, ids[index], approved)
            except HarnessError as error:
                # A decision the harness refuses is swallowed; the round still resumes.
                if error.code != "approval_not_pending":
                    raise
                refused = refused or str(error.code)
            if len(record_refusals) > kept:
                # Refused at record time: the round's refusal, counted once.
                refused = refused or record_refusals.pop()
        refusals.append(refused)
        runtime.send(session, "")
    for _ in range((later or {}).get("resumes", 0)):
        runtime.send(session, "")

    # What the thread RECORDED for each approval the first step issued, in
    # issue order: the decision that STOOD (0.8.0: a denial before the call
    # ran revokes an approval; otherwise the first answer), or None when none
    # was recorded (0.2.0).
    answered: set[str] = set()
    for entry in session.thread().messages():
        if entry.message.get("type") != "tool_result":
            continue
        for response in entry.message.get("tool_approval_responses", []):
            answered.add(response["approval_id"])
    recorded: dict[str, bool] = {
        approval_id: decision.get("approved") is True
        for approval_id, decision in standing_decisions(session.thread().rows()).items()
        if approval_id in answered
    }
    ids = issued if window is not None else [approval.id for approval in pending]
    outcome: dict[str, Any] = {
        "approvals": len(ids),
        "free": free.count,
        "ran": sorted(ran),
        "decided": [recorded.get(approval_id) for approval_id in ids],
    }
    if "supersede" in row or later is not None:
        # The result each call of a step ended with, in call order: its first
        # result IN ITS STEP'S SEGMENT (the rows after the step and before the
        # next assistant row with tool calls), or None (G-387 round 13b).
        found = segments(session)
        # apr-0035: the parked step is the second with tool calls.
        at = 1 if after_copy else 0
        outcome["outcomes"] = segment_outcomes(row["calls"], found[at] if len(found) > at else [])
        if later is not None:
            outcome["later_outcomes"] = segment_outcomes(
                later["calls"], found[1] if len(found) > 1 else []
            )
        # The code each round of decisions was refused with, or None, the
        # later step's rounds first. Python records decisions one by one (it
        # has no batch call): a round is refused when any of its decisions is.
        # A decision refused at record time outside any round comes first.
        outcome["refusals"] = [*record_refusals, *refusals]
    if window is not None:
        outcome["turn"] = turn
    if supersede in ("concurrent_user", "concurrent_text"):
        outcome["sent"] = answers_every_call(sent)
    if unsupplied:
        # 0.9.0: per call, the answer the model was sent (the wire).
        outcome["wire_outcomes"] = [wire_answer(sent, call["id"]) for call in row["calls"]]
    if record_refusals and "refusals" not in outcome:
        # Each decision the decision API refused at record time, in order
        # (nothing stored for any of them).
        outcome["refusals"] = list(record_refusals)
    return outcome


def segments(session: Session) -> list[list[dict[str, Any]]]:
    """The tool result entries of each step's segment, oldest first: one list
    per assistant row with tool calls, in thread order."""
    found: list[list[dict[str, Any]]] = []
    for entry in session.thread().messages():
        message = entry.message
        if message.get("type") == "assistant" and message.get("tool_calls"):
            found.append([])
        elif found and message.get("type") == "tool_result":
            found[-1].extend(message.get("tool_results", []))
    return found


def segment_outcomes(
    calls: list[dict[str, Any]], entries: list[dict[str, Any]]
) -> list[str | None]:
    """The first result each call got in its segment, in call order, or None.
    An entry is a call's by exact arguments, then id and tool name, then id:
    the first call so matched with no result yet; an entry whose match
    already has one is a repeat, and an entry that matches no call counts for
    nothing (the PHP reference's reading)."""
    first: list[str | None] = [None] * len(calls)
    for entry in entries:
        args = entry.get("args") if isinstance(entry.get("args"), dict) else {}
        for level in (3, 2, 1):
            matched = [at for at, call in enumerate(calls) if _matches(call, entry, args, level)]
            if not matched:
                continue
            open_ = [at for at in matched if first[at] is None]
            if open_:
                first[open_[0]] = str(entry["result"])
            break
    return first


def _matches(call: dict[str, Any], entry: dict[str, Any], args: Any, level: int) -> bool:
    """Level 3: id, tool name and arguments; 2: id and tool name; 1: id."""
    return (
        call["id"] == entry["tool_call_id"]
        and (level < 2 or call["name"] == entry["tool_name"])
        and (level < 3 or call["args"] == args)
    )


def test_has_rows() -> None:
    assert CORPUS["cases"]


@pytest.mark.parametrize("row", CORPUS["cases"], ids=[row["id"] for row in CORPUS["cases"]])
def test_records_the_corpus_row(row: dict[str, Any], tmp_path: Path) -> None:
    assert record(row, tmp_path) == row["expected"]
