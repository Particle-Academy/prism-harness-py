"""An approval of a call without an id is for that call.

Entered at the public seam, on file stores. The model is scripted. Judged on
the arguments each run of the tool received, the stored rows and what the
model reads.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, TypeVar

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
    PendingApproval,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)

T = TypeVar("T")
SCHEMA = {"type": "object", "properties": {}, "required": []}
MODES = ModeRegistry(
    {
        "default": "office",
        "modes": {
            "office": {
                "system_prompt": "Careful.",
                "tools": ["pay"],
                "max_steps": 8,
                "requires_approval": ["pay"],
            }
        },
    }
)
FIRST = {"to": "A", "amount": 1}
SHAPES = ["text", "structured"]
CUT_OFF = '{"to": "A", "amou'
UNREADABLE = "Not run: the arguments for pay are not a JSON object."
SECOND = [pytest.param(FIRST, id="same-arguments"), pytest.param({"to": "B"}, id="others")]


class Gone(BaseException):
    """The process ends while the tool runs."""


class LapsedStore(FileSessionStore):
    """The session lock keeps nobody out; the conversation's own lock does.

    ``before`` runs once, right before the conversation is written for the
    time after ``writes`` others."""

    before: Callable[[], None] | None = None
    writes = 0

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        if not key.endswith(":thread"):
            return callback()
        if self.before is not None and self.writes == 0:
            before, self.before = self.before, None
            before()
        self.writes -= 1
        return super().with_lock(key, callback, ttl_seconds, wait_seconds)


class Pay:
    name = "pay"

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        self.ends = False

    def handle(self, args: dict[str, Any]) -> Any:
        self.received.append(args)
        if self.ends:
            raise Gone
        return f"paid {len(self.received)}"


class Office:
    """One conversation. Each reply of the model is one call of ``pay`` with the
    id ``own`` (none), and the next of ``asks``, until none is left."""

    def __init__(self, directory: Path, shape: str, *asks: Any, own: str = "") -> None:
        self._own = own
        self.directory, self._shape, self._asks = directory, shape, list(asks)
        self.pay = Pay()
        self.requests: list[LlmRequest] = []
        self.store = LapsedStore(str(directory))

    def _session(self, store: FileSessionStore | None = None) -> Session:
        store = store or LapsedStore(str(self.directory))
        harness = PrismHarness(
            drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
        )
        session = harness.for_(Participant("User", 1)).session("support")
        return session.using_mode("office").using_provider("anthropic").using_model("m")

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if self._asks:
            call = LlmToolCall(self._own, "pay", self._asks.pop(0))
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])
        return LlmResponse(text="Done.", finish_reason="stop", structured={})

    def send(self, prompt: str, store: LapsedStore | None = None) -> list[PendingApproval]:
        """Continues the conversation; returns what the person is asked."""
        runtime = AgentRuntime(
            client=self._client, modes=MODES, tools=ToolRegistry().register(self.pay)
        )
        session = self._session(store or self.store)
        if self._shape == "structured":
            return runtime.send_structured(session, prompt, SCHEMA).pending_approvals
        return runtime.send(session, prompt).pending_approvals

    def decide(self, asked: PendingApproval, approved: bool, reason: str | None = None) -> None:
        record_approval(self._session(), asked.id, approved, reason)

    def record(self, *rows: dict[str, Any]) -> None:
        self._session().thread().record(list(rows))

    def results(self) -> list[str]:
        return [
            entry["result"]
            for stored in self._session().thread().messages()
            for entry in stored.message.get("tool_results") or []
        ]

    def read(self) -> list[str]:
        """The results in the last request."""
        return [
            entry["result"]
            for message in self.requests[-1].messages
            for entry in message.get("tool_results") or []
        ]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("second", SECOND)
def test_an_approval_is_not_for_the_call_of_an_earlier_step(
    tmp_path: Path, shape: str, second: dict[str, Any]
) -> None:
    office = Office(tmp_path, shape, FIRST, second)
    office.send("go")
    [asked] = office.send("")
    assert office.pay.received == []

    office.decide(asked, True)
    office.send("")
    office.send("more")

    assert office.pay.received == [second]
    assert office.read() == ["No approval response provided", "paid 1"]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("second", SECOND)
def test_an_approval_is_not_for_the_call_of_a_later_step(
    tmp_path: Path, shape: str, second: dict[str, Any]
) -> None:
    office = Office(tmp_path, shape, FIRST, second)
    [asked] = office.send("go")
    office.decide(asked, True)
    [later] = office.send("")
    assert later.id != asked.id
    assert office.pay.received == [FIRST]

    office.send("")
    office.send("more")

    assert office.pay.received == [FIRST]
    assert office.read() == ["paid 1", "No approval response provided"]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("second", SECOND)
def test_a_late_approval_is_not_for_the_call_that_waits_now(
    tmp_path: Path, shape: str, second: dict[str, Any]
) -> None:
    office = Office(tmp_path, shape, FIRST, second)
    [asked] = office.send("go")
    [waiting] = office.send("")
    assert waiting.id != asked.id

    # Whether the late decision is taken or refused, it is for no other call.
    with suppress(HarnessError):
        office.decide(asked, True)
    office.send("")
    office.send("more")

    assert office.pay.received == []
    assert office.read() == ["No approval response provided"] * 2


@pytest.mark.parametrize("shape", SHAPES)
def test_the_tool_receives_the_arguments_the_person_was_shown(tmp_path: Path, shape: str) -> None:
    arguments = {"to": "Zoë \u4f60", "lines": [{"amount": 10.5, "n": 3}, None, True, ""], "": {}}
    office = Office(tmp_path, shape, arguments)
    [asked] = office.send("go")
    assert dict(asked.arguments) == arguments

    office.decide(asked, True)
    office.send("")

    assert office.pay.received == [arguments]


@pytest.mark.parametrize("shape", SHAPES)
def test_an_approved_call_runs_once_in_later_sends(tmp_path: Path, shape: str) -> None:
    office = Office(tmp_path, shape, FIRST)
    [asked] = office.send("go")
    office.decide(asked, True)
    for prompt in ("", "", "more"):
        office.send(prompt)

    assert office.pay.received == [FIRST]
    assert office.read() == ["paid 1"]


@pytest.mark.parametrize("shape", SHAPES)
def test_an_approved_call_runs_once_when_another_send_comes_first(
    tmp_path: Path, shape: str
) -> None:
    refused = 0
    for writes in range(20):
        office = Office(tmp_path / str(writes), shape, FIRST)
        [asked] = office.send("go")
        office.decide(asked, True)
        ran: list[int] = []

        def another(office: Office = office, ran: list[int] = ran) -> None:
            nonlocal refused
            ran.append(len(office.pay.received))
            try:
                office.send("", LapsedStore(str(office.directory)))
            except HarnessError as error:
                assert error.code == "session_locked"
                refused += 1
            ran.append(len(office.pay.received))

        office.store.before, office.store.writes = another, writes
        office.send("")
        office.store.before = None
        office.send("more")

        assert office.pay.received == [FIRST]
        assert office.read() == ["paid 1"]
        if not ran:
            break
        # The other send starts nothing: the call is for the send that carries it out.
        assert ran[0] == ran[1]
    # Each write of the send had another send right before it, and one that came while
    # this send carried out the approval was refused.
    assert ran == []
    assert refused >= 1


@pytest.mark.parametrize("shape", SHAPES)
def test_an_approved_call_that_started_does_not_start_again(tmp_path: Path, shape: str) -> None:
    office = Office(tmp_path, shape, FIRST)
    [asked] = office.send("go")
    office.decide(asked, True)
    office.pay.ends = True
    with pytest.raises(Gone):
        office.send("")
    office.pay.ends = False
    office.send("")
    office.send("more")

    assert office.pay.received == [FIRST]
    [text] = office.read()
    assert text.endswith("it may have run")


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("reason", [None, "Too expensive."], ids=["plain", "with-a-reason"])
def test_a_denied_call_does_not_run_and_the_model_reads_why(
    tmp_path: Path, shape: str, reason: str | None
) -> None:
    office = Office(tmp_path, shape, FIRST)
    [asked] = office.send("go")
    office.decide(asked, False, reason)
    office.send("")
    office.send("more")

    text = reason or "User denied tool execution"
    assert office.pay.received == []
    assert office.results() == [text]
    assert office.read() == [text]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("own", ["", "c1"], ids=["no-id", "an-id-used-again"])
def test_an_approved_call_runs_after_an_earlier_one_whose_arguments_could_not_be_read(
    tmp_path: Path, shape: str, own: str
) -> None:
    office = Office(tmp_path, shape, CUT_OFF, FIRST, own=own)
    [asked] = office.send("go")
    assert dict(asked.arguments) == FIRST

    office.decide(asked, True)
    office.send("")
    office.send("more")

    assert office.pay.received == [FIRST]
    assert office.read() == [UNREADABLE, "paid 1"]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("own", ["", "c1"], ids=["no-id", "with-an-id"])
def test_a_call_whose_arguments_cannot_be_read_does_not_run_when_approved(
    tmp_path: Path, shape: str, own: str
) -> None:
    """The step is stored with a question for each call, as an application's own step is."""
    office = Office(tmp_path, shape)
    calls = [(own, CUT_OFF, "apr_1"), ("c2", FIRST, "apr_2")]
    office.record(
        {"type": "user", "content": "go"},
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": i, "name": "pay", "arguments": a} for i, a, _ in calls],
            "tool_approval_requests": [
                {"approval_id": approval, "tool_call_id": i, "arguments_format": 1}
                for i, _, approval in calls
            ],
            "harness_tool_names": ["pay"],
        },
    )
    for _, _, approval in calls:
        office.decide(PendingApproval(approval, "pay", {}, ""), True)
    office.send("")
    office.send("more")

    assert office.pay.received == [FIRST]
    # Each text by the id its call has in the request: the order says nothing.
    messages = office.requests[-1].messages
    [ids] = [[c["id"] for c in m["tool_calls"]] for m in messages if m.get("tool_calls")]
    read = {e["tool_call_id"]: e["result"] for m in messages for e in m.get("tool_results") or []}
    assert len(office.read()) == len(ids) == len(set(ids)) == 2
    assert sorted(read) == sorted(ids)
    assert read[ids[0]].endswith("it may have run")
    assert read[ids[1]] == "paid 1"
