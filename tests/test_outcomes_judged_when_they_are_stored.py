"""The harness stores its own text for a call only while that is the call's outcome.

What happens while an approved call runs is made by the tool itself: another
turn continues the conversation, or a person decides. Entered at the public
seam, on file stores, with a session lock whose lease has run out. Judged on
the runs of each tool, the stored rows and what the model reads.
"""

from __future__ import annotations

from collections.abc import Callable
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
                "tools": ["pay", "report", "file"],
                "max_steps": 8,
                "requires_approval": ["pay", "report", "file"],
            }
        },
    }
)


class LapsedStore(FileSessionStore):
    """The session lock keeps nobody out; the conversation's own lock does.

    ``before`` runs once, right before the conversation is next written."""

    before: Callable[[], None] | None = None

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        if not key.endswith(":thread"):
            return callback()
        before, self.before = self.before, None
        if before is not None:
            before()
        return super().with_lock(key, callback, ttl_seconds, wait_seconds)


class Tool:
    def __init__(self, name: str) -> None:
        self.name = name
        self.ran = 0
        self.meanwhile: Callable[[], object] | None = None

    def handle(self, args: dict[str, Any]) -> Any:
        self.ran += 1
        meanwhile, self.meanwhile = self.meanwhile, None
        if meanwhile is not None:
            meanwhile()
        return f"{self.name} ran"


class Office:
    """One conversation whose step asks about ``pay`` (c1) and ``report`` (c2),
    and about ``file`` (c3) when ``third`` is set."""

    def __init__(self, directory: Path, shape: str, third: bool = False) -> None:
        self._directory, self._shape, self._third = directory, shape, third
        self.pay, self.report, self.file = Tool("pay"), Tool("report"), Tool("file")
        self.requests: list[LlmRequest] = []
        self.store = LapsedStore(str(directory))
        self.send("go")
        [step] = [row for row in self.rows() if row.get("tool_calls")]
        self.c1, self.c2, *more = (r["approval_id"] for r in step["tool_approval_requests"])
        self.c3 = more[0] if more else ""

    def session(self, store: FileSessionStore | None = None) -> Session:
        store = store or LapsedStore(str(self._directory))
        harness = PrismHarness(
            drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
        )
        session = harness.for_(Participant("User", 1)).session("support")
        return session.using_mode("office").using_provider("anthropic").using_model("m")

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if len(self.requests) == 1:
            calls = [LlmToolCall("c1", "pay", {"to": "A"}), LlmToolCall("c2", "report", {})]
            calls += [LlmToolCall("c3", "file", {})] if self._third else []
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)
        return LlmResponse(text="Done.", finish_reason="stop", structured={})

    def send(self, prompt: str, names: list[str] | None = None) -> None:
        tools = ToolRegistry().register(self.pay).register(self.report).register(self.file)
        runtime = AgentRuntime(client=self._client, modes=MODES, tools=tools)
        if self._shape == "structured":
            runtime.send_structured(self.session(self.store), prompt, SCHEMA, names)
        else:
            runtime.send(self.session(self.store), prompt, names)

    def decide(self, approval: str, approved: bool, reason: str | None = None) -> None:
        record_approval(self.session(), approval, approved, reason)

    def rows(self) -> list[dict[str, Any]]:
        return [entry.message for entry in self.session().thread().messages()]

    def stored(self, call: str) -> set[str]:
        return {
            entry["result"]
            for row in self.rows()
            for entry in row.get("tool_results") or []
            if entry["tool_call_id"] == call
        }

    def read(self, call: str, since: int = 0) -> list[str]:
        """What each request since then says of the call, once per request."""
        texts = []
        for request in self.requests[1 + since :]:
            [text] = [
                entry["result"]
                for message in request.messages
                for entry in message.get("tool_results") or []
                if entry["tool_call_id"] == call
            ]
            texts.append(text)
        return texts


@pytest.fixture(params=["text", "structured"])
def office(tmp_path: Path, request: pytest.FixtureRequest) -> Office:
    return Office(tmp_path, request.param)


@pytest.mark.parametrize("case", ["not-offered-here", "decided-meanwhile"])
def test_a_turn_begun_while_an_approved_call_runs_is_refused(office: Office, case: str) -> None:
    office.decide(office.c1, True)
    if case == "not-offered-here":
        office.decide(office.c2, True)

    def meanwhile() -> None:
        if case == "decided-meanwhile":
            office.decide(office.c2, True)
        with pytest.raises(HarnessError) as refused:
            office.send("")
        assert refused.value.code == "session_locked"
        refusals.append(refused.value.code)

    refusals: list[str] = []
    office.pay.meanwhile = meanwhile
    office.send("", ["pay"] if case == "not-offered-here" else None)
    office.send("next")

    assert refusals == ["session_locked"]
    # The turn that carries out the approvals runs the other call too, where it has its tool.
    offered = case == "decided-meanwhile"
    said = "report ran" if offered else "Not run: report is not available to this run."
    assert (office.pay.ran, office.report.ran) == (1, 1 if offered else 0)
    assert office.stored("c1") == {"pay ran"}
    assert office.stored("c2") == {said}
    # This turn's request and the next message's.
    assert office.read("c2") == [said] * 2


def test_a_call_not_offered_and_run_by_nobody_reads_as_not_run(office: Office) -> None:
    office.decide(office.c1, True)
    office.decide(office.c2, True)
    office.send("", ["pay"])
    office.send("next")

    assert (office.pay.ran, office.report.ran) == (1, 0)
    assert office.read("c2") == ["Not run: report is not available to this run."] * 2


def test_an_approval_given_while_another_call_runs_runs_its_call_once(office: Office) -> None:
    office.decide(office.c1, True)
    office.pay.meanwhile = lambda: office.decide(office.c2, True)
    office.send("")
    office.send("")
    office.send("next")

    assert (office.pay.ran, office.report.ran) == (1, 1)
    assert office.stored("c2") == {"report ran"}
    assert "No approval response provided" not in office.read("c2")
    assert office.read("c2")[-1] == "report ran"


@pytest.mark.parametrize("last", [True, False], ids=["then-a-yes", "then-a-no"])
@pytest.mark.parametrize("shape", ["text", "structured"])
def test_decisions_given_in_two_rounds_in_a_row_are_each_acted_on_once(
    tmp_path: Path, shape: str, last: bool
) -> None:
    office = Office(tmp_path, shape, third=True)
    office.decide(office.c1, True)
    office.pay.meanwhile = lambda: office.decide(office.c2, True)
    office.report.meanwhile = lambda: office.decide(office.c3, last, None if last else "No filing.")
    office.send("")

    # One turn ended all three, and asked the model once.
    assert len(office.requests) == 2
    office.send("next")
    outcome = "file ran" if last else "No filing."
    assert (office.pay.ran, office.report.ran, office.file.ran) == (1, 1, int(last))
    assert [office.stored(call) for call in ("c1", "c2", "c3")] == [
        {"pay ran"},
        {"report ran"},
        {outcome},
    ]
    assert office.read("c3") == [outcome] * 2


@pytest.mark.parametrize("shape", ["text", "structured"])
def test_a_call_nobody_decided_stays_open_while_a_decision_given_meanwhile_is_acted_on(
    tmp_path: Path, shape: str
) -> None:
    office = Office(tmp_path, shape, third=True)
    office.decide(office.c1, True)
    office.pay.meanwhile = lambda: office.decide(office.c2, True)
    while_report_runs: list[set[str]] = []
    office.report.meanwhile = lambda: while_report_runs.append(office.stored("c3"))
    office.send("")
    office.send("next")

    assert (office.pay.ran, office.report.ran, office.file.ran) == (1, 1, 0)
    assert while_report_runs == [set()]
    assert office.stored("c3") == {"No approval response provided"}
    assert office.read("c3") == ["No approval response provided"] * 2


def test_a_denial_given_while_another_call_runs_keeps_its_reason(office: Office) -> None:
    office.decide(office.c1, True)
    office.pay.meanwhile = lambda: office.decide(office.c2, False, "Too expensive.")
    office.send("")
    office.send("next")

    assert (office.pay.ran, office.report.ran) == (1, 0)
    assert office.stored("c2") == {"Too expensive."}
    assert office.read("c2")[-1] == "Too expensive."


A_STEP = {
    "type": "assistant",
    "content": "",
    "tool_calls": [{"id": "x1", "name": "note", "arguments": {}}],
}


@pytest.mark.parametrize(
    "written",
    [{"type": "user", "content": "Something else."}, A_STEP],
    ids=["a-message", "a-step"],
)
@pytest.mark.parametrize("reason", ["Too expensive.", None], ids=["a-reason", "no-answer"])
def test_a_call_keeps_its_outcome_when_the_application_writes_while_another_runs(
    office: Office, reason: str | None, written: dict[str, Any]
) -> None:
    office.decide(office.c1, True)
    if reason:
        office.decide(office.c2, False, reason)
    office.pay.meanwhile = lambda: office.session().thread().record([written])
    office.send("")
    office.send("next")

    outcome = reason or "No approval response provided"
    assert (office.pay.ran, office.report.ran) == (1, 0)
    assert (office.stored("c1"), office.stored("c2")) == ({"pay ran"}, {outcome})
    assert office.read("c2") == [outcome] * 2


def test_a_call_nobody_decided_reads_that_no_approval_came(office: Office) -> None:
    office.decide(office.c1, True)
    office.send("")
    office.send("next")

    assert (office.pay.ran, office.report.ran) == (1, 0)
    assert office.read("c2") == ["No approval response provided"] * 2


def test_a_result_recorded_right_before_a_replaced_step_is_answered_stays(office: Office) -> None:
    app = office.session()
    app.thread().record([{"type": "user", "content": "Something else."}])

    def result() -> None:
        entry = {"tool_call_id": "c2", "tool_name": "report", "args": {}, "result": "by the app"}
        app.thread().record([{"type": "tool_result", "tool_results": [entry]}])

    office.store.before = result
    office.send("next")
    office.send("more")

    assert (office.pay.ran, office.report.ran) == (0, 0)
    assert office.stored("c1") == {"Tool call was not run because a later step replaced it"}
    assert office.stored("c2") == {"by the app"}
    assert office.read("c2") == ["by the app"] * 2


def record_for_report(office: Office, args: dict[str, Any]) -> None:
    """The application records a result for ``report`` (c2)."""
    entry = {"tool_call_id": "c2", "tool_name": "report", "args": args, "result": "by the app"}
    office.session().thread().record([{"type": "tool_result", "tool_results": [entry]}])


@pytest.mark.parametrize("args", [{}, {"to": "B"}], ids=["its-arguments", "others"])
@pytest.mark.parametrize("reason", ["Too expensive.", None], ids=["a-reason", "no-reason"])
def test_a_refusal_is_stored_when_the_application_records_a_result_while_another_call_runs(
    office: Office, reason: str | None, args: dict[str, Any]
) -> None:
    office.decide(office.c1, True)
    office.decide(office.c2, False, reason)
    office.pay.meanwhile = lambda: record_for_report(office, args)
    office.send("")
    office.send("next")

    refusal = reason or "User denied tool execution"
    assert (office.pay.ran, office.report.ran) == (1, 0)
    assert (office.stored("c1"), office.stored("c2")) == ({"pay ran"}, {"by the app", refusal})
    assert office.read("c1") == ["pay ran"] * 2
    assert office.read("c2") == [refusal] * 2


def test_a_result_recorded_for_an_approved_call_while_another_runs_is_its_own(
    office: Office,
) -> None:
    office.decide(office.c1, True)
    office.decide(office.c2, True)
    office.pay.meanwhile = lambda: record_for_report(office, {})
    office.send("")
    office.send("next")

    assert (office.pay.ran, office.report.ran) == (1, 0)
    assert office.stored("c2") == {"by the app"}
    assert office.read("c2") == ["by the app"] * 2


class Gone(BaseException):
    """The process ends while a tool runs."""


def test_a_call_that_started_before_the_no_keeps_the_result_recorded_then(office: Office) -> None:
    def ends() -> None:
        raise Gone

    office.decide(office.c2, True)
    office.report.meanwhile = ends
    with pytest.raises(Gone):
        office.send("")
    office.decide(office.c1, True)
    no = {"approval_id": office.c2, "approved": False, "reason": "Too expensive."}
    office.session().thread().record([{"type": "tool_result", "tool_approval_responses": [no]}])
    office.pay.meanwhile = lambda: record_for_report(office, {})
    office.send("")
    office.send("next")

    assert (office.pay.ran, office.report.ran) == (1, 1)
    assert (office.stored("c1"), office.stored("c2")) == ({"pay ran"}, {"by the app"})
    assert office.read("c2") == ["by the app"] * 2
