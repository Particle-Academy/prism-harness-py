"""A stored call without an id goes on in the conversation.

Providers pair a result with its call by id. A call stored with an empty id,
and the result that answers it, are sent under an id made for the request:
the same in every later request, nine letters and digits (which every
provider accepts), and no other id of the conversation. The store is not
changed. An empty result id is sent as the call's own id.

The model is scripted. Judged on the run counts, the stored rows and the
request, which the installed prism-ai-core then maps for each of its formats.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.mistral.maps import map_messages as mistral_map
from prism.providers.openai.chat_completions import map_chat_messages
from prism.providers.openai.maps import map_messages as openai_map
from prism.value_objects import ToolCall
from prism.value_objects.messages import AssistantMessage, SystemMessage, message_from_dict
from test_runtime import GUARDED, CountingTool, a_session
from written_by_0_5_5 import a_step

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING

MAY_HAVE_RUN = "Tool call has no stored result, it may have run"
REPEATED = "Tool call was not run because another call in this step has the same id"
UNCLEAR = (
    "Not run: this call has more than one question, so it is not clear which answer belongs to it."
)
GIVEN = re.compile(r"[A-Za-z0-9]{9}")
EMPTY = ["", "\u200b"]


def again(tool: str) -> str:
    return (
        "Not run: this step has more than one call without an id. "
        f"Call {tool} again, in a reply of its own."
    )


class Gone(BaseException):
    """The process ends while the tool runs."""


class Ending(CountingTool):
    def handle(self, args: dict[str, Any]) -> Any:
        super().handle(args)
        raise Gone


class Talk:
    """A conversation whose first answer holds ``calls``: ``echo`` asks, ``shout`` does not."""

    def __init__(
        self,
        *calls: LlmToolCall,
        content: dict[str, Any] | None = None,
        echo: Callable[[str, dict[str, int]], CountingTool] = CountingTool,
    ) -> None:
        self.ran: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.session: Session = a_session("guarded")
        self._calls, self._content = list(calls), content
        tools = ToolRegistry().register(echo("echo", self.ran))
        self._runtime = AgentRuntime(
            client=self._client,
            modes=GUARDED,
            tools=tools.register(CountingTool("shout", self.ran)),
        )

        #: The requests before the step was there.
        self._before = 1

    @classmethod
    def of_0_5_5(
        cls, *calls: LlmToolCall, content: dict[str, Any] | None = None, told_again: int = 0
    ) -> Talk:
        """A conversation that version 0.5.5 stored up to the same step. The last
        ``told_again`` calls repeat one of the step, which ran once."""
        talk = cls()
        talk._before = 0
        a_step(talk.session, calls, content=content, told_again=told_again)
        return talk

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(deepcopy(request))
        if self._calls:
            calls, self._calls = self._calls, []
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=calls,
                additional_content=self._content or {},
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    def rows(self) -> list[dict[str, Any]]:
        return deepcopy([entry.message for entry in self.session.thread().messages()])

    def send(self, prompt: str) -> None:
        before = self.rows()
        self._runtime.send(self.session, prompt)
        assert self.rows()[: len(before)] == before

    def decide(self, approved: bool, reason: str | None = None) -> None:
        [step] = [row for row in self.rows() if row.get("tool_approval_requests")]
        for request in step["tool_approval_requests"]:
            record_approval(self.session, request["approval_id"], approved, reason)

    def goes_on(self, *texts: str) -> list[str]:
        """Every request since the step is one each provider format takes, with
        these results under the ids of these calls. Returns those ids."""
        self.send("next")
        self.send("more")
        asked: list[list[str]] = []
        for request in self.requests[self._before :]:
            calls = [c for m in request.messages for c in m.get("tool_calls") or []]
            entries = [e for m in request.messages for e in m.get("tool_results") or []]
            ids = [call["id"] for call in calls]
            assert len(set(ids)) == len(ids)
            assert [(e["tool_call_id"], e["tool_name"], e["result"]) for e in entries] == [
                (call["id"], call["name"], text) for call, text in zip(calls, texts, strict=True)
            ]
            in_every_format(request, ids, list(texts))
            asked.append(ids)
        assert len(asked) >= 2
        assert all(ids == asked[0] for ids in asked)
        return asked[0]


def in_every_format(request: LlmRequest, ids: list[str], texts: list[str]) -> None:
    """The bodies prism-ai-core builds pair each result with its call."""
    messages = [message_from_dict(m) for m in deepcopy(request.messages)]
    talk = [m for m in messages if not isinstance(m, SystemMessage)]
    blocks = [
        block
        for message in anthropic_map(talk)
        if isinstance(message["content"], list)
        for block in message["content"]
    ]
    assert [b["id"] for b in blocks if b["type"] == "tool_use"] == ids
    assert [(b["tool_use_id"], b["content"]) for b in blocks if b["type"] == "tool_result"] == list(
        zip(ids, texts, strict=True)
    )
    for body in (mistral_map(messages, []), map_chat_messages(messages, [])):
        assert [c["id"] for m in body for c in m.get("tool_calls") or []] == ids
        assert [(m["tool_call_id"], m["content"]) for m in body if m["role"] == "tool"] == list(
            zip(ids, texts, strict=True)
        )
    items = openai_map(messages)
    assert [i["output"] for i in items if i.get("type") == "function_call_output"] == texts


@pytest.mark.parametrize("empty", EMPTY, ids=["no-characters", "no-visible-character"])
@pytest.mark.parametrize("answer", ["none", "yes", "no", "no-with-a-reason"])
def test_a_question_about_a_call_without_an_id(empty: str, answer: str) -> None:
    talk = Talk(LlmToolCall(empty, "echo", {"value": "a"}))
    talk.send("go")
    if answer != "none":
        talk.decide(answer == "yes", "Too expensive." if answer == "no-with-a-reason" else None)
    talk.send("")

    text = {
        "none": "No approval response provided",
        "yes": "echo:a",
        "no": "User denied tool execution",
        "no-with-a-reason": "Too expensive.",
    }[answer]
    [given] = talk.goes_on(text)
    assert GIVEN.fullmatch(given)
    assert talk.ran == ({"echo": 1} if answer == "yes" else {})


def test_a_call_without_an_id_that_ran_with_no_question() -> None:
    talk = Talk(LlmToolCall("", "shout", {"value": "a"}))
    talk.send("go")

    [given] = talk.goes_on("shout:a")
    assert GIVEN.fullmatch(given)
    assert talk.ran == {"shout": 1}


def test_a_call_without_an_id_whose_start_is_stored_and_no_result() -> None:
    talk = Talk(LlmToolCall("", "echo", {"value": "a"}), echo=Ending)
    talk.send("go")
    talk.decide(True)
    with pytest.raises(Gone):
        talk.send("")

    [given] = talk.goes_on(MAY_HAVE_RUN)
    assert GIVEN.fullmatch(given)
    assert talk.ran == {"echo": 1}


@pytest.mark.parametrize("values", [("a", "b"), ("b", "a"), ("a", "a")])
def test_two_calls_without_an_id_keep_their_own_results(values: tuple[str, str]) -> None:
    talk = Talk(*(LlmToolCall("", "shout", {"value": value}) for value in values))
    talk.send("go")

    given = talk.goes_on(*(f"shout:{value}" for value in values))
    assert all(GIVEN.fullmatch(one) for one in given)
    assert talk.ran == {"shout": 2}


def nobody_is_asked(talk: Talk) -> bool:
    return not any(row.get("tool_approval_requests") for row in talk.rows())


@pytest.mark.parametrize("ids", [("", ""), ("", "\u200b")], ids=["same", "different"])
def test_nobody_is_asked_about_two_calls_without_an_id(ids: tuple[str, str]) -> None:
    talk = Talk(*(LlmToolCall(i, "echo", {"value": v}) for i, v in zip(ids, "ab", strict=True)))
    talk.send("go")

    assert nobody_is_asked(talk)
    given = talk.goes_on(again("echo"), again("echo"))
    assert all(GIVEN.fullmatch(one) for one in given)
    assert talk.ran == {}


@pytest.mark.parametrize("gated_first", [True, False], ids=["gated-first", "free-first"])
def test_the_result_stays_with_the_call_that_ran(gated_first: bool) -> None:
    calls = [LlmToolCall("", "echo", {"value": "a"}), LlmToolCall("", "shout", {"value": "b"})]
    texts = [again("echo"), "shout:b"]
    talk = Talk(*(calls if gated_first else calls[::-1]))
    talk.send("go")

    assert nobody_is_asked(talk)
    given = talk.goes_on(*(texts if gated_first else texts[::-1]))
    assert all(GIVEN.fullmatch(one) for one in given)
    assert talk.ran == {"shout": 1}


def test_calls_with_an_id_beside_two_without_one() -> None:
    talk = Talk(
        LlmToolCall("c1", "echo", {"value": "a"}),
        LlmToolCall("", "shout", {"value": "b"}),
        LlmToolCall("c3", "shout", {"value": "c"}),
        LlmToolCall("", "shout", {"value": "d"}),
    )
    talk.send("go")

    assert nobody_is_asked(talk)
    first, _, third, _ = talk.goes_on(again("echo"), "shout:b", "shout:c", "shout:d")
    assert (first, third) == ("c1", "c3")
    assert talk.ran == {"shout": 3}


def waiting(
    talk: Talk, *ids: str, harness: bool = True, questions: int = 1, stored: str = "empty"
) -> None:
    """The step as 0.5.4 stored it: every call of ``echo`` was asked about.

    ``stored`` is how an empty id stands in the row: as it is, as null, or not at all.
    """
    step: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "name": "echo",
                "arguments": {"value": str(at)},
                "result_id": None,
                "reasoning_id": None,
                "reasoning_summary": None,
            }
            for at, call_id in enumerate(ids)
        ],
        "additional_content": {},
        "tool_approval_requests": [
            {"approval_id": f"apr_{at:032x}", "tool_call_id": call_id, "arguments_format": 1}
            for at, call_id in enumerate(ids * questions)
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    named = [(call, "id") for call in step["tool_calls"]]
    named += [(request, "tool_call_id") for request in step["tool_approval_requests"]]
    for entry, key in named if stored != "empty" else []:
        assert entry.pop(key) == ""
        if stored == "null":
            entry[key] = None
    rows: list[dict[str, Any]] = [{"type": "user", "content": "go"}, step]
    if harness:
        talk.session.thread().record(rows, "run_1", _HARNESS_RECORDING)
    else:
        talk.session.thread().record(rows)


def answer(talk: Talk, *answers: str) -> None:
    """``yes``, ``none``, ``no``, or ``no `` and the reason."""
    for at, given in enumerate(answers):
        if given != "none":
            reason = given.removeprefix("no ") if given.startswith("no ") else None
            record_approval(talk.session, f"apr_{at:032x}", given == "yes", reason)


STORED = pytest.mark.parametrize("stored", ["empty", "null", "missing"])


def refused(reason: str) -> str:
    return f"Not run: the person refused a call in this step. Their reason: {reason}"


@pytest.mark.parametrize(
    ("answers", "text"),
    [
        (("yes", "yes"), again("echo")),
        (("yes", "none"), again("echo")),
        (("none", "none"), again("echo")),
        (("yes", "no"), REPEATED),
        (("no", "yes"), REPEATED),
        (("no", "none"), REPEATED),
        (("no", "no"), REPEATED),
        (("no Too expensive.", "yes"), refused("Too expensive.")),
        (("yes", "no Too expensive."), refused("Too expensive.")),
        (("no Too expensive.", "none"), refused("Too expensive.")),
        (("no Too expensive.", "no"), refused("Too expensive.")),
        (("no Too expensive.", "no Too expensive."), refused("Too expensive.")),
        (
            ("no Too expensive.", "no Wrong account."),
            "Not run: the person refused calls in this step. Their reasons: "
            + "Too expensive.; Wrong account.",
        ),
        (("no One.\nTwo.", "yes"), refused("One.\nTwo.")),
        (("no " + "long " * 4000, "yes"), refused("long " * 4000)),
    ],
    ids=lambda value: "-".join(part[:22] for part in value) if isinstance(value, tuple) else "",
)
@STORED
def test_two_questions_already_open_about_calls_without_an_id(
    answers: tuple[str, ...], text: str, stored: str
) -> None:
    talk = Talk()
    waiting(talk, "", "", stored=stored)
    answer(talk, *answers)
    talk.requests = [LlmRequest(system_prompt="", messages=[], tools=[], provider="", model="")]

    given = talk.goes_on(text, text)
    assert all(GIVEN.fullmatch(one) for one in given)
    assert talk.ran == {}


def test_an_open_question_about_a_call_with_an_id_beside_two_without_one() -> None:
    talk = Talk()
    waiting(talk, "", "c2", "")
    answer(talk, "yes", "yes", "yes")
    talk.requests = [LlmRequest(system_prompt="", messages=[], tools=[], provider="", model="")]

    _, kept, _ = talk.goes_on(again("echo"), REPEATED, again("echo"))
    assert kept == "c2"
    assert talk.ran == {}


@pytest.mark.parametrize("late", [False, True], ids=["before-the-step", "after-the-step"])
def test_a_no_about_an_earlier_step_does_not_change_the_text(late: bool) -> None:
    talk = Talk(LlmToolCall("c0", "echo", {"value": "first"}))
    talk.send("go")
    if not late:
        talk.decide(False, "Too expensive.")
    waiting(talk, "", "")
    if late:
        [earlier, _] = [row for row in talk.rows() if row.get("tool_approval_requests")]
        [request] = earlier["tool_approval_requests"]
        record_approval(talk.session, request["approval_id"], False, "Too expensive.")
    answer(talk, "yes", "yes")
    talk.requests = talk.requests[:1]

    assert talk.goes_on("Too expensive.", again("echo"), again("echo"))[0] == "c0"
    assert talk.ran == {}


@pytest.mark.parametrize("given", ["yes", "none"])
@STORED
def test_two_calls_without_an_id_in_a_step_the_application_recorded(
    given: str, stored: str
) -> None:
    talk = Talk()
    waiting(talk, "", "", harness=False, stored=stored)
    answer(talk, given, given)
    talk.requests = [LlmRequest(system_prompt="", messages=[], tools=[], provider="", model="")]

    talk.goes_on(MAY_HAVE_RUN, MAY_HAVE_RUN)
    assert talk.ran == {}


@pytest.mark.parametrize("harness", [True, False], ids=["by-the-harness", "by-the-application"])
@pytest.mark.parametrize("own", ["", "c1"], ids=["no-id", "with-an-id"])
@pytest.mark.parametrize("answers", [(False, True), (True, False), (True, True), (True, None)])
def test_two_questions_about_one_call_run_nothing(
    answers: tuple[bool, bool | None], own: str, harness: bool
) -> None:
    talk = Talk()
    waiting(talk, own, harness=harness, questions=2)
    for at, approved in enumerate(answers):
        if approved is not None:
            record_approval(talk.session, f"apr_{at:032x}", approved)
    talk.send("")
    talk.send("")
    talk.send("next")

    assert talk.ran == {}
    [result] = [e for m in talk.requests[-1].messages for e in m.get("tool_results") or []]
    assert result["result"] == (UNCLEAR if harness else MAY_HAVE_RUN)


#: Whether this core sends a call that has no result id under the call's own id.
OWN_ID_SENT = (
    next(
        item["call_id"]
        for item in openai_map(
            [AssistantMessage(content="", tool_calls=[ToolCall("c1", "echo", {"value": "a"})])]
        )
        if item.get("type") == "function_call"
    )
    == "c1"
)


def read(request: LlmRequest) -> tuple[list[tuple[Any, str | None]], list[str]]:
    """The value of each call and the result it reads, in order, and all that is
    wrong with the request, also in the bodies prism-ai-core builds: a call
    needs one result in the row right after its step, and no result is left."""
    wrong: list[str] = []
    names: list[str] = []
    texts: dict[str, str] = {}
    found: list[tuple[Any, str | None]] = []
    for at, message in enumerate(request.messages):
        calls = message.get("tool_calls") or []
        if not calls:
            continue
        after = request.messages[at + 1] if at + 1 < len(request.messages) else {}
        beside = [(e["tool_call_id"], e["result"]) for e in after.get("tool_results") or []]
        ids = [call["id"] for call in calls]
        if sorted(ids) != sorted(name for name, _ in beside):
            wrong.append(f"step {ids} has the results {beside}")
        texts |= dict(beside)
        names += ids
        found += [(call["arguments"].get("value"), dict(beside).get(call["id"])) for call in calls]
    results = [e for m in request.messages for e in m.get("tool_results") or []]
    if len(set(names)) != len(names) or not all(GIVEN.fullmatch(name) for name in names):
        wrong.append(f"ids {names}")
    if len(results) != len(names):
        wrong.append(f"{len(results)} results for {len(names)} calls")

    messages = [message_from_dict(m) for m in deepcopy(request.messages)]
    body = anthropic_map([m for m in messages if not isinstance(m, SystemMessage)])
    blocks = [m["content"] if isinstance(m["content"], list) else [] for m in body]
    for at, content in enumerate(blocks):
        used = sorted(b["id"] for b in content if b["type"] == "tool_use")
        answers = blocks[at + 1] if used and at + 1 < len(blocks) else []
        if used and used != sorted(b["tool_use_id"] for b in answers if b["type"] == "tool_result"):
            wrong.append(f"anthropic: {used} has {answers}")
    sent = [b for content in blocks for b in content if b["type"] == "tool_result"]
    if any(texts.get(b["tool_use_id"], "none") not in str(b["content"]) for b in sent):
        wrong.append(f"anthropic: {sent}")
    for kind, chat in (
        ("mistral", mistral_map(messages, [])),
        ("chat", map_chat_messages(messages, [])),
    ):
        for at, message in enumerate(chat):
            used = sorted(c["id"] for c in message.get("tool_calls") or [])
            after_it = chat[at + 1 : at + 1 + len(used)]
            if used != sorted(str(m.get("tool_call_id")) for m in after_it):
                wrong.append(f"{kind}: {used} has {after_it}")
        tools = {m["tool_call_id"]: m["content"] for m in chat if m["role"] == "tool"}
        if tools != texts:
            wrong.append(f"{kind}: {tools}")
    items = openai_map(messages)
    called = [i["call_id"] for i in items if i.get("type") == "function_call"]
    outputs = [i for i in items if i.get("type") == "function_call_output"]
    if len(called) != len(names) or sorted(i["output"] for i in outputs) != sorted(texts.values()):
        wrong.append(f"responses: {len(called)} calls, {outputs}")
    if OWN_ID_SENT and (called != names or {i["call_id"]: i["output"] for i in outputs} != texts):
        wrong.append(f"responses: {called}, {outputs}")
    return found, wrong


def rows_of(conversation: str) -> list[dict[str, Any]]:
    """``S0,1`` is a step with these two calls without an id, ``R1`` a row with
    the result of call 1, ``R-`` one without arguments, ``U`` and ``A`` words.
    A result ending in ``!`` names another tool, in ``?`` none, and one ending
    in ``'`` is a second text for its call."""
    rows: list[dict[str, Any]] = [{"type": "user", "content": "go"}]
    for part in conversation.split():
        values = part[1:].split(",")
        if part[0] == "S":
            calls = [{"id": "", "name": "echo", "arguments": {"value": v}} for v in values]
            rows.append({"type": "assistant", "content": "", "tool_calls": calls})
        elif part[0] == "R":
            results = [
                {
                    "tool_call_id": "",
                    "tool_name": {"!": "shout", "?": ""}.get(v[-1], "echo"),
                    "args": {} if v[0] == "-" else {"value": v[0]},
                    "result": f"paid {v}",
                }
                for v in values
            ]
            rows.append({"type": "tool_result", "tool_results": results})
        else:
            words = {"type": "user" if part == "U" else "assistant", "content": "In between."}
            rows.append(words)
    return rows


@pytest.mark.parametrize(
    ("conversation", "not_known", "other"),
    [
        ("S0,1 R0,1 U", "", {}),
        ("S0 U R0", "", {}),
        ("S0,1 U R0,1", "", {}),
        ("S0,1 A R0,1", "", {}),
        ("S0,1 U R1,0", "", {}),
        ("S0,1 U R1 R0", "", {}),
        ("S0,1 R1 U R0", "", {}),
        ("S0,1 U R0 A U R1", "", {}),
        ("S0,1,2 U R2,0,1", "", {}),
        ("S0,1,2 U R2 U R0,1", "", {}),
        ("S0,1 U R1", "0", {}),
        ("S0,1,2 U R2 A R0", "1", {}),
        ("S0,1 U R0,1 S2,3 U R3,2", "", {}),
        ("S0,1 S2,3 U R0,1,2,3", "", {}),
        ("S0,1 S2,3 U R3,0", "12", {}),
        ("S0 S1 U R0", "1", {}),
        ("S0 S1 U R1 R0", "", {}),
        ("S0,1 R-", "01", {}),
        ("S0,1 U R-,-", "01", {}),
        ("S0,1 U R0 R-", "1", {}),
        ("S0 S1 U R-", "01", {}),
        ("S0 S1 R- U", "01", {}),
        ("S0 U R-", "", {"0": "paid -"}),
        ("S0 U R9", "", {"0": "paid 9"}),
        ("S0,1 U R9", "01", {}),
        ("S0 S1 U R9", "01", {}),
        ("S0 R0 U R0'", "", {"0": "paid 0'"}),
        ("S0,1 R0 U R0'", "1", {"0": "paid 0'"}),
        ("S0 S1 U R0 U R0'", "1", {"0": "paid 0'"}),
        ("S0 U R0!", "0", {}),
        ("S0 U R9!", "0", {}),
        ("S0 U R-!", "0", {}),
        ("S0,1 U R1!", "01", {}),
        ("S0 U R0?", "", {"0": "paid 0?"}),
        ("S0 U R9?", "", {"0": "paid 9?"}),
        ("S0,1 U R1?", "01", {}),
    ],
)
@pytest.mark.parametrize("sends", [0, 1], ids=["recorded-before", "a-send-before-the-last-row"])
def test_each_call_without_an_id_reads_its_own_result(
    conversation: str, not_known: str, other: dict[str, str], sends: int
) -> None:
    talk = Talk()
    rows = rows_of(conversation)
    talk.session.thread().record(rows[:-1] if sends else rows)
    if sends:
        talk.send("")
        talk.session.thread().record(rows[-1:])
        talk.requests = []
    talk.send("next")
    talk.send("more")

    values = [c["arguments"]["value"] for row in rows for c in row.get("tool_calls") or []]
    texts = [
        (value, MAY_HAVE_RUN if value in not_known else other.get(value, f"paid {value}"))
        for value in values
    ]
    assert [read(request) for request in talk.requests] == [(texts, [])] * 2
    assert talk.ran == {}


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in-order", "swapped"])
def test_an_open_question_from_an_earlier_version_and_results_recorded_later(
    order: tuple[int, int],
) -> None:
    talk = Talk()
    waiting(talk, "", "")
    results = rows_of(f"R{order[0]},{order[1]}")[1:]
    talk.session.thread().record([{"type": "user", "content": "In between."}, *results])
    talk.send("next")
    talk.send("more")

    texts = [("0", "paid 0"), ("1", "paid 1")]
    assert [read(request) for request in talk.requests] == [(texts, [])] * 2
    assert talk.ran == {}


@pytest.mark.parametrize(
    ("steps", "args", "paid"),
    [
        # It fits a call of each of the first two steps, and a third one stands behind them.
        ([[{"value": "a"}], [{"value": "a"}], [{"value": "b"}]], {"value": "a"}, None),
        ([[{"value": "a"}], [{"value": "a"}]], {"value": "a"}, 1),
        ([[{"value": "a"}, {"value": "a"}]], {"value": "a"}, 0),
        ([[{}, {}]], {}, 0),
        ([[{"value": 1}, {"value": "b"}]], {"value": True}, None),
        ([[{"value": 1}, {"value": True}]], {"value": True}, 1),
        ([[{"value": 1}, {"value": "b"}]], {"value": 1.0}, 0),
        ([[{"value": 1}, {"value": 1.0}]], {"value": 1.0}, 1),
    ],
    ids=[
        "two-steps",
        "the-step-before",
        "one-step",
        "no-arguments",
        "true-for-1",
        "1-and-true",
        "1.0-for-1",
        "1-and-1.0",
    ],
)
@pytest.mark.parametrize("between", [False, True], ids=["right-after", "after-a-message"])
def test_a_result_goes_to_the_first_open_call_with_exactly_its_arguments(
    steps: list[list[dict[str, Any]]], args: dict[str, Any], paid: int | None, between: bool
) -> None:
    talk = Talk()
    rows: list[dict[str, Any]] = [{"type": "user", "content": "go"}]
    for calls in steps:
        made = [{"id": "", "name": "echo", "arguments": arguments} for arguments in calls]
        rows.append({"type": "assistant", "content": "", "tool_calls": made})
    result = {"tool_call_id": "", "tool_name": "echo", "args": args, "result": "paid"}
    rows += [{"type": "user", "content": "In between."}] * between
    rows += [{"type": "tool_result", "tool_results": [result]}]
    talk.session.thread().record(rows)
    talk.send("next")
    talk.send("more")

    texts = ["paid" if at == paid else MAY_HAVE_RUN for at in range(sum(map(len, steps)))]
    seen = [read(request) for request in talk.requests]
    assert [([text for _, text in found], wrong) for found, wrong in seen] == [(texts, [])] * 2
    assert talk.ran == {}


@pytest.mark.parametrize("conversation", ["S0,1 R1,0", "S0,1 R1 U", "S0,1 U R1,0", "S0 S1 U R0"])
@pytest.mark.parametrize("text", ["both", "calls", "results"])
def test_arguments_stored_as_text_name_the_same_call(conversation: str, text: str) -> None:
    talk = Talk()
    rows = rows_of(conversation)
    for row in rows:
        for call in (row.get("tool_calls") or []) if text != "results" else []:
            call["arguments"] = json.dumps(call["arguments"])
        for entry in (row.get("tool_results") or []) if text != "calls" else []:
            entry["args"] = json.dumps(entry["args"])
    talk.session.thread().record(rows)
    talk.send("next")
    talk.send("more")

    own = [e["result"][-1] for row in rows for e in row.get("tool_results") or []]
    texts = [(value, f"paid {value}" if value in own else MAY_HAVE_RUN) for value in ("0", "1")]
    assert [read(request) for request in talk.requests] == [(texts, [])] * 2
    assert talk.ran == {}


def test_the_results_of_two_equal_calls_recorded_one_after_the_other() -> None:
    talk = Talk()
    [first, second] = [rows_of("S0,0 R0")[2], rows_of("S0,0 R0'")[2]]
    talk.session.thread().record([*rows_of("S0,0")])
    talk.session.thread().record([first])
    talk.send("next")
    talk.session.thread().record([second])
    talk.send("more")
    talk.send("again")

    texts = [[("0", "paid 0"), ("0", text)] for text in (MAY_HAVE_RUN, "paid 0'", "paid 0'")]
    assert [read(request) for request in talk.requests] == [(text, []) for text in texts]
    assert talk.ran == {}


def test_two_calls_of_a_tool_without_arguments_keep_their_results() -> None:
    talk = Talk(LlmToolCall("", "shout", {}), LlmToolCall("", "shout", {}))
    talk.send("go")
    talk.send("next")

    texts = [(None, "shout:"), (None, "shout:")]
    assert [read(request) for request in talk.requests[1:]] == [(texts, [])] * 2
    assert talk.ran == {"shout": 2}


def test_a_call_without_an_id_beside_one_with_an_id() -> None:
    talk = Talk(
        LlmToolCall("c1", "shout", {"value": "a"}),
        LlmToolCall("", "shout", {"value": "b"}),
        LlmToolCall("c3", "echo", {"value": "c"}),
    )
    talk.send("go")
    talk.decide(True)
    talk.send("")

    first, given, last = talk.goes_on("shout:a", "shout:b", "echo:c")
    assert (first, last) == ("c1", "c3")
    assert GIVEN.fullmatch(given)
    assert talk.ran == {"shout": 2, "echo": 1}


def test_the_id_given_is_no_other_id_of_the_conversation() -> None:
    call = LlmToolCall("", "shout", {"value": "a"})
    other = Talk(call)
    other.send("go")
    [usual] = other.goes_on("shout:a")

    talk = Talk(call, LlmToolCall(usual, "shout", {"value": "b"}))
    talk.send("go")
    given, kept = talk.goes_on("shout:a", "shout:b")
    assert GIVEN.fullmatch(given)
    assert kept == usual != given


@pytest.mark.parametrize("own", ["", "c1"], ids=["no-id", "with-an-id"])
def test_a_result_the_application_records_later_is_the_one_read(own: str) -> None:
    talk = Talk()
    call = {"id": own, "name": "shout", "arguments": {"value": "a"}, "result_id": None}
    talk.session.thread().record(
        [
            {"type": "user", "content": "go"},
            {"type": "assistant", "content": "", "tool_calls": [call]},
        ]
    )
    talk.send("still there?")
    assert [
        entry["result"]
        for message in talk.requests[-1].messages
        for entry in message.get("tool_results") or []
    ] == [MAY_HAVE_RUN]
    entry = {"tool_call_id": own, "tool_name": "shout", "args": {}, "result": "by the app"}
    talk.session.thread().record([{"type": "tool_result", "tool_results": [entry]}])
    talk.requests = talk.requests[:1]

    [given] = talk.goes_on("by the app")
    assert given == own or GIVEN.fullmatch(given)
    # The result comes right after its call, before what the person wrote.
    kinds = [m["type"] for m in talk.requests[-1].messages if m["type"] != "system"]
    assert kinds[:4] == ["user", "assistant", "tool_result", "user"]
    assert talk.ran == {}


def test_the_providers_own_content_names_the_call_by_the_same_id() -> None:
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": "Calling."},
        {"type": "tool_use", "id": "", "name": "shout", "input": {"value": "a"}},
        {"type": "tool_use", "id": "t2", "name": "shout", "input": {"value": "b"}},
    ]
    talk = Talk(
        LlmToolCall("", "shout", {"value": "a"}),
        LlmToolCall("t2", "shout", {"value": "b"}),
        content={"content_blocks": blocks},
    )
    talk.send("go")

    given, kept = talk.goes_on("shout:a", "shout:b")
    assert GIVEN.fullmatch(given)
    assert kept == "t2"
    # The provider's text goes back with its calls, and the store keeps its own.
    [sent] = [
        m["additional_content"]["content_blocks"]
        for m in talk.requests[-1].messages
        if m.get("tool_calls")
    ]
    assert sent == [blocks[0], {**blocks[1], "id": given}, blocks[2]]
    [step] = [row for row in talk.rows() if row.get("tool_calls")]
    assert step["additional_content"]["content_blocks"] == blocks


@pytest.mark.parametrize("stored_item", [False, True], ids=["call-only", "with-its-item"])
def test_an_empty_result_id_is_sent_as_the_calls_own_id(stored_item: bool) -> None:
    item = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "",
        "name": "shout",
        "arguments": json.dumps({"value": "a"}),
    }
    talk = Talk(
        LlmToolCall("fc_1", "shout", {"value": "a"}, result_id=""),
        content={"output_items": [item]} if stored_item else None,
    )
    talk.send("go")

    assert talk.goes_on("shout:a") == ["fc_1"]
    for request in talk.requests[1:]:
        items = openai_map([message_from_dict(m) for m in deepcopy(request.messages)])
        assert [
            i["call_id"]
            for i in items
            if i.get("type") in ("function_call", "function_call_output")
        ] == ["fc_1", "fc_1"]
    assert talk.ran == {"shout": 1}
