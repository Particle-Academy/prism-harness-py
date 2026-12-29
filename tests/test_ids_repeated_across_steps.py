"""A call id that two steps of a thread share is sent under two ids.

An application may record a step whose calls repeat the ids of an earlier
step's calls, from a provider that reuses ids. With the same tool and arguments
too it is a copy of the earlier call, which is sent once. Providers pair every result with its call by id across the whole
request, so the request cannot hold one id twice. The request gives the
EARLIER step's repeated calls, and the results that answer them in that
step, ids of their own, unique in the request; the later step keeps its ids.
Every call stays paired with its own step's result, nothing is left out, and
the store is not changed.

Each request is checked as the harness hands it to the client, and again as
prism-py's own OpenAI and Anthropic message maps turn it into a provider body.
"""

from __future__ import annotations

import tempfile
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.openai.maps import map_messages as openai_map
from prism.value_objects.messages import SystemMessage, message_from_dict

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
)

MODES = ModeRegistry(
    {
        "default": "pay",
        "modes": {
            "pay": {
                "system_prompt": "Careful.",
                "tools": ["pay", "other"],
                "max_steps": 4,
                "requires_approval": ["pay"],
            }
        },
    }
)
ARGS = {"to": "ALICE"}


class Counting:
    def __init__(self, name: str, ran: list[str]) -> None:
        self._name = name
        self._ran = ran

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(self._name)
        return f"{self._name} ran"


def a_session() -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-repeated-ids-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    return harness.for_(Participant("User", 1)).session("support")


class Model:
    def __init__(self, ask: bool) -> None:
        self.ask = ask
        self.requests: list[LlmRequest] = []

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if self.ask:
            self.ask = False
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "pay", ARGS, result_id="c1")],
            )
        return LlmResponse(text="Done.", finish_reason="stop")


def pairs(request: LlmRequest) -> list[list[tuple[str, str]]]:
    """Each step's calls as (id, tool), and the results of the message after it as (id, text)."""
    out: list[list[tuple[str, str]]] = []
    messages = request.messages
    for index, message in enumerate(messages):
        if message.get("type") != "assistant" or not message.get("tool_calls"):
            continue
        after = messages[index + 1] if index + 1 < len(messages) else {}
        out.append([(call["id"], call["name"]) for call in message["tool_calls"]])
        out.append(
            [
                (entry["tool_call_id"], str(entry["result"]))
                for entry in after.get("tool_results") or []
            ]
        )
    return out


def maps(request: LlmRequest) -> None:
    """Map the request as a client on prism-py would; a refusal raises."""
    messages = [message_from_dict(m) for m in request.messages]
    anthropic_map([m for m in messages if not isinstance(m, SystemMessage)])
    openai_map(messages)


def call_ids(request: LlmRequest) -> list[str]:
    return [
        call["id"]
        for message in request.messages
        if message.get("type") == "assistant"
        for call in message.get("tool_calls") or []
    ]


def test_a_copy_of_the_paused_step_is_not_sent() -> None:
    session = a_session()
    model = Model(ask=True)
    ran: list[str] = []
    runtime = AgentRuntime(
        client=model,
        modes=MODES,
        tools=ToolRegistry().register(Counting("pay", ran)).register(Counting("other", ran)),
    )
    runtime.send(session, "go")
    paused = [m.message for m in session.thread().messages()][-1]
    session.thread().record([dict(paused)])
    stored = [m.message for m in session.thread().messages()]

    runtime.send(session, "next")
    runtime.send(session, "later")

    for request in model.requests[1:]:
        assert call_ids(request) == ["c1"]
        steps = pairs(request)
        assert [len(step) for step in steps] == [1, 1]
        assert steps[1][0][0] == steps[0][0][0] == "c1"
        maps(request)
    assert ran == []
    assert [m.message for m in session.thread().messages()][: len(stored)] == stored


@pytest.mark.parametrize("by", ["right after it", "after a user message"])
@pytest.mark.parametrize("arguments", [{}, {"more": 1}], ids=["the-same-call", "another-call"])
def test_a_later_step_that_reuses_an_id_is_sent_beside_the_earlier_one_unless_it_is_a_copy(
    arguments: dict[str, Any], by: str
) -> None:
    session = a_session()
    model = Model(ask=False)
    ran: list[str] = []
    runtime = AgentRuntime(
        client=model,
        modes=MODES,
        tools=ToolRegistry().register(Counting("pay", ran)).register(Counting("other", ran)),
    )
    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "other", "arguments": {}, "result_id": "c1"}],
            },
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": "c1",
                        "tool_name": "other",
                        "args": {},
                        "result": "FIRST",
                        "tool_call_result_id": "c1",
                        "artifacts": [],
                    }
                ],
                "tool_approval_responses": [],
            },
        ]
    )
    later: list[dict[str, Any]] = [
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "other", "arguments": arguments, "result_id": "c1"}
            ],
        },
        {
            "type": "tool_result",
            "tool_results": [
                {
                    "tool_call_id": "c1",
                    "tool_name": "other",
                    "args": arguments,
                    "result": "SECOND",
                    "tool_call_result_id": "c1",
                    "artifacts": [],
                }
            ],
            "tool_approval_responses": [],
        },
    ]
    if by == "right after it":
        session.thread().record(later)
    else:
        session.thread().record([{"type": "user", "content": "again"}, *later])

    runtime.send(session, "next")

    request = model.requests[-1]
    ids = call_ids(request)
    assert len(set(ids)) == (2 if arguments else 1)
    assert ids[-1] == "c1"
    earlier = [[(ids[0], "other")], [(ids[0], "FIRST")]] if arguments else []
    assert pairs(request) == [*earlier, [("c1", "other")], [("c1", "SECOND")]]
    maps(request)
    assert ran == []


def _result(call_id: str, text: str, **arguments: int) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [
            {
                "tool_call_id": call_id,
                "tool_name": "other",
                "args": arguments,
                "result": text,
                "tool_call_result_id": call_id,
                "artifacts": [],
            }
        ],
        "tool_approval_responses": [],
    }


def _step(call_id: str, **arguments: int) -> dict[str, Any]:
    call = {"id": call_id, "name": "other", "arguments": arguments, "result_id": call_id}
    return {"type": "assistant", "content": "", "tool_calls": [call]}


@pytest.mark.parametrize("more", [{}, {"more": 1}], ids=["the-same-call", "another-call"])
def test_a_result_recorded_before_the_id_came_back_is_read_for_the_earlier_step(
    more: dict[str, int],
) -> None:
    """A result recorded apart from its step, while one call had the id, is that
    call's. A later step with another call under the id does not change whose it is: the
    earlier call is sent with it, under an id of its own. A copy is no step: the call is
    sent once, with its last result."""
    session = a_session()
    model = Model(ask=False)
    ran: list[str] = []
    runtime = AgentRuntime(
        client=model,
        modes=MODES,
        tools=ToolRegistry().register(Counting("pay", ran)).register(Counting("other", ran)),
    )
    session.thread().record([{"type": "user", "content": "go"}, _step("c1")])
    session.thread().record([{"type": "user", "content": "meanwhile"}, _result("c1", "LOOSE")])
    session.thread().record([_step("c1", **more), _result("c1", "SECOND", **more)])
    stored = [m.message for m in session.thread().messages()]

    runtime.send(session, "next")

    request = model.requests[-1]
    earlier = [[("c1-s1", "other")], [("c1-s1", "LOOSE")]] if more else []
    assert pairs(request) == [*earlier, [("c1", "other")], [("c1", "SECOND")]]
    sent = [
        str(entry["result"])
        for message in request.messages
        for entry in message.get("tool_results") or []
    ]
    assert sent == (["LOOSE", "SECOND"] if more else ["SECOND"])
    assert [m.get("content") for m in request.messages if m.get("type") == "user"] == [
        "go",
        "meanwhile",
        "next",
    ]
    maps(request)
    assert ran == []
    assert [m.message for m in session.thread().messages()][: len(stored)] == stored


def test_a_yes_for_a_call_that_has_such_a_result_runs_nothing() -> None:
    """The earlier step asked approval for a gated call, and the application
    recorded a result for it. A yes recorded afterwards runs nothing, and every
    request shows the call with that result, whether the yes is refused or
    taken."""
    session = a_session()
    model = Model(ask=False)
    ran: list[str] = []
    runtime = AgentRuntime(
        client=model,
        modes=MODES,
        tools=ToolRegistry().register(Counting("pay", ran)).register(Counting("other", ran)),
    )
    asked: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "name": "pay", "arguments": ARGS, "result_id": "c1"}],
        "tool_approval_requests": [{"approval_id": "apr_left", "tool_call_id": "c1"}],
    }
    refused: list[str] = []
    batches: list[list[dict[str, Any]]] = [
        [{"type": "user", "content": "go"}, asked],
        [{"type": "user", "content": "meanwhile"}, _result("c1", "LOOSE")],
        [_step("c1"), _result("c1", "SECOND")],
    ]
    for rows in batches:
        try:
            session.thread().record(rows)
        except Exception as error:  # noqa: BLE001 - a refusal is an outcome here
            refused.append(type(error).__name__)

    runtime.send(session, "next")
    try:
        session.thread().record(
            [
                {
                    "type": "tool_result",
                    "tool_results": [],
                    "tool_approval_responses": [
                        {"approval_id": "apr_left", "approved": True, "reason": None}
                    ],
                }
            ]
        )
    except Exception as error:  # noqa: BLE001 - a refusal is an outcome here
        refused.append(type(error).__name__)
    runtime.send(session, "")

    assert ran == []
    assert model.requests
    for request in model.requests:
        assert pairs(request) == [
            [("c1-s1", "pay")],
            [("c1-s1", "LOOSE")],
            [("c1", "other")],
            [("c1", "SECOND")],
        ]
        maps(request)


def test_a_result_recorded_while_one_step_had_the_id_stays_with_that_step() -> None:
    """The earlier step holds a gated call asked about, and another call with its
    result. The application records a result for the gated call while no other
    step has its id: it is that step's own, and is sent with it under an id of
    its own once a later step has the id too. A yes recorded for the call then
    runs nothing."""
    session = a_session()
    model = Model(ask=False)
    ran: list[str] = []
    runtime = AgentRuntime(
        client=model,
        modes=MODES,
        tools=ToolRegistry().register(Counting("pay", ran)).register(Counting("other", ran)),
    )
    earlier: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "name": "pay", "arguments": ARGS, "result_id": "c1"},
            {"id": "c2", "name": "other", "arguments": {}, "result_id": "c2"},
        ],
        "tool_approval_requests": [{"approval_id": "apr_mixed", "tool_call_id": "c1"}],
    }
    refused: list[str] = []
    batches: list[list[dict[str, Any]]] = [
        [{"type": "user", "content": "go"}, earlier, _result("c2", "C2")],
        [{"type": "user", "content": "meanwhile"}, _result("c1", "LOOSE")],
        [_step("c1"), _result("c1", "SECOND")],
    ]
    for rows in batches:
        try:
            session.thread().record(rows)
        except Exception as error:  # noqa: BLE001 - a refusal is an outcome here
            refused.append(type(error).__name__)
    stored = [m.message for m in session.thread().messages()]

    runtime.send(session, "next")
    first = model.requests[-1]
    try:
        session.thread().record(
            [
                {
                    "type": "tool_result",
                    "tool_results": [],
                    "tool_approval_responses": [
                        {"approval_id": "apr_mixed", "approved": True, "reason": None}
                    ],
                }
            ]
        )
    except Exception as error:  # noqa: BLE001 - a refusal is an outcome here
        refused.append(type(error).__name__)
    runtime.send(session, "")

    assert refused == []
    assert pairs(first) == [
        [("c1-s1", "pay"), ("c2", "other")],
        [("c2", "C2"), ("c1-s1", "LOOSE")],
        [("c1", "other")],
        [("c1", "SECOND")],
    ]
    assert ran == []
    for request in model.requests:
        maps(request)
    assert [m.message for m in session.thread().messages()][: len(stored)] == stored
