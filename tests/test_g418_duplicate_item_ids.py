"""No request the harness sends carries one provider item id twice (G-418).

A host that records an EXACT copy of a step (``thread().record`` of the step
as stored, provider content included) used to make the replay send the
step's OpenAI Responses function_call item twice; OpenAI refuses such a
request ("Duplicate item found with id"), and the stored shape refused every
later request of the session. The rule (the PHP reference's, round 18): a
host row's call whose id or result id was already sent is not sent, nor the
results answering it, and its provider content goes; harness rows are sent
as stored. Every call that IS sent is answered exactly once in its own
result run (round 17).

Entered at the real seam (``AgentRuntime.send``, ``record_approval``,
``thread().record`` as a host). Each request is read through prism-py's own
provider maps, the bodies a provider would receive: OpenAI Responses
(``input``), Chat Completions (Mistral's map: ``messages``) and Anthropic
(``messages``).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.mistral.maps import map_messages as chat_map
from prism.providers.openai.maps import map_messages as responses_map
from prism.value_objects.messages import SystemMessage, message_from_dict
from test_review_r16_items import misplaced
from test_runtime import a_session, guarded_runtime

from prism_harness import (
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Session,
    record_approval,
)

SUMMARY = [{"type": "summary_text", "text": "thinking"}]
OUTPUT_ITEMS: list[dict[str, Any]] = [
    {"type": "reasoning", "id": "rs_p", "summary": SUMMARY, "encrypted_content": "enc"},
    {
        "type": "function_call",
        "id": "fc_p",
        "call_id": "call_p",
        "name": "echo",
        "arguments": '{"value":"P"}',
    },
]


def bodies(request: LlmRequest) -> dict[str, Any]:
    """The request as each provider's own map sends it."""
    messages = [message_from_dict(m) for m in request.messages]
    plain = [m for m in messages if not isinstance(m, SystemMessage)]
    return {
        "responses": json.loads(json.dumps(responses_map(messages), default=str)),
        "chat": json.loads(json.dumps(chat_map(plain, []), default=str)),
        "anthropic": json.loads(json.dumps(anthropic_map(plain), default=str)),
    }


def duplicate_ids(request: LlmRequest) -> list[str]:
    """Every non-empty provider item id one body carries more than once:
    OpenAI Responses ``input[*].id`` and a function_call's ``call_id``; Chat
    Completions ``messages[*].tool_calls[*].id``; Anthropic ``tool_use``
    block ids."""
    sent = bodies(request)
    found: list[str] = []

    def count(provider: str, ids: list[object]) -> None:
        seen: dict[str, int] = {}
        for value in ids:
            if isinstance(value, str) and value:
                seen[value] = seen.get(value, 0) + 1
        found.extend(f"{provider}:{i}" for i, n in seen.items() if n > 1)

    items = [i for i in sent["responses"] if isinstance(i, dict)]
    count(
        "responses",
        [i.get("id") for i in items]
        + [i.get("call_id") for i in items if i.get("type") == "function_call"],
    )
    count(
        "chat",
        [
            call.get("id")
            for m in sent["chat"]
            if isinstance(m, dict)
            for call in m.get("tool_calls") or []
            if isinstance(call, dict)
        ],
    )
    count(
        "anthropic",
        [
            block.get("id")
            for m in sent["anthropic"]
            if isinstance(m, dict) and isinstance(m.get("content"), list)
            for block in m["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ],
    )
    return found


def parked(provider: str) -> tuple[Session, Any, list[LlmRequest], dict[str, int]]:
    session = a_session("guarded")
    session.using_provider(provider)
    requests: list[LlmRequest] = []
    counts: dict[str, int] = {}

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("fc_p", "echo", {"value": "P"}, "call_p", "rs_p", SUMMARY)],
                additional_content={"output_items": copy.deepcopy(OUTPUT_ITEMS)},
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, counts)
    response = runtime.send(session, "go")
    assert len(response.pending_approvals) == 1
    return session, runtime, requests, counts


def exact_copy(session: Session) -> dict[str, Any]:
    step = next(
        m.message
        for m in session.thread().messages()
        if m.message.get("type") == "assistant" and m.message.get("tool_calls")
    )
    return copy.deepcopy(step)


PROVIDERS = ["openai", "mistral", "anthropic"]


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("when", ["after-the-call-ran", "before-the-decision"])
def test_an_exact_host_copy_of_a_step_never_sends_an_item_id_twice(
    provider: str, when: str
) -> None:
    session, runtime, requests, counts = parked(provider)
    approval = runtime.send  # keep the runtime referenced for clarity
    pending = [
        e
        for e in session.thread().rows()
        if e.get("type") == "assistant" and e.get("tool_approval_requests")
    ][0]["tool_approval_requests"][0]["approval_id"]

    if when == "before-the-decision":
        session.thread().record([exact_copy(session)])
        try:
            # The copy re-asks the approval id: main's rules decide whether
            # the decision still lands (the copy is a later step).
            record_approval(session, pending, True)
        except HarnessError as error:
            assert error.code == "approval_not_pending"
        runtime.send(session, "")
    else:
        record_approval(session, pending, True)
        runtime.send(session, "")
        session.thread().record([exact_copy(session)])
        runtime.send(session, "Next.")
    approval(session, "Later.")

    assert counts.get("echo", 0) <= 1
    assert len(requests) >= 2
    for number, request in enumerate(requests):
        assert duplicate_ids(request) == [], number
        assert misplaced(list(request.messages)) == [], number


def test_the_harness_own_step_is_still_sent_with_its_reasoning_and_ids() -> None:
    """The copy yields; the runtime's own step keeps its reasoning item and
    its function call, each once, in order."""
    session, runtime, requests, _ = parked("openai")
    approval = session.thread().rows()[1]["tool_approval_requests"][0]["approval_id"]
    record_approval(session, approval, True)
    runtime.send(session, "")
    session.thread().record([exact_copy(session)])
    runtime.send(session, "Next.")

    sent = bodies(requests[-1])["responses"]
    ids = [item.get("id") for item in sent if isinstance(item, dict)]
    assert ids.count("rs_p") == 1 and ids.count("fc_p") == 1
    assert ids.index("rs_p") < ids.index("fc_p")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_host_row_carrying_one_id_on_two_calls_sends_it_once(provider: str) -> None:
    """A host row whose two calls share an id: the second call (and the
    result answering it) is not sent; the first is answered once."""
    session, runtime, requests, _ = parked(provider)
    session.thread().record(
        [
            {"type": "user", "content": "Host turn."},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "h1", "name": "shout", "arguments": {}},
                    {"id": "h1", "name": "shout", "arguments": {"value": "b"}},
                ],
            },
            {
                "type": "tool_result",
                "tool_results": [
                    {"tool_call_id": "h1", "tool_name": "shout", "args": {}, "result": "a"},
                    {
                        "tool_call_id": "h1",
                        "tool_name": "shout",
                        "args": {"value": "b"},
                        "result": "b",
                    },
                ],
            },
        ]
    )
    runtime.send(session, "Next.")

    request = requests[-1]
    assert duplicate_ids(request) == []
    assert misplaced(list(request.messages)) == []
    host = [m for m in request.messages if m["type"] == "assistant" and m["tool_calls"]]
    assert [c["arguments"] for m in host for c in m["tool_calls"] if c["id"] == "h1"] == [{}]
