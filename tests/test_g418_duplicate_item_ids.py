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
from test_runtime import GUARDED, CountingTool, a_session, guarded_runtime

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread_rows import COPIED_ROW, pending_approval_ids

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


def answered_by_own_arguments(request: LlmRequest) -> bool:
    """Every result in the request names, by its wire id, the call it was
    written for: the call sent under that id carries the result's arguments."""
    args: dict[str, Any] = {}
    for m in request.messages:
        if m["type"] == "assistant":
            for c in m.get("tool_calls") or []:
                args[c["id"]] = c["arguments"]
    return all(
        args.get(e["tool_call_id"]) == e["args"]
        for m in request.messages
        if m["type"] == "tool_result"
        for e in m["tool_results"]
    )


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
    pending = next(
        e
        for e in session.thread().rows()
        if e.get("type") == "assistant" and e.get("tool_approval_requests")
    )["tool_approval_requests"][0]["approval_id"]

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
    runtime.send(session, "Later.")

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


def host_turn(session: Session, *calls: dict[str, Any], answered: bool = True) -> None:
    """A host turn: a user row, an assistant row with ``calls``, and (when
    ``answered``) one result row answering each call with its own
    arguments."""
    rows: list[dict[str, Any]] = [
        {"type": "user", "content": "Host turn."},
        {"type": "assistant", "content": "", "tool_calls": list(calls)},
    ]
    session.thread().record(
        rows
        + [
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": c["id"],
                        "tool_name": c["name"],
                        "args": c["arguments"],
                        "result": f"r:{json.dumps(c['arguments'], sort_keys=True)}",
                    }
                    for c in calls
                ],
            },
        ][: 1 if answered else 0]
    )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_later_host_copy_of_a_host_call_still_open_is_no_call_and_its_other_call_stays(
    provider: str,
) -> None:
    """An earlier host row carries h1 shout {} with NO result yet; a later
    host row carries the exact copy h1 shout {} and h1 shout {value: b} (the
    same id with other arguments: a DIFFERENT call, G-392). The row shows the
    first is a copy (its original is still open: fourth edition, rule (i)),
    so only the second stays, answered once with the result computed for
    ITS arguments (section 5's passes, thr-0050); no call is sent
    unanswered."""
    session, runtime, requests, _ = parked(provider)
    record_approval(
        session, session.thread().rows()[1]["tool_approval_requests"][0]["approval_id"], True
    )
    runtime.send(session, "")
    first = {"id": "h1", "name": "shout", "arguments": {}}
    other = {"id": "h1", "name": "shout", "arguments": {"value": "b"}}
    host_turn(session, first, answered=False)
    host_turn(session, first, other)
    runtime.send(session, "Next.")

    request = requests[-1]
    assert misplaced(list(request.messages)) == []
    steps = [m for m in request.messages if m["type"] == "assistant" and m["tool_calls"]]
    assert [c["arguments"] for c in steps[-1]["tool_calls"]] == [{"value": "b"}]
    # The first host step's call (replaced) and the kept call reusing its id
    # with other arguments: each is sent under its own wire id, with its own
    # result, and no body carries an id twice.
    assert [c["id"] for s in steps[-2:] for c in s["tool_calls"]] == ["h1", "h1_1"]
    assert duplicate_ids(request) == []
    assert answered_by_own_arguments(request)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_host_repeat_of_an_answered_call_under_its_id_is_a_copy_and_its_other_call_stays(
    provider: str,
) -> None:
    """The earlier h1 shout {} WAS answered; a later host row carries the
    exact copy h1 shout {} and h1 shout {value: b}. A call with an earlier
    call's id, tool and arguments is a copy whether that call is open or
    answered (sent again, its id would appear twice and a provider requiring
    unique ids refuses the request), so only the second stays, answered once
    with its own result."""
    session, runtime, requests, _ = parked(provider)
    record_approval(
        session, session.thread().rows()[1]["tool_approval_requests"][0]["approval_id"], True
    )
    runtime.send(session, "")
    first = {"id": "h1", "name": "shout", "arguments": {}}
    other = {"id": "h1", "name": "shout", "arguments": {"value": "b"}}
    host_turn(session, first)
    host_turn(session, first, other)
    runtime.send(session, "Next.")

    request = requests[-1]
    assert misplaced(list(request.messages)) == []
    steps = [m for m in request.messages if m["type"] == "assistant" and m["tool_calls"]]
    assert [c["arguments"] for c in steps[-1]["tool_calls"]] == [{"value": "b"}]
    answers = [
        (e["tool_call_id"], e["result"])
        for m in request.messages
        if m["type"] == "tool_result"
        for e in m["tool_results"]
        if e["tool_call_id"].startswith("h1")
    ]
    # The kept call reuses the answered call's id: it is sent as h1_1.
    assert answers == [("h1", "r:{}"), ("h1_1", 'r:{"value": "b"}')]
    assert duplicate_ids(request) == []
    assert answered_by_own_arguments(request)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_host_row_reusing_an_id_with_other_arguments_keeps_both_calls(provider: str) -> None:
    """One host row, h1 shout {} and h1 shout {value: b}, no earlier copy:
    both are calls (a repeated id merges nothing), each answered once in
    its own run, each under
    its own wire id."""
    session, runtime, requests, _ = parked(provider)
    host_turn(
        session,
        {"id": "h1", "name": "shout", "arguments": {}},
        {"id": "h1", "name": "shout", "arguments": {"value": "b"}},
    )
    runtime.send(session, "Next.")

    request = requests[-1]
    assert misplaced(list(request.messages)) == []
    steps = [m for m in request.messages if m["type"] == "assistant" and m["tool_calls"]]
    assert [c["arguments"] for c in steps[-1]["tool_calls"]] == [{}, {"value": "b"}]
    # Both calls are sent, each under its own wire id with its own result.
    assert [c["id"] for c in steps[-1]["tool_calls"]] == ["h1", "h1_1"]
    assert duplicate_ids(request) == []
    assert answered_by_own_arguments(request)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_host_copy_of_a_harness_text_row_sends_its_message_item_once(provider: str) -> None:
    """The second seam: the runtime's text row carries output_items [message
    msg_1]; a host records an exact copy of it; msg_1 is sent once."""
    session = a_session("guarded")
    session.using_provider(provider)
    requests: list[LlmRequest] = []
    item = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Hello."}],
    }

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(
            text="Hello.", finish_reason="stop", additional_content={"output_items": [item]}
        )

    runtime = guarded_runtime(client, {})
    runtime.send(session, "go")
    row = next(
        copy.deepcopy(m.message)
        for m in session.thread().messages()
        if m.message.get("type") == "assistant"
    )
    session.thread().record([row])
    runtime.send(session, "Next.")

    for request in requests:
        assert duplicate_ids(request) == []
    ids = [i.get("id") for i in bodies(requests[-1])["responses"] if isinstance(i, dict)]
    assert ids.count("msg_1") == 1


def test_a_host_step_asking_the_same_call_again_after_its_answer_is_a_copy_never_a_step() -> None:
    """The host asks the same call again under the same id, after the first
    was answered: a copy (its id would be sent twice), never a step. Its own
    request goes with it, nothing waits on a person, and it never runs."""
    counts: dict[str, int] = {}

    def client(request: LlmRequest) -> LlmResponse:
        return LlmResponse(text="Sunny.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("shout", counts)),
    )

    def ask(approval: str) -> dict[str, Any]:
        return {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": "echo", "name": "echo", "arguments": {"city": "Paris"}}],
            "tool_approval_requests": [{"approval_id": approval, "tool_call_id": "echo"}],
        }

    session = a_session("guarded", runtime)
    thread = session.thread()
    thread.record([{"type": "user", "content": "Weather in Paris?"}, ask("apr_g1")])
    record_approval(session, "apr_g1", True)
    runtime.send(session, "")
    assert counts == {"echo": 1}

    thread.record([{"type": "user", "content": "And now?"}, ask("apr_g2")])
    assert pending_approval_ids(session.thread().rows()) == []
    with pytest.raises(HarnessError):
        record_approval(session, "apr_g2", True)
    runtime.send(session, "")
    assert counts == {"echo": 1}


@pytest.mark.parametrize(
    ("earlier", "later", "copy"),
    [
        ("not json", "also not json", False),
        ("not json", "not json", True),
        (5, "5", False),
        (True, 1, False),
        ('{"n": 1}', {"n": 1}, True),
        ("[1]", [1], True),
        (None, {}, True),
        ("", {}, True),
        ("", "not json", False),
    ],
)
def test_a_call_key_never_gives_two_different_raw_arguments_one_key(
    earlier: object, later: object, copy: bool
) -> None:
    """Coordinator ruling (round 18): a stored string that decodes to an
    object or a list IS that value; anything else is keyed by its RAW value
    behind a marker, never as {}, so a host call whose arguments differ is
    never read as a copy. Read through the readers' own pass: the earlier
    host call is still open, so an exact copy is dropped."""
    from prism_harness.thread_rows import without_copied_calls

    def step(arguments: object, approval: str) -> dict[str, Any]:
        return {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": "h1", "name": "shout", "arguments": arguments}],
            "tool_approval_requests": [{"approval_id": approval, "tool_call_id": "h1"}],
        }

    rows = without_copied_calls([step(earlier, "apr_1"), step(later, "apr_2")])
    # A row that is nothing but a copy reads as no row (COPIED_ROW).
    assert (rows[1].get("type") == COPIED_ROW) is copy
