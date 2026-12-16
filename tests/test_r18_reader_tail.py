"""What a reader is shown versus what a request sends (G-387 round 18, the
reference's fifth-edition shapes; harness-thread-rows thr-0055, thr-0056).

- A step at the TAIL of the thread (nothing follows it) whose call has no
  outcome is left OPEN for a reader: nothing has answered it. Every request
  answers it: a resume sends "Tool call was interrupted, it may have run",
  and a new message supersedes the step, storing the replaced result first.
- Arguments that cannot be used (not JSON, not a map) are carried VERBATIM,
  as the row stores them, flagged ``arguments_malformed``, to a reader and to
  the client alike: the harness never rewrites them to ``{}``, and the flag
  tells the client not to send the call as it is (prism-py refuses it).
"""

from __future__ import annotations

from typing import Any

from test_review_r16_items import misplaced
from test_runtime import a_session, guarded_runtime

from prism_harness import LlmRequest, LlmResponse
from prism_harness.thread_rows import INTERRUPTED_RESULT, SUPERSEDED_RESULT, placed_rows

TAIL: list[dict[str, Any]] = [
    {"type": "user", "content": "Weather?", "harness": True},
    {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "name": "weather", "arguments": "not json"}],
        "tool_approval_requests": [],
    },
]


def test_a_reader_leaves_the_tail_steps_open_call_open_and_shows_unusable_arguments_as_stored() -> (
    None
):
    rows = placed_rows(TAIL)

    assert [row["type"] for row in rows] == ["user", "assistant"]
    call = rows[1]["tool_calls"][0]
    assert call["arguments"] == "not json" and call["arguments_malformed"] is True
    assert list(call)[:4] == ["id", "name", "arguments", "arguments_malformed"]


def test_a_reader_answers_an_open_call_that_is_no_longer_the_tail() -> None:
    rows = placed_rows([*TAIL, {"type": "user", "content": "And now?"}])

    results = [row for row in rows if row["type"] == "tool_result"]
    assert [entry["result"] for entry in results[0]["tool_results"]] == [INTERRUPTED_RESULT]


def _world() -> tuple[Any, Any, list[LlmRequest]]:
    session = a_session("guarded")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, {})
    runtime.send(session, "hi")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "h1", "name": "shout", "arguments": "not json"}],
            }
        ]
    )
    return session, runtime, requests


def _sent(request: LlmRequest) -> tuple[list[Any], list[str]]:
    calls = [
        (call["arguments"], call.get("arguments_malformed"))
        for message in request.messages
        if message["type"] == "assistant"
        for call in message.get("tool_calls", [])
        if call["id"] == "h1"
    ]
    results = [
        entry["result"]
        for message in request.messages
        if message["type"] == "tool_result"
        for entry in message["tool_results"]
        if entry["tool_call_id"] == "h1"
    ]
    return calls, results


def test_a_resume_request_answers_the_tail_call_interrupted_and_flags_unusable_arguments() -> None:
    session, runtime, requests = _world()

    runtime.send(session, "")

    # The flag reaches the client with the stored text; no "{}" stands in.
    assert _sent(requests[-1]) == ([("not json", True)], [INTERRUPTED_RESULT])
    assert misplaced(list(requests[-1].messages)) == []


def test_a_new_message_stores_the_replaced_result_and_sends_it() -> None:
    session, runtime, requests = _world()

    runtime.send(session, "Something else.")

    assert _sent(requests[-1]) == ([("not json", True)], [SUPERSEDED_RESULT])
    stored = [
        entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results", [])
        if entry.get("tool_call_id") == "h1"
    ]
    assert stored == [SUPERSEDED_RESULT]
