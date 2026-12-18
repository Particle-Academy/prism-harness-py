"""A step whose MODEL call ids repeat runs none of its gated calls.

The id a provider answers a call by is the model's call id: ``result_id``
when the call carries one (OpenAI Responses' ``call_id``), else ``id``. Two
calls of one step under the same model call id cannot say which decision
answers which call, so none of the step's gated calls runs, whatever was
approved. Two calls that differ in their model call id are two calls, even
when another id they carry (a Responses item id) is the same: each runs
exactly when its own request is approved.

Every test enters at the public seams (``send``, ``record_approval``); the
model is scripted and the network is refused.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime

from prism_harness import LlmRequest, LlmResponse, LlmToolCall, record_approval
from prism_harness.thread_rows import REPEATED_CALL_ID


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


def _calls(ids: list[tuple[str, str | None]]) -> list[LlmToolCall]:
    """One gated ``echo`` call per (id, result_id), each with its own value."""
    return [
        LlmToolCall(call_id, "echo", {"value": f"v{n}"}, result_id)
        for n, (call_id, result_id) in enumerate(ids, 1)
    ]


def _run(
    ids: list[tuple[str, str | None]], decide: list[bool], provider: str = "openai"
) -> dict[str, Any]:
    """The step's calls park; each pending approval is decided in order by
    ``decide``; the session resumes."""
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    calls = _calls(ids)

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) == 1:
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, counts)
    session = a_session("guarded", runtime)
    session.using_provider(provider)
    parked = runtime.send(session, "go")
    approvals = [pending.id for pending in parked.pending_approvals]
    assert len(approvals) == len(ids)
    for approval, approved in zip(approvals, decide, strict=True):
        record_approval(session, approval, approved, None if approved else "no")
    runtime.send(session, "")
    results = [
        (entry["tool_call_id"], entry.get("tool_call_result_id"), entry["result"])
        for row in session.thread().rows()
        if row["type"] == "tool_result"
        for entry in row["tool_results"]
    ]
    decisions = [
        decision.get("reason")
        for row in session.thread().rows()
        if row["type"] == "tool_result"
        for decision in row.get("tool_approval_responses") or []
    ]
    return {"ran": counts.get("echo", 0), "results": results, "reasons": decisions}


def test_two_calls_under_one_model_call_id_never_run_when_their_item_ids_differ() -> None:
    outcome = _run([("fc_A", "call_X"), ("fc_B", "call_X")], [True, True])
    assert outcome["ran"] == 0
    assert {result for _, _, result in outcome["results"]} == {REPEATED_CALL_ID}


@pytest.mark.parametrize("provider", ["anthropic", "openai", "mistral"])
def test_two_calls_under_one_id_never_run_on_a_provider_with_one_id_per_call(
    provider: str,
) -> None:
    outcome = _run([("call_X", None), ("call_X", None)], [True, True], provider)
    assert outcome["ran"] == 0
    assert {result for _, _, result in outcome["results"]} == {REPEATED_CALL_ID}


def test_a_model_call_id_equal_to_another_calls_only_id_is_a_repeat() -> None:
    outcome = _run([("call_X", None), ("fc_B", "call_X")], [True, True])
    assert outcome["ran"] == 0


def test_two_calls_with_distinct_model_call_ids_are_two_calls_when_their_item_ids_match() -> None:
    outcome = _run([("fc_A", "call_X"), ("fc_A", "call_Y")], [True, True])
    assert outcome["ran"] == 2
    assert REPEATED_CALL_ID not in outcome["reasons"]
    assert sorted((rid, result) for _, rid, result in outcome["results"]) == [
        ("call_X", "echo:v1"),
        ("call_Y", "echo:v2"),
    ]


@pytest.mark.parametrize(
    ("decide", "ran"), [([True, False], ["call_X"]), ([False, True], ["call_Y"])]
)
def test_each_call_with_a_shared_item_id_runs_only_on_its_own_approval(
    decide: list[bool], ran: list[str]
) -> None:
    outcome = _run([("fc_A", "call_X"), ("fc_A", "call_Y")], decide)
    assert outcome["ran"] == 1
    assert [rid for _, rid, result in outcome["results"] if result.startswith("echo:")] == ran


def test_distinct_ids_everywhere_run_each_approved_call_once() -> None:
    outcome = _run([("fc_A", "call_X"), ("fc_B", "call_Y")], [True, True])
    assert outcome["ran"] == 2
