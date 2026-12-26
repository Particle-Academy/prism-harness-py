"""The model reads one result for each gated call of a step the application
recorded, also when nobody was asked about it. A call nobody was asked about may
have run: it reads so, and nothing is stored for it.

Four small cases from the generated pairing test: a copy of the paused step
whose calls repeat an id, a copy whose calls do not, and a step whose gated
call shares an id with a call that has a result. Read from the stored rows and
the request of the first resume, and from the tools' own count.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


def _step(calls: list[tuple[str, str, str]], asked: list[str]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": i, "name": n, "arguments": {"token": t}} for i, n, t in calls],
        "tool_approval_requests": [
            {"approval_id": f"apr_{k}", "tool_call_id": i, "arguments_format": 1}
            for k, i in enumerate(asked)
        ],
        "harness_tool_names": ["echo", "shout"],
    }


def _results(calls: list[tuple[str, str, str]]) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [
            {"tool_call_id": i, "tool_name": n, "args": {"token": t}, "result": f"prior:{t}"}
            for i, n, t in calls
        ],
        "tool_approval_responses": [],
    }


def _first_resume(
    folder: Path, rows: list[dict[str, Any]]
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str]]:
    store = H.FileSessionStore(str(folder))
    harness = H.PrismHarness(
        drivers={"f": lambda: store}, stores={"ephemeral": "f", "durable": "f"}
    )
    session = harness.for_(H.Participant("User", 1)).session("chat")
    ran: list[str] = []

    class Tool:
        def __init__(self, name: str) -> None:
            self.name = name

        def handle(self, arguments: dict[str, Any]) -> str:
            ran.append(str(arguments.get("token")))
            return "ran"

    modes = H.ModeRegistry(
        {
            "default": "m",
            "modes": {
                "m": {
                    "system_prompt": "x",
                    "max_steps": 9,
                    "tools": ["echo", "shout"],
                    "requires_approval": ["echo"],
                }
            },
        }
    )
    tools = H.ToolRegistry().register(Tool("echo")).register(Tool("shout"))
    requests: list[H.LlmRequest] = []

    def client(request: H.LlmRequest) -> H.LlmResponse:
        requests.append(request)
        return H.LlmResponse(text="done", finish_reason="stop", tool_calls=[])

    runtime = H.AgentRuntime(
        client=client,
        modes=modes,
        tools=tools,
    )
    session.thread().record(rows)
    runtime.send(session, "")
    [request] = requests
    stored = _by_token([entry.message for entry in session.thread().messages()])
    return stored, _by_token(request.messages), ran


def _by_token(messages: list[dict[str, Any]]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for message in messages:
        for result in message.get("tool_results") or []:
            found.setdefault(str((result.get("args") or {}).get("token")), []).append(
                result["result"]
            )
    return found


@pytest.mark.parametrize(
    ("rows", "stored", "read"),
    [
        pytest.param(
            [
                _step([("", "echo", "t1"), ("", "echo", "t2"), ("b", "echo", "t3")], ["", "b", ""]),
                _step(
                    [("", "echo", "copy1"), ("", "echo", "copy2"), ("b", "echo", "copy3")],
                    ["", "b", ""],
                ),
            ],
            {"copy1": [], "copy2": [], "copy3": []},
            {"copy1": [MAY_HAVE_RUN], "copy2": [MAY_HAVE_RUN], "copy3": [MAY_HAVE_RUN]},
            id="a copy whose calls repeat an id",
        ),
        pytest.param(
            [
                _step(
                    [("a", "echo", "t0"), ("", "echo", "t1"), ("a", "echo", "t2")], ["a", "", "a"]
                ),
                _step(
                    [("a", "echo", "copy0"), ("", "echo", "copy1"), ("a", "echo", "copy2")],
                    ["a", "", "a"],
                ),
            ],
            {"copy0": [], "copy1": [], "copy2": []},
            {"copy0": [MAY_HAVE_RUN], "copy1": [MAY_HAVE_RUN], "copy2": [MAY_HAVE_RUN]},
            id="a copy whose calls repeat an id, all of them asked about in the first step",
        ),
        pytest.param(
            [
                _step([("b", "shout", "t0"), ("", "echo", "t1"), ("c", "echo", "t2")], ["c", ""]),
                _results([("b", "shout", "t0"), ("c", "echo", "t2")]),
                _step([("", "echo", "copy1"), ("c", "echo", "copy2")], ["c", ""]),
            ],
            {"copy1": [], "copy2": []},
            {"copy1": [MAY_HAVE_RUN], "copy2": [MAY_HAVE_RUN]},
            id="a copy whose calls do not repeat an id",
        ),
        pytest.param(
            [
                _step(
                    [
                        ("b", "echo", "t0"),
                        ("a", "shout", "t1"),
                        ("b", "echo", "t2"),
                        ("a", "echo", "t3"),
                    ],
                    ["b", "b"],
                ),
                _results([("a", "shout", "t1")]),
            ],
            {"t0": [], "t2": [], "t3": []},
            {"t0": [MAY_HAVE_RUN], "t2": [MAY_HAVE_RUN], "t3": [MAY_HAVE_RUN]},
            id="a gated call sharing its id with a call that has a result",
        ),
    ],
)
def test_reads_one_result_for_each_gated_call_of_a_step_the_application_recorded(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    stored: dict[str, list[str]],
    read: dict[str, list[str]],
) -> None:
    in_the_store, in_the_request, ran = _first_resume(tmp_path, rows)

    assert ran == []
    assert {token: in_the_store.get(token, []) for token in stored} == stored
    assert {token: in_the_request.get(token, []) for token in read} == read
