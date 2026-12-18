"""The cross-language thread-rows corpus from prism-parity.

The rows this port stores for a run, and what it replays them as. A PHP app and
a Python agent can share a session; if the rows differed, one would resume the
other's approval against the wrong call, or replay a conversation a provider
refuses.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    Durability,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolCallInput,
    ToolRegistry,
    assistant_row,
    ended_by_start_row,
    thread_view,
    tool_result_row,
)
from prism_harness.plans.thread_facts import approval_decisions
from prism_harness.thread_rows import (
    answering_step,
    as_ran,
    bound_step,
    call_results,
    ended_approval_ids,
    new_results,
    owned_rows,
    paired_requests,
    pending_approval_ids,
    placed_rows,
    started_row,
    step_calls,
)
from prism_harness.tool_arguments import usable_arguments


def with_wire_ids(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from prism_harness.wire_ids import with_wire_ids as wire

    return wire(rows)


TEXT = (Path(__file__).parent / "fixtures" / "harness-thread-rows.json").read_text(encoding="utf-8")
#: prism-parity fbbc168 (suites/harness-thread-rows/cases.json), line endings as LF.
PINNED = "47c14566f4a6026da6954042e1ed17fcef8b7adac1d5e2d5d6a49a1c0dd9e92b"
CORPUS: dict[str, Any] = json.loads(TEXT)


def rows_for(case: dict[str, Any]) -> list[Any]:
    """The same conversion prism-parity's recorder makes."""
    if case.get("read") == "approval_states":
        # Which approvals read ended by a runner start (G-387 round 13), read
        # from the stored rows by the harness's own reader, one entry per id
        # asked about, in order.
        ended = ended_approval_ids(case["stored"])
        return [
            {"approval_id": approval, "ended_by_start": approval in ended}
            for approval in case["approvals"]
        ]

    if case.get("read") == "call_outcomes":
        # 0.6.0 (G-387 round 16): whether each call of the step at 1-based
        # ``step`` has an outcome among the rows it owns, paired as every
        # reader pairs results.
        at = case["step"] - 1
        answered = call_results(step_calls(case["stored"][at]), owned_rows(case["stored"], at))
        return [index in answered for index in range(len(step_calls(case["stored"][at])))]

    if case.get("read") == "approval_reads":
        # 0.6.0: what each approval reads: pending, and the decision that
        # stands (true, false, or none).
        stored = case["stored"]
        pending = pending_approval_ids(stored)
        decided = approval_decisions(stored)
        return [
            {
                "approval_id": approval,
                "pending": approval in pending,
                "decision": decided.get(approval),
            }
            for approval in case["approvals"]
        ]

    if "fold" in case:
        return thread_view(case["fold"])

    if "place" in case:
        # 0.5.1 (G-387 round 15): the rows AS STORED, ``harness: true`` on a
        # row the harness wrote, positions 1-based by index; what a provider
        # is sent (the harness's own placement, then the fold), as a READER
        # takes it: a tail step's open calls are left open (round 18). 0.10.0:
        # as a request SENDS them, every call under a wire id no earlier row
        # of the request used (the reference's requestView).
        return with_wire_ids(placed_rows(case["place"]))

    spec = case["input"]

    if spec["write"] == "answer":
        # 0.6.0: the answer row the resolver writes for the step at
        # ``position``: only the results the step does not hold yet, the
        # decisions, and the step's mark when a result is kept.
        stored = spec["stored"]
        at = spec["position"] - 1
        row = tool_result_row(new_results(stored, at, spec["results"]), spec["decisions"])
        if not row["tool_results"] and not row["tool_approval_responses"]:
            return []
        return [answering_step(row, spec["position"]) if row["tool_results"] else row]

    if spec["write"] == "started":
        # The write-ahead row the resolver records before it runs a call.
        return [
            started_row(
                {"id": spec["tool_call_id"], "name": spec["tool_name"]},
                spec["approval_id"],
                spec["position"],
            )
        ]

    if spec["write"] == "ended_by_start":
        # The row a runner start's task row closes a child's pending calls
        # with (G-387): the harness's own writer, handed the calls and each
        # call's own approval, paired as the runtime pairs the parked step.
        step = {
            "tool_calls": spec["tool_calls"],
            "tool_approval_requests": spec["approval_requests"],
        }
        own: dict[int, str] = {
            index: request["approval_id"]
            for request, index in paired_requests(step)
            if index is not None
        }
        return [
            ended_by_start_row(
                [
                    ToolCallInput(
                        id=call["id"],
                        name=call["name"],
                        arguments=call["arguments"],
                        result_id=call.get("result_id"),
                    )
                    for call in spec["tool_calls"]
                ],
                [own.get(index) for index in range(len(spec["tool_calls"]))],
            )
        ]

    if spec["write"] == "model_call":
        # 0.9.0: a model call as the thread STORES it (what ran: the object
        # core runs it with, or the marker, flagged), with its OpenAI
        # function_call item carrying the raw text as the provider sent it;
        # then core's own decision: whether it runs, and with what.
        usable = usable_arguments(spec["arguments"])
        return [
            as_ran(
                assistant_row(
                    "",
                    [
                        ToolCallInput(
                            id=spec["id"],
                            name=spec["tool"],
                            arguments=spec["arguments"],
                            result_id=spec["result_id"],
                        )
                    ],
                    {
                        "output_items": [
                            {
                                "id": spec["id"],
                                "type": "function_call",
                                "status": "completed",
                                "arguments": spec["arguments"],
                                "call_id": spec["result_id"],
                                "name": spec["tool"],
                            }
                        ]
                    },
                )
            ),
            {"runs": usable is not None, "runs_with": usable},
        ]

    if spec["write"] == "assistant":
        # ``bind`` (0.5.1): the step as the thread stores it, each request
        # bound to its call (``harness_call``). Each call stored as what ran,
        # in the row and its tool-call items (0.9.0, as the thread writes it).
        bind = bound_step if spec.get("bind") else (lambda row: row)
        return [
            bind(
                as_ran(
                    assistant_row(
                        spec["content"],
                        [
                            ToolCallInput(
                                id=call["id"],
                                name=call["name"],
                                arguments=call["arguments"],
                                result_id=call.get("result_id"),
                                reasoning_id=call.get("reasoning_id"),
                                reasoning_summary=call.get("reasoning_summary"),
                            )
                            for call in spec["tool_calls"]
                        ],
                        spec["additional_content"],
                        spec["approval_requests"],
                    )
                )
            )
        ]

    return [
        tool_result_row(
            [
                {
                    "tool_call_id": result["tool_call_id"],
                    "tool_name": result["tool_name"],
                    "args": result["args"],
                    "result": result["result"],
                    "tool_call_result_id": result.get("tool_call_result_id"),
                    "artifacts": [],
                }
                for result in spec["results"]
            ],
            spec["decisions"],
        )
    ]


class _Durable(MemorySessionStore):
    def durability(self) -> Durability:
        return Durability.DURABLE


class _CityTool:
    def __init__(self, name: str, results: dict[str, str]) -> None:
        self._name = name
        self._results = results

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        return self._results.get(str(args.get("city")), "")


def in_run(spec: dict[str, Any]) -> Any:
    """An IN-RUN case (0.10.0), run through the public runtime: a model that
    takes ``model_steps`` (each a step of tool calls, then a stop), each
    call's result ``tool_results[city]``. Its output is the messages of the
    1-based model request ``request``, or, for ``observe: stored_ids``, the
    stored call ids and approval request call ids."""
    harness = PrismHarness(
        drivers={"m": MemorySessionStore, "d": _Durable},
        stores={"ephemeral": "m", "durable": "d"},
    )
    session = harness.for_(Participant("User", 1)).session("in-run")
    names = list(
        dict.fromkeys(call["name"] for step in spec["model_steps"] for call in step["tool_calls"])
    )
    tools = ToolRegistry()
    for name in names:
        tools.register(_CityTool(name, spec["tool_results"]))
    steps = list(spec["model_steps"])
    requests: list[list[dict[str, Any]]] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(json.loads(json.dumps(request.messages)))
        if not steps:
            return LlmResponse(text="Done.", finish_reason="stop")
        step = steps.pop(0)
        return LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[
                LlmToolCall(call["id"], call["name"], call["arguments"], call.get("result_id"))
                for call in step["tool_calls"]
            ],
        )

    runtime = AgentRuntime(
        client=client,
        modes=ModeRegistry(
            {
                "default": "m",
                "modes": {
                    "m": {
                        "system_prompt": "Corpus.",
                        "tools": names,
                        "max_steps": len(steps) + 2,
                        "requires_approval": spec.get("approval_required", []),
                    }
                },
            }
        ),
        tools=tools,
    )
    session.using_mode("m")
    runtime.send(session, spec["prompt"])
    if spec.get("observe") == "stored_ids":
        stored = [
            entry.message
            for entry in session.thread().messages()
            if entry.message.get("type") == "assistant"
        ]
        return {
            "call_ids": [call["id"] for row in stored for call in row.get("tool_calls") or []],
            "approval_tool_call_ids": [
                request["tool_call_id"]
                for row in stored
                for request in row.get("tool_approval_requests") or []
            ],
        }
    return requests[spec.get("request", 1) - 1]


#: The rows the corpus holds no recording of this port for (its value is
#: null). Each is held to the REFERENCE's recording instead.
UNRECORDED = frozenset(case["id"] for case in CORPUS["cases"] if case["rows"].get("py") is None)


def test_the_corpus_is_the_vendored_file_byte_for_byte() -> None:
    digest = hashlib.sha256(TEXT.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    assert digest == PINNED


def test_is_the_whole_suite_not_a_subset_someone_trimmed_to_green() -> None:
    assert len(CORPUS["cases"]) == 80
    assert UNRECORDED == {"thr-0078", "thr-0079"}


def output_for(case: dict[str, Any]) -> Any:
    """What this port produces for a case. A refused value is recorded as
    ``{"refused": "<code>"}`` (the harness's own code, never its message); a
    stored row value is always a list, so the two cannot be confused."""
    try:
        return in_run(case["in_run"]) if "in_run" in case else rows_for(case)
    except HarnessError as error:
        return {"refused": error.code}


#: Set to an absolute path to write what this port produces for every row
#: (for the parity recorder): each case id to its value as compact JSON text.
RECORD = os.environ.get("HARNESS_THREAD_ROWS_RECORD", "")

if RECORD:

    def test_records_this_ports_rows() -> None:
        recorded = {
            case["id"]: json.dumps(output_for(case), ensure_ascii=False, separators=(",", ":"))
            for case in CORPUS["cases"]
        }
        Path(RECORD).write_text(
            json.dumps(recorded, ensure_ascii=False, indent=2), encoding="utf-8", newline=""
        )


@pytest.mark.parametrize("case", CORPUS["cases"], ids=[case["id"] for case in CORPUS["cases"]])
def test_stores_and_replays_the_rows_the_corpus_records_for_this_port(case: dict[str, Any]) -> None:
    produced = json.dumps(output_for(case), ensure_ascii=False, separators=(",", ":"))

    expected = case["rows"]["php"] if case["id"] in UNRECORDED else case["rows"]["py"]
    assert produced == expected


def test_the_contradicting_row_is_refused_with_the_pairing_code() -> None:
    """thr-0049, by the ruling it is held to: refused, not sent."""
    case = next(case for case in CORPUS["cases"] if case["id"] == "thr-0049")
    assert output_for(case) == {"refused": "duplicate_tool_call_id"}


def test_agrees_with_the_reference_and_the_typescript_port_on_every_recorded_row() -> None:
    for case in CORPUS["cases"]:
        if case["id"] in UNRECORDED:
            assert case["agrees"] is False, case["id"]
            continue
        assert [case["rows"]["ts"], case["rows"]["py"]] == [case["rows"]["php"]] * 2, case["id"]
        assert case["agrees"] is True, case["id"]
