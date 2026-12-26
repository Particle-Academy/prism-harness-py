"""The work for a stored chat grows with its length, not with its square.

Counted, not timed: how often a stored row is read, and how often the position of
one is looked up.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from prism_harness.thread_rows import replaced_steps, thread_view


class Position(int):
    looked_up = 0

    def __hash__(self) -> int:
        Position.looked_up += 1
        return super().__hash__()

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other)


class Row:
    """A row the harness recorded."""

    read = 0
    harness = True
    recorded_as = None

    def __init__(self, position: int, message: dict[str, Any]) -> None:
        self.position = Position(position)
        self.run_id = f"run-{(position - 1) // 3}"
        self._message = message

    @property
    def message(self) -> dict[str, Any]:
        Row.read += 1
        return self._message


def a_chat(steps: int) -> list[Row]:
    """Each step holds one gated call and its result."""
    rows: list[Row] = []
    for at in range(steps):
        call = {"id": f"c_{at}", "name": "echo", "arguments": {"value": at}}
        question = {"approval_id": f"apr_{at}", "tool_call_id": f"c_{at}", "arguments_format": 1}
        done = {"tool_call_id": f"c_{at}", "tool_name": "echo", "args": {"value": at}}
        for message in (
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [call],
                "tool_approval_requests": [question],
            },
            {
                "type": "tool_result",
                "tool_results": [{**done, "result": "done"}],
                "harness_answers_step": {"position": 3 * at + 2},
            },
        ):
            rows.append(Row(len(rows) + 1, message))
    return rows


READERS: dict[str, Callable[[list[Row]], object]] = {
    "replaced_steps": lambda rows: replaced_steps(rows, lambda _: True),
    "thread_view": lambda rows: thread_view([row.message for row in rows], rows),
}


def work(reader: str, steps: int) -> int:
    rows = a_chat(steps)
    Row.read = Position.looked_up = 0
    READERS[reader](rows)
    return Row.read + Position.looked_up


@pytest.mark.parametrize("reader", READERS)
def test_a_chat_four_times_as_long_takes_about_four_times_the_work(reader: str) -> None:
    assert work(reader, 200) < 5 * work(reader, 50)
