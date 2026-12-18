"""A copy of a waiting step that differs only in how a number is written is
the same step.

A host that re-encodes a step's arguments may write ``1.0`` as ``1`` (or the
reverse), ``1e0`` for ``1``, or ``-0.0`` for ``0``: the value is unchanged, so
the copy is read exactly as a byte-identical copy is. A copy whose VALUE
differs (another number, ``true`` for ``1``, a non-finite number, an integer
beyond the range a float holds exactly) is still a changed copy, read as a new
step that waits on its own decision.

Every scenario enters at the public seams (``send``, ``record_approval``,
``Thread.record``); the model is scripted and the network is refused.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest
from test_invariant_matrix import _Resolving

from prism_harness import HarnessError, LlmResponse, LlmToolCall, record_approval
from prism_harness.thread_rows import _canonical, _copy_key

BIG = 2**53


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


def _recopy(world: _Resolving, arguments: object) -> None:
    """A host records step 1 again, its one call carrying ``arguments``."""
    thread = world.root().thread()
    step = next(e for e in thread.messages() if e.message["type"] == "assistant")
    copy = dict(step.message)
    copy["tool_calls"] = [{**copy["tool_calls"][0], "arguments": arguments}]
    thread.record([copy])


def _observe(world: _Resolving, stopped: str | None) -> dict[str, Any]:
    rows = [entry.message for entry in world.fresh().root().thread().messages()]
    return {
        "stopped": stopped,
        "outcomes": [
            entry["result"]
            for row in rows
            if row.get("type") == "tool_result"
            for entry in row["tool_results"]
            if entry["tool_call_id"] == "c1"
        ],
        "ran": list(world.ran_with),
    }


def _parked(original: dict[str, Any]) -> tuple[_Resolving, str]:
    world = _Resolving()
    world.queue.append(
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("c1", "echo", original)],
        )
    )
    parked = world.runtime.send(world.root(), "Go")
    return world, parked.pending_approvals[0].id


def copied_while_the_approved_call_runs(
    original: dict[str, Any], arguments: object
) -> dict[str, Any]:
    """Step 1 asks for ``echo`` with ``original``; it is approved, and while
    the approved call runs a host records step 1 again with ``arguments``."""
    world, approval = _parked(original)
    record_approval(world.fresh().root(), approval, True)
    world.text("Done.")
    world.fresh()
    world.during = lambda: _recopy(world, arguments)
    stopped: str | None = None
    try:
        world.runtime.send(world.root(), "")
    except HarnessError as error:
        stopped = str(error.code)
    return _observe(world, stopped)


def copied_before_the_decision(original: dict[str, Any], arguments: object) -> dict[str, Any]:
    """Step 1 asks for ``echo`` with ``original`` and parks; a host records
    it again with ``arguments``; the person then approves it and the session
    resumes."""
    world, approval = _parked(original)
    _recopy(world, arguments)
    stopped: str | None = None
    try:
        record_approval(world.fresh().root(), approval, True)
    except HarnessError as error:
        stopped = str(error.code)
    world.text("Done.")
    try:
        world.fresh().runtime.send(world.root(), "")
    except HarnessError as error:
        stopped = stopped or str(error.code)
    return _observe(world, stopped)


SAME_VALUE = [
    (1, {"n": 1.0}),
    (1, '{"n": 1e0}'),
    (1, '{"n":1.0}'),
    (1.0, {"n": 1}),
    (0, {"n": -0.0}),
    (0, '{"n":-0.0}'),
    (-0.0, {"n": 0}),
    ({"m": [{"k": 2}], "n": 1}, {"m": [{"k": 2.0}], "n": 1.0}),
    (-BIG, {"n": float(-BIG)}),
]
SAME_IDS = [
    "1-as-1.0",
    "1-as-1e0-text",
    "1-as-1.0-text",
    "1.0-as-1",
    "0-as-minus-0.0",
    "0-as-minus-0.0-text",
    "minus-0.0-as-0",
    "nested-integral-floats",
    "minus-2^53-as-float",
]


def _step(n: object) -> dict[str, Any]:
    """Step 1's arguments: ``{"n": n}``, or ``n`` itself when it is a map."""
    return n if isinstance(n, dict) else {"n": n}


@pytest.mark.parametrize(("n", "arguments"), SAME_VALUE, ids=SAME_IDS)
def test_a_copy_recorded_while_the_approved_call_runs_that_only_writes_a_number_differently_is_the_same_step(
    n: object, arguments: object
) -> None:
    exact = copied_while_the_approved_call_runs(_step(n), _step(n))
    assert exact["stopped"] is None
    assert len(exact["ran"]) == 1
    assert copied_while_the_approved_call_runs(_step(n), arguments) == exact


@pytest.mark.parametrize(("n", "arguments"), SAME_VALUE, ids=SAME_IDS)
def test_a_copy_recorded_before_the_decision_that_only_writes_a_number_differently_is_the_same_step(
    n: object, arguments: object
) -> None:
    exact = copied_before_the_decision(_step(n), _step(n))
    assert exact["stopped"] is None
    assert len(exact["ran"]) == 1
    assert copied_before_the_decision(_step(n), arguments) == exact


CHANGED_VALUE = [
    (1, {"n": 2}),
    (1, {"n": 1.5}),
    (1, {"n": True}),
    (True, {"n": 1}),
    (0, {"n": False}),
    (1, '{"n": NaN}'),
    (1, '{"n": Infinity}'),
    (1, '{"n": -Infinity}'),
    (BIG + 1, {"n": float(BIG + 1)}),
    (BIG + 1, {"n": BIG}),
    (2 * BIG, {"n": float(2 * BIG)}),
    (1, {"n": "1"}),
]
CHANGED_IDS = [
    "1-to-2",
    "1-to-1.5",
    "1-to-true",
    "true-to-1",
    "0-to-false",
    "1-to-nan-text",
    "1-to-infinity-text",
    "1-to-minus-infinity-text",
    "2^53+1-to-its-float",
    "2^53+1-to-2^53",
    "2^54-to-its-float",
    "1-to-string-1",
]


@pytest.mark.parametrize(("n", "arguments"), CHANGED_VALUE, ids=CHANGED_IDS)
def test_a_copy_recorded_while_the_approved_call_runs_with_a_changed_value_waits_on_its_own_decision(
    n: object, arguments: object
) -> None:
    changed = copied_while_the_approved_call_runs(_step(n), arguments)
    # Only the approved call ran, once; the changed copy is a new step that
    # stops the resume before its next model step.
    assert len(changed["ran"]) == 1
    assert changed["stopped"] == "run_not_permitted"
    assert changed != copied_while_the_approved_call_runs(_step(n), _step(n))


# The comparison key itself.


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"n": 1}, {"n": 1.0}),
        ({"n": 0}, {"n": -0.0}),
        ({"n": -0.0}, {"n": 0.0}),
        ([1, {"a": [2.0, -0.0]}], [1.0, {"a": [2, 0]}]),
        ({"n": BIG}, {"n": float(BIG)}),
        ({"n": -BIG}, {"n": float(-BIG)}),
        ({"n": 1.5}, {"n": 1.5}),
    ],
)
def test_the_canonical_form_reads_one_value_written_two_ways_as_one(
    left: object, right: object
) -> None:
    assert _canonical(left) == _canonical(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"n": True}, {"n": 1}),
        ({"n": False}, {"n": 0}),
        ({"n": True}, {"n": 1.0}),
        ({"n": BIG + 1}, {"n": float(BIG + 1)}),
        ({"n": BIG + 1}, {"n": BIG}),
        ({"n": 2 * BIG}, {"n": float(2 * BIG)}),
        ({"n": 1}, {"n": 1.5}),
        ({"n": 1}, {"n": "1"}),
    ],
)
def test_the_canonical_form_keeps_different_values_apart(left: object, right: object) -> None:
    assert _canonical(left) != _canonical(right)


def test_big_integers_one_apart_key_differently_in_the_canonical_form_and_the_call_key() -> None:
    above, at = {"n": 9007199254740993}, {"n": 9007199254740992}
    assert _canonical(above) != _canonical(at)
    assert _canonical(above) == _canonical({"n": 9007199254740993})

    def call(arguments: object) -> dict[str, Any]:
        return {"id": "c1", "name": "echo", "arguments": arguments}

    assert _copy_key(call(above)) != _copy_key(call(at))
    assert _copy_key(call('{"n":9007199254740993}')) != _copy_key(call('{"n":9007199254740992}'))
    assert _copy_key(call(above)) == _copy_key(call('{"n":9007199254740993}'))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_number_equals_nothing_in_the_canonical_form(bad: float) -> None:
    assert _canonical({"n": bad}) != _canonical({"n": bad})
    for other in (0, 1, 0.0, None, "NaN", "Infinity", True):
        assert _canonical({"n": bad}) != _canonical({"n": other})


@pytest.mark.parametrize("text", ['{"n":NaN}', '{"n":Infinity}', '{"n":-Infinity}'])
def test_a_non_finite_number_in_argument_text_keys_as_that_text_and_matches_no_number(
    text: str,
) -> None:
    def call(arguments: object) -> dict[str, Any]:
        return {"id": "c1", "name": "echo", "arguments": arguments}

    assert _copy_key(call(text)) == _copy_key(call(text))
    for other in ({"n": 0}, {"n": 1}, {"n": None}, {"n": "NaN"}, '{"n":0}'):
        assert _copy_key(call(text)) != _copy_key(call(other))


def test_the_canonical_form_never_maps_a_large_integer_through_a_float() -> None:
    # Integers keep every digit: no float rounding ever reaches them.
    for value in (BIG + 1, -(BIG + 1), 10**30, -(10**30)):
        assert _canonical({"n": value}) == '{"n":' + str(value) + "}"
