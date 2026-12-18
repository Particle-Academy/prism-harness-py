"""An approval's binding reads arguments as the same values pairing reads.

The digest a binding names (``args_digest``) and the key that pairs copies of
a call (``_canonical``) agree on which arguments are the same: keys in any
order, ``1`` and ``1.0``, ``-0.0`` and ``0`` are the same; ``true`` is not
``1``; and an integer is bound EXACTLY at any size, so ``2**53`` and
``2**53 + 1`` are two different arguments. Argument text that is not JSON
(unparsable, or carrying NaN or Infinity) cannot be bound: it is refused with
``malformed_tool_call_arguments``. A decision whose binding names a digest
the arguments no longer have fails closed: its call never runs.

The seam tests enter at ``send``, ``record_approval`` and ``Thread.record``,
or change the thread as a store writer would leave it.
"""

from __future__ import annotations

import hashlib
import socket
from collections.abc import Iterator
from typing import Any

import pytest
from test_repeated_call_ids import Recording, park, rows
from test_step_allowance import rewrite_paused_row

from prism_harness import HarnessError, args_digest, canonical_json, record_approval
from prism_harness.thread_rows import (
    CALL_BINDING,
    NOT_THE_APPROVED_CALL,
    _canonical,
    binding_digest,
    binds,
)

BIG = 2**53


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


SAME = [
    ({"n": 1}, {"n": 1.0}),
    ({"n": 0}, {"n": -0.0}),
    ({"a": 1, "b": [2.0, {"c": -0.0}]}, {"b": [2, {"c": 0}], "a": 1.0}),
    ({"n": BIG}, {"n": float(BIG)}),
]
DIFFERENT = [
    ({"n": True}, {"n": 1}),
    ({"n": False}, {"n": 0}),
    ({"n": BIG}, {"n": BIG + 1}),
    ({"n": -BIG}, {"n": -BIG - 1}),
    ({"n": 2 * BIG}, {"n": 2 * BIG + 1}),
    ({"n": BIG + 1}, {"n": float(BIG)}),
    ({"n": 10**30}, {"n": 10**30 + 1}),
    ({"n": 1}, {"n": 1.5}),
    ({"n": 1}, {"n": "1"}),
]


@pytest.mark.parametrize(("left", "right"), SAME)
def test_the_binding_and_pairing_read_one_value_written_two_ways_as_one(
    left: object, right: object
) -> None:
    assert _canonical(left) == _canonical(right)
    assert args_digest(left) == args_digest(right)
    assert binding_digest(left) == binding_digest(right)


@pytest.mark.parametrize(("left", "right"), DIFFERENT)
def test_the_binding_and_pairing_keep_different_values_apart(left: object, right: object) -> None:
    assert _canonical(left) != _canonical(right)
    assert args_digest(left) != args_digest(right)
    assert binding_digest(left) != binding_digest(right)


def test_big_integers_one_apart_get_different_binding_digests() -> None:
    assert binding_digest({"n": 9007199254740992}) != binding_digest({"n": 9007199254740993})
    assert binding_digest('{"n":9007199254740992}') != binding_digest('{"n":9007199254740993}')
    assert binding_digest('{"n":9007199254740993}') == binding_digest({"n": 9007199254740993})


def test_an_integer_too_large_for_a_float_is_still_bound() -> None:
    huge = {"n": 10**400}
    assert args_digest(huge) != args_digest({"n": 10**400 + 1})
    assert binding_digest(huge).startswith("sha256:")


def test_the_digest_of_ordinary_arguments_is_unchanged() -> None:
    for value in ({"city": "Paris"}, {"text": "hi", "a": [1, 2.5]}, {"n": 1.5, "m": 1e21}):
        expected = "sha256:" + hashlib.sha256(canonical_json(value).encode()).hexdigest()
        assert args_digest(value) == expected


@pytest.mark.parametrize(
    "text",
    ["{bad", "]", '{"n": 1', '{"n":NaN}', '{"n":Infinity}', '{"n":-Infinity}', "[NaN]"],
)
def test_argument_text_that_is_not_json_cannot_be_bound(text: str) -> None:
    with pytest.raises(HarnessError) as caught:
        binding_digest(text)
    assert caught.value.code == "malformed_tool_call_arguments"


@pytest.mark.parametrize("text", ["{bad", '{"n":NaN}'])
def test_a_request_never_binds_a_call_whose_argument_text_is_not_json(text: str) -> None:
    request = {CALL_BINDING: {"tool_name": "echo", "args_digest": binding_digest({})}}
    assert not binds(request, {"name": "echo", "arguments": text})
    assert not binds(request, {"name": "echo", "arguments": {}}, text)


def test_a_binding_to_one_big_integer_never_binds_its_neighbour() -> None:
    request = {CALL_BINDING: {"tool_name": "echo", "args_digest": binding_digest({"n": BIG})}}
    assert binds(request, {"name": "echo", "arguments": {"n": BIG}})
    assert not binds(request, {"name": "echo", "arguments": {"n": BIG + 1}})
    assert not binds(request, {"name": "echo", "arguments": {"n": BIG}}, {"n": BIG + 1})


def _resume(world: Recording, times: int = 2) -> None:
    for _ in range(times):
        world.text("Done.")
        world.fresh().runtime.send(world.root(), "")


def _outcomes(world: Recording) -> list[str]:
    return [
        entry["result"]
        for row in rows(world.root())
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results") or []
    ]


def test_an_approved_call_with_a_big_integer_runs_once_with_that_exact_integer() -> None:
    world = Recording()
    _, approvals = park(world, ("c1", "echo", {"n": BIG + 1}))
    record_approval(world.fresh().root(), approvals[0], True)
    _resume(world)
    assert world.ran_with == [("echo", {"n": BIG + 1})]


def test_a_decision_bound_under_a_digest_the_arguments_no_longer_have_never_runs() -> None:
    """A binding written by the earlier digest form, where integers beyond
    2**53 were written as doubles, names another digest: the call fails
    closed."""
    world = Recording()
    _, approvals = park(world, ("c1", "echo", {"n": BIG + 1}))
    earlier = "sha256:" + hashlib.sha256(canonical_json({"n": BIG + 1}).encode()).hexdigest()
    assert earlier != binding_digest({"n": BIG + 1})

    def earlier_form(row: dict[str, Any]) -> None:
        row["tool_approval_requests"][0][CALL_BINDING]["args_digest"] = earlier

    rewrite_paused_row(world.root(), earlier_form)
    record_approval(world.fresh().root(), approvals[0], True)
    _resume(world)
    assert world.ran_with == []
    assert _outcomes(world) == [NOT_THE_APPROVED_CALL]
