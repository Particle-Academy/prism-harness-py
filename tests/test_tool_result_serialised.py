"""A tool result JSON cannot hold exactly fails its own call, and only that call.

Two calls in one step: ``a`` returns a plain string, ``b`` returns a value
JSON cannot hold exactly: bytes, a set, a frozenset, a cycle, NaN or
Infinity, or a mapping with a key that is not a string (JSON would write
``1``, ``None``, ``True`` or ``1.5`` as a different, string key). ``b``'s
outcome is exactly the fixed refusal, with nothing of the value and no
exception text; ``a`` keeps its real result. Each call runs once and is
answered once, in either order, approved or not, and later resumes add
nothing. A top-level ``None`` is recorded as ``null``, as JSON writes it.
Entered at the public seam: ``send`` and ``record_approval``.
"""

from __future__ import annotations

import json
import math
import tracemalloc
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import pytest
from test_runtime import a_session, once

from prism_harness import (
    AgentRuntime,
    LlmToolCall,
    ModeRegistry,
    Session,
    ToolRegistry,
    record_approval,
)

REFUSED = "The tool's result could not be serialised, so it was not recorded."
MARK = "MARK-VALUE"


class Returns:
    def __init__(self, name: str, counts: dict[str, int], value: Callable[[], Any]) -> None:
        self._name = name
        self._counts = counts
        self._value = value

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._counts[self._name] = self._counts.get(self._name, 0) + 1
        return self._value()


def _cycle() -> Any:
    looped: dict[str, Any] = {"note": MARK}
    looped["self"] = looped
    return looped


UNHELD: dict[str, Callable[[], Any]] = {
    "bytes": lambda: MARK.encode(),
    "set": lambda: {MARK},
    "frozenset": lambda: frozenset({MARK}),
    "cycle": _cycle,
    "nan": lambda: {"note": MARK, "v": math.nan},
    "infinity": lambda: [MARK, math.inf],
    "negative-infinity": lambda: {"note": MARK, "v": -math.inf},
    "int-key": lambda: {1: MARK},
    "none-key": lambda: {None: MARK},
    "bool-key": lambda: {True: MARK},
    "float-key": lambda: {1.5: MARK},
    "nested-int-key": lambda: {"rows": [{"ok": 1}, {2: MARK}]},
    "colliding-keys": lambda: {1: MARK, "1": MARK},
    "colliding-str-subclass-keys": lambda: _colliding_keys(),
}


class _Twin(str):
    """Two of these with the same text are different keys of one dict."""

    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        return self is other


def _colliding_keys() -> Any:
    held: dict[Any, Any] = {}
    held[_Twin("k")] = MARK
    held[_Twin("k")] = MARK
    return held


def a_runtime(
    counts: dict[str, int], value: Callable[[], Any], gated: bool, order: str
) -> AgentRuntime:
    calls = [LlmToolCall("c1", "a", {}), LlmToolCall("c2", "b", {})]
    if order == "b-first":
        calls.reverse()
    modes = ModeRegistry(
        {
            "default": "work",
            "modes": {
                "work": {
                    "system_prompt": "Work.",
                    "tools": ["a", "b"],
                    "max_steps": 4,
                    "requires_approval": ["a", "b"] if gated else [],
                }
            },
        }
    )
    return AgentRuntime(
        client=once(calls),
        modes=modes,
        tools=ToolRegistry()
        .register(Returns("a", counts, lambda: "a-result"))
        .register(Returns("b", counts, value)),
    )


def outcomes(session: Session) -> list[dict[str, str]]:
    """Each tool result row's outcomes by call id, row by row."""
    return [
        {entry["tool_call_id"]: entry["result"] for entry in m.message["tool_results"]}
        for m in session.thread().messages()
        if m.message["type"] == "tool_result" and m.message["tool_results"]
    ]


def drive(value: Callable[[], Any], gated: bool, order: str) -> tuple[Session, dict[str, int]]:
    """The first send, every approval granted, then two resumes."""
    session = a_session("work")
    counts: dict[str, int] = {}
    runtime = a_runtime(counts, value, gated, order)
    first = runtime.send(session, "go")
    if gated:
        assert len(first.pending_approvals) == 2
        for pending in first.pending_approvals:
            record_approval(session, pending.id, True)
    for _ in range(2):
        runtime.send(session, "")
    return session, counts


@pytest.mark.parametrize("order", ["a-first", "b-first"])
@pytest.mark.parametrize("gated", [True, False], ids=["approved", "ungated"])
@pytest.mark.parametrize("kind", list(UNHELD))
def test_a_result_json_cannot_hold_exactly_fails_only_its_own_call(
    kind: str, gated: bool, order: str
) -> None:
    session, counts = drive(UNHELD[kind], gated, order)

    assert counts == {"a": 1, "b": 1}
    assert outcomes(session) == [{"c1": "a-result", "c2": REFUSED}]
    stored = json.dumps([m.message for m in session.thread().messages()])
    assert MARK not in stored
    assert "serializable" not in stored
    assert "Circular" not in stored


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (lambda: None, "null"),
        (lambda: {"k": [1, 2.5, True, None, "s"]}, '{"k": [1, 2.5, true, null, "s"]}'),
        (lambda: ("t", 1), '["t", 1]'),
        (lambda: "plain", "plain"),
    ],
    ids=["none", "string-keys", "tuple", "string"],
)
@pytest.mark.parametrize("gated", [True, False], ids=["approved", "ungated"])
def test_a_result_json_holds_exactly_is_recorded(
    value: Callable[[], Any], text: str, gated: bool
) -> None:
    session, counts = drive(value, gated, "a-first")

    assert counts == {"a": 1, "b": 1}
    assert outcomes(session) == [{"c1": "a-result", "c2": text}]


class _ClassReadRaisesInt(int):
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        raise RuntimeError(MARK)


class _ClassReadRaisesStr(str):
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        raise RuntimeError(MARK)


INCONSISTENT = (
    "The tool result passed to the harness does not match its own serialised form, "
    "so it was refused."
)


@pytest.mark.parametrize(
    "value",
    [
        lambda: {"k": [_ClassReadRaisesInt(3)]},
        lambda: {_ClassReadRaisesStr("k"): 1},
    ],
    ids=["item", "key"],
)
@pytest.mark.parametrize("order", ["a-first", "b-first"])
@pytest.mark.parametrize("gated", [True, False], ids=["approved", "ungated"])
def test_a_result_whose_class_read_raises_fails_only_its_own_call(
    value: Callable[[], Any], gated: bool, order: str
) -> None:
    session, counts = drive(value, gated, order)

    assert counts == {"a": 1, "b": 1}
    assert outcomes(session) == [{"c1": "a-result", "c2": INCONSISTENT}]
    assert MARK not in json.dumps([m.message for m in session.thread().messages()])


class _ItemsHideAll(dict):  # type: ignore[type-arg]
    """A mapping JSON reads as empty (through ``items()``) while its storage
    holds itself."""

    def items(self) -> Any:
        return iter([])


def _hidden_cycle() -> Any:
    looped = _ItemsHideAll()
    dict.__setitem__(looped, "self", looped)
    return looped


class _ItemsRaise(dict):  # type: ignore[type-arg]
    def items(self) -> Any:
        raise RuntimeError(MARK)


class _IterRaise(list):  # type: ignore[type-arg]
    def __iter__(self) -> Any:
        raise RuntimeError(MARK)


def _shared_wide() -> Any:
    # A value shared by many places is not a cycle: JSON writes it in each.
    shared = {"leaf": [1, 2, 3]}
    return {"a": shared, "b": [shared, shared], "c": {"d": shared}}


@pytest.mark.parametrize(
    ("value", "recorded"),
    [
        (_hidden_cycle, None),
        (lambda: {"k": [_hidden_cycle()]}, None),
        (lambda: _IterRaise([1]), None),
        # Copied from its storage, which its own key and value reads agree
        # with: what it holds is recorded, and its raising items() never runs.
        (lambda: _ItemsRaise({"k": 1}), '{"k": 1}'),
        (lambda: {"k": _ItemsRaise({"j": 1})}, '{"k": {"j": 1}}'),
    ],
    ids=[
        "hidden-cycle",
        "nested-hidden-cycle",
        "iter-raises",
        "items-raises",
        "nested-items-raises",
    ],
)
@pytest.mark.parametrize("order", ["a-first", "b-first"])
@pytest.mark.parametrize("gated", [True, False], ids=["approved", "ungated"])
def test_a_result_that_hides_a_cycle_or_raises_when_read_fails_only_its_own_call(
    value: Callable[[], Any], recorded: str | None, gated: bool, order: str
) -> None:
    session, counts = drive(value, gated, order)

    assert counts == {"a": 1, "b": 1}
    (answered,) = outcomes(session)
    assert answered["c1"] == "a-result"
    if recorded is None:
        assert answered["c2"] in (REFUSED, INCONSISTENT)
    else:
        assert answered["c2"] == recorded
    assert MARK not in json.dumps([m.message for m in session.thread().messages()])


def test_a_result_sharing_a_value_in_many_places_is_recorded() -> None:
    session, counts = drive(_shared_wide, False, "a-first")

    assert counts == {"a": 1, "b": 1}
    assert outcomes(session) == [{"c1": "a-result", "c2": json.dumps(_shared_wide())}]


class _EndlessKeys(dict):  # type: ignore[type-arg]
    """JSON reads its storage through ``items()``; its own key iteration
    never ends."""

    def __iter__(self) -> Any:
        while True:
            yield "k"


class _EndlessItems(list):  # type: ignore[type-arg]
    def __iter__(self) -> Any:
        while True:
            yield MARK


@pytest.mark.parametrize(
    "value",
    [lambda: _EndlessKeys({"k": 1}), lambda: {"k": _EndlessItems([1])}],
    ids=["endless-keys", "endless-items"],
)
def test_a_result_whose_own_iteration_never_ends_fails_only_its_own_call(
    value: Callable[[], Any],
) -> None:
    session, counts = drive(value, False, "a-first")

    assert counts == {"a": 1, "b": 1}
    (answered,) = outcomes(session)
    assert answered["c1"] == "a-result"
    assert answered["c2"] in (REFUSED, INCONSISTENT)
    assert MARK not in json.dumps([m.message for m in session.thread().messages()])


def _reordered() -> Any:
    ordered = OrderedDict(a=1, b=2)
    ordered.move_to_end("a")
    return {"o": ordered, "top": ordered}


def test_an_ordered_mapping_is_recorded_in_its_own_order() -> None:
    session, counts = drive(_reordered, False, "a-first")

    assert counts == {"a": 1, "b": 1}
    assert outcomes(session) == [
        {"c1": "a-result", "c2": '{"o": {"b": 2, "a": 1}, "top": {"b": 2, "a": 1}}'}
    ]


class _ShiftingKey(str):
    """A key whose hash changes after its first read."""

    reads = 0

    def __hash__(self) -> int:
        _ShiftingKey.reads += 1
        return str.__hash__(self) if _ShiftingKey.reads == 1 else 7

    def __eq__(self, other: object) -> bool:
        return str.__eq__(self, other)


class _Fakes(dict):  # type: ignore[type-arg]
    def __missing__(self, key: Any) -> str:
        return "FAKE"

    def __getitem__(self, key: Any) -> Any:
        return "FAKE"


def _missing_fake() -> Any:
    _ShiftingKey.reads = 0
    fakes = _Fakes()
    dict.__setitem__(fakes, _ShiftingKey("a"), "REAL")
    return fakes


def test_a_result_is_copied_from_what_its_storage_holds_never_a_lookup() -> None:
    session, counts = drive(_missing_fake, False, "a-first")

    assert counts == {"a": 1, "b": 1}
    (answered,) = outcomes(session)
    assert "FAKE" not in answered["c2"]

    from prism_harness.runtime import _storage_copy

    assert _storage_copy(_missing_fake()) == {"a": "REAL"}


def test_copying_a_result_too_large_to_record_holds_little_more_than_the_limit() -> None:
    from prism_harness.runtime import _storage_copy

    level: Any = [0]
    for _ in range(3):
        level = [level] * 200_000
    tracemalloc.start()
    try:
        with pytest.raises(TypeError):
            _storage_copy(level)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 200 * 1024 * 1024


class _HashingKey(str):
    """A key whose own hash changes what the result holds when it runs."""

    ran = 0

    def __hash__(self) -> int:
        _HashingKey.ran += 1
        _INNER.append("INJECT")
        return str.__hash__(self)


class _ComparingKey(str):
    """A key whose own comparison runs code."""

    ran = 0

    def __eq__(self, other: object) -> bool:
        _ComparingKey.ran += 1
        return str.__eq__(self, other)

    __hash__ = str.__hash__


class _NotStr:
    ran = 0

    def __hash__(self) -> int:
        _NotStr.ran += 1
        return 1


_INNER: list[Any] = []


def _ordered_with(key: Any) -> Any:
    _INNER.clear()
    _INNER.append(1)
    ordered: OrderedDict[Any, Any] = OrderedDict()
    ordered[key] = _INNER  # storing it runs the key's own hash once
    _INNER[:] = [1]
    _HashingKey.ran = _ComparingKey.ran = _NotStr.ran = 0
    return ordered


@pytest.mark.parametrize("key", [_HashingKey("k"), _ComparingKey("k"), _NotStr()])
def test_an_ordered_mapping_is_copied_without_running_its_keys_own_code(key: Any) -> None:
    from prism_harness.runtime import _storage_copy

    ordered = _ordered_with(key)
    with pytest.raises(TypeError):
        _storage_copy(ordered)
    assert (_HashingKey.ran, _ComparingKey.ran, _NotStr.ran) == (0, 0, 0)
    assert _INNER == [1]


def test_an_ordered_mapping_with_a_pair_outside_its_own_order_is_refused() -> None:
    from prism_harness.runtime import _storage_copy

    ordered: OrderedDict[str, Any] = OrderedDict(a=1)
    dict.__setitem__(ordered, "secret", MARK)
    with pytest.raises(TypeError):
        _storage_copy(ordered)

    session, counts = drive(lambda: _hidden_pair(), False, "a-first")
    assert counts == {"a": 1, "b": 1}
    (answered,) = outcomes(session)
    assert answered["c1"] == "a-result"
    assert answered["c2"] == REFUSED
    assert MARK not in json.dumps([m.message for m in session.thread().messages()])


def _hidden_pair() -> Any:
    ordered: OrderedDict[str, Any] = OrderedDict(a=1)
    dict.__setitem__(ordered, "secret", MARK)
    return ordered


def test_a_result_whose_text_is_too_large_to_record_is_refused_while_the_copy_is_small() -> None:
    from prism_harness.runtime import MAX_RESULT_TEXT, _storage_copy

    chunk = "x" * 1_000_000
    shared = [chunk] * (MAX_RESULT_TEXT // len(chunk) + 1)
    tracemalloc.start()
    try:
        with pytest.raises(TypeError):
            _storage_copy(shared)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 50 * 1024 * 1024
    assert _storage_copy([chunk] * (MAX_RESULT_TEXT // len(chunk) - 1)) is not None
    keyed = {"x" * (MAX_RESULT_TEXT + 1): 1}
    with pytest.raises(TypeError):
        _storage_copy(keyed)


class _Steering(type):
    """A metaclass that answers str's own methods for a class keeping its own."""

    looked = 0

    def __getattribute__(cls, name: str) -> Any:
        _Steering.looked += 1
        if name in ("__hash__", "__eq__"):
            return getattr(str, name)
        return type.__getattribute__(cls, name)


class _SteeredKey(str, metaclass=_Steering):
    hashed = 0

    def __hash__(self) -> int:
        _SteeredKey.hashed += 1
        return str.__hash__(self)


class _PlainSub(str):
    pass


@pytest.mark.parametrize("make", [_SteeredKey, _PlainSub])
def test_an_ordered_mapping_keyed_by_anything_but_exact_str_is_refused_unread(
    make: Callable[[str], str],
) -> None:
    from prism_harness.runtime import _storage_copy

    ordered: OrderedDict[Any, Any] = OrderedDict()
    ordered[make("a")] = 1
    _Steering.looked = _SteeredKey.hashed = 0
    with pytest.raises(TypeError):
        _storage_copy(ordered)
    assert (_Steering.looked, _SteeredKey.hashed) == (0, 0)


class _Wide(str):
    pass


def test_a_container_or_text_too_large_to_record_is_refused_before_it_is_copied() -> None:
    from prism_harness.runtime import MAX_RESULT_TEXT, MAX_RESULT_VALUES, _storage_copy

    wide_list: list[Any] = [None] * (MAX_RESULT_VALUES + 1)
    wide_map = dict.fromkeys(map(str, range(MAX_RESULT_VALUES + 1)))
    long_text = _Wide("x" * (MAX_RESULT_TEXT + 1))
    long_key = {long_text: 1}
    for value in (wide_list, tuple(wide_list), wide_map, long_text, long_key):
        tracemalloc.start()
        try:
            with pytest.raises(TypeError):
                _storage_copy(value)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 2 * 1024 * 1024


def test_a_mapping_whose_keys_copy_to_the_same_text_is_refused() -> None:
    from prism_harness.runtime import _storage_copy

    with pytest.raises(TypeError):
        _storage_copy(_colliding_keys())
