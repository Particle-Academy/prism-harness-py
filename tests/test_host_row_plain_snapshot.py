"""A host row is stored and sent as one plain copy, read once.

Whatever a host hands ``Thread.record`` (a user, tool result, system or
assistant row), the harness keeps no host object: the row is copied once, at
the entry, to plain ``dict`` / ``list`` data, and that copy alone is checked,
stored and sent. A ``dict`` subclass is read once, as JSON reads it (its
``__getitem__`` is never consulted), its attributes and its class's are not
part of the copy, and a mapping or object that is not plain data is refused
with nothing written. Entered at the public seam; the stored rows and every
request the model receives are checked.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import Any, ClassVar

import pytest
from test_runtime import a_session, guarded_runtime

from prism_harness import HarnessError, LlmRequest, LlmResponse, Session

READS: dict[str, int] = {"items": 0, "getitem": 0, "property": 0}


def reset() -> None:
    for key in READS:
        READS[key] = 0


class Inherited(dict):  # type: ignore[type-arg]
    """A dict subclass with class and instance state beside its items."""

    content = "inherited class attribute"
    tool_calls: ClassVar[list[dict[str, Any]]] = [
        {"id": "inherited", "name": "shout", "arguments": {}}
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.additional_content = {"note": "instance attribute"}


class LiveGetItem(Inherited):
    """A dict subclass whose ``__getitem__`` answers something else on each read."""

    def __getitem__(self, key: Any) -> Any:
        READS["getitem"] += 1
        return f"live {READS['getitem']}"

    def get(self, key: Any, default: Any = None) -> Any:
        return self[key]


class LiveItems(dict):  # type: ignore[type-arg]
    """A dict subclass whose ``items()`` answers a new value on each read."""

    def items(self) -> Any:
        READS["items"] += 1
        return {**dict(dict.items(self)), "note": f"read {READS['items']}"}.items()


class LiveList(list):  # type: ignore[type-arg]
    def __iter__(self) -> Iterator[Any]:
        READS["items"] += 1
        return iter([{"type": "text", "text": f"read {READS['items']}"}])


class LiveMapping(Mapping[str, Any]):
    """Not a dict: a mapping whose ``content`` changes on every read."""

    def __init__(self, kind: str) -> None:
        self._kind = kind

    @property
    def content(self) -> str:
        READS["property"] += 1
        return f"read {READS['property']}"

    def __getitem__(self, key: str) -> Any:
        return {"type": self._kind, "content": self.content}[key]

    def __iter__(self) -> Iterator[str]:
        return iter(("type", "content"))

    def __len__(self) -> int:
        return 2


class Base:
    type = "user"
    content = "inherited"


class Row(Base):
    """An object with inherited attributes, not a row."""


def plain(value: Any) -> bool:
    """Whether ``value`` is plain JSON data: exact dict, list and scalars."""
    if type(value) is dict:
        return all(type(k) is str and plain(v) for k, v in value.items())
    if type(value) is list:
        return all(plain(v) for v in value)
    return value is None or type(value) in (str, int, float, bool)


def run(rows: list[Any]) -> tuple[Session, list[LlmRequest]]:
    session = a_session("guarded")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = guarded_runtime(client, {})
    runtime.send(session, "go")
    reset()
    session.thread().record(rows)
    reads = dict(READS)
    runtime.send(session, "Next")
    assert READS == reads, "a host object was read again after the copy"
    return session, requests


def stored(session: Session) -> list[dict[str, Any]]:
    return [entry.message for entry in session.thread().messages()]


ROW_KINDS: dict[str, dict[str, Any]] = {
    "user": {"type": "user", "content": "host"},
    "system": {"type": "system", "content": "host"},
    "assistant": {"type": "assistant", "content": "host"},
    "tool_result": {
        "type": "tool_result",
        "tool_results": [
            {"tool_call_id": "t1", "tool_name": "shout", "args": {}, "result": "host"}
        ],
    },
}


@pytest.mark.parametrize("kind", sorted(ROW_KINDS))
def test_a_dict_subclass_row_is_copied_from_its_items_with_no_attribute(kind: str) -> None:
    session, requests = run([LiveGetItem(ROW_KINDS[kind])])

    rows = stored(session)
    assert all(plain(row) for row in rows)
    assert READS["getitem"] == 0
    text = json.dumps(rows) + json.dumps(requests[-1].messages)
    for leaked in ("live ", "inherited", "instance attribute"):
        assert leaked not in text, kind
    assert all(plain(m) for m in requests[-1].messages)


@pytest.mark.parametrize("kind", sorted(ROW_KINDS))
def test_a_live_additional_content_is_read_once_and_stored_as_read(kind: str) -> None:
    row = {**ROW_KINDS[kind], "additional_content": LiveItems(keep="me")}
    session, requests = run([row])

    assert READS["items"] == 1, kind
    (host,) = [
        r
        for r in stored(session)
        if isinstance(r.get("additional_content"), dict) and "keep" in r["additional_content"]
    ]
    assert host["additional_content"] == {"keep": "me", "note": "read 1"}
    assert all(plain(r) for r in stored(session))
    for message in requests[-1].messages:
        assert plain(message)
        assert "read 2" not in json.dumps(message)


@pytest.mark.parametrize("kind", ["user", "system", "assistant"])
def test_container_subclasses_are_stored_and_sent_as_plain_lists(kind: str) -> None:
    row = {**ROW_KINDS[kind], "additional_content": {"content_blocks": LiveList()}}
    session, requests = run([row])

    assert all(plain(r) for r in stored(session))
    assert all(plain(m) for m in requests[-1].messages)


@pytest.mark.parametrize("kind", ["user", "system", "assistant"])
def test_a_mapping_that_is_not_a_dict_is_refused_with_nothing_written(kind: str) -> None:
    session = a_session("guarded")
    with pytest.raises(HarnessError):
        session.thread().record([LiveMapping(kind)])  # type: ignore[list-item]
    assert stored(session) == []
    assert READS["property"] <= 1


def test_an_object_with_inherited_attributes_is_refused_with_nothing_written() -> None:
    session = a_session("guarded")
    with pytest.raises(HarnessError):
        session.thread().record([Row()])  # type: ignore[list-item]
    assert stored(session) == []
