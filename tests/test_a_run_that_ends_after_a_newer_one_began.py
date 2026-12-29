"""A newer turn comes while an older one is still going. One that runs keeps its record, also
when the older run ends last. One that comes while the older run stores its end is refused, and
the record of the older run stands. No threads: the newer turn comes at the chosen moment.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H


class _Store(H.FileSessionStore):
    """Lets the other worker act right before the older run takes the lock for its end, or
    before it writes that end when it takes none."""

    act: Callable[[], object] | None = None

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._act_once(key, ":ephemeral")
        super().put(key, payload, ttl_seconds)

    def with_lock(
        self,
        key: str,
        callback: Callable[[], Any],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> Any:
        self._act_once(key, ":mode")
        return super().with_lock(key, callback, ttl_seconds, wait_seconds)

    def _act_once(self, key: str, half: str) -> None:
        act = self.act
        if act is not None and key.endswith(half):
            self.act = None
            act()


@pytest.mark.parametrize("ends", ["completed", "failed"])
@pytest.mark.parametrize("newer", ["while-answering", "at-the-end", "control-never"])
def test_the_record_of_the_run_that_took_place_stands(
    tmp_path: Path, newer: str, ends: str
) -> None:
    store = _Store(str(tmp_path))
    harness = H.PrismHarness(
        drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
    )
    prompts: list[str] = []
    records: list[dict[str, Any]] = []

    def session() -> H.Session:
        return harness.for_(H.Participant("User", 1)).session("support")

    refused: list[str] = []

    def newer_turn() -> None:
        try:
            response = runtime.send(session(), "newer")
        except H.HarnessError as error:
            refused.append(error.code)
            return
        record = session().run() or {}
        assert record.get("id") == response.run_id
        records.append(record)

    def client(_request: H.LlmRequest) -> H.LlmResponse:
        prompts.append("newer" if prompts else "older")
        if len(prompts) == 1:
            if newer == "while-answering":
                newer_turn()
            elif newer == "at-the-end":
                store.act = newer_turn
            if ends == "failed":
                raise RuntimeError("the model is down")
        return H.LlmResponse(text="done", finish_reason="stop")

    modes = {"default": "chat", "modes": {"chat": {"tools": []}}}
    runtime = H.AgentRuntime(client=client, modes=H.ModeRegistry(modes), tools=H.ToolRegistry())
    if ends == "failed":
        with pytest.raises(RuntimeError):
            runtime.send(session(), "older")
    else:
        runtime.send(session(), "older")
    stored = session().run() or {}

    assert refused == (["session_locked"] if newer == "at-the-end" else [])
    if newer != "while-answering":
        assert (stored.get("status"), prompts) == (ends, ["older"])
    else:
        assert (prompts, [stored]) == (["older", "newer"], records)
