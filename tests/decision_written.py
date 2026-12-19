"""TEST-ONLY: an approval the decision API now refuses, written past that
refusal, standing in for a host or an older version that wrote the row
directly.

``record_approval`` and ``AgentRuntime.decide`` refuse an approval whose
call the session's offer does not hold now (``offer_probe_required``,
nothing written). A resume still judges its step on its own, by the same
rule, because a decision row can be in the store without having passed that
check: one recorded while the offer still held, before the offer changed;
one an older version wrote; or one a host wrote into the store directly
(the store is trusted storage, which the harness does not defend). Tests of
the resume's own judgement need such a row in the thread.

:func:`approval_past_the_offer` asserts the decision API refuses the
approval now, with nothing written, and then writes the very row the
harness's own decision write stores, through the PRIVATE
``Thread._record_decisions`` (under the session lock, with the run id), so
the resume reads it as a decision and not as host history. This module
lives only under ``tests/``; no public API offers this write, and nothing
in the package imports it.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from prism_harness import HarnessError, record_approval, tool_result_row
from prism_harness.failures import harness_code


def approval_past_the_offer(session: Any, approval_id: str) -> None:
    """Assert ``record_approval`` refuses approving ``approval_id`` now, then
    write that approval as the harness's own decision write would have."""
    before = session.thread().rows()
    with pytest.raises(HarnessError) as error:
        record_approval(session, approval_id, True)
    assert harness_code(error.value) == "offer_probe_required"
    assert session.thread().rows() == before
    written(session, approval_id, True)


def written(session: Any, approval_id: str, approved: bool, reason: str | None = None) -> None:
    """The decision row ``record_approval`` stores, written with no check."""

    def write(live: Any) -> None:
        run = live.run()
        live.thread()._record_decisions(
            [
                tool_result_row(
                    [], [{"approval_id": approval_id, "approved": approved, "reason": reason}]
                )
            ],
            run["id"] if run else None,
        )

    session.lock(write, 10, 5)


def stored_as_parked_unsupplied(session: Any, names: list[str]) -> None:
    """TEST-ONLY: the parked step rewritten in the store as an earlier
    version stored it when it parked a call whose tool no source supplied:
    its recorded offer ``names``, and its record naming each call whose tool
    is outside them, with the approval asked for it.

    This version never parks such a call (it answers it at once), so a test
    of how a resume judges such a stored step makes the step by parking with
    the tool supplied, then stores the record that earlier version wrote."""
    thread = session.thread()
    document = copy.deepcopy(thread._store.get(thread._key))
    for entry in document["messages"]:
        row = entry["message"]
        requests = row.get("tool_approval_requests")
        if not requests:
            continue
        asked = {request["tool_call_id"]: request["approval_id"] for request in requests}
        row["harness_tool_names"] = list(names)
        row["harness_unsupplied"] = [
            {"tool_call_id": call["id"], "approval_id": asked.get(call["id"])}
            for call in row["tool_calls"]
            if call["name"] not in names
        ]
    thread._store.put(thread._key, document)
