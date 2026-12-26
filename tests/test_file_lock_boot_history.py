"""Boot history vectors shared byte for byte with the TypeScript port."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from prism_harness.stores import _file_lock_boot_history as history
from prism_harness.stores._file_lock_identity import LockIdentity, native_identity

VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "file-lock-boot-history.json").read_text(encoding="utf-8")
)
WINDOWS, LINUX = VECTORS["windows"], VECTORS["linux"]


def text(lines: list[str], end: str = "\n") -> str:
    return "".join(line + end for line in lines)


def identified(row: dict[str, Any]) -> str:
    return str(row["id"])


@pytest.mark.parametrize("case", WINDOWS["cases"], ids=identified)
def test_places_a_windows_owner(case: dict[str, Any]) -> None:
    for end in ("\r\n", "\n"):
        classify = history.parse_windows_boots(text(WINDOWS["stdout_lines"], end))
        assert classify is not None
        assert classify(case["boot_id"]) == case["expected"]


@pytest.mark.parametrize("case", WINDOWS["no_evidence"], ids=identified)
def test_takes_no_evidence_from_a_windows_log(case: dict[str, Any]) -> None:
    assert history.parse_windows_boots(text(case["stdout_lines"])) is None


@pytest.mark.parametrize("log", WINDOWS["other_logs"], ids=identified)
def test_joins_and_ends_windows_starts(log: dict[str, Any]) -> None:
    classify = history.parse_windows_boots(text(log["stdout_lines"]))
    assert classify is not None
    for case in log["cases"]:
        assert classify(case["boot_id"]) == case["expected"], case["boot_id"]


@pytest.mark.parametrize("case", LINUX["mounts"], ids=identified)
def test_tells_a_kernel_boot_id_from_a_mounted_one(case: dict[str, Any]) -> None:
    assert history.shows_kernel_boot_id(text(case["lines"])) is case["expected"]


def test_takes_no_evidence_from_output_over_4_mib() -> None:
    padding = "step 1 2026-12-15T00:00:00Z 2026-12-15T00:00:00Z\n" * 90000
    start = "boot 2026-12-14T10:17:55.5000000Z\n"
    assert history.parse_windows_boots("now 639328402755000000\n" + padding + start) is None
    line = LINUX["stdout_lines"][-1] + "\n"
    assert history.parse_linux_boots(line * 60000, LINUX["current_boot_id"]) is None


def test_takes_no_evidence_from_a_cut_off_journal_list() -> None:
    cut = text(LINUX["stdout_lines"])[:-1]
    assert history.parse_linux_boots(cut, LINUX["current_boot_id"]) is None


def test_takes_no_evidence_from_a_cut_off_windows_log() -> None:
    assert history.parse_windows_boots(text(WINDOWS["stdout_lines"])[:-1]) is None
    assert history.parse_windows_boots("") is None


@pytest.mark.parametrize("case", LINUX["cases"], ids=identified)
def test_places_a_linux_owner(case: dict[str, Any]) -> None:
    classify = history.parse_linux_boots(text(LINUX["stdout_lines"]), LINUX["current_boot_id"])
    assert classify is not None
    assert classify(case["boot_id"]) == case["expected"]


@pytest.mark.parametrize("case", LINUX["no_evidence"], ids=identified)
def test_takes_no_evidence_from_a_journal(case: dict[str, Any]) -> None:
    assert history.parse_linux_boots(text(case["stdout_lines"]), LINUX["current_boot_id"]) is None


def test_reads_the_system_records_by_a_fixed_first_party_query_only() -> None:
    source = Path(history.__file__).read_text(encoding="utf-8")
    assert not re.search(
        r"Add-Type|DllImport|EncodedCommand|Set-|Remove-|Clear-|Write-EventLog|ctypes", source
    )
    assert "$PSModuleAutoloadingPreference = 'None'" in history._COMMAND


@pytest.mark.skipif(sys.platform != "win32", reason="reads the Windows event log")
def test_reads_this_machines_real_records_unstubbed() -> None:
    history._reset_after_fork()
    local = native_identity()
    assert local is not None

    def at(ticks: int) -> LockIdentity:
        return {**local, "boot_id": f"cim-utc-ticks:{ticks}"}

    # One microsecond off is still this start, but only the records can say so.
    assert history.owner_boot(at(int(local["boot_id"][14:]) + 10), local) == "current"
    assert history.owner_boot(at(1), local) == "unknown"
