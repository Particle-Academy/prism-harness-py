"""Provider tools (tools the provider runs itself, such as Anthropic's
``web_fetch``) on a mode, and a run's narrowing of them.

- OFF unless a mode declares them. The harness has no default provider tool,
  no version of its own and no list of known types: the mode's declaration is
  the only allow-list, and its ``type`` reaches the client as declared, for
  the client, core and the provider to accept or refuse.
- A declaration is copied to plain data ONCE, when the mode is built. A host's
  object is read then and never held, so nothing the host changes later
  reaches a request, and every check reads the copy.
- A tool is identified by its ``name``, or by its ``type`` when it has none,
  compared exactly. No stripping and no case folding: a near miss is a
  different tool, and refused.
- A run names the tools it keeps, nothing more. It cannot pass a declaration,
  so it cannot add a tool, change a type or widen an option.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from prism_harness.errors import ErrorCode, HarnessError

if TYPE_CHECKING:
    from prism_harness.modes import AgentMode

__all__ = [
    "normalise_provider_tools",
    "provider_tool_identity",
    "provider_tool_marks",
    "provider_tools_for_run",
    "provider_tools_within",
    "requested_provider_tools",
    "same_provider_tool",
    "stored_provider_tool_bound",
]

_KEYS = frozenset({"type", "name", "options"})
_MAX_DEPTH = 32


class _Malformed(Exception):
    pass


def _malformed(mode: str) -> HarnessError:
    return HarnessError.mode_declaration(
        f"Harness mode [{mode}] declares a malformed provider_tools list: each entry is a type, "
        "an optional name and options as a map of plain data."
    )


SHOWN_NAME_LIMIT = 128
"""The most characters of a refused name the message repeats."""

_ESCAPED = re.compile(
    "[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ufeff\ud800-\udfff]"
)


def shown_name(name: str) -> str:
    """The name as the message repeats it. The host chose it, so it is capped
    at 128 characters (code points), then every C0 and C1 control, DEL, line
    and paragraph separator, bidi control and BOM, and any lone surrogate, is
    written as ``\\uXXXX`` (lowercase hex): a name can neither forge a log
    line nor reorder the text around it. The same rule, in the same order, in
    every language."""
    return _ESCAPED.sub(lambda match: f"\\u{ord(match.group(0)):04x}", name[:SHOWN_NAME_LIMIT])


def undeclared(name: str) -> HarnessError:
    return HarnessError(
        ErrorCode.PROVIDER_TOOL_UNDECLARED,
        f"The provider tool [{shown_name(name)}] is not declared by this mode. "
        "A run may narrow its mode's provider tools, never add one.",
    )


def malformed_override() -> HarnessError:
    return HarnessError(
        ErrorCode.PROVIDER_TOOL_UNDECLARED,
        "A run names the provider tools it keeps as a list of declared tool names.",
    )


def normalise_provider_tools(mode: str, declared: object) -> list[dict[str, Any]]:
    """A mode's declared provider tools, as plain data. Malformed is refused,
    never ignored."""
    if not isinstance(declared, list):
        raise _malformed(mode)
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in declared:
        if isinstance(entry, Mapping):
            if not set(entry.keys()) <= _KEYS:
                raise _malformed(mode)
            type_, name, options = entry.get("type"), entry.get("name"), entry.get("options", {})
        elif hasattr(entry, "type"):
            type_ = getattr(entry, "type", None)
            name = getattr(entry, "name", None)
            options = getattr(entry, "options", {})
        else:
            raise _malformed(mode)
        options = {} if options is None else options
        if (
            type(type_) is not str
            or type_ == ""
            or (name is not None and (type(name) is not str or name == ""))
            or not isinstance(options, Mapping)
        ):
            raise _malformed(mode)
        try:
            copied = _plain(options, 0)
        except _Malformed:
            raise _malformed(mode) from None
        # The options are spread over ``type`` and ``name`` by core: either
        # key would send a tool other than the one the allow-list matched.
        # Checked on the plain copy, which is what is sent.
        if "type" in copied or "name" in copied:
            raise _malformed(mode)
        tool = {"type": type_, "name": name, "options": copied}
        identity = provider_tool_identity(tool)
        if identity in seen:
            raise HarnessError.mode_declaration(
                f"Harness mode [{mode}] declares the provider tool [{identity}] twice."
            )
        seen.add(identity)
        tools.append(tool)
    return tools


def requested_provider_tools(names: object) -> list[str] | None:
    """A run's override, checked at entry: None, or a list of nonempty names."""
    if names is None:
        return None
    if not isinstance(names, list) or any(type(n) is not str or n == "" for n in names):
        raise malformed_override()
    return list(names)


def provider_tools_for_run(
    mode: AgentMode, requested: Sequence[str] | None
) -> list[dict[str, Any]]:
    """The provider tools a run in this mode sends: the mode's, narrowed by the
    run's names. Each name must be one the mode declares. Fresh copies, in the
    mode's order, each sent once."""
    declared = mode.provider_tools
    if requested is not None:
        if any(type(name) is not str for name in requested):
            raise malformed_override()
        identities = [provider_tool_identity(tool) for tool in declared]
        for name in requested:
            if name not in identities:
                raise undeclared(name)
        declared = [tool for tool in declared if provider_tool_identity(tool) in requested]
    return deepcopy(list(declared))


def provider_tool_identity(tool: Mapping[str, Any]) -> str:
    name = tool.get("name")
    return name if isinstance(name, str) else str(tool["type"])


def provider_tools_within(
    tools: Sequence[Mapping[str, Any]], kept: Sequence[Mapping[str, Any]] | None
) -> list[dict[str, Any]]:
    """The provider tools a subagent's run sends: its own, kept only where the
    run that started it sent the SAME tool: the same type, the same name (or
    both unnamed) and options deep-equal to the parent's (key order aside).
    Sharing a name is not enough: a tool of another type, or one with other
    options, under a name the parent kept is a different tool. ``kept`` is
    None only for a session no run started (the runtime decides when); then
    it bounds nothing. Never refused: what the parent did not send is simply
    not sent."""
    if kept is None:
        return deepcopy([dict(tool) for tool in tools])
    return deepcopy(
        [dict(tool) for tool in tools if any(same_provider_tool(p, tool) for p in kept)]
    )


def same_provider_tool(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two declarations are the same tool: type, name and options all equal."""
    return (
        _same_json(a.get("type"), b.get("type"))
        and _same_json(a.get("name"), b.get("name"))
        and _same_json(a.get("options"), b.get("options"))
    )


def stored_provider_tool_bound(value: object, bounded: bool) -> list[dict[str, Any]] | None:
    """A stored bound as the runtime reads it: the declarations the starting
    run sent. Absent or None reads as None (no bound) only where ``bounded``
    is false, a session the runner never started; for a runner child it reads
    as none at all, so a record saved without one fails closed. A value that
    does not read as a list of declarations is none at all, too."""
    if value is None:
        return [] if bounded else None
    if not isinstance(value, list):
        return []
    try:
        return normalise_provider_tools("stored", value)
    except HarnessError:
        return []


def _same_json(a: object, b: object) -> bool:
    """Plain data compared exactly: a bool is never a number, text is never a
    number, a list is never a map; numbers compare by value."""
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        return (
            isinstance(a, Mapping)
            and isinstance(b, Mapping)
            and len(a) == len(b)
            and all(key in b and _same_json(a[key], b[key]) for key in a)
        )
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(_same_json(x, y) for x, y in zip(a, b, strict=True))
        )
    if type(a) is bool or type(b) is bool:
        return type(a) is bool and type(b) is bool and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a is None and b is None


def provider_tool_marks(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """The cache marks the provider tools carry: a ``cache_control`` in a
    tool's options is a mark the body sends at the tools level, and counts
    against the four like any other. Tools render first, so these come first."""
    marks: list[dict[str, str]] = []
    for tool in tools:
        control = tool["options"].get("cache_control")
        if isinstance(control, Mapping):
            marks.append({"at": "tools", "ttl": "1h" if control.get("ttl") == "1h" else "5m"})
    return marks


def _plain(value: object, depth: int) -> Any:
    """A copy holding only plain data: str, int, finite float, bool, None, and
    lists and string-keyed maps of them. Anything else is refused.

    Keys must be plain text. A scalar of a subclass is copied to its plain
    value with the base type's own method, so nothing the host's class
    defines (a comparison, a conversion) is held or reaches a request."""
    if depth > _MAX_DEPTH:
        raise _Malformed
    if isinstance(value, Mapping):
        copy: dict[str, Any] = {}
        for key, child in value.items():
            if type(key) is not str:
                raise _Malformed
            copy[key] = _plain(child, depth + 1)
        return copy
    if isinstance(value, list):
        return [_plain(child, depth + 1) for child in value]
    if value is None or type(value) is bool:
        return value
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        number = float.__float__(value)
        if not math.isfinite(number):
            raise _Malformed
        return number
    raise _Malformed
