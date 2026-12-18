"""What a model client is told about an offered tool, and nothing that runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prism_harness.plain_json import plain_json_copy

if TYPE_CHECKING:
    from prism_harness.tools import HarnessTool

__all__ = ["LlmToolDescriptor", "base_text", "described", "tool_descriptors", "tool_schema"]


@dataclass(frozen=True)
class LlmToolDescriptor:
    """One offered tool, as a model client sees it.

    A client DESCRIBES tools and never runs them. The harness is the only place
    an offered tool executes, after its gates and approvals; a client handed the
    tool itself could run one a person has not approved, and so could an SDK
    that executes tool calls on its own. So this is plain data: no handler, no
    callable, and no reference back to the tool or the registry it came from.
    """

    name: str
    description: str | None
    #: JSON Schema for the arguments, or None when the tool declares none. A
    #: copy: plain dicts, lists and scalars only.
    parameters: dict[str, Any] | None


def tool_descriptors(tools: Sequence[HarnessTool]) -> tuple[LlmToolDescriptor, ...]:
    """The descriptors for a turn's offered tools, in offer order.

    The schema is read from the tool's ``parameters_as_schema()`` when it has
    one, else from a ``parameters`` dict, then copied with
    :func:`~prism_harness.plain_json.plain_json_copy`, which refuses anything
    that is not plain, bounded JSON, so nothing callable or tool-owned survives
    it.
    """
    return tuple(_describe(tool) for tool in tools)


def _describe(tool: HarnessTool) -> LlmToolDescriptor:
    name = tool.name  # read once: the name described is the name checked
    return LlmToolDescriptor(
        name=base_text(name if isinstance(name, str) else str(name)),
        description=described(getattr(tool, "description", None)),
        parameters=tool_schema(tool),
    )


def base_text(value: str) -> str:
    """``value`` as a plain ``str``, read with ``str``'s own method: a
    subclass is copied, and none of its overrides or attributes (a way back
    to the tool) come with it."""
    if not isinstance(value, str):
        raise TypeError("a tool name must be a str")
    return str.__str__(value)


def described(description: object) -> str | None:
    """A tool's description as a plain ``str`` (:func:`base_text`), or None
    when it has none that is text."""
    return str.__str__(description) if isinstance(description, str) else None


def tool_schema(tool: HarnessTool) -> dict[str, Any] | None:
    """The tool's argument schema as a JSON copy, or None.

    Also carried through :class:`~prism_harness.tools.AuthorizedTool`, so a
    wrapped tool is described with its schema.
    """
    as_schema = getattr(tool, "parameters_as_schema", None)
    declared: object = as_schema() if callable(as_schema) else getattr(tool, "parameters", None)
    if declared is None or callable(declared) or isinstance(declared, (str, int, float)):
        return None
    return plain_json_copy(declared, f"schema of tool [{tool.name}]")
