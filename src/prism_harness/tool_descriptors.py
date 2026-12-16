"""What a model client is told about an offered tool, and nothing that runs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from prism_harness.tools import HarnessTool

__all__ = ["LlmToolDescriptor", "tool_descriptors", "tool_schema"]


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
    one, else from a ``parameters`` dict, then copied by a JSON round trip, which
    refuses anything that is not JSON, so nothing callable or tool-owned
    survives it.
    """
    return tuple(_describe(tool) for tool in tools)


def _describe(tool: HarnessTool) -> LlmToolDescriptor:
    description = getattr(tool, "description", None)
    return LlmToolDescriptor(
        name=str(tool.name),
        description=description if isinstance(description, str) else None,
        parameters=tool_schema(tool),
    )


def tool_schema(tool: HarnessTool) -> dict[str, Any] | None:
    """The tool's argument schema as a JSON copy, or None.

    Also carried through :class:`~prism_harness.tools.AuthorizedTool`, so a
    wrapped tool is described with its schema.
    """
    as_schema = getattr(tool, "parameters_as_schema", None)
    declared: object = as_schema() if callable(as_schema) else getattr(tool, "parameters", None)
    if not isinstance(declared, dict):
        return None
    copy: object = json.loads(json.dumps(declared))
    return copy if isinstance(copy, dict) else None
