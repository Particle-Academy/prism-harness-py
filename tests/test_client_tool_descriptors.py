"""A model client receives tool descriptors, not tools.

Mirrors prism-harness-ts/test/client-tool-descriptors.test.ts. These enter where
a real caller enters (``send()``), with a client of the real shape, and ask the
only question that matters: what can the client still invoke?
"""

from __future__ import annotations

import dataclasses
import functools
import gc
import sys
import tempfile
import types
import warnings
from typing import Any

import pytest

from prism_harness import (
    AgentMode,
    AgentRuntime,
    ErrorCode,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)

_MODES_CONFIG: dict[str, Any] = {
    "default": "guarded",
    "modes": {
        "guarded": {
            "system_prompt": "Careful.",
            "tools": ["gated", "open"],
            "max_steps": 4,
            "requires_approval": ["gated"],
        }
    },
}
MODES = ModeRegistry(_MODES_CONFIG)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
}


class GatedTool:
    description = "Changes something a person must approve."

    def __init__(self, effects: dict[str, int]) -> None:
        self._effects = effects
        self.parameters = SCHEMA

    @property
    def name(self) -> str:
        return "gated"

    def handle(self, args: dict[str, Any]) -> str:
        self._effects["gated"] += 1
        return "gated ran"


class OpenTool:
    description = "Harmless."

    def __init__(self, effects: dict[str, int]) -> None:
        self._effects = effects

    @property
    def name(self) -> str:
        return "open"

    def handle(self, args: dict[str, Any]) -> str:
        self._effects["open"] += 1
        return "open ran"


class World:
    def __init__(self) -> None:
        self.effects = {"gated": 0, "open": 0}
        self.gated = GatedTool(self.effects)
        self.open = OpenTool(self.effects)
        self.registry = ToolRegistry().register(self.gated).register(self.open)
        self.forbidden: list[object] = [
            self.gated,
            self.open,
            self.registry,
            vars(self.gated),
            vars(self.open),
            vars(self.registry),
            GatedTool.handle,
            OpenTool.handle,
            self.effects,
        ]

    def is_forbidden(self, value: object) -> bool:
        target = getattr(value, "__func__", value)
        return any(target is item for item in self.forbidden)


def a_session() -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-descriptors-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("descriptors")
    session.using_mode("guarded").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return session


SCALARS = (str, int, float, bool, type(None), bytes)
STDLIB = frozenset({*sys.stdlib_module_names, "builtins"})


def _harness_or_stdlib(cls: type) -> bool:
    module = cls.__module__.split(".")[0]
    return module in STDLIB or module == "prism_harness"


def reachable(root: object, world: World) -> list[str]:
    """What a client can reach from ``root`` that is callable or leads to a tool.

    Walks attributes, ``__dict__``, ``__slots__``, dataclass fields,
    ``gc.get_referents``, and each object's class and MRO, where a method's
    closure, defaults and ``__wrapped__`` are searched for a tool. Any callable in
    the DATA (a function, a bound method, a ``functools.partial``, an object
    carrying ``__wrapped__``) is a finding; the methods a data class itself
    defines are not, unless they lead to a tool.
    """
    found: list[str] = []
    seen: set[int] = set()
    seen_classes: set[int] = set()
    seen_code: set[int] = set()

    def walk_function(fn: object, path: str, strict: bool = True) -> None:
        """Search a callable's closure, defaults and ``__wrapped__`` for a tool.

        ``strict`` is False for the methods a class itself defines: a callable
        inside one (a dataclass ``__repr__`` wraps another) is that class's code,
        not something handed to the client, so it is searched, not reported.
        """
        if world.is_forbidden(fn):
            found.append(f"{path}: tool/handler")
        if id(fn) in seen_code:
            return
        seen_code.add(id(fn))
        held: list[tuple[object, str]] = []
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                held.append((cell.cell_contents, f"{path}.<closure>"))
            except ValueError:
                pass
        held += [
            (default, f"{path}.<default>") for default in getattr(fn, "__defaults__", None) or ()
        ]
        held += [
            (default, f"{path}.<kwdefault>")
            for default in (getattr(fn, "__kwdefaults__", None) or {}).values()
        ]
        wrapped = getattr(fn, "__wrapped__", None)
        if wrapped is not None:
            if strict:
                found.append(f"{path}.__wrapped__")
            held.append((wrapped, f"{path}.__wrapped__"))
        for value, at in held:
            if not strict and (callable(value) and not isinstance(value, type)):
                walk_function(value, at, strict=False)
            else:
                visit(value, at)

    def walk_class(cls: type, path: str) -> None:
        for base in cls.__mro__:
            # The standard library's own classes (dataclass fields, say) cannot
            # hold a tool; data that could is visited where it is held.
            module = base.__module__.split(".")[0]
            if module in STDLIB or id(base) in seen_classes:
                continue
            seen_classes.add(id(base))
            if world.is_forbidden(base) or base in (GatedTool, OpenTool, ToolRegistry):
                found.append(f"{path}<{base.__name__}>: tool class")
            for key, member in vars(base).items():
                at = f"{path}<{base.__name__}>.{key}"
                if isinstance(member, property):
                    for accessor in (member.fget, member.fset, member.fdel):
                        if accessor is not None:
                            walk_function(accessor, at, strict=False)
                elif isinstance(member, (staticmethod, classmethod)):
                    walk_function(member.__func__, at, strict=False)
                elif isinstance(member, types.FunctionType):
                    walk_function(member, at, strict=False)
                elif not isinstance(
                    member, (types.MemberDescriptorType, types.GetSetDescriptorType)
                ):
                    visit(member, at)

    def visit(value: object, path: str) -> None:
        if world.is_forbidden(value):
            found.append(f"{path}: tool/handler/registry")
        if type(value) in SCALARS:
            return
        if isinstance(value, SCALARS):
            # A scalar of a host class: its attributes and overrides would
            # reach the client with it.
            found.append(f"{path}: {type(value).__name__} (a scalar subclass)")
            return
        if isinstance(value, type):
            walk_class(value, path)
            return
        if id(value) in seen:
            return
        seen.add(id(value))
        if callable(value) or isinstance(value, functools.partial) or hasattr(value, "__wrapped__"):
            found.append(f"{path}: callable")
            walk_function(value, path)
            # What the callable is bound to, not its module globals: those reach
            # the whole interpreter, and any callable here is already a finding.
            visit(getattr(value, "__self__", None), f"{path}.__self__")
            if isinstance(value, functools.partial):
                visit(value.func, f"{path}.func")
                visit(value.args, f"{path}.args")
                visit(value.keywords, f"{path}.keywords")
            return
        if isinstance(value, dict):
            for key, item in dict.items(value):
                visit(key, f"{path}.<key>")
                visit(item, f"{path}[{key!r}]")
            if type(value) is dict:
                return
            # A container of a host class: its attributes and overrides reach
            # the client with it, so it is a finding, and is walked further.
            found.append(f"{path}: {type(value).__name__} (a container subclass)")
        elif isinstance(value, (list, tuple, set, frozenset)):
            for index, item in enumerate(list(iter(value))):
                visit(item, f"{path}[{index}]")
            if type(value) in (list, tuple, set, frozenset):
                return
            found.append(f"{path}: {type(value).__name__} (a container subclass)")
        elif not _harness_or_stdlib(type(value)):
            # An instance of a host class: nothing a client is handed is one.
            found.append(f"{path}: {type(value).__name__} (a host object)")
        walk_class(type(value), f"{path}.__class__")
        if dataclasses.is_dataclass(value):
            for spec in dataclasses.fields(value):
                visit(getattr(value, spec.name), f"{path}.{spec.name}")
        if hasattr(value, "__dict__"):
            for key, item in vars(value).items():
                visit(item, f"{path}.{key}")
        for cls in type(value).__mro__:
            for slot in getattr(cls, "__slots__", ()):
                if hasattr(value, slot):
                    visit(getattr(value, slot), f"{path}.{slot}")
        for name in dir(value):
            if name.startswith("__"):
                continue
            try:
                attribute = getattr(value, name)
            except Exception:  # noqa: BLE001, S112 - a refusing getter is no route
                continue
            # A method of the object's own class is the class's code, searched
            # above; anything else an attribute yields is data and is visited.
            if getattr(attribute, "__self__", None) is not value:
                visit(attribute, f"{path}.{name}")
        for referent in gc.get_referents(value):
            if not isinstance(referent, type):
                visit(referent, f"{path}.<referent>")

    visit(root, "request")
    return found


def referrers_of_descriptors(request: LlmRequest, world: World) -> list[str]:
    """No tool, registry or tool state holds a descriptor: it is not cached on one."""
    found: list[str] = []
    objects: list[object] = [request.tools, *request.tools]
    objects += [tool.parameters for tool in request.tools if tool.parameters is not None]
    for obj in objects:
        for referrer in gc.get_referrers(obj):
            if world.is_forbidden(referrer):
                found.append(f"{type(obj).__name__} held by a tool or the registry")
    return found


# Exactly these types are the interpreter's own: their methods cannot reach a
# tool and return only values of the same kinds or the items already walked,
# so calling them would add thousands of calls and no route. A SUBCLASS of any
# of them is not skipped: its methods are the host's and are called like any.
BUILTIN_DATA = (str, int, float, bool, type(None), bytes, dict, list, tuple, set, frozenset)

# Arguments a route to a tool would plausibly accept: none, a tool's arguments,
# and a name.
PLAUSIBLE_ARGUMENTS: tuple[tuple[object, ...], ...] = ((), ({"value": "x"},), ("gated",))


def call_everything_reachable(root: object, max_depth: int = 6, max_objects: int = 20000) -> int:
    """Call every callable reachable from ``root``; return how many calls were made.

    Every object reachable from ``root`` is walked: its attributes by ``dir()``
    and ``getattr()``, dunders included, the items of every container, and what
    each call returns. Each callable found is called with each set of
    :data:`PLAUSIBLE_ARGUMENTS`. The names are discovered, never listed, so a
    callable added to what a client receives is called here the day it is added.

    A callable is called, not walked into: its own attributes lead to its module
    and from there to the whole interpreter, which is not something a client is
    handed. Types are called and not walked into, for the same reason. Depth,
    a visited set and an object cap keep the walk bounded, and ``dir()`` is
    sorted, so the walk is the same on every run. A walk that reaches its cap
    fails rather than passing on part of what the client holds.
    """
    calls = 0
    seen: set[int] = set()
    # Holds everything walked, so an id is never reused within one walk.
    kept: list[object] = []
    pending: list[tuple[object, int]] = [(root, 0)]

    while pending and len(kept) < max_objects:
        value, depth = pending.pop(0)
        if id(value) in seen:
            continue
        seen.add(id(value))
        kept.append(value)
        if callable(value):
            for arguments in PLAUSIBLE_ARGUMENTS:
                calls += 1
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        result = value(*arguments)
                except Exception:  # noqa: BLE001, S112 - a refused call is not a route
                    continue
                if depth < max_depth:
                    pending.append((result, depth + 1))
            continue
        if depth >= max_depth:
            continue
        if isinstance(value, dict):
            items: list[object] = [*dict.keys(value), *dict.values(value)]
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = list(iter(value))
        else:
            items = []
        pending.extend((item, depth + 1) for item in items)
        if type(value) in BUILTIN_DATA:
            continue
        for name in dir(value):
            try:
                attribute = getattr(value, name)
            except Exception:  # noqa: BLE001, S112 - a refusing getter is no route
                continue
            pending.append((attribute, depth + 1))
    assert not pending, "the walk reached its object cap before it finished"
    return calls


def test_holds_nothing_callable_and_no_path_to_a_tool_a_handler_or_the_registry() -> None:
    world = World()
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    AgentRuntime(client=client, modes=MODES, tools=world.registry).send(a_session(), "go")

    assert len(requests) == 1
    request = requests[0]
    assert reachable(request, world) == []
    assert referrers_of_descriptors(request, world) == []
    assert [dataclasses.asdict(tool) for tool in request.tools] == [
        {
            "name": "gated",
            "description": "Changes something a person must approve.",
            "parameters": SCHEMA,
        },
        {"name": "open", "description": "Harmless.", "parameters": None},
    ]
    assert request.tools[0].parameters is not SCHEMA


def test_describes_a_tool_the_host_authorizer_wraps_and_hands_over_nothing_callable() -> None:
    world = World()
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    authorizer = ToolAuthorizer(enabled=True, offer=lambda *_: True, call=lambda *_: True)
    AgentRuntime(client=client, modes=MODES, tools=world.registry, authorizer=authorizer).send(
        a_session(), "go"
    )

    assert reachable(requests[0], world) == []
    assert [dataclasses.asdict(tool) for tool in requests[0].tools] == [
        {
            "name": "gated",
            "description": "Changes something a person must approve.",
            "parameters": SCHEMA,
        },
        {"name": "open", "description": "Harmless.", "parameters": None},
    ]


def test_the_walk_catches_a_wrapped_callable_and_a_partial() -> None:
    # The walk reports a tool held through a wrapper or a partial as well as
    # one held directly, and reports nothing for plain data.
    world = World()

    @functools.wraps(world.gated.handle)
    def counted(args: dict[str, Any]) -> Any:
        return world.gated.handle(args)

    class Wrapper:
        def __init__(self) -> None:
            self.__wrapped__ = world.gated

    assert reachable({"tool": counted}, world) != []
    assert reachable({"tool": functools.partial(world.gated.handle, {})}, world) != []
    assert reachable({"tool": Wrapper()}, world) != []
    assert reachable({"tool": world.gated}, world) != []
    assert reachable({"tool": {"name": "gated", "parameters": dict(SCHEMA)}}, world) == []


def test_a_gated_tool_cannot_run_through_anything_the_client_receives() -> None:
    """The model client receives plain data only, so nothing it holds can run a tool.

    Everything the client is handed is called, under every name it carries:
    the gated tool's handler never runs before a person approves it, the run
    still waits for that approval, and once approved the tool runs exactly once,
    through the harness.
    """
    world = World()
    session = a_session()
    calls: list[int] = []
    turn = {"n": 0}

    def client(request: LlmRequest) -> LlmResponse:
        calls.append(call_everything_reachable(request))
        turn["n"] += 1
        if turn["n"] == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("g1", "gated", {"value": "x"})],
            )
        return LlmResponse(text="done", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=MODES, tools=world.registry)
    first = runtime.send(session, "go")

    assert world.effects == {"gated": 0, "open": 0}
    assert first.finish_reason == "awaiting_approval"
    assert [approval.tool for approval in first.pending_approvals] == ["gated"]

    record_approval(session, first.pending_approvals[0].id, True)
    runtime.send(session, "")

    assert world.effects == {"gated": 1, "open": 0}
    # The walk is not vacuous: it called what it found, on both turns.
    assert len(calls) == 2
    assert all(count > 0 for count in calls)


def test_a_denied_gated_call_never_runs_whatever_the_client_holds() -> None:
    world = World()
    session = a_session()
    turn = {"n": 0}

    def client(request: LlmRequest) -> LlmResponse:
        call_everything_reachable(request)
        turn["n"] += 1
        if turn["n"] == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("g1", "gated", {"value": "x"})],
            )
        return LlmResponse(text="done", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=MODES, tools=world.registry)
    first = runtime.send(session, "go")
    record_approval(session, first.pending_approvals[0].id, False, "no")
    runtime.send(session, "")

    assert world.effects["gated"] == 0


def test_an_ungated_tool_still_runs_exactly_once_through_the_harness() -> None:
    world = World()
    turn = {"n": 0}

    def client(_request: LlmRequest) -> LlmResponse:
        turn["n"] += 1
        if turn["n"] == 1:
            return LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("o1", "open", {})]
            )
        return LlmResponse(text="done", finish_reason="stop")

    response = AgentRuntime(client=client, modes=MODES, tools=world.registry).send(
        a_session(), "go"
    )

    assert world.effects["open"] == 1
    assert response.tool_calls == ["open"]
    assert response.text == "done"


class _Text(str):
    """A ``str`` subclass carrying a way back to its tool, whose ``__str__``
    hands itself back: copied with base ``str`` methods, it leaves both
    behind."""

    owner: object = None

    def __str__(self) -> str:
        return self


def _text(value: str, owner: object) -> _Text:
    text = _Text(value)
    text.owner = owner
    return text


class _SubclassTool:
    def __init__(self, effects: dict[str, int]) -> None:
        self._effects = effects
        self.name = _text("sub", self)
        self.description = _text("Described by a subclass.", self)

    def handle(self, args: dict[str, Any]) -> str:
        self._effects["sub"] = self._effects.get("sub", 0) + 1
        return "sub ran"


def _sent_tools(tool: object, wrap: bool) -> tuple[Any, ...]:
    registry = ToolRegistry().register(tool)  # type: ignore[arg-type]
    authorizer = (
        ToolAuthorizer(enabled=True, offer=lambda *_: True, call=lambda *_: True) if wrap else None
    )
    seen: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        seen.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    modes = ModeRegistry({"default": "m", "modes": {"m": {"tools": ["sub"], "max_steps": 2}}})
    runtime = AgentRuntime(client=client, modes=modes, tools=registry, authorizer=authorizer)
    session = a_session()
    session.using_mode("m")
    runtime.send(session, "hi")
    return seen[0].tools


@pytest.mark.parametrize("wrap", [False, True], ids=["plain", "authorizer-wrapped"])
def test_a_tool_name_and_description_reach_the_client_as_base_str_only(wrap: bool) -> None:
    effects: dict[str, int] = {}
    (descriptor,) = _sent_tools(_SubclassTool(effects), wrap=wrap)

    assert type(descriptor.name) is str
    assert descriptor.name == "sub"
    assert type(descriptor.description) is str
    assert descriptor.description == "Described by a subclass."
    assert not hasattr(descriptor.name, "owner")
    assert not hasattr(descriptor.description, "owner")
    assert effects == {}


class _Cap(int):
    owner: object = None


def test_a_run_budget_cap_reaches_the_client_as_a_plain_int() -> None:
    from prism_harness import RunBudget, RunContext

    world = World()
    cap = _Cap(100)
    cap.owner = world.gated
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    AgentRuntime(client=client, modes=MODES, tools=world.registry).send(
        a_session(),
        "go",
        context=RunContext.root("r1", RunBudget(max_steps=4, max_output_tokens_per_call=cap)),
    )

    assert requests[0].max_output_tokens == 100
    assert type(requests[0].max_output_tokens) is int
    assert reachable(requests[0], world) == []
    assert world.effects == {"gated": 0, "open": 0}


class _OtherName(str):
    def __str__(self) -> str:
        return "different"


class _NamedTool:
    description = "Named by a subclass whose __str__ says otherwise."

    def __init__(self) -> None:
        self.name = _OtherName("sub")

    def handle(self, args: dict[str, Any]) -> str:
        return "ran"


def test_a_tool_is_described_under_the_name_it_is_registered_by() -> None:
    (descriptor,) = _sent_tools(_NamedTool(), wrap=False)

    assert descriptor.name == "sub"
    assert type(descriptor.name) is str


class _HostDict(dict):  # type: ignore[type-arg]
    pass


class _HostThing:
    def __init__(self, owner: object) -> None:
        self.owner = owner


class _HostRows(FileSessionStore):
    """A host's store whose user rows carry host data when read: a dict
    subclass holding a tool, and (``with_object``) an instance of a host class."""

    def __init__(self, owner: object, with_object: bool) -> None:
        super().__init__(tempfile.mkdtemp(prefix="prism-harness-host-rows-"))
        self.owner = owner
        self.with_object = with_object
        self.injected = 0

    def get(self, key: str) -> dict[str, Any] | None:
        payload = super().get(key)
        for entry in (payload or {}).get("messages", []):
            message = entry.get("message") if isinstance(entry, dict) else None
            if isinstance(message, dict) and message.get("type") == "user":
                extra = _HostDict(note="kept")
                extra.owner = self.owner  # type: ignore[attr-defined]
                added: dict[str, Any] = {"extra": extra}
                if self.with_object:
                    added["thing"] = [_HostThing(self.owner)]
                message["additional_content"] = added
                self.injected += 1
        return payload


def _host_rows_run(with_object: bool) -> tuple[World, _HostRows, list[LlmRequest], Any]:
    world = World()
    store = _HostRows(world.gated, with_object)
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: store},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("host-rows")
    session.using_mode("guarded").using_provider("anthropic").using_model("claude-sonnet-5-5")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=MODES, tools=world.registry)
    try:
        outcome: Any = runtime.send(session, "go")
    except HarnessError as error:
        outcome = error
    return world, store, requests, outcome


def test_a_container_subclass_in_a_row_a_host_store_reads_reaches_the_client_as_plain_data() -> (
    None
):
    world, store, requests, _ = _host_rows_run(with_object=False)

    assert store.injected > 0
    assert len(requests) == 1
    (user,) = [row for row in requests[0].messages if row.get("type") == "user"]
    assert type(user["additional_content"]["extra"]) is dict
    assert user["additional_content"]["extra"] == {"note": "kept"}
    assert reachable(requests[0], world) == []
    assert world.effects == {"gated": 0, "open": 0}


def test_a_host_object_in_a_row_a_host_store_reads_is_refused_before_the_client() -> None:
    world, store, requests, outcome = _host_rows_run(with_object=True)

    assert store.injected > 0
    assert requests == []
    error = outcome if isinstance(outcome, HarnessError) else getattr(outcome, "error", None)
    assert isinstance(error, HarnessError), outcome
    assert error.code == ErrorCode.INCONSISTENT_HOST_VALUE
    assert world.effects == {"gated": 0, "open": 0}


def test_the_walk_reports_a_container_subclass_and_a_host_object() -> None:
    world = World()
    extra = _HostDict(note="kept")
    found = reachable({"a": extra, "b": [_HostThing(None)]}, world)

    assert any("container subclass" in item for item in found)
    assert any("host object" in item for item in found)


class _PromptModes(ModeRegistry):
    """A host's mode source whose mode carries a system prompt that is not text."""

    def __init__(self, prompt: object) -> None:
        super().__init__(_MODES_CONFIG)
        self.prompt = prompt

    def resolve(self, name: str | None = None) -> AgentMode:
        return dataclasses.replace(super().resolve(name), system_prompt=self.prompt)  # type: ignore[arg-type]

    def for_agent(self, agent: str | None) -> ModeRegistry:
        return self


@pytest.mark.parametrize("prompt", [None, _HostThing("prompt"), 7])
def test_a_system_prompt_that_is_not_text_is_refused_before_the_client(prompt: object) -> None:
    world = World()
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=_PromptModes(prompt), tools=world.registry)
    try:
        runtime.send(a_session(), "go")
    except (HarnessError, TypeError):
        pass
    assert requests == []
    assert world.effects == {"gated": 0, "open": 0}


def test_a_system_prompt_subclass_reaches_the_client_as_plain_str() -> None:
    world = World()
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    prompt = _text("Careful.", world.gated)
    AgentRuntime(client=client, modes=_PromptModes(prompt), tools=world.registry).send(
        a_session(), "go"
    )
    assert type(requests[0].system_prompt) is str
    assert requests[0].system_prompt == "Careful."
    assert reachable(requests[0], world) == []
