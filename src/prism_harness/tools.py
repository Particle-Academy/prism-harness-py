"""Which tools exist, which a run may be offered, and which calls may proceed."""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from prism_harness.address import validate_agent
from prism_harness.errors import HarnessError
from prism_harness.registration import RegistrationCollision, registration_owner
from prism_harness.subagents import Subagent

if TYPE_CHECKING:  # pragma: no cover - typing only
    from prism_harness.session import Session

__all__ = [
    "AuthorizedTool",
    "CallPolicy",
    "HarnessTool",
    "OfferPolicy",
    "ScopedTool",
    "ToolAuthorizer",
    "ToolFactory",
    "ToolProvider",
    "ToolRegistry",
]


class HarnessTool(Protocol):
    """The shape this package needs from a tool.

    STRUCTURAL, not an import. ``prism-ai-core``'s tool satisfies it, and so does
    anything else with a name and a handler -- which keeps this package at zero
    dependencies and lets a consumer bring their own tool type. The reference
    imports Prism's ``Tool`` directly because it is already a dependency there.
    """

    @property
    def name(self) -> str: ...

    def handle(self, args: dict[str, Any]) -> Any: ...


ToolFactory = Callable[["Session"], HarnessTool]
ToolProvider = Callable[["Session"], Iterable[HarnessTool]]
#: Whether a tool may be OFFERED to a run.
OfferPolicy = Callable[["Session", HarnessTool], bool]
#: Whether THIS call, with THESE arguments, may proceed.
CallPolicy = Callable[["Session", HarnessTool, dict[str, Any]], bool]


class AgentAuthorizationOptions(TypedDict, total=False):
    enabled: bool
    offer: OfferPolicy | None
    call: CallPolicy | None


@dataclass(frozen=True)
class ResolvedTool:
    tool: HarnessTool
    owner: str
    source: str


class ToolRegistry:
    """Three ways in, because the three answer different questions: a tool that
    is always the same, one that needs the session to build, and a set
    discovered at resolve time -- an MCP server's catalogue, say.
    """

    def __init__(
        self,
        agent: str | None = None,
        _root: ToolRegistry | None = None,
        *,
        refuse_duplicates: bool = False,
    ) -> None:
        if not isinstance(refuse_duplicates, bool):
            raise TypeError("refuse_duplicates must be a boolean")
        self._refuse_duplicates = refuse_duplicates
        validate_agent(agent)
        self._agent = agent
        self._root = _root
        self._agents: dict[str, ToolRegistry] = {}
        self._tools: dict[str, HarnessTool] = {}
        self._factories: dict[str, ToolFactory] = {}
        self._metadata: dict[str, tuple[str, str]] = {}
        self._static_owners: dict[str, str] = {}
        self._factory_owners: dict[str, str] = {}
        self._providers: dict[str, tuple[ToolProvider, str]] = {}

    def for_agent(self, agent: str | None) -> ToolRegistry:
        validate_agent(agent)
        root = self._root if self._root is not None else self
        if agent is None:
            return root
        if agent not in root._agents:
            root._agents[agent] = ToolRegistry(
                agent, root, refuse_duplicates=root._refuse_duplicates
            )
        return root._agents[agent]

    def register(self, tool: HarnessTool, owner: str | None = None) -> ToolRegistry:
        self._claim(tool.name, owner, "static")
        self._tools[tool.name] = tool
        self._static_owners[tool.name] = registration_owner(owner, self._agent)
        return self

    def register_many(self, tools: Iterable[HarnessTool], owner: str | None = None) -> ToolRegistry:
        for tool in tools:
            self.register(tool, owner)
        return self

    def register_factory(
        self, name: str, factory: ToolFactory, owner: str | None = None
    ) -> ToolRegistry:
        self._claim(name, owner, "factory")
        self._factories[name] = factory
        self._factory_owners[name] = registration_owner(owner, self._agent)
        return self

    def register_provider(
        self, provider: ToolProvider, owner: str | None = None, name: str | None = None
    ) -> ToolRegistry:
        label = registration_owner(owner, self._agent)
        identifier = (
            name
            if name is not None
            else (f"provider:{len(self._providers)}" if self._agent is None else None)
        )
        if not identifier:
            raise ValueError("A named provider requires a registration name.")
        previous = self._providers.get(identifier)
        if self._strict() and previous is not None:
            raise RegistrationCollision(self._agent, identifier, previous[1], label)
        self._providers[identifier] = (provider, label)
        return self

    def replace(
        self, tool: HarnessTool, predecessor_owner: str, owner: str | None = None
    ) -> ToolRegistry:
        self._claim(tool.name, owner, "static", predecessor_owner)
        self._tools[tool.name] = tool
        self._static_owners[tool.name] = registration_owner(owner, self._agent)
        return self

    def replace_factory(
        self, name: str, factory: ToolFactory, predecessor_owner: str, owner: str | None = None
    ) -> ToolRegistry:
        self._claim(name, owner, "factory", predecessor_owner)
        self._factories[name] = factory
        self._factory_owners[name] = registration_owner(owner, self._agent)
        return self

    def replace_provider(
        self, name: str, provider: ToolProvider, predecessor_owner: str, owner: str | None = None
    ) -> ToolRegistry:
        label = registration_owner(owner, self._agent)
        previous = self._providers.get(name)
        if previous is None or previous[1] != predecessor_owner:
            raise ValueError("Replacement must name the registered predecessor owner.")
        self._providers[name] = (provider, label)
        return self

    def _claim(
        self, name: str, owner: str | None, source: str, predecessor: str | None = None
    ) -> None:
        label = registration_owner(owner, self._agent)
        previous = self._metadata.get(name)
        if predecessor is not None:
            if previous is None or previous[0] != predecessor:
                raise ValueError("Replacement must name the registered predecessor owner.")
        elif self._strict() and previous is not None:
            raise RegistrationCollision(self._agent, name, previous[0], label)
        if self._strict() or predecessor is not None:
            self._tools.pop(name, None)
            self._factories.pop(name, None)
            self._static_owners.pop(name, None)
            self._factory_owners.pop(name, None)
        self._metadata[name] = (label, source)

    def _strict(self) -> bool:
        return self._agent is not None or self._refuse_duplicates

    def declarations(self) -> list[object]:
        """The statically registered tools, for what they declare about themselves.

        A tool may carry ``server`` (the MCP server it comes from) and ``tier``
        (``read_only``, ``write`` or ``destructive``; advisory). For a tool that
        arrives through ``register_provider`` the REGISTRY sets ``server`` to the
        provider's registered name, whatever the tool itself says.
        """
        return list(self._tools.values())

    def names(self) -> list[str]:
        """Every name this registry can produce without a session."""
        return sorted({*self._tools, *self._factories})

    def resolve(
        self,
        names: Sequence[str],
        session: Session | None = None,
        *,
        strict: bool = False,
        absent: Container[str] = (),
    ) -> dict[str, HarnessTool]:
        """Resolve the named tools for a session.

        ``'*'`` means every tool this registry can produce. A name that resolves
        to nothing is left out, never granted, as the reference resolves it
        (see :meth:`resolve_detailed`); ``strict=True`` refuses it instead.
        """
        return {
            name: entry.tool
            for name, entry in self.resolve_detailed(
                names, session, **_only_where_they_say_something(strict, absent)
            ).items()
        }

    def resolve_detailed(
        self,
        names: Sequence[str],
        session: Session | None = None,
        *,
        strict: bool = False,
        absent: Container[str] = (),
    ) -> dict[str, ResolvedTool]:
        """As the reference resolves: a name no source supplies is LEFT OUT,
        never granted, so a mode naming such a tool is offered the rest.
        Inside an agent namespace a name the namespace does not register is
        refused, and ``strict=True`` refuses any such name, with
        ``tool_not_available``.

        ``absent`` are names the session's mode has no subagent under, though another
        mode has: a factory that cannot build one of these supplies nothing. It is
        passed only where the names asked for hold such a one, so an override without
        the keyword serves every other run, and refuses that one before any call."""
        if session is not None and session.agent != self._agent:
            if self._agent is not None:
                raise ValueError("Harness registry/session agent mismatch.")
            return self.for_agent(session.agent).resolve_detailed(
                names, session, **_only_where_they_say_something(strict, absent)
            )
        provided: dict[str, HarnessTool] = {}
        metadata = self._metadata.copy()

        if session is not None:
            for server, (provider, owner) in self._providers.items():
                for tool in provider(session):
                    previous = metadata.get(tool.name)
                    if self._strict() and previous is not None:
                        raise RegistrationCollision(self._agent, tool.name, previous[0], owner)
                    provided[tool.name] = scoped_tool(tool, server)
                    metadata[tool.name] = (owner, "provider")

        available = sorted({*self._tools, *self._factories, *provided})
        selected = available if "*" in names else list(names)
        resolved: dict[str, ResolvedTool] = {}

        for name in selected:
            existing = self._tools.get(name) or provided.get(name)

            if existing is not None:
                details = (
                    (self._static_owners[name], "static") if name in self._tools else metadata[name]
                )
                resolved[name] = ResolvedTool(existing, *details)
                continue

            factory = self._factories.get(name)

            if factory is None:
                if not strict and self._agent is None:
                    continue
                raise HarnessError.tool_not_available(name, available)

            if session is None:
                raise HarnessError.tool_not_available(
                    f"{name} (needs a session to build)", available
                )

            try:
                built = factory(session)
            except Exception:
                if name in absent:
                    continue
                raise
            if self._strict() and built.name != name:
                raise ValueError(f"Session-bound tool factory [{name}] returned [{built.name}].")
            if built.name != name:
                previous = metadata.get(built.name)
                if self._strict() and previous is not None:
                    raise RegistrationCollision(
                        self._agent, built.name, previous[0], metadata[name][0]
                    )
                metadata[built.name] = metadata[name]
            resolved[name] = ResolvedTool(built, self._factory_owners[name], "factory")

        return resolved


def _only_where_they_say_something(strict: bool, absent: Container[str]) -> dict[str, Any]:
    """The keywords of ``resolve_detailed`` that are not at their default, so that an
    application's override with fewer keywords is asked for no more than it can do."""
    given: dict[str, Any] = {"strict": True} if strict else {}
    return {**given, "absent": absent} if absent else given


def subagent_of(tool: object) -> Subagent | None:
    """The subagent a tool runs, through whatever this package wrapped it in, or None
    for a tool that is none (or a tool class of the application, which does not say)."""
    while tool is not None:
        subagent = getattr(tool, "_subagent", None)
        if isinstance(subagent, Subagent):
            return subagent
        tool = tool._tool if isinstance(tool, (AuthorizedTool, ScopedTool)) else None
    return None


class ScopedTool:
    """A provider's tool, scoped to the provider's registered name (G-326).

    OVERRIDES rather than refuses a tool that claims another server: refusing
    would let one tool with a bad claim take every tool of every provider out of
    the run, and once overridden the claim has no effect anyway, because the
    tool can then only match a policy entry that names the provider it really
    came from. Everything else is read from the original tool.
    """

    __slots__ = ("_server", "_tool")

    def __init__(self, tool: HarnessTool, server: str) -> None:
        self._tool = tool
        self._server = server

    @property
    def name(self) -> str:
        return self._tool.name

    @property
    def server(self) -> str:
        return self._server

    def handle(self, args: dict[str, Any]) -> Any:
        return self._tool.handle(args)

    def __getattr__(self, key: str) -> Any:
        # Only reached for a name this class does not define. Its own slots are
        # refused here so a half-built copy cannot recurse looking for them.
        if key in ScopedTool.__slots__:
            raise AttributeError(key)
        return getattr(self._tool, key)


def scoped_tool(tool: HarnessTool, server: str) -> HarnessTool:
    """``tool`` with ``server`` set to the provider's name; ``tool`` itself when it already is."""
    if getattr(tool, "server", None) == server:
        return tool
    return ScopedTool(tool, server)


class AuthorizedTool:
    """A tool that asks the policy AGAIN, at call time, with the arguments.

    Refuses by RAISING rather than returning an error string: a refusal handed
    back as a tool result reads to the model as a failure it might retry
    differently, and a denied action being retried is the opposite of what a
    guard is for.
    """

    def __init__(self, tool: HarnessTool, session: Session, authorizer: ToolAuthorizer) -> None:
        self._tool = tool
        self._session = session
        self._authorizer = authorizer

    @property
    def name(self) -> str:
        return self._tool.name

    # Carried through, because the host tool policy decides on them: a wrapper
    # that dropped ``server`` would let an unscoped entry match an MCP tool, and
    # one that dropped ``tier`` would let a destructive tool run unasked.
    @property
    def server(self) -> str | None:
        server = getattr(self._tool, "server", None)
        return server if isinstance(server, str) else None

    @property
    def tier(self) -> str | None:
        tier = getattr(self._tool, "tier", None)
        return tier if isinstance(tier, str) else None

    def allowed_now(self, session: Session) -> list[HarnessTool]:
        """This tool when the offer policy still allows it, or nothing."""
        return self._authorizer.allowed(session, {self.name: self._tool})

    def asked(self, args: dict[str, Any]) -> tuple[HarnessTool, bool]:
        """The tool itself, and whether the call policy allows this call of it."""
        return self._tool, bool(self._authorizer.allows_call(self._session, self._tool, args))

    def handle(self, args: dict[str, Any]) -> Any:
        # The policy gets a copy: what it changes there does not reach the tool.
        tool, allowed = self.asked(deepcopy(args))
        if not allowed:
            raise HarnessError.call_not_authorized(tool.name)

        return tool.handle(args)


class ToolAuthorizer:
    """The two authorization questions, kept apart.

    Whether a tool may be OFFERED to a run, and whether THIS invocation of it --
    with these arguments, this many calls in -- may proceed. At the moment the
    toolset is assembled the arguments do not exist yet, so an offer policy can
    say "may use delete_file" and never "only under /tmp".

    OFF BY DEFAULT, matching the reference. But a policy that is defined and
    never consulted is REFUSED at construction rather than tolerated: it looks
    like a control to every reader and is not one. That is the one configuration
    not to leave in place -- both at once.
    """

    def __init__(
        self,
        enabled: bool = False,
        offer: OfferPolicy | None = None,
        call: CallPolicy | None = None,
        agents: dict[str, AgentAuthorizationOptions] | None = None,
        _agent: str | None = None,
        _root: ToolAuthorizer | None = None,
    ) -> None:
        validate_agent(_agent)
        self.enabled = enabled
        self._offer = offer
        self._call = call
        self._agent, self._root = _agent, _root
        self._agents = {agent: options.copy() for agent, options in (agents or {}).items()}
        self._scoped: dict[str, ToolAuthorizer] = {}
        for agent in self._agents:
            validate_agent(agent)

        if not enabled and (offer is not None or call is not None):
            raise HarnessError.policy_defined_but_disabled()

    def for_agent(self, agent: str | None) -> ToolAuthorizer:
        validate_agent(agent)
        root = self._root if self._root is not None else self
        if agent is None:
            return root
        if agent not in root._scoped:
            options = root._agents.get(agent, {})
            enabled = options.get("enabled", root.enabled)
            offer, call = options.get("offer", root._offer), options.get("call", root._call)
            if (
                not isinstance(enabled, bool)
                or (offer is not None and not callable(offer))
                or (call is not None and not callable(call))
            ):
                raise TypeError("Malformed agent tool authorization options.")
            root._scoped[agent] = ToolAuthorizer(enabled, offer, call, _agent=agent, _root=root)
        return root._scoped[agent]

    def has_call_policy(self) -> bool:
        return self._call is not None

    def allowed(self, session: Session, tools: dict[str, HarnessTool]) -> list[HarnessTool]:
        """The tools a run may be offered, each wrapped so the call policy is asked again."""
        if session.agent != self._agent:
            if self._agent is not None:
                raise ValueError("Harness authorizer/session agent mismatch.")
            return self.for_agent(session.agent).allowed(session, tools)
        if not self.enabled:
            return list(tools.values())

        allowed: list[HarnessTool] = []

        for tool in tools.values():
            if self._offer is None or self._offer(session, tool):
                # Wrapped so the SAME policy is asked when the tool is actually
                # called, with arguments. Offer-time filtering alone cannot
                # bound how a tool is used, only whether it is present.
                allowed.append(AuthorizedTool(tool, session, self))

        return allowed

    def allows_call(self, session: Session, tool: HarnessTool, args: dict[str, Any]) -> bool:
        """True when the authorizer is disabled, matching :meth:`allowed` -- the
        constructor has already refused the configuration where that silence
        would be mistaken for enforcement.
        """
        if session.agent != self._agent:
            if self._agent is not None:
                raise ValueError("Harness authorizer/session agent mismatch.")
            return self.for_agent(session.agent).allows_call(session, tool, args)
        if not self.enabled or self._call is None:
            return True

        return self._call(session, tool, args)
