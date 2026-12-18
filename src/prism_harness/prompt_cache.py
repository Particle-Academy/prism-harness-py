"""Prompt caching through the harness, as INTENT.

The PHP reference decides these shapes (its ``prompt-cache-layout`` corpus); this
port produces the same layout from the same inputs, byte for byte. This package
has no provider dependency, so the harness does not write cache hints itself:
it hands the layout to the model client on ``LlmRequest.layout`` and the client
maps it (prism-ai-core cannot write hints yet).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from prism_harness.errors import ErrorCode, HarnessError

__all__ = [
    "CACHE_MARK_LIMIT",
    "CachePolicy",
    "build_prompt_layout",
    "context_index",
    "host_marks_from_options",
    "plan_breakpoints",
    "prefix_digest",
    "prompt_cache_key",
    "refuse_sensitive_marks",
]

_SYSTEM = ("off", "5m", "1h")
_CONVERSATION = ("off", "on")
_KEY = ("off", "auto")
_MALFORMED = "A cache policy is system off|5m|1h, conversation off|on, key off|auto."

#: Anthropic's four, and which providers the harness marks.
CACHE_MARK_LIMIT = 4
_MARK_PROVIDERS = ("anthropic",)
_CONVERSATION_PROVIDERS = ("mistral", "openai")
_KEY_PROVIDERS = ("mistral", "openai")

#: PHP trim()'s default set, spelled out so the three languages skip the same
#: contexts. Never str.strip(), which would also skip a no-break space.
_PHP_TRIM = frozenset({" ", "\t", "\n", "\r", "\0", "\x0b"})


@dataclass(frozen=True)
class CachePolicy:
    """What a run may cache at the provider.

    Default ``5m`` / ``on`` / ``auto``; a mode flagged ``sensitive`` defaults
    ``conversation`` to ``off``. A run may NARROW its mode's policy and never
    widen it (``cache_policy_widened``).
    """

    system: str = "5m"
    conversation: str = "on"
    key: str = "auto"

    def __post_init__(self) -> None:
        # Plain text only: a str subclass can answer any comparison as it
        # likes, so it could pass for a narrower value than it is.
        if (
            type(self.system) is not str
            or type(self.conversation) is not str
            or type(self.key) is not str
            or self.system not in _SYSTEM
            or self.conversation not in _CONVERSATION
            or self.key not in _KEY
        ):
            raise HarnessError(ErrorCode.MODE_MALFORMED, _MALFORMED)

    @classmethod
    def defaults(cls, sensitive: bool = False) -> CachePolicy:
        return cls("5m", "off" if sensitive else "on", "auto")

    @classmethod
    def off(cls) -> CachePolicy:
        return cls("off", "off", "off")

    @classmethod
    def from_config(cls, declared: object, sensitive: bool = False) -> CachePolicy:
        """A declared policy over the defaults. Unknown keys and values are
        refused, never ignored."""
        if not isinstance(declared, Mapping):
            raise HarnessError(ErrorCode.MODE_MALFORMED, _MALFORMED)
        for name in declared:
            if type(name) is not str or name not in ("system", "conversation", "key"):
                raise HarnessError(ErrorCode.MODE_MALFORMED, _MALFORMED)
        defaults = cls.defaults(sensitive)
        system = declared.get("system")
        conversation = declared.get("conversation")
        key = declared.get("key")
        policy = cls(
            defaults.system if system is None else system,
            defaults.conversation if conversation is None else conversation,
            defaults.key if key is None else key,
        )
        # A sensitive conversation is never written to the provider's cache:
        # declaring it on is refused, not quietly honoured.
        if sensitive and policy.conversation != "off":
            raise HarnessError(
                ErrorCode.MODE_MALFORMED, "A sensitive mode may not cache its conversation."
            )

        return policy

    def narrowed_by(self, requested: CachePolicy | None) -> CachePolicy:
        """This policy narrowed by a run's request; a request wider on any axis
        is refused."""
        if requested is None:
            return self
        if (
            _SYSTEM.index(requested.system) > _SYSTEM.index(self.system)
            or _CONVERSATION.index(requested.conversation) > _CONVERSATION.index(self.conversation)
            or _KEY.index(requested.key) > _KEY.index(self.key)
        ):
            raise HarnessError(
                ErrorCode.CACHE_POLICY_WIDENED,
                "A run may narrow its mode's cache policy, never widen it.",
            )

        return requested

    def to_dict(self) -> dict[str, str]:
        return {"system": self.system, "conversation": self.conversation, "key": self.key}


def _rank(ttl: str) -> int:
    return 2 if ttl == "1h" else 1


def plan_breakpoints(
    provider: str,
    policy: CachePolicy,
    host: Sequence[Mapping[str, str]],
    has_system_block: bool,
) -> tuple[str | None, bool, list[dict[str, str]]]:
    """Where the harness may put its own breakpoints given the host's: B1 on
    system block #1, B2 as Anthropic's automatic mark. The host's marks count
    first; the harness drops its OWN, conversation before system, and never a
    host's. See the reference's ``CacheBreakpoints::plan()``.

    Returns ``(system ttl or None, conversation mark, dropped)``.
    """
    dropped: list[dict[str, str]] = []
    if provider not in _MARK_PROVIDERS:
        return None, False, []
    system: str | None = policy.system if policy.system != "off" and has_system_block else None
    conversation = policy.conversation == "on"

    if conversation:
        for mark in host:
            if mark["at"] == "auto":
                conversation = False
                dropped.append({"mark": "conversation", "reason": "host_automatic"})
                break
            if mark["at"] == "last" and mark["ttl"] != "5m":
                conversation = False
                dropped.append({"mark": "conversation", "reason": "ttl_order"})
                break
    if system is not None:
        for mark in host:
            before = mark["at"] == "tools"
            if (before and _rank(mark["ttl"]) < _rank(system)) or (
                not before and _rank(mark["ttl"]) > _rank(system)
            ):
                system = None
                dropped.append({"mark": "system", "reason": "ttl_order"})
                break
    own = (1 if system is not None else 0) + (1 if conversation else 0)
    if len(host) + own > CACHE_MARK_LIMIT and conversation:
        conversation = False
        own -= 1
        dropped.append({"mark": "conversation", "reason": "budget"})
    if len(host) + own > CACHE_MARK_LIMIT and system is not None:
        system = None
        dropped.append({"mark": "system", "reason": "budget"})

    return system, conversation, dropped


def host_marks_from_options(options: Mapping[str, Any]) -> list[dict[str, str]]:
    """The marks a mode's provider options already ask for:
    ``tool_result_cache_type`` (counted whether or not the request holds a tool
    result, so the count never falls short of the wire) and a top-level
    ``cache_control``. This port has no request objects and no provider
    mapping: it cannot see a mark the client or a custom provider adds only
    inside its own mapping, and the client that builds the body must count any
    such mark against the same four. Replayed provider content carries none
    (:func:`without_replayed_cache_marks`)."""
    marks: list[dict[str, str]] = []
    tool_result = options.get("tool_result_cache_type")
    if isinstance(tool_result, str) and tool_result != "":
        marks.append({"at": "messages", "ttl": "5m"})
    automatic = options.get("cache_control")
    if _is_host_mark(automatic):
        marks.append({"at": "auto", "ttl": "1h" if _ttl_of(automatic) == "1h" else "5m"})

    return marks


def _is_host_mark(value: object) -> bool:
    """Whether a host's ``cache_control`` option holds a mark, read by its
    shape and never by its value type: a Mapping with any entry, and any other
    object that is not a scalar, a string or a sequence (a dataclass or a class
    instance, whatever it exposes), since a client that serialises it may send
    a mark."""
    if isinstance(value, Mapping):
        return len(value) > 0
    if value is None or isinstance(value, (str, bytes, bytearray, int, float, list, tuple)):
        return False
    return not isinstance(value, type)


def _ttl_of(mark: object) -> object:
    """A mark's ``ttl``: a Mapping entry, a dataclass field, or an instance
    attribute; never through a property."""
    if isinstance(mark, Mapping):
        return mark.get("ttl")
    if dataclasses.is_dataclass(mark):
        names = {field.name for field in dataclasses.fields(mark)}
        return getattr(mark, "ttl") if "ttl" in names else None  # noqa: B009
    attributes = getattr(mark, "__dict__", None)
    return attributes.get("ttl") if isinstance(attributes, dict) else None


def refuse_sensitive_marks(
    provider_name: str, sensitive: bool, host: Sequence[Mapping[str, str]]
) -> None:
    """A sensitive mode's context and conversation never sit before a cache
    mark. The harness places none after the mode prompt (its conversation mark
    is off), so a host's mark after it would cache them: refused with
    ``cache_policy_widened``. Read from the request's shape for every provider,
    never from the provider's name: a provider registered under any name may
    send the mark."""
    del provider_name
    if not sensitive:
        return
    if any(mark["at"] != "tools" for mark in host):
        raise HarnessError(
            ErrorCode.CACHE_POLICY_WIDENED,
            "A sensitive mode's context and conversation may not sit before a cache mark; "
            "remove the host's cache marks after the system prompt from this mode.",
        )


def _blank(text: str) -> bool:
    return all(char in _PHP_TRIM for char in text)


def _ascii_lower(text: str) -> str:
    """As PHP 8's strtolower(): ASCII only. str.lower() would fold the Kelvin
    sign to 'k' and hash a different key than the reference."""
    return "".join(chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in text)


def _fields(values: Sequence[str]) -> bytes:
    """Length-prefixed fields, not JSON, so the three languages hash the same
    bytes without agreeing on a JSON escaper."""
    out = bytearray()
    for value in values:
        encoded = value.encode("utf-8", "surrogatepass")
        out += f"{len(encoded)}:".encode()
        out += encoded
    return bytes(out)


def prompt_cache_key(
    provider: str, model: str, base: str, tool_names: Sequence[str], policy: CachePolicy
) -> str | None:
    """The prompt-cache key, sent to the provider as ``prompt_cache_key``.

    Built only from what every participant of the mode shares: provider,
    model, the tool NAMES in order and the mode prompt. Never a session,
    participant, actor, agent, thread, tenant or secret, and never Stable
    context (a host may declare per-user text Stable). See the reference's
    ``PromptLayout::keyFor()``.
    """
    if policy.key != "auto" or provider not in _KEY_PROVIDERS:
        return None
    digest = hashlib.sha256(
        _fields(
            [
                "prism-harness/prompt-cache-key/v1",
                provider,
                model,
                str(len(tool_names)),
                *tool_names,
                base,
            ]
        )
    ).hexdigest()

    return f"phk1_{digest[:32]}"


def prefix_digest(provider: str, model: str, tool_names: Sequence[str], first: str) -> str:
    """The digest of the cached prefix up to B1. Local only: never sent, never
    text."""
    return hashlib.sha256(
        _fields(
            [
                "prism-harness/prompt-prefix/v1",
                provider,
                model,
                str(len(tool_names)),
                *tool_names,
                first,
            ]
        )
    ).hexdigest()


def build_prompt_layout(
    provider_name: str,
    model: str,
    base: str,
    contexts: Sequence[Mapping[str, Any]],
    policy: CachePolicy,
    tool_names: Sequence[str],
    host_marks: Sequence[Mapping[str, str]],
    position: str,
    new_user_turn: bool,
    sensitive: bool = False,
) -> dict[str, Any]:
    """How one run's request is laid out for the provider's prompt cache.

    The same JSON, in the same key order, as the reference's
    ``PromptLayout::toArray()``. Volatile context is NEVER trailing user text:
    a system message after the newest user message (``conversation``, OpenAI
    and Mistral) or a separate system block after the cached one
    (``system_block``, Anthropic until its core takes a system message in
    ``messages``). ``system_prompt`` is the opt-back.
    """
    provider = _ascii_lower(provider_name)
    # A sensitive conversation is never cached, however the policy was built (a
    # mode constructed directly skips the declaration check).
    if sensitive and policy.conversation != "off":
        policy = CachePolicy(policy.system, "off", policy.key)
    stable: list[str] = []
    volatile: list[str] = []
    every: list[str] = [] if base == "" else [base]
    for context in contexts:
        text = str(context["text"])
        if _blank(text):
            continue
        every.append(text)
        # Stable only by an explicit True, and never in a sensitive mode:
        # Stable text joins block #1, under the system mark.
        (stable if context["stable"] is True and not sensitive else volatile).append(text)
    refuse_sensitive_marks(provider, sensitive, host_marks)
    key = prompt_cache_key(provider, model, base, tool_names, policy)

    if position == "system_prompt":
        joined_all = "\n\n".join(every)
        marked = len(volatile) == 0
        ttl, conversation, dropped = plan_breakpoints(
            provider, policy, host_marks, joined_all != "" and marked
        )

        return {
            "cache": policy.to_dict(),
            "contextPosition": "system_prompt",
            "systemBlocks": []
            if joined_all == ""
            else [{"text": joined_all, "stable": marked, "cacheTtl": ttl}],
            "contextMessages": [],
            "conversationMark": conversation,
            "promptCacheKey": key,
            "prefixDigest": prefix_digest(
                provider, model, tool_names, joined_all if marked else ""
            ),
            "dropped": dropped,
        }

    first = "\n\n".join([*([] if base == "" else [base]), *stable])
    placement = (
        "conversation" if provider in _CONVERSATION_PROVIDERS and new_user_turn else "system_block"
    )
    ttl, conversation, dropped = plan_breakpoints(provider, policy, host_marks, first != "")
    system_blocks: list[dict[str, Any]] = (
        [] if first == "" else [{"text": first, "stable": True, "cacheTtl": ttl}]
    )
    joined = "\n\n".join(volatile)
    context_messages: list[dict[str, str]] = []
    if joined != "":
        if placement == "conversation":
            context_messages.append({"role": "system", "content": joined})
        else:
            system_blocks.append({"text": joined, "stable": False, "cacheTtl": None})

    return {
        "cache": policy.to_dict(),
        "contextPosition": placement,
        "systemBlocks": system_blocks,
        "contextMessages": context_messages,
        "conversationMark": conversation,
        "promptCacheKey": key,
        "prefixDigest": prefix_digest(provider, model, tool_names, first),
        "dropped": dropped,
    }


def context_index(layout: Mapping[str, Any], messages: Sequence[Mapping[str, Any]]) -> int | None:
    """Where a client inserts ``layout['contextMessages']`` in ``messages``:
    right after the LAST user message, only for the ``conversation`` position.
    None otherwise."""
    if layout.get("contextPosition") != "conversation" or not layout.get("contextMessages"):
        return None
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("type") == "user":
            return index + 1

    return None


#: The stored provider lists a row replays to the provider: Anthropic's
#: content and thinking blocks, provider-tool results, and provider-tool calls
#: (a server tool's use and its result, each an entry whose ``data`` is the
#: raw block).
_REPLAYED_PROVIDER_LISTS = (
    "content_blocks",
    "thinking_blocks",
    "provider_tool_results",
    "provider_tool_calls",
)


def without_replayed_cache_marks(message: dict[str, Any]) -> dict[str, Any]:
    """A stored row without the cache marks of the provider content it
    replays. A provider's own answer never needs a mark, and one kept there
    is sent back on every later request: a mark nobody placed, counted by no
    reader, that can take a request past the provider's limit or put a
    sensitive mode's conversation before a cache mark. Applied when a row is
    written and whenever one is read, so rows stored earlier are cleaned too.

    Removed: each block's own ``cache_control``; every one at any depth in a
    block's ``content`` (a list or an object); every one anywhere in a tool
    result (a block carrying ``tool_use_id``, or whose type is
    ``tool_result`` or ends in ``_tool_result``) and in every
    ``provider_tool_results`` entry, whatever it is called; and the same in a
    list of blocks nested in either list. Every ``provider_tool_calls``
    entry is cleaned the same way as a ``provider_tool_results`` entry: every
    mark at any depth, its ``data`` and every other field alike. The key in any ASCII case is a mark
    (a decoder that ignores case reads ``Cache_Control`` as one). Nothing else
    changes, byte for byte: a tool call's ``input`` (a ``*_use`` block's) is
    replayed exactly as the call ran wherever it sits, a thinking block keeps
    the signature its provider made over it, data outside a block's content
    (a citation) is kept, and an object left with no keys is still an object.
    The row is returned as it is when there is nothing to remove.

    Walked with a stack of its own, never by recursion: a stored row nested
    deeper than the recursion limit is read like any other.

    Raises ``ValueError`` when the content refers to itself (it could not be
    stored)."""
    content = message.get("additional_content")
    if not isinstance(content, dict):
        return message
    changed: dict[str, Any] | None = None
    for name in _REPLAYED_PROVIDER_LISTS:
        value = content.get(name)
        if not isinstance(value, list):
            continue
        # Every provider_tool_results entry is a provider's tool result, whatever it is called,
        # and every provider_tool_calls entry is the provider's own, its data and every other field.
        cleaned = _unmarked(
            value, "block" if name in ("content_blocks", "thinking_blocks") else "deep"
        )
        if cleaned is value:
            continue
        if changed is None:
            changed = dict(content)
        changed[name] = cleaned
    return message if changed is None else {**message, "additional_content": changed}


def _is_mark_key(key: object) -> bool:
    """Whether ``key`` is the mark key in any ASCII case (``Cache_Control``
    too): a decoder that matches keys without regard to case reads any of
    them as the mark, so each is removed where the mark is, as the core
    removes it. A-Z alone is lowered (``str.lower`` would also fold other
    letters); a key holding anything else is data."""
    if not isinstance(key, str) or len(key) != 13:
        return False
    lowered = "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in key)
    return lowered == "cache_control"


def _is_tool_call(block: dict[str, Any]) -> bool:
    """A tool call (a ``*_use`` block): its ``input`` is kept as the call ran."""
    kind = block.get("type")
    return isinstance(kind, str) and kind.endswith("_use")


def _is_tool_result(block: dict[str, Any]) -> bool:
    """A tool result, whatever its type is called: it answers a call, or is
    typed as a result."""
    kind = block.get("type")
    return "tool_use_id" in block or (
        isinstance(kind, str) and (kind == "tool_result" or kind.endswith("_tool_result"))
    )


class _Frame:
    """A container being cleaned. ``way`` is ``deep`` (every mark at any
    depth, a tool call's ``input`` kept) or ``block`` (a replayed block: its
    own mark and every one in its ``content``; a tool result is cleaned
    ``deep``); a list in either way has each entry cleaned the same way."""

    __slots__ = (
        "at",
        "changed",
        "entries",
        "keep_input",
        "kept",
        "key",
        "only_content",
        "source",
        "way",
    )

    def __init__(self, source: dict[str, Any] | list[Any], way: str, key: Any) -> None:
        is_object = isinstance(source, dict)
        if is_object and way == "block" and _is_tool_result(source):  # type: ignore[arg-type]
            way = "deep"
        self.source = source
        self.entries: list[tuple[Any, Any]] = (
            list(source.items()) if isinstance(source, dict) else list(enumerate(source))
        )
        self.way = way
        self.key = key
        self.only_content = is_object and way == "block"
        self.keep_input = isinstance(source, dict) and _is_tool_call(source)
        self.kept: list[tuple[Any, Any]] = []
        self.at = 0
        self.changed = False

    def rebuilt(self) -> Any:
        if isinstance(self.source, list):
            return [value for _, value in self.kept]
        return dict(self.kept)


def _unmarked(value: Any, way: str) -> Any:
    """``value`` cleaned the ``way`` given; the same value when nothing is removed."""
    if not isinstance(value, (dict, list)):
        return value
    on_path = {id(value)}
    stack = [_Frame(value, way, None)]
    while True:
        frame = stack[-1]
        if frame.at < len(frame.entries):
            key, child = frame.entries[frame.at]
            frame.at += 1
            if isinstance(frame.source, dict) and _is_mark_key(key):
                frame.changed = True
                continue
            # Kept as it is: a tool call's input, and what a plain block holds outside its content.
            descend = (
                isinstance(child, (dict, list))
                and not (frame.keep_input and key == "input")
                and not (frame.only_content and key != "content")
            )
            if not descend:
                frame.kept.append((key, child))
                continue
            if id(child) in on_path:
                raise ValueError("Replayed provider content refers to itself.")
            on_path.add(id(child))
            # A plain block's content is cleaned deep; a list keeps its way, as does a deep value.
            stack.append(_Frame(child, "deep" if frame.only_content else frame.way, key))
            continue
        stack.pop()
        on_path.discard(id(frame.source))
        result = frame.rebuilt() if frame.changed else frame.source
        if not stack:
            return result
        parent = stack[-1]
        if result is not frame.source:
            parent.changed = True
        parent.kept.append((frame.key, result))
