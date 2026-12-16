"""Sequential provider fallback (G-391.6 B).

A run falls back to another provider/model ONLY when its host listed that
binding (the mode's ``fallback`` list, narrowed per run), ONLY on an
availability failure (a 429, an overload, a 5xx, a connection failure), and
only one attempt at a time. Every binding is priced before the run's first
call. Nothing here is derived from what a provider returned, and nothing
here ever selects a credential: ``account`` names a rate-limit window only.

The shapes (binding rule, wire strings, event names, store and config keys)
follow the PHP reference byte for byte; see the README.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from prism_harness.errors import ErrorCode, HarnessError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from prism_harness.events import HarnessEvent
    from prism_harness.runtime import LlmRequest

__all__ = [
    "ANSWERED_BY",
    "CONNECTION",
    "MAX_BACKOFF_MS",
    "MAX_BINDINGS",
    "OVERLOADED",
    "RATE_LIMITED",
    "SERVER_ERROR",
    "STALLED",
    "CountedTool",
    "FallbackBinding",
    "FallbackPlan",
    "FallbackTimer",
    "LimitWindows",
    "ProviderUnavailable",
    "RateLimit",
    "assert_priced",
    "carries_provider_files",
    "classify",
    "for_binding",
    "narrowed",
    "parse_fallback",
    "portable_for",
    "retry_after",
    "status_reason",
]

RATE_LIMITED = "rate_limited"
OVERLOADED = "overloaded"
SERVER_ERROR = "server_error"
CONNECTION = "connection"
#: The longest wait between two attempts of one step, in milliseconds.
MAX_BACKOFF_MS = 5000
#: G-391.5's liveness verdict. Reserved: nothing in this package produces it.
STALLED = "stalled"

#: The most bindings one mode may list.
MAX_BINDINGS = 8

#: Where an assistant step records the binding that answered it. Read by no
#: provider map.
ANSWERED_BY = "harness_answered_by"

#: The identifier rule, spelled identically in all three languages. ASCII
#: classes only, matched against the WHOLE string (``re.fullmatch``): no trim,
#: no case fold, so a near-miss name is a different binding.
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}")

_BINDING_KEYS = frozenset({"provider", "model", "account"})

#: How far down an exception's cause chain the classifier reads.
_DEPTH = 8

#: cURL's own "operation timed out", as Laravel words it, or any "timed out":
#: a transport timeout, never an availability failure.
_TIMED_OUT = re.compile(r"\bcURL error 28\b|timed out", re.IGNORECASE)

#: Codes of errors that are never an availability failure, whatever wraps
#: them: a provider's refusal, and the deadlines (G-430 composes).
_NEVER_CODES = frozenset({"response_refused", "step_deadline_exceeded", "stream_deadline_exceeded"})

#: The keys of an assistant step's ``additional_content`` that are the
#: harness's own, kept on every copy sent to another binding.
_OWN_KEYS = (ANSWERED_BY, "structured")

#: Waits between one failed attempt of a step and the next, in milliseconds.
FallbackTimer = Callable[[int], None]


def _at() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sleep(milliseconds: int) -> None:
    time.sleep(milliseconds / 1000)


@dataclass(frozen=True)
class FallbackBinding:
    """One provider/model a run may be answered by.

    Compared EXACTLY, field by field. ``account`` names the limit window the
    binding draws on; it never selects credentials, which the host's own
    client resolves for each provider, so a key never follows a hop."""

    provider: str
    model: str
    account: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("provider", self.provider),
            ("model", self.model),
            ("account", self.account),
        ):
            if value is None and name == "account":
                continue
            if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
                raise ValueError(f"A fallback binding declares a malformed {name}.")

    def to_dict(self) -> dict[str, str | None]:
        """The wire form: ``account`` always present."""
        return {"provider": self.provider, "model": self.model, "account": self.account}

    def window_key(self) -> str:
        """The limit windows this binding draws on: per account and provider."""
        return (self.account or "") + "\n" + self.provider

    @classmethod
    def from_value(cls, value: object) -> FallbackBinding | None:
        """A declared or stored binding, read strictly: a map with exactly the
        keys provider, model and optionally account. None when it is not one."""
        if not isinstance(value, Mapping):
            return None
        if any(not isinstance(key, str) or key not in _BINDING_KEYS for key in value):
            return None
        provider, model, account = value.get("provider"), value.get("model"), value.get("account")
        if (
            not isinstance(provider, str)
            or not isinstance(model, str)
            or (account is not None and not isinstance(account, str))
        ):
            return None
        try:
            return cls(provider, model, account)
        except ValueError:
            return None


def parse_fallback(declared: object, label: str) -> tuple[FallbackBinding, ...]:
    """A ``fallback`` declaration, read strictly. Refused (``ValueError``),
    never ignored, when malformed: a list that quietly read as empty would
    leave a mode its author believes is protected with no fallback at all."""
    if declared is None:
        return ()
    message = (
        f"{label} declares a malformed fallback list: expected a list of up to "
        f"{MAX_BINDINGS} {{provider, model, account?}} entries, no duplicates."
    )
    if not isinstance(declared, (list, tuple)) or len(declared) > MAX_BINDINGS:
        raise ValueError(message)
    bindings: list[FallbackBinding] = []
    for entry in declared:
        binding = FallbackBinding.from_value(entry)
        if binding is None or binding in bindings:
            raise ValueError(message)
        bindings.append(binding)
    return tuple(bindings)


def narrowed(
    mode: Sequence[FallbackBinding],
    run: Sequence[FallbackBinding] | None,
    primary: FallbackBinding,
) -> tuple[FallbackBinding, ...]:
    """The run's chain: the mode's bindings, in the MODE's order, that the
    run's list also names. None keeps the mode's list; an empty list turns
    fallback off. A run can never add a binding. The primary is never in it."""
    return tuple(
        binding for binding in mode if binding != primary and (run is None or binding in run)
    )


# -- what a host client's failure says -----------------------------------------


@dataclass(frozen=True)
class RateLimit:
    """One rate-limit window a provider reported: ``resets_at`` in unix seconds."""

    name: str
    limit: int | None = None
    remaining: int | None = None
    resets_at: int | None = None


class ProviderUnavailable(Exception):
    """What a host client raises when a provider was not available.

    The harness reads ``kind`` (``rate_limited``, ``overloaded``,
    ``server_error``, ``connection``), else ``status`` by the one status rule.
    ``retry_after`` (seconds) and ``rate_limits`` feed the limit windows. A
    client that raises its own errors instead is read by duck typing: see
    :func:`classify`.
    """

    _KINDS = frozenset({RATE_LIMITED, OVERLOADED, SERVER_ERROR, CONNECTION})

    def __init__(
        self,
        message: str = "The provider is not available.",
        *,
        kind: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
        rate_limits: Sequence[RateLimit | Mapping[str, Any]] = (),
    ) -> None:
        super().__init__(message)
        if kind is not None and kind not in self._KINDS:
            # "stalled" is G-391.5's, and nothing produces it yet.
            raise ValueError(f"ProviderUnavailable kind must be one of {sorted(self._KINDS)}.")
        if status is not None and (isinstance(status, bool) or not isinstance(status, int)):
            raise ValueError("ProviderUnavailable status must be an integer.")
        self.kind = kind
        self.status = status
        self.retry_after = retry_after
        self.rate_limits = list(rate_limits)


def status_reason(status: object) -> str | None:
    """The one status rule, the same in every language."""
    if isinstance(status, bool) or not isinstance(status, int):
        return None
    if status == 429:
        return RATE_LIMITED
    if status == 529:
        return OVERLOADED
    if 500 <= status <= 599:
        return SERVER_ERROR
    return None


def _chain(error: BaseException) -> Iterator[BaseException]:
    """The error and its causes, at most :data:`_DEPTH` deep: the explicit
    ``__cause__`` first, else the implicit ``__context__``."""
    at: BaseException | None = error
    seen: set[int] = set()
    for _ in range(_DEPTH):
        if at is None or id(at) in seen:
            return
        seen.add(id(at))
        yield at
        cause = at.__cause__
        at = cause if cause is not None else (None if at.__suppress_context__ else at.__context__)


def _attribute(error: BaseException, name: str) -> object:
    """An attribute of someone else's exception, read without trusting it."""
    try:
        return getattr(error, name, None)
    except Exception:  # noqa: BLE001 - a getter that raises says nothing
        return None


def _message(error: BaseException) -> str:
    try:
        return str(error)
    except Exception:  # noqa: BLE001 - an unreadable message says nothing
        return ""


def _never(error: BaseException) -> bool:
    """Whether ``error`` rules fallback out, wherever it sits in the chain: any
    of the harness's own refusals (budget, cancel, a lost lock, a nested park,
    a deadline), a provider's refusal, or a timeout (the call may have reached
    the provider and may still bill: asking another model the same step would
    run it twice)."""
    if isinstance(error, (HarnessError, TimeoutError)):
        return True
    code = _attribute(error, "code")
    if isinstance(code, str) and code in _NEVER_CODES:
        return True
    connection = isinstance(error, ConnectionError) or (
        isinstance(error, ProviderUnavailable) and error.kind == CONNECTION
    )
    return connection and _TIMED_OUT.search(_message(error)) is not None


def _own(error: BaseException) -> str | None:
    if isinstance(error, ProviderUnavailable):
        return error.kind if error.kind is not None else status_reason(error.status)
    if isinstance(error, ConnectionError):
        return CONNECTION
    for name in ("status", "status_code"):
        reason = status_reason(_attribute(error, name))
        if reason is not None:
            return reason
    return None


def classify(error: BaseException) -> str | None:
    """The reason to fall back on, or None when the failure is not one.

    Walks the error and its causes. None if anywhere in the chain there is a
    refusal, a harness refusal or a timeout; else the first own reason found:
    a :class:`ProviderUnavailable`'s kind or status, a ``ConnectionError``,
    or a numeric ``status`` / ``status_code`` attribute (429 rate_limited,
    529 overloaded, other 5xx server_error). Everything else, every 4xx
    included, is None."""
    reason: str | None = None
    for at in _chain(error):
        if _never(at):
            return None
        if reason is None:
            reason = _own(at)
    return reason


def _rate_limited(error: BaseException) -> BaseException | None:
    for at in _chain(error):
        if _own(at) == RATE_LIMITED:
            return at
    return None


def retry_after(error: BaseException) -> int | None:
    """The retry-after a rate-limited failure carries, in whole seconds."""
    found = _rate_limited(error)
    value = _attribute(found, "retry_after") if found is not None else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return math.ceil(value)


def _limits(values: object) -> list[RateLimit]:
    """Rate limits as a client reported them: :class:`RateLimit` values, or
    maps / objects with ``name``, ``limit``, ``remaining``, ``resets_at``."""
    if not isinstance(values, (list, tuple)):
        return []
    out: list[RateLimit] = []
    for value in values:
        if isinstance(value, RateLimit):
            out.append(value)
            continue

        def read(name: str, item: object = value) -> object:
            if isinstance(item, Mapping):
                return item.get(name)
            try:
                return getattr(item, name, None)
            except Exception:  # noqa: BLE001 - someone else's object
                return None

        name = read("name")
        if not isinstance(name, str):
            continue
        out.append(
            RateLimit(
                name, _whole(read("limit")), _whole(read("remaining")), _whole(read("resets_at"))
            )
        )
    return out


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value)


# -- limit windows -------------------------------------------------------------


class LimitWindows:
    """What this process has READ about each (account, provider)'s rate-limit
    windows, fed from responses and 429s.

    The binding's headroom is its TIGHTEST known window. A WINDOW NEVER READ
    IS UNKNOWN, NEVER FULL (Tynn #1070): unknown is eligible; only a window
    read as empty and not yet reset is exhausted. A window whose reset has
    passed is forgotten, and reads unknown again. The clock is injected."""

    UNKNOWN = "unknown"
    AVAILABLE = "available"
    EXHAUSTED = "exhausted"
    #: The window a 429 with no readable empty window records.
    RETRY_AFTER = "retry_after"
    #: How long a 429 that names no reset holds its window, in seconds.
    DEFAULT_RETRY_SECONDS = 60

    def __init__(self, clock: Callable[[], int] | None = None) -> None:
        self._clock = clock
        self._windows: dict[str, dict[str, dict[str, int | None]]] = {}
        self._lock = threading.Lock()

    def use_clock(self, clock: Callable[[], int] | None) -> None:
        """Unix seconds; None restores the system clock."""
        self._clock = clock

    def now(self) -> int:
        return int(self._clock()) if self._clock is not None else int(time.time())

    @staticmethod
    def key_of(binding: FallbackBinding, base_url: str = "") -> str:
        """Whose windows these are: the binding's account label, its provider
        and the base URL the host configured for that provider (F10). Two
        tenants on one provider name with different endpoints never share a
        window; two on one endpoint share one unless the host sets
        ``account``."""
        return binding.window_key() + "\n" + base_url

    def observe(
        self,
        binding: FallbackBinding,
        limits: Sequence[RateLimit | Mapping[str, Any]],
        limited: bool = False,
        retry_after: int | None = None,
        base_url: str = "",
    ) -> None:
        """Record windows read from a response or a 429 (``limited``: the
        binding is full now, whatever the windows say). A window read EMPTY
        that names no reset holds for :attr:`DEFAULT_RETRY_SECONDS`, then
        reads unknown again: never full forever."""
        key, now = self.key_of(binding, base_url), self.now()
        with self._lock:
            windows = self._windows.setdefault(key, {})
            empty = False
            for limit in _limits(list(limits)):
                if limit.name == "":
                    continue
                resets = limit.resets_at
                if resets is None and limit.remaining is not None and limit.remaining <= 0:
                    resets = now + self.DEFAULT_RETRY_SECONDS
                windows[limit.name] = {
                    "limit": limit.limit,
                    "remaining": None if limit.remaining is None else max(0, limit.remaining),
                    "resets_at": resets,
                }
                empty = empty or (limit.remaining is not None and limit.remaining <= 0)
            if limited and not empty:
                wait = retry_after if retry_after is not None and retry_after > 0 else None
                windows[self.RETRY_AFTER] = {
                    "limit": None,
                    "remaining": 0,
                    "resets_at": now + (wait or self.DEFAULT_RETRY_SECONDS),
                }

    def state(self, binding: FallbackBinding, base_url: str = "") -> str:
        """``unknown``, ``available`` or ``exhausted``."""
        key, now = self.key_of(binding, base_url), self.now()
        with self._lock:
            windows = self._windows.get(key, {})
            known = False
            for name in list(windows):
                window = windows[name]
                resets = window["resets_at"]
                if resets is not None and resets <= now:
                    del windows[name]
                    continue
                remaining = window["remaining"]
                if remaining is None:
                    continue
                if remaining <= 0:
                    return self.EXHAUSTED
                known = True
            return self.AVAILABLE if known else self.UNKNOWN

    def flush(self) -> None:
        """Forget everything read (tests)."""
        with self._lock:
            self._windows = {}


# -- the conversation as one binding may receive it ----------------------------


def _marked(message: Mapping[str, Any]) -> bool:
    content = message.get("additional_content")
    return isinstance(content, Mapping) and ANSWERED_BY in content


def _belongs(
    message: Mapping[str, Any], target: FallbackBinding | None, primary: FallbackBinding | None
) -> bool:
    """Whether ``message`` (an assistant step) is ``target``'s own. Unmarked:
    the primary's. Marked: only the binding the mark names, read strictly, so
    a malformed or forged mark is nobody's (F6)."""
    if target is None:
        return False
    if not _marked(message):
        return target == primary
    content = message["additional_content"]
    return FallbackBinding.from_value(content.get(ANSWERED_BY)) == target


def _stripped(message: Mapping[str, Any]) -> dict[str, Any]:
    """A request copy: same text, same calls (ids, names, arguments and the
    provider's result ids, which pair a call with its output on the wire, as
    OpenAI's call_id; never dropped), reasoning dropped, same approval
    requests, the harness's own additional_content only, no provider
    options."""
    copy = dict(message)
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        copy["tool_calls"] = [
            {**call, "reasoning_id": None, "reasoning_summary": None}
            if isinstance(call, Mapping)
            else call
            for call in calls
        ]
    content = message.get("additional_content")
    copy["additional_content"] = (
        {key: content[key] for key in _OWN_KEYS if key in content}
        if isinstance(content, Mapping)
        else {}
    )
    copy.pop("provider_options", None)
    return copy


def for_binding(
    messages: Sequence[dict[str, Any]],
    target: FallbackBinding | None,
    primary: FallbackBinding | None,
) -> list[dict[str, Any]]:
    """The conversation as ``target`` may receive it (G-415 own content).

    An assistant step goes unchanged to the binding that answered it (its
    ``harness_answered_by``), or, with no mark, to the run's PRIMARY; every
    other binding gets a stripped copy. Results are never changed: a call's
    result id and its output's are the pairing the provider reads. Copies
    are request-only: the thread keeps the original. Approval requests are
    never dropped."""
    return [
        _stripped(message)
        if message.get("type") == "assistant" and not _belongs(message, target, primary)
        else message
        for message in messages
    ]


def portable_for(
    messages: Sequence[dict[str, Any]], provider: str, model: str
) -> list[dict[str, Any]]:
    """The conversation as a run WITH NO FALLBACK PLAN may send it to its own
    binding (F6): unchanged unless the history carries a
    ``harness_answered_by`` mark, and then each step another binding answered
    (or whose mark is not readable) is stripped as :func:`for_binding` would.
    Unmarked steps are this binding's."""
    if not any(message.get("type") == "assistant" and _marked(message) for message in messages):
        return list(messages)
    try:
        target: FallbackBinding | None = FallbackBinding(provider, model)
    except ValueError:
        target = None
    return for_binding(messages, target, target)


def _file_ids(parts: object) -> bool:
    return isinstance(parts, list) and any(
        isinstance(part, Mapping)
        and isinstance(part.get("file_id"), str)
        and part.get("file_id") != ""
        for part in parts
    )


def carries_provider_files(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the conversation carries a provider file id (user media, or a
    tool result's artifacts): content that is not portable without
    re-uploading it (no re-upload in 0.28)."""
    for message in messages:
        kind = message.get("type")
        if kind == "user" and _file_ids(message.get("additional_content")):
            return True
        if kind == "tool_result":
            results = message.get("tool_results")
            for result in results if isinstance(results, list) else []:
                if isinstance(result, Mapping) and _file_ids(result.get("artifacts")):
                    return True
    return False


# -- pricing at start ----------------------------------------------------------

_UNPRICED = "The capped provider/model needs finite, non-negative input and output prices."


def _unpriced() -> HarnessError:
    return HarnessError(ErrorCode.BUDGET_UNPRICED, _UNPRICED)


def _rate_ok(value: object, optional: bool) -> bool:
    if value is None:
        return optional
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value >= 0


def _rates_ok(rates: Mapping[str, Any]) -> bool:
    return (
        _rate_ok(rates.get("inputPerMTok"), False)
        and _rate_ok(rates.get("outputPerMTok"), False)
        and _rate_ok(rates.get("cacheWritePerMTok"), True)
        and _rate_ok(rates.get("cacheReadPerMTok"), True)
    )


def assert_priced(pricing: object, provider: str, model: str) -> None:
    """Refuse a binding with no valid price (``budget_unpriced``), by the
    reference's own price rules. Every binding a run may fall back to,
    the primary included, is checked before the run's first call."""
    by_provider = pricing.get(provider) if isinstance(pricing, Mapping) else None
    price = by_provider.get(model) if isinstance(by_provider, Mapping) else None
    if not isinstance(price, Mapping) or not _rates_ok(price):
        raise _unpriced()
    router = provider.lower() == "openrouter"
    billing = price.get("billing", "reported-complete" if router else "reported-or-tokens")
    if billing not in ("reported-complete", "reported-or-tokens") or (
        router and billing != "reported-complete"
    ):
        raise _unpriced()
    multiplier = price.get("multiplier", 1)
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float))
        or not math.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise _unpriced()
    tiers = price.get("tiers", [])
    if not isinstance(tiers, list):
        raise _unpriced()
    previous = -1
    for tier in tiers:
        above = tier.get("aboveInputTokens") if isinstance(tier, Mapping) else None
        if (
            not isinstance(tier, Mapping)
            or isinstance(above, bool)
            or not isinstance(above, int)
            or above <= previous
            or not _rates_ok(tier)
        ):
            raise _unpriced()
        previous = above


# -- one run's plan ------------------------------------------------------------


class CountedTool:
    """An offered tool as an attempt's request carries it when the run has a
    fallback chain (G-391.6 round 3, F5): the same name and attributes, and
    every ``handle`` call counted, so a step whose failed attempt dispatched
    a tool (a client that runs tools itself) never falls back. The tool
    itself is ``__wrapped__``."""

    def __init__(self, tool: Any, counter: list[int]) -> None:
        self.__wrapped__ = tool
        self._counter = counter

    @property
    def name(self) -> str:
        return str(self.__wrapped__.name)

    def handle(self, args: dict[str, Any]) -> Any:
        self._counter[0] += 1
        return self.__wrapped__.handle(args)

    def __getattr__(self, attribute: str) -> Any:
        # Only for a wrapper that holds its tool: a copy under construction
        # (copy, pickle) has none yet, and must not recurse looking for it.
        if attribute.startswith("__") or "__wrapped__" not in self.__dict__:
            raise AttributeError(attribute)
        return getattr(self.__dict__["__wrapped__"], attribute)


class FallbackPlan:
    """One run's sequential provider fallback.

    Built at run start from the mode's explicit list, narrowed by the run, and
    only when that chain is non-empty: a run with no chain has no plan and is
    exactly the run it was before fallback existed. Once a step falls back,
    the run STAYS on the binding that answered; the next run starts on the
    primary again."""

    def __init__(
        self,
        primary: FallbackBinding,
        chain: Sequence[FallbackBinding],
        primary_options: Mapping[str, Any],
        retries: int,
        backoff_ms: int,
        windows: LimitWindows,
        timer: FallbackTimer,
        emit: Callable[[HarnessEvent], None],
        identity: Mapping[str, Any],
        base_urls: Mapping[str, str] | None = None,
    ) -> None:
        self.primary = primary
        self.chain = tuple(chain)
        self._primary_options = dict(primary_options)
        self._retries = retries
        self._backoff_ms = backoff_ms
        self._windows = windows
        self._timer = timer
        self._emit = emit
        self._identity = dict(identity)
        self._current = primary
        self._urls = dict(base_urls or {})

    def _url(self, binding: FallbackBinding) -> str:
        return self._urls.get(binding.provider, "")

    @property
    def current(self) -> FallbackBinding:
        return self._current

    def request_for(self, request: LlmRequest, binding: FallbackBinding) -> LlmRequest:
        """``request`` pointed at ``binding``, with the conversation as that
        binding may receive it. A provider's options go only to that provider."""
        return replace(
            request,
            provider=binding.provider,
            model=binding.model,
            provider_options=(
                dict(self._primary_options) if binding.provider == self.primary.provider else {}
            ),
            messages=for_binding(request.messages, binding, self.primary),
        )

    def next(
        self,
        failure: BaseException,
        messages: Sequence[Mapping[str, Any]],
        attempted: Sequence[FallbackBinding],
        unsafe: bool,
    ) -> FallbackBinding | None:
        """After a step's attempt failed: the binding to try next, or None when
        the step must fail with the original failure. ``attempted`` is this
        step's attempts so far, the failed one last; ``unsafe``: the run was
        cancelled (or anything of the attempt reached the host)."""
        from prism_harness.events import RunFallbackSkipped, RunFellBack

        reason = classify(failure)
        failed = attempted[-1] if attempted else self._current
        if reason == RATE_LIMITED:
            found = _rate_limited(failure)
            limits = _attribute(found, "rate_limits") if found is not None else None
            self._windows.observe(
                failed, _limits(limits), True, retry_after(failure), self._url(failed)
            )
        if reason is None or unsafe or len(attempted) > self._retries:
            return None
        files = carries_provider_files(messages)
        for candidate in (self.primary, *self.chain):
            if candidate in attempted:
                continue
            if files and (
                candidate.provider != self.primary.provider
                or candidate.account != self.primary.account
            ):
                self._emit(
                    RunFallbackSkipped(
                        binding=candidate.to_dict(),
                        reason="non_portable_content",
                        **self._identity,
                        at=_at(),
                    )
                )
                continue
            if self._windows.state(candidate, self._url(candidate)) == LimitWindows.EXHAUSTED:
                self._emit(
                    RunFallbackSkipped(
                        binding=candidate.to_dict(),
                        reason="limit_exhausted",
                        **self._identity,
                        at=_at(),
                    )
                )
                continue
            self._emit(
                RunFellBack(
                    from_=failed.to_dict(),
                    to=candidate.to_dict(),
                    reason=reason,
                    primary_may_still_bill=reason == STALLED,
                    cache_lost=True,
                    at=_at(),
                    **self._identity,
                )
            )
            if self._backoff_ms > 0:
                self._timer(self._backoff_ms)
            self._current = candidate
            return candidate
        return None

    def answered(self, binding: FallbackBinding, rate_limits: object) -> None:
        """A step was answered by ``binding``: its limits are read, and the run
        stays on it."""
        self._windows.observe(binding, _limits(rate_limits), base_url=self._url(binding))
        self._current = binding


def default_timer() -> FallbackTimer:
    """The timer a runtime uses when none is injected: a real sleep."""
    return _sleep
