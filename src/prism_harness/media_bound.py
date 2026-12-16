"""The media input cost bound (G-391.1), as a pure function.

Every provider bills a document by the page and audio or video by the second,
never by the bytes it was sent as, so neither the 1-byte-1-token rule nor a
byte heuristic bounds them: base64 over-counts wildly, and a file id or URL is
a few local bytes the provider expands to a whole document. Each part is
reserved at the SMALLEST of the upper bounds the harness can justify, and the
call is then capped by the model's context window, which every provider
enforces by rejecting the request unbilled::

    units(part)  = min(inspector units, ceil(bytes / minBytesPerSecond), provider cap)
    tokens(part) = units x perUnitTokens, else contextWindowTokens, else REFUSED
    input        = min(base_tokens + sum(tokens), contextWindowTokens)

Every input to min() is itself an upper bound, never an estimate. A host count
(``countPolicy`` ``"provider"``) can only LOWER a part's already-safe bound. A
context window is not a bound when the request carries server tools: they loop
inside one request and can bill past it.

The same function, with the same inputs, outputs and refusal codes, as PHP's
``MediaInputBound::compute`` and TypeScript's ``mediaInputBound``; the
``harness-media-bound`` corpus pins all three. The Python runtime has no USD
call cap yet, so nothing in this package calls it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

from prism_harness.errors import ErrorCode, HarnessError

__all__ = [
    "DEFAULT_COUNT_MARGIN",
    "MAX_TOKENS",
    "MediaBound",
    "MediaPart",
    "MediaPartBound",
    "MediaUnits",
    "media_input_bound",
]

#: 2^53 - 1: every product and sum saturates here, identically in all three languages.
MAX_TOKENS = 9007199254740991

#: The fail-closed answer to the design's open question 2 (10% or 25%).
DEFAULT_COUNT_MARGIN = 0.25

KINDS = ("document", "audio", "video")
TRANSPORTS = ("inline", "file_id", "url", "text")

_UNIT_TOKEN_KEYS = {
    "document": "documentPageTokenBound",
    "audio": "audioSecondTokenBound",
    "video": "videoSecondTokenBound",
}
_CAP_KEYS = {
    "document": "maxDocumentPagesPerRequest",
    "audio": "maxAudioSecondsPerRequest",
    "video": "maxVideoSecondsPerRequest",
}
#: No default: a hostile audio file can sit below any byte rate, so the host opts in.
_BYTE_KEYS = {"audio": "audioMinBytesPerSecond", "video": "videoMinBytesPerSecond"}
_USD_KEYS = {"document": "documentPerPageUsd", "audio": "audioInputPerMinuteUsd"}
_INT_KEYS = (
    "documentPageTokenBound",
    "audioSecondTokenBound",
    "videoSecondTokenBound",
    "maxDocumentPagesPerRequest",
    "maxAudioSecondsPerRequest",
    "maxVideoSecondsPerRequest",
    "audioMinBytesPerSecond",
    "videoMinBytesPerSecond",
    "contextWindowTokens",
)
#: Media a provider does not accept at all: refused before any request, not a budget problem.
_UNSUPPORTED = {"anthropic": ("audio", "video")}

_MEDIA_INSPECTOR_FAILED = "media_inspector_failed"
_INPUT_COUNTER_FAILED = "input_counter_failed"
_INPUT_WINDOW_BOUND = "input_window_bound"


@dataclass(frozen=True)
class MediaPart:
    """One media part as the bound sees it. Language-neutral on purpose: the
    cross-language corpus describes parts in exactly these fields.

    - ``kind``: ``document``, ``audio`` or ``video`` (anything else is refused)
    - ``transport``: ``inline`` (bytes in hand), ``file_id``, ``url``, or
      ``text`` (a text or chunked document, bounded by its UTF-8 bytes)
    - ``bytes``: decoded byte length for inline and text parts, None otherwise
    - ``media``: whatever the host wants its inspector and counter to see
    """

    kind: str
    transport: str
    bytes: int | None = None
    media: Any = None


@dataclass(frozen=True)
class MediaUnits:
    """What a host inspector reports for one part: pages for a document,
    seconds for audio and video. None is unknown. Values are validated where
    they are used, never trusted here."""

    pages: int | float | None = None
    seconds: int | float | None = None


@dataclass(frozen=True)
class MediaPartBound:
    """The bound one part was reserved at, and the source that justified it:
    ``inspector``, ``bytes``, ``provider_cap``, ``context_window`` or
    ``counted``. Content-free."""

    kind: str
    source: str
    units: int | None
    tokens: int
    usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "units": self.units,
            "tokens": self.tokens,
            "usd": self.usd,
        }


@dataclass(frozen=True)
class MediaBound:
    """The result of :func:`media_input_bound`. ``to_dict()`` is the wire and
    corpus shape, with the same camelCase keys as the other languages."""

    input_tokens: int
    media_tokens: int
    media_usd: float
    parts: tuple[MediaPartBound, ...]
    diagnostics: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputTokens": self.input_tokens,
            "mediaTokens": self.media_tokens,
            "mediaUsd": self.media_usd,
            "parts": [part.to_dict() for part in self.parts],
            "diagnostics": list(self.diagnostics),
        }


def _refuse(code: ErrorCode = ErrorCode.BUDGET_INPUT_UNBOUNDED) -> HarnessError:
    return HarnessError.call_budget(code)


def _is_int(value: object) -> TypeGuard[int]:
    """An int that is not a bool: ``True`` is never a count."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> TypeGuard[int | float]:
    return _is_int(value) or isinstance(value, float)


def _finite(value: float) -> bool:
    """Finite as a double: an int too large for a float is infinite to PHP and JS."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _ascii_lower(text: str) -> str:
    """PHP's ``strtolower``: ASCII letters only, so no Unicode folding reaches a provider name."""
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in text)


def _assert_supported(parts: Sequence[MediaPart], provider: str) -> None:
    unsupported = _UNSUPPORTED.get(_ascii_lower(provider), ())
    for part in parts:
        if part.kind not in KINDS or part.transport not in TRANSPORTS:
            raise _refuse()
        if part.kind in unsupported:
            raise _refuse(ErrorCode.MEDIA_UNSUPPORTED)


def _config_int(value: object) -> int:
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and 1 <= value <= MAX_TOKENS:
            return int(value)
        raise _refuse()
    if not _is_int(value) or not 1 <= value <= MAX_TOKENS:
        raise _refuse()
    return value


def _non_negative(value: object) -> float:
    """A USD rate or a margin: a number (not bool), finite, >= 0."""
    if not _is_number(value) or not _finite(value) or value < 0:
        raise _refuse()
    return float(value)


def _config(price: Mapping[str, object]) -> dict[str, Any]:
    """Present-but-invalid keys refuse rather than being ignored: a typo in a
    bound is reported on the first call, never silently read as unset."""
    config: dict[str, Any] = {}
    for key in _INT_KEYS:
        config[key] = _config_int(price[key]) if key in price else None
    for key in _USD_KEYS.values():
        config[key] = _non_negative(price[key]) if key in price else None
    policy = price.get("countPolicy", "structural")
    if not isinstance(policy, str) or policy not in ("structural", "provider"):
        raise _refuse()
    config["countPolicy"] = policy
    config["countMargin"] = _non_negative(price.get("countMargin", DEFAULT_COUNT_MARGIN))
    return config


def _positive_units(value: object) -> int | None:
    """A reported page or second count: finite and positive, rounded UP, saturated."""
    if not _is_number(value) or not _finite(value) or value <= 0:
        return None
    units = value if _is_int(value) else math.ceil(value)
    return min(MAX_TOKENS, units)


def _count(value: object) -> int | None:
    """A count for a request holding a part is never zero: zero is a broken counter."""
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and 1 <= value <= MAX_TOKENS:
            return int(value)
        return None
    if _is_int(value) and 1 <= value <= MAX_TOKENS:
        return value
    return None


def _ceil_div(numerator: int, denominator: int) -> int:
    return numerator // denominator + (1 if numerator % denominator > 0 else 0)


def _multiply(units: int, per_unit: int) -> int:
    if units == 0 or per_unit == 0:
        return 0
    return MAX_TOKENS if units > MAX_TOKENS // per_unit else units * per_unit


def _add(left: int, right: int) -> int:
    return min(left + right, MAX_TOKENS)


def media_input_bound(
    parts: Sequence[MediaPart],
    price: Mapping[str, object],
    *,
    provider: str,
    base_tokens: int,
    server_tools: bool = False,
    inspector: Callable[[MediaPart], object] | None = None,
    counter: Callable[[MediaPart], object] | None = None,
) -> MediaBound:
    """Bound a call's input tokens and media USD, or refuse it.

    ``price`` is one model's price-table entry (trusted caller config).
    ``inspector`` returns a :class:`MediaUnits` or None (anything else is
    ignored with ``media_inspector_failed``); ``counter`` returns a whole
    token count or None (anything else falls back with
    ``input_counter_failed``). Either may raise; neither ever refuses.

    Raises :class:`HarnessError` with code ``budget_input_unbounded`` or
    ``media_unsupported``.
    """
    if not _is_int(base_tokens) or base_tokens < 0:
        raise _refuse()
    _assert_supported(parts, provider)
    config = _config(price)
    window: int | None = None if server_tools else config["contextWindowTokens"]
    diagnostics: list[str] = []
    bounds: list[MediaPartBound] = []
    media_tokens = 0
    media_usd = 0.0

    for part in parts:
        kind = part.kind
        units: int | None = None
        tokens: int | None = None
        source: str | None = None
        if part.transport == "text":
            if kind != "document" or not _is_int(part.bytes) or part.bytes < 0:
                raise _refuse()
            # Text is text: the 1-byte-1-token rule bounds it, as everywhere else.
            tokens = min(part.bytes, MAX_TOKENS)
            source = "bytes"
        else:
            candidates: list[tuple[int, str]] = []
            if inspector is not None:
                try:
                    reported: object = inspector(part)
                except Exception:  # noqa: BLE001 - a host inspector that fails is ignored
                    reported = False
                if isinstance(reported, MediaUnits):
                    value = reported.pages if kind == "document" else reported.seconds
                    if value is not None:
                        measured = _positive_units(value)
                        if measured is None:
                            diagnostics.append(_MEDIA_INSPECTOR_FAILED)
                        else:
                            candidates.append((measured, "inspector"))
                elif reported is not None:
                    diagnostics.append(_MEDIA_INSPECTOR_FAILED)
            rate = config[_BYTE_KEYS[kind]] if kind in _BYTE_KEYS else None
            size = part.bytes
            if rate is not None and part.transport == "inline" and _is_int(size) and size >= 0:
                # Never zero: a provider may still bill a part we measured as empty.
                candidates.append((max(1, _ceil_div(size, rate)), "bytes"))
            cap = config[_CAP_KEYS[kind]]
            if cap is not None:
                candidates.append((cap, "provider_cap"))
            for candidate_units, candidate_source in candidates:
                if units is None or candidate_units < units:
                    units = candidate_units
                    source = candidate_source
            per_unit = config[_UNIT_TOKEN_KEYS[kind]]
            if units is not None and per_unit is not None:
                tokens = _multiply(units, per_unit)
            else:
                source = None
        if tokens is None:
            if window is None:
                raise _refuse()
            tokens = window
            source = "context_window"

        usd = 0.0
        usd_rate = config[_USD_KEYS[kind]] if kind in _USD_KEYS else None
        if usd_rate is not None:
            # Billed per unit: a window or a count bounds tokens, never pages or minutes.
            if units is None or part.transport == "text":
                raise _refuse()
            billed = _ceil_div(units, 60) if kind == "audio" else units
            usd = billed * usd_rate

        if config["countPolicy"] == "provider" and counter is not None and not server_tools:
            try:
                count = _count(counter(part))
            except Exception:  # noqa: BLE001 - a host counter that fails is ignored
                count = None
            if count is None:
                diagnostics.append(_INPUT_COUNTER_FAILED)
            else:
                product = count * (1 + config["countMargin"])
                margined = (
                    MAX_TOKENS
                    if not math.isfinite(product) or product >= MAX_TOKENS
                    else math.ceil(product)
                )
                if margined < tokens:
                    tokens = margined
                    source = "counted"

        bounds.append(MediaPartBound(kind, str(source), units, tokens, usd))
        media_tokens = _add(media_tokens, tokens)
        media_usd += usd

    input_tokens = _add(base_tokens, media_tokens)
    if window is not None and input_tokens > window:
        input_tokens = window
        diagnostics.append(_INPUT_WINDOW_BOUND)

    return MediaBound(
        input_tokens,
        media_tokens,
        media_usd,
        tuple(bounds),
        tuple(dict.fromkeys(diagnostics)),
    )
