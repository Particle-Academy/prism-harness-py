"""The deadline of one model step (G-430).

How long one call of the model client may take. Requested by the caller
(:meth:`Session.with_step_deadline`), else the mode's ``step_deadline``, else
the agent's or the runtime's; never longer than the time the run tree has left
under its ``max_seconds``. With neither, nothing is set.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from prism_harness.subagents import RunContext

#: The shortest step deadline accepted, in seconds: the PHP reference's (prism core's) own.
MINIMUM_SECONDS = 0.001
#: The longest step deadline accepted, in seconds (one day).
MAXIMUM_SECONDS = 86400.0

#: The clock a step is timed by. A test seam: replace it, never the system clock.
clock: Callable[[], float] = time.monotonic


def step_deadline_seconds(value: object, source: str) -> float | None:
    """A configured or requested step deadline: None is unset; a finite number
    from 0.001 to 86400 is itself. Anything else is refused, zero included: a
    step cannot turn its deadline off. Numbers only; a bool or a string is
    refused rather than read.
    """
    if value is None:
        return None
    message = (
        f"A step_deadline ({source}) must be a number of seconds from 0.001 to 86400; "
        "zero, negative, non-finite and other values are refused."
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(message)
    try:
        seconds = float(value)
    except (ArithmeticError, ValueError, TypeError) as refused:
        # An int past a float's range (10**400) overflows: refused, never raised as is.
        raise ValueError(message) from refused
    if not math.isfinite(seconds) or seconds < MINIMUM_SECONDS or seconds > MAXIMUM_SECONDS:
        raise ValueError(message)
    return seconds


@dataclass(frozen=True)
class StepDeadline:
    """One model step's deadline, and which limit set it."""

    seconds: float
    #: ``step``: the step's own requested deadline. ``run``: the run tree's remaining time.
    bound: Literal["step", "run"]


def step_deadline_for(requested: float | None, run: RunContext) -> StepDeadline | None:
    """The deadline of the run's next step: the requested one held to the time
    the run tree has left, the time left alone when none was asked for, None
    when there is neither. Never longer than a day."""
    remaining = (
        None
        if run.budget.max_seconds is None
        else max(MINIMUM_SECONDS, float(run.budget.max_seconds) - run.ledger.elapsed_seconds())
    )
    if requested is None:
        seconds = remaining
    elif remaining is None:
        seconds = requested
    else:
        seconds = min(requested, remaining)
    if seconds is None:
        return None
    # Decided after the one-day cap: a step the cap bound is the step's own limit.
    capped = min(seconds, MAXIMUM_SECONDS)
    return StepDeadline(capped, "run" if remaining is not None and capped == remaining else "step")


def partial_text_of(failure: BaseException) -> str | None:
    """The text a streaming client had received when it gave up, if its error says."""
    try:
        text = getattr(failure, "partial_text", None)
    except Exception:  # noqa: BLE001 - a getter that raises reports no text
        return None
    # type() is str, never isinstance(): a str subclass's own __ne__ or
    # __bool__ could raise, or change its answer, wherever the text is read.
    return text if type(text) is str and text != "" else None


#: How far along ``__cause__`` a deadline failure is looked for.
CAUSE_DEPTH = 8


def is_deadline_failure(failure: BaseException) -> bool:
    """Whether a client's error says the step was stopped by its deadline: a
    ``TimeoutError`` (``socket.timeout`` and prism-ai-core's request timeout
    included), or an error carrying ``partial_text`` (a streaming client giving
    up), itself or along its explicit ``__cause__`` chain. Anything else (a
    401, a refused request) is the client's own failure, whenever it came, and
    is never relabelled as the deadline."""
    seen: BaseException | None = failure
    for _ in range(CAUSE_DEPTH):
        if seen is None:
            return False
        try:
            # type(), never isinstance(): a ``__class__`` property cannot lie to it.
            if issubclass(type(seen), TimeoutError):
                return True
            if type(getattr(seen, "partial_text", None)) is str:
                return True
            seen = seen.__cause__
        except Exception:  # noqa: BLE001 - a getter that raises says nothing: not the deadline
            return False
    return False
