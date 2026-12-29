"""A ``with`` block written as a generator, that leaves the errors passing it untouched."""

from __future__ import annotations

from collections.abc import Callable, Generator
from types import TracebackType
from typing import Generic, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


class Scope(Generic[T]):
    """As :func:`contextlib.contextmanager` makes one, except that the traceback of
    the error is not written back: an error may refuse to be written to."""

    def __init__(self, body: Generator[T, None, None]) -> None:
        self._body = body

    def __enter__(self) -> T:
        return next(self._body)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        if error is None:
            for _ in self._body:
                raise RuntimeError("the scope yielded twice")
            return False
        try:
            self._body.throw(error)
        except StopIteration as stop:
            # The body ended without raising the error again: it is dealt with.
            return stop is not error
        except BaseException as raised:
            # A StopIteration comes out of a generator wrapped in a RuntimeError.
            wrapped = isinstance(error, StopIteration) and raised.__cause__ is error
            if raised is error or wrapped:
                return False
            raise
        raise RuntimeError("the scope yielded twice")


def as_scope(body: Callable[P, Generator[T, None, None]]) -> Callable[P, Scope[T]]:
    """The generator function ``body`` as a ``with`` block."""

    def opened(*args: P.args, **kwargs: P.kwargs) -> Scope[T]:
        return Scope(body(*args, **kwargs))

    opened.__name__, opened.__doc__ = body.__name__, body.__doc__
    return opened
