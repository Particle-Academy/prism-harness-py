"""An error passes a ``with`` block of the package as the same object, untouched."""

from __future__ import annotations

from collections.abc import Generator

import pytest

from prism_harness.scope import as_scope


class _Sealed(Exception):
    def __setattr__(self, name: str, value: object) -> None:
        raise TypeError(name)


def test_every_error_comes_out_as_it_went_in_and_the_block_is_closed() -> None:
    closed: list[str] = []

    @as_scope
    def block(name: str) -> Generator[str, None, None]:
        try:
            yield name
        finally:
            closed.append(name)

    for error in (_Sealed("sealed"), ValueError("plain"), StopIteration("stop"), SystemExit(1)):
        with pytest.raises(type(error)) as raised, block("outer") as outer, block("inner"):
            assert outer == "outer"
            raise error
        assert raised.value is error
        assert closed == ["inner", "outer"]
        closed.clear()

    with block("quiet"):
        pass
    assert closed == ["quiet"]


def test_a_block_that_deals_with_an_error_or_raises_another_does_so() -> None:
    @as_scope
    def deals() -> Generator[None, None, None]:
        try:
            yield
        except ValueError:
            return
        except KeyError as error:
            raise LookupError("another") from error

    with deals():
        raise ValueError
    with pytest.raises(LookupError, match="another"), deals():
        raise KeyError("one")
