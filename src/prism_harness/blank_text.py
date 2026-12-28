"""When an id or a name counts as empty: it has no characters, or only
characters from one fixed set, the same in every language. The set decides
emptiness and nothing else: nothing is ever removed from a value."""

from __future__ import annotations

_CHARACTERS = frozenset(
    map(
        chr,
        (
            0x0000,
            *range(0x0009, 0x000E),
            0x0020,
            0x0085,
            0x00A0,
            0x1680,
            *range(0x2000, 0x200E),
            0x2028,
            0x2029,
            0x202F,
            0x205F,
            0x3000,
            0xFEFF,
        ),
    )
)


def is_empty(value: str) -> bool:
    return all(character in _CHARACTERS for character in value)
