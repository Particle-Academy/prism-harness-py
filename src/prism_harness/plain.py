"""The one boundary rule for host-supplied data (G-387 round 18).

Every value a host hands the harness to check and store (a row, a tool call,
an approval request, a result, a decision) is copied ONCE, at the entry
point, to the plain data a store keeps, and every check, event and write
uses only that copy. Nothing a host object does when it is read again (a
property, ``__getattr__``, ``to_dict``, an iterator, a ``__bool__`` that
changes) can make a check see one value while the store keeps another.
"""

from __future__ import annotations

import json
from typing import Any


def stored_form(value: Any) -> Any:
    """``value`` as a store keeps it: the JSON round trip
    :class:`~prism_harness.stores.file.FileSessionStore` makes, so every
    store sees the same plain data. A tuple becomes a list; a ``str``,
    ``int``, ``float``, ``dict`` or ``list`` subclass becomes its plain
    type, read once. A value JSON cannot hold (an object, a set, a ``to_dict``
    or an iterator a host passes) raises ``TypeError``."""
    return json.loads(json.dumps(value))
