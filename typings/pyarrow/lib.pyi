from __future__ import annotations

from typing import Any
from collections.abc import Sequence, Iterable

class Array:
    """
    Base stub for pyarrow.lib.Array
    """

    def to_numpy(self, zero_copy_only: bool = ...) -> Any: ...
    def cast(self, ty: str) -> Array: ...

class BooleanArray(Array):
    """
    Stub for the boolean-typed Array
    """

    pass

class Int32Array(Array):
    """
    Stub for the int32-typed Array (e.g. find_substring)
    """

    pass

class Table:
    """
    Minimal stub of pyarrow.lib.Table
    """

    num_rows: int
    schema: Any

    @classmethod
    def from_batches(
        cls,
        batches: Iterable[Any],
        schema: Any = ...,
        preserve_order: bool = ...,
        safe: bool = ...,
    ) -> Table: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def column(self, name: str) -> Any: ...
    def select(self, columns: Sequence[str]) -> Table: ...
    def slice(self, offset: int, length: int) -> Table: ...
    def to_pandas(self, *args: Any, **kwargs: Any) -> Any: ...
    def to_pylist(self) -> list[Any]: ...
