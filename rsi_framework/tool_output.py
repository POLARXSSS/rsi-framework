"""Capture command output in the Worker and read it by content digest."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from io import TextIOWrapper
from tempfile import SpooledTemporaryFile

_PAGE_CHARS = 4096
_SPOOL_BYTES = 4 * _PAGE_CHARS
_MAX_READ_CHARS = 64 * 1024


@dataclass(slots=True)
class _SavedToolOutput:
    reader: TextIOWrapper
    total_chars: int
    # TextIOWrapper cookies preserve the decoder state at each character boundary.
    checkpoints: list[int]

    def page(self, offset: int, limit: int) -> dict:
        if offset >= self.total_chars:
            return {"total_chars": self.total_chars, "next_offset": None, "text": ""}
        page, skip = divmod(offset, _PAGE_CHARS)
        self.reader.seek(self.checkpoints[page])
        if skip:
            self.reader.read(skip)
        text = self.reader.read(limit)
        end = offset + len(text)
        return {
            "total_chars": self.total_chars,
            "next_offset": end if end < self.total_chars else None,
            "text": text,
        }


_outputs: ContextVar[dict[str, _SavedToolOutput] | None] = ContextVar("rsi_tool_outputs", default=None)


@contextmanager
def _install_tool_outputs() -> Iterator[None]:
    outputs: dict[str, _SavedToolOutput] = {}
    token = _outputs.set(outputs)
    try:
        yield
    finally:
        _outputs.reset(token)
        for output in outputs.values():
            output.reader.close()


class ToolOutput:
    """Collect raw bytes, then keep only paginated text in the tool response."""

    def __init__(self) -> None:
        self._capture = SpooledTemporaryFile(max_size=_SPOOL_BYTES, mode="w+b")
        self._hash = sha256()
        self._size = 0

    def __enter__(self) -> "ToolOutput":
        return self

    def __exit__(self, *exc_info) -> None:
        if self._capture is not None:
            self._capture.close()
            self._capture = None

    def write(self, data: bytes) -> None:
        if self._capture is None:
            raise ValueError("Tool output capture is closed.")
        if self._capture.write(data) != len(data):
            raise OSError("Could not save all bytes of tool output.")
        self._hash.update(data)
        self._size += len(data)

    def matches(self, expected: bytes) -> bool:
        """Check the complete captured stream even after text paging."""
        return len(expected) == self._size and sha256(expected).digest() == self._hash.digest()

    def finish(self) -> tuple[str, dict | None]:
        capture = self._capture
        if capture is None:
            raise ValueError("Tool output capture is closed.")
        capture.flush()
        capture.seek(0)
        reader = TextIOWrapper(capture, encoding="utf-8", errors="replace", newline="")
        self._capture = None
        try:
            first = reader.read(_PAGE_CHARS)
            if len(first) < _PAGE_CHARS:
                return first, None
            checkpoint = reader.tell()
            tail = reader.read(_PAGE_CHARS)
            if not tail:
                return first, None

            outputs = _outputs.get()
            if outputs is None:
                raise RuntimeError("Cannot retain tool output outside an active Worker tool session.")
            digest = self._hash.hexdigest()
            saved = outputs.get(digest)
            if saved is None:
                capture.rollover()
                checkpoints = [0, checkpoint]
                total = len(first)
                while tail:
                    total += len(tail)
                    if len(tail) < _PAGE_CHARS:
                        break
                    checkpoints.append(reader.tell())
                    tail = reader.read(_PAGE_CHARS)
                saved = _SavedToolOutput(reader, total, checkpoints)
                outputs[digest] = saved
                reader = None
            return first, {
                "sha256": digest, "total_bytes": self._size,
                "total_chars": saved.total_chars, "next_offset": _PAGE_CHARS,
            }
        finally:
            if reader is not None:
                reader.close()


def read_tool_output(digest: str, offset: int, limit: int) -> dict | None:
    """Read one Worker-local page of captured text using character offsets."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= _MAX_READ_CHARS:
        raise ValueError(f"Tool output requires a nonnegative offset and a limit from 1 to {_MAX_READ_CHARS}.")
    outputs = _outputs.get()
    saved = outputs.get(digest) if outputs is not None else None
    return saved.page(offset, limit) if saved is not None else None
