"""Stream raw messages out of Takeout archives without extracting them.

A source may be a Takeout .zip, a .tgz/.tar.gz, a single .mbox file, or a folder holding
any of those. Every .mbox member is read as a stream, so a multi-gigabyte export needs
no extra disk space.
"""
from __future__ import annotations

import re
import tarfile
import zipfile
from pathlib import Path
from typing import BinaryIO, Iterator

# Takeout writes "From 1784...@xxx Mon Nov 23 14:36:34 +0000 2026". The strict date shape
# stops a body line that happens to start with "From " from splitting a message.
FROM_LINE = re.compile(
    rb"^From \S+ +(Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    rb" +\d{1,2} \d{1,2}:\d{2}:\d{2}"
)
ESCAPED_FROM = re.compile(rb"^>(>*From )")
READ_CHUNK = 64 * 1024


def _mbox_streams(path: Path) -> Iterator[tuple[str, BinaryIO]]:
    name = path.name.lower()
    if name.endswith(".mbox"):
        with path.open("rb") as stream:
            yield str(path), stream
    elif name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                if member.lower().endswith(".mbox"):
                    with archive.open(member) as stream:
                        yield f"{path}:{member}", stream
    elif name.endswith((".tgz", ".tar.gz")):
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith(".mbox"):
                    stream = archive.extractfile(member)
                    if stream is not None:
                        yield f"{path}:{member.name}", stream


def source_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        path = path.expanduser()
        if path.is_dir():
            for pattern in ("*.zip", "*.tgz", "*.tar.gz", "*.mbox"):
                files.extend(sorted(path.rglob(pattern)))
        elif path.exists():
            files.append(path)
        else:
            raise SystemExit(f"Source not found: {path}")
    return files


def iter_raw_messages(paths: list[Path]) -> Iterator[tuple[str, bytes, bytes]]:
    """Yield (location, From_ line, raw RFC 822 bytes) for every message in every source."""
    for file in source_files(paths):
        for label, stream in _mbox_streams(file):
            index = 0
            from_line: bytes | None = None
            lines: list[bytes] = []
            for line in stream:
                if line.startswith(b"From ") and FROM_LINE.match(line):
                    if from_line is not None:
                        yield f"{label}#{index}", from_line, _finish(lines)
                        index += 1
                    from_line, lines = line, []
                else:
                    lines.append(ESCAPED_FROM.sub(rb"\1", line))
            if from_line is not None:
                yield f"{label}#{index}", from_line, _finish(lines)


def _finish(lines: list[bytes]) -> bytes:
    # mbox puts one blank separator line before the next From_ line.
    if lines and lines[-1].strip() == b"":
        lines = lines[:-1]
    return b"".join(lines)


def iter_bounded_messages(paths, limit, *, selected=None):
    """Read headers, or complete records at selected locations, within a per-record cap.

    A payload of None indicates that the requested part exceeded the cap. Even
    an unbroken line in an attachment is read in bounded chunks.
    """
    headers_only = selected is None
    for path in source_files(paths):
        for label, stream in _mbox_streams(path):
            index = 0
            location = None
            buffer = None
            collecting = False
            wanted = False
            line_start = True
            while chunk := stream.readline(READ_CHUNK):
                starts_line = line_start
                line_start = chunk.endswith(b"\n")
                if starts_line and chunk.startswith(b"From ") and FROM_LINE.match(chunk):
                    if wanted:
                        yield location, from_line, _bounded_payload(buffer, headers_only)
                    location = f"{label}#{index}"
                    index += 1
                    from_line = chunk
                    wanted = headers_only or location in selected
                    buffer = bytearray() if wanted else None
                    collecting = wanted
                    continue
                if not collecting:
                    continue
                if headers_only and starts_line and chunk in (b"\n", b"\r\n"):
                    collecting = False
                    continue
                if not headers_only and starts_line and chunk.startswith(b">"):
                    chunk = ESCAPED_FROM.sub(rb"\1", chunk)
                if len(buffer) + len(chunk) > limit:
                    buffer = None
                    collecting = False
                    continue
                buffer.extend(chunk)
            if wanted:
                yield location, from_line, _bounded_payload(buffer, headers_only)


def _bounded_payload(buffer, headers_only):
    if buffer is None:
        return None
    if not headers_only and buffer.endswith(b"\n\r\n"):
        del buffer[-2:]
    elif not headers_only and buffer.endswith(b"\n\n"):
        del buffer[-1:]
    return bytes(buffer)
