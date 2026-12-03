"""Read JSONL and publish generated private files atomically."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_text(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(text)
    os.replace(temporary, path)


def write_private(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, records):
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))


@contextmanager
def new_directory(path):
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".email-voice-") as temporary:
        result = Path(temporary) / "bundle"
        result.mkdir(mode=0o700)
        yield result
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
        result.rename(path)
