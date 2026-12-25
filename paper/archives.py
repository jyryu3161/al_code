"""Read only pinned, non-executable artifacts. Never execute files from a deposit."""

from __future__ import annotations

import hashlib
import re
import stat
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

LOCK = Path(__file__).with_name("SHA256SUMS")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(text):
    members = {}
    for line in text.splitlines():
        digest, path = line.split("  ", 1)
        if not re.fullmatch("[a-f0-9]{64}", digest) or path in members:
            raise ValueError(f"Corrupt checksum entry for {path}")
        members[path] = digest
    if not members:
        raise ValueError("Empty checksum list")
    return members


def authenticate(path, kind):
    expected = parse(LOCK.read_text(encoding="utf-8"))[f"ALDock-{kind}-v1.zip"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Use an original data ZIP from the companion dataset."
        )
    actual = sha256(path)
    if actual != expected:
        raise ValueError(
            f"{path.name} does not match the {kind} release. Expected {expected}. Got {actual}."
        )
    return actual


class Contents:
    def __init__(self, z, limit):
        entries = z.infolist()
        names = z.namelist()
        if (
            len(names) != len(set(names))
            or len(names) > 256
            or sum(e.file_size for e in entries) > limit
        ):
            raise ValueError("Unexpected archive size or duplicate names")
        for e in entries:
            name = e.filename
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in name
                or path.as_posix() != name
                or e.is_dir()
                or stat.S_ISLNK(e.external_attr >> 16)
            ):
                raise ValueError(f"Invalid archive path {name}")
        self.z = z
        self.hashes = parse(z.read("SHA256SUMS").decode())
        if set(names) != set(self.hashes) | {"SHA256SUMS"} or "SHA256SUMS" in self.hashes:
            raise ValueError("Unexpected or missing deposit file")
        self.checked = set()

    def read(self, name):
        data = self.z.read(name)
        if hashlib.sha256(data).hexdigest() != self.hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        self.checked.add(name)
        return data

    def finish(self):
        if self.checked != set(self.hashes):
            raise ValueError(f"Unchecked entries: {sorted(set(self.hashes) - self.checked)}")


def unpack_data(archive, folder):
    with ZipFile(archive) as z:
        entries = Contents(z, 512 * 1024**2)
        folder.mkdir()
        for name in entries.hashes:
            dest = folder / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(entries.read(name))
        (folder / "SHA256SUMS").write_bytes(z.read("SHA256SUMS"))
        entries.finish()
