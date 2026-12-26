"""Checks what a build made: one wheel and one source archive that hold the files of this
commit and nothing else.

    python .github/scripts/package_files.py dist

The lists are made from the files git knows under ``src``, so a file the build added or
left out stops it, and so does one whose content is not the file of the commit. Needs
Python 3.11 for tomllib.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import tomllib

#: Written by the build itself. Their content is not compared.
MADE = ("METADATA", "WHEEL", "RECORD")
#: What reading a file or an archive that is damaged raises.
UNREADABLE = (OSError, tarfile.TarError, zipfile.BadZipFile)


class PackageError(Exception):
    """The build made something else than the files of this commit."""


def tracked(root: Path, package: str) -> list[str]:
    """The files of the package that git knows, as paths from ``root``."""
    said = subprocess.run(
        ["git", "ls-files", "-z", "--", f"src/{package}"],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    )
    return [name for name in said.stdout.split("\0") if name]


def wheel_files(path: Path) -> list[tuple[str, bytes]]:
    """Every entry of the wheel, with its name and content. An entry that is no plain file stops."""
    found = []
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            kind = stat.S_IFMT(entry.external_attr >> 16)
            # Bit 4 of the lower half is the folder flag of the systems that keep no kind.
            if entry.is_dir() or kind not in (0, stat.S_IFREG) or entry.external_attr & 0x10:
                raise PackageError(f"{path.name} holds {entry.filename!r}, which is no plain file.")
            found.append((entry.filename, archive.read(entry)))
    return found


def sdist_files(path: Path) -> list[tuple[str, bytes]]:
    """The same of the source archive."""
    found = []
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            content = archive.extractfile(member) if member.type == tarfile.REGTYPE else None
            if content is None:
                raise PackageError(f"{path.name} holds {member.name!r}, which is no plain file.")
            found.append((member.name, content.read()))
    return found


def compare(archive: str, found: list[tuple[str, bytes]], wanted: dict[str, bytes | None]) -> None:
    """Each wanted name once, with its content where that is given, and no other name."""
    names = [name for name, _ in found]
    twice = sorted({name for name in names if names.count(name) > 1})
    more = sorted(set(names) - set(wanted))
    missing = sorted(set(wanted) - set(names))
    other = sorted(name for name, content in found if wanted.get(name) not in (None, content))
    for what, which in (
        ("a name twice", twice),
        ("files that do not belong in it", more),
        ("not every file", missing),
        ("files that are not those of the commit", other),
    ):
        if which:
            raise PackageError(f"{archive} holds {what}: {', '.join(which)}")


def check(root: Path, dist: Path, files: list[str]) -> list[str]:
    """The names of the two files, when both are right."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(text)["project"]
    stem = f"{project['name'].replace('-', '_')}-{project['version']}"
    wheel, sdist = f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"
    made = sorted(os.listdir(dist))
    if made != sorted([wheel, sdist]):
        raise PackageError(f"The build made {made}, not exactly {wheel} and {sdist}.")
    if not files:
        raise PackageError("Git knows no file of the package.")

    source = {name: (root / name).read_bytes() for name in files}
    licence = (root / "LICENSE").read_bytes()
    info = f"{stem}.dist-info"
    compare(
        wheel,
        wheel_files(dist / wheel),
        {
            **{name.removeprefix("src/"): content for name, content in source.items()},
            f"{info}/licenses/LICENSE": licence,
            **{f"{info}/{name}": None for name in MADE},
        },
    )
    beside = ("README.md", "LICENSE", "pyproject.toml", ".gitignore")
    compare(
        sdist,
        sdist_files(dist / sdist),
        {
            **{f"{stem}/{name}": content for name, content in source.items()},
            **{f"{stem}/{name}": (root / name).read_bytes() for name in beside},
            f"{stem}/PKG-INFO": None,
        },
    )
    return [wheel, sdist]


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        print("Usage: package_files.py <folder of the build>", file=sys.stderr)
        return 2
    root = Path.cwd()
    try:
        made = check(root, Path(arguments[0]), tracked(root, "prism_harness"))
    except (PackageError, subprocess.CalledProcessError, *UNREADABLE) as wrong:
        print(f"::error::{wrong}", file=sys.stderr)
        return 1
    print(f"{' and '.join(made)} hold the files of this commit and nothing else.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
