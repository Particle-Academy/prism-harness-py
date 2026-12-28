"""package_files.py refuses what it claims to. Every archive here is made up.

python -m unittest discover -s .github/scripts
"""

from __future__ import annotations

import io
import stat
import tarfile
import tempfile
import unittest
import zipfile
from collections.abc import Callable
from pathlib import Path

import package_files

STEM = "some_name-1.2.3"
FILES = {"src/thing/__init__.py": b"one\n", "src/thing/py.typed": b"", "src/thing/a/b.py": b"b\n"}
BESIDE = {
    "README.md": b"read\n",
    "LICENSE": b"licence\n",
    ".gitignore": b"dist\n",
    "pyproject.toml": b'[project]\nname = "some-name"\nversion = "1.2.3"\n',
}
INFO = f"{STEM}.dist-info"

Entries = list[tuple[str, bytes, int]]


def wheel_entries() -> Entries:
    made = [f"{INFO}/{name}" for name in ("METADATA", "WHEEL", "RECORD")]
    return [
        *((name.removeprefix("src/"), content, 0o100644) for name, content in FILES.items()),
        (f"{INFO}/licenses/LICENSE", BESIDE["LICENSE"], 0o100644),
        # The build writes these without a kind.
        *((name, b"made", 0o644) for name in made),
    ]


def sdist_entries() -> Entries:
    whole = {**FILES, **BESIDE, "PKG-INFO": b"made"}
    return [(f"{STEM}/{name}", content, 0o100644) for name, content in whole.items()]


def without(entries: Entries, name: str) -> Entries:
    left = [entry for entry in entries if not entry[0].endswith(name)]
    assert len(left) == len(entries) - 1
    return left


class PackageFiles(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, content in {**FILES, **BESIDE}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(content)

    def check(self, wheel: Entries | None = None, sdist: Entries | None = None) -> list[str]:
        dist = self.root / "dist"
        dist.mkdir(exist_ok=True)
        with zipfile.ZipFile(dist / f"{STEM}-py3-none-any.whl", "w") as archive:
            for name, content, mode in wheel or wheel_entries():
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = mode << 16
                archive.writestr(entry, content)
        with tarfile.open(dist / f"{STEM}.tar.gz", "w:gz") as archive:
            for name, content, mode in sdist or sdist_entries():
                member = tarfile.TarInfo(name)
                if stat.S_ISLNK(mode):
                    member.type, member.linkname = tarfile.SYMTYPE, content.decode()
                elif stat.S_ISDIR(mode):
                    member.type = tarfile.DIRTYPE
                else:
                    member.size = len(content)
                archive.addfile(member, io.BytesIO(content) if member.size else None)
        return package_files.check(self.root, dist, list(FILES))

    def refused(self, says: str, do: Callable[[], object]) -> None:
        with self.assertRaisesRegex(package_files.PackageError, says):
            do()

    def test_control_the_right_two_files(self) -> None:
        self.assertEqual(self.check(), [f"{STEM}-py3-none-any.whl", f"{STEM}.tar.gz"])

    def test_a_wrong_wheel_or_source_archive(self) -> None:
        for side, entries, first in (
            ("wheel", wheel_entries(), "thing/__init__.py"),
            ("sdist", sdist_entries(), f"{STEM}/src/thing/__init__.py"),
        ):
            for says, wrong in (
                ("do not belong in it", [*entries, ("thing/more.py", b"x", 0o100644)]),
                ("do not belong in it", [*entries, ("../out.py", b"x", 0o100644)]),
                ("not every file", without(entries, "py.typed")),
                ("not every file", without(entries, "LICENSE")),
                ("a name twice", [*entries, (first, b"one\n", 0o100644)]),
                (
                    "not those of the commit",
                    [*without(entries, first), (first, b"other\n", 0o100644)],
                ),
                (
                    "no plain file",
                    [*without(entries, first), (first, b"../../x", stat.S_IFLNK | 0o777)],
                ),
                ("no plain file", [*entries, ("thing/a/", b"", stat.S_IFDIR | 0o755)]),
            ):
                with self.subTest(side=side, says=says):
                    self.refused(says, lambda: self.check(**{side: wrong}))  # noqa: B023

    def test_a_third_file_or_only_one(self) -> None:
        self.check()
        extra = self.root / "dist" / "more.whl"
        extra.write_bytes(b"")
        dist = self.root / "dist"
        check = package_files.check
        self.refused("not exactly", lambda: check(self.root, dist, list(FILES)))
        extra.unlink()
        (dist / f"{STEM}.tar.gz").unlink()
        self.refused("not exactly", lambda: check(self.root, dist, list(FILES)))

    def test_a_package_without_a_file_git_knows(self) -> None:
        self.check()
        dist = self.root / "dist"
        self.refused("knows no file", lambda: package_files.check(self.root, dist, []))


if __name__ == "__main__":
    unittest.main()
