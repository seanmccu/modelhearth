"""Checks that an installed modelhearth has every file it reads while it runs. Run it with the wheel installed:

    uv build --wheel -o DIR
    uv run --isolated --no-project --with DIR/modelhearth-*.whl python ci/check_installed.py

setup and start read the files in payload/ and defaults/, so one that is missing from the wheel would show up first on a
user's computer.
"""

from __future__ import annotations

import sys
from importlib.resources import files
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "src" / "modelhearth"
FOLDERS = ("payload", "defaults")


def main() -> int:
    installed = files("modelhearth")
    if Path(str(installed)).resolve() == SOURCE:
        print("FAIL: this is the checkout, not an installed modelhearth")
        return 1
    sources = [path for folder in FOLDERS for path in sorted((SOURCE / folder).iterdir()) if path.is_file()]
    bad = []
    for path in sources:
        name = path.relative_to(SOURCE).as_posix()
        copy = installed.joinpath(name)
        if not copy.is_file() or copy.read_bytes() != path.read_bytes():
            bad.append(name)
    for name in bad:
        print(f"FAIL: {name} isn't in the installed package, or differs")
    if not bad:
        print(f"{installed} has all {len(sources)} files of {' and '.join(FOLDERS)}")
    return 1 if bad or not sources else 0


if __name__ == "__main__":
    sys.exit(main())
