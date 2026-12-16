"""Puts a Basalt model file (a .basalt pack) in the models volume. Runs in Basalt's container, which has this Python:

    python - <url> <file> <sha256> <pack version> <architectures, comma-separated>
    python - --check <url> <pack version> <architectures, comma-separated>

First it reads the pack's header over HTTP, a few MB, and stops when this Basalt can't run the model, before tens of
GB are downloaded. Then it downloads, going on where an earlier run stopped, checks the whole file's sha256 and writes
<file>.sha256 beside it, which says the file is complete. --check only reads the header: modelhearth runs it on the
computer itself before it asks whether to download anything. Standard library only.
"""

import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request

try:
    import fcntl
except ImportError:                  # the tests on Windows: the container is Linux
    fcntl = None

HEADER = struct.Struct("<8sIIQ")     # magic, version, sections, the file's size
ENTRY = struct.Struct("<64sQQ")      # a section's name, offset and size, then its sha256 and padding
ENTRY_SIZE, TABLE_AT, HEADER_SIZE = 128, 64, 65536
META_LIMIT = 256 * 1024 * 1024
BLOCK = 8 * 1024 * 1024
TRIES = 10                           # in a row without a new byte


class Stop(Exception):
    """What to tell the user."""


def fetch(url, start, end=None):
    """The answer's body from a byte on (to end, not included)."""
    span = f"bytes={start}-" + (str(end - 1) if end is not None else "")
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": span}), timeout=60)


def read(url, start, size):
    with fetch(url, start, start + size) as answer:
        if answer.status != 206:
            raise Stop(f"the server sent HTTP {answer.status}, not part of the file")
        data = answer.read()
    if len(data) != size:
        raise Stop("the server sent only part of what was asked: try again")
    return data


def check(url, version, architectures):
    """Reads the pack's header and metadata; returns the file's size. Stop when this Basalt can't run it."""
    head = read(url, 0, HEADER_SIZE)
    magic, found, count, size = HEADER.unpack_from(head)
    if magic != b"BASALTMF":
        raise Stop("it isn't a .basalt model file")
    if found != version:
        raise Stop(f"it is a version {found} .basalt file, and this Basalt reads version {version}")
    sections = {}
    for i in range(min(count, (HEADER_SIZE - TABLE_AT) // ENTRY_SIZE)):
        name, at, length = ENTRY.unpack_from(head, TABLE_AT + i * ENTRY_SIZE)
        sections[name.split(b"\0")[0].decode("utf-8", "replace")] = (at, length)
    at, length = sections.get("meta", (0, 0))
    if not 0 < length <= META_LIMIT:
        raise Stop("it has no metadata, so this can't tell which model it is")
    meta = json.loads(read(url, at, length))
    architecture = (meta.get("gguf_kv") or {}).get("general.architecture")
    if architecture not in architectures:
        raise Stop(f"its model's architecture is {architecture}, which this Basalt doesn't run "
                   f"(it runs {', '.join(architectures)})")
    print(f"    {meta.get('name') or 'the model'} ({architecture}), {size / 1e9:.1f} GB", flush=True)
    return size


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(BLOCK):
            h.update(block)
    return h.hexdigest()


def download(url, part, size):
    """Fills `part` to `size`, from where it is."""
    misses, shown, t0, first = 0, -1, time.monotonic(), None
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        first = have if first is None else first
        if have >= size:
            break
        before = have
        try:
            with fetch(url, have) as answer, open(part, "ab") as out:
                if answer.status != 206:
                    raise Stop(f"the server sent HTTP {answer.status}, not the rest of the file")
                while block := answer.read(BLOCK):
                    out.write(block)
                    have += len(block)
                    misses = 0
                    if have * 20 // size > shown:
                        shown = have * 20 // size
                        speed = (have - first) / max(time.monotonic() - t0, 0.001) / 1e6
                        print(f"    {have * 100 // size:3}%  {have / 1e9:.1f} of {size / 1e9:.1f} GB  "
                              f"{speed:.0f} MB/s", flush=True)
            if have == before:
                misses += 1          # an answer with nothing in it
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise Stop(f"the download stopped: HTTP {e.code}") from e
            misses += 1
        except OSError:
            misses += 1
        if have < size:
            if misses >= TRIES:
                raise Stop("the download keeps stopping: run it again later, it goes on from here")
            if misses:
                time.sleep(min(2 ** misses, 60))


def lock(folder):
    """One download at a time in the folder: two would write into the same file. Held until this program ends."""
    if fcntl is None:
        return None
    held = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise Stop("another download of it is still running, in another terminal or left by one that was closed: run "
                   "this again when it has finished") from None
    return held


def main(url, path, sha256, version, architectures):
    size = check(url, int(version), architectures.split(","))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock(os.path.dirname(path))
    part, done = path + ".part", path + ".sha256"
    if os.path.exists(path) and not os.path.exists(part):
        os.replace(path, part)       # there without its .sha256, or another file's: checked again below
    if os.path.exists(done):
        os.remove(done)
    if os.path.exists(part) and os.path.getsize(part) > size:
        os.remove(part)              # another file under the same name
    here = os.path.getsize(part) if os.path.exists(part) else 0
    free = shutil.disk_usage(os.path.dirname(path)).free
    if free < size - here + 1_000_000_000:
        raise Stop(f"it needs {(size - here) / 1e9:.0f} GB more, and the volume's disk has {free / 1e9:.0f} GB free")
    if here < size:
        download(url, part, size)
    print("    checking its sha256", flush=True)
    found = digest(part)
    if found != sha256:
        os.remove(part)
        raise Stop(f"its sha256 is {found}, not {sha256}: deleted it")
    os.replace(part, path)
    with open(done, "w", encoding="ascii") as f:
        f.write(sha256 + "\n")


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--check":
            check(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","))
        else:
            main(*sys.argv[1:])
    except (Stop, OSError, ValueError) as problem:
        print(f"    {problem}", flush=True)
        sys.exit(1)
