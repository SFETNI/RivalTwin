"""Names and sizes only. No shell, extraction, table parsing or network calls."""

from collections import Counter
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
from zipfile import ZipFile

MAX_ENTRIES = 50000
TOKENS = ("bf6fksxpp2", "coretemperatureageingstudy",
          "internaltemperatureduringlithiumionbatteryageing",
          "internaltemperatureduringlithiumionbatteryaging",
          "shorttermageing100cycles", "longtermageing450cycles")
PACKS = {".zip", ".7z", ".rar", ".gz", ".tar"}


def matches(name):
    key = re.sub("[^a-z0-9]", "", name.casefold())
    return any(s in key for s in TOKENS)


def linked(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def discover(downloads):
    root = Path(downloads).expanduser()
    if not root.is_dir():
        raise ValueError("Downloads folder missing. Supply --downloads with its actual local path.")
    found = []
    for path in root.iterdir():
        if not matches(path.name) or linked(path):
            continue
        if path.is_dir() or (path.is_file() and path.suffix.casefold() in PACKS):
            found.append(path.name)
    return sorted(found, key=str.casefold)


def archive_entries(root):
    with ZipFile(root, "r") as pack:
        if len(pack.filelist) > MAX_ENTRIES:
            raise ValueError("Too many entries")
        seen = set()
        for item in pack.infolist():
            name = item.filename.replace(chr(92), "/")
            p = PurePosixPath(name)
            if (not p.parts or p.is_absolute() or PureWindowsPath(name).drive
                    or ".." in p.parts or ":" in name or any(ord(x) < 32 for x in name)
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError("Unsafe member name or link in archive")
            key = p.as_posix().casefold()
            if key in seen:
                raise ValueError("Duplicate or case-colliding archive member")
            seen.add(key)
            if not item.is_dir():
                yield p.as_posix(), item.file_size, bool(item.flag_bits & 1)


def folder_entries(root):
    def fail(error):
        raise error

    count = 0
    for base, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        count += len(dirs) + len(files)
        if count > MAX_ENTRIES:
            raise ValueError("Too many entries")
        for d in dirs:
            if linked(Path(base) / d):
                raise ValueError("Refusing directory links or reparse points")
        for f in files:
            path = Path(base) / f
            if linked(path) or not path.is_file():
                raise ValueError("Refusing linked or special file")
            yield path.relative_to(root).as_posix(), path.stat().st_size, False


def inventory(path):
    root = Path(path).expanduser()
    if linked(root):
        raise ValueError("Refusing a linked root or reparse point")
    if root.is_dir():
        entries = folder_entries(root)
    elif root.is_file() and root.suffix.lower() == ".zip":
        entries = archive_entries(root)
    else:
        raise ValueError("Choose a confirmed dataset folder or a ZIP file")
    files, counts, branches = [], Counter(), Counter()
    for name, size, encrypted in entries:
        ext = PurePosixPath(name).suffix.lower() or "(none)"
        key = re.sub("[^a-z0-9]", "", name.lower())
        branch = next((b for b in ("shorttermageing", "longtermageing", "loadprofiletesting")
                       if b in key), "unclassified")
        files.append(dict(relative_name=name, bytes=size, branch_hint=branch,
                          unopened_archive=ext in PACKS, encrypted=encrypted))
        counts[ext] += 1
        branches[branch] += 1
    return dict(scope="names_and_sizes_only", file_count=len(files),
                total_bytes=sum(f["bytes"] for f in files), by_extension=dict(counts),
                branches=dict(branches), unopened_archives=sum(f["unopened_archive"] for f in files),
                files=sorted(files, key=lambda x: x["relative_name"].casefold()))
