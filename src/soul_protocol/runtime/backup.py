# backup.py — Side-by-side backup helper for destructive soul mutations.
# Created: feat/0.3.2-backup-safety-net — Writes <path>.bak before destructive
#   writes in cleanup/forget/etc., so a single "soul cleanup --auto" can't
#   silently wipe memory with no undo. Fixes #148.
# Updated: 2026-12-20 (#334 review) — backup_soul_path() also covers unpacked
#   soul directories, so cleanup writes a backup in every load mode. The new
#   copy is made under a temp name and swapped in, so a failed copy keeps the
#   previous backup, and a file named <dir>.bak is replaced too.

from __future__ import annotations

import shutil
from pathlib import Path


def backup_soul_file(path: str | Path) -> Path | None:
    """Copy a .soul file to `<path>.bak` before a destructive overwrite.

    Returns the backup path on success, or None if no backup was made
    (source missing, or source is a directory — unpacked form relies on
    filesystem-level history like git until the in-zip snapshot feature
    from #148 lands).

    Any existing `.soul.bak` is overwritten — we keep exactly one
    generation, which is enough to recover from "I ran cleanup by
    accident." Multi-generation history is tracked in #148 as future
    work.
    """
    src = Path(path)
    if not src.exists() or src.is_dir():
        return None
    bak = src.with_suffix(src.suffix + ".bak")
    shutil.copy2(src, bak)
    return bak


def backup_soul_path(path: str | Path) -> Path | None:
    """Back up a soul before a destructive write, whatever its on-disk form.

    - ``.soul`` archive → ``<path>.bak`` (same as :func:`backup_soul_file`).
    - Unpacked soul directory → ``<dir>.bak/`` (a full copy; any previous
      ``.bak`` directory is replaced, keeping exactly one generation).

    Returns the backup path, or ``None`` if ``path`` does not exist.
    """
    src = Path(path)
    if not src.exists():
        return None
    if not src.is_dir():
        return backup_soul_file(src)
    bak = src.with_name(src.name + ".bak")
    # Copy to a temporary name first, so the previous backup survives until
    # the new copy is complete (a full disk mid-copy leaves the old one).
    tmp = src.with_name(src.name + ".bak.tmp")
    _remove(tmp)
    try:
        shutil.copytree(src, tmp)
    except BaseException:
        _remove(tmp)
        raise
    _remove(bak)  # a file or a directory named <dir>.bak
    tmp.rename(bak)
    return bak


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()
