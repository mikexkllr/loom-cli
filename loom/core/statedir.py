"""The project's ``.loom/`` directory, created so git does not see Loom's state.

Every run writes runtime state there: the sessions database (the whole
conversation, code included), ``/undo`` snapshots, tool output offloaded from
the context. Left alone that is ``?? .loom/`` in ``git status`` of every repo
Loom touches, one ``git add -A`` away from committing a conversation — and on
Terminal-Bench, an untracked directory in a tree a grader inspects. Claude Code
and opencode keep this state in the home directory and leave the repo clean.

So the directory carries its own ``.gitignore``: runtime state ignored, the
files a team commits on purpose (``settings.json``, ``skills/``, ``commands/``)
still visible. A ``.gitignore`` the user already put there is never touched.
"""

from __future__ import annotations

from pathlib import Path

GITIGNORE = """\
# Written by Loom. Its runtime state (sessions, undo snapshots, offloaded tool
# output) stays on this machine; settings, skills and commands are meant to be
# committed. Edit freely: Loom only writes this file when there is none.
*
!settings.json
!skills/
!skills/**
!commands/
!commands/**
"""


def project_state_dir(cwd: str | Path) -> Path:
    """``<cwd>/.loom``, created if need be, with its ``.gitignore`` in place."""
    d = Path(cwd).resolve() / ".loom"
    d.mkdir(parents=True, exist_ok=True)
    ignore = d / ".gitignore"
    if not ignore.exists():
        try:
            ignore.write_text(GITIGNORE, encoding="utf-8")
        except OSError:
            pass  # a read-only checkout still runs; git just sees the directory
    return d
