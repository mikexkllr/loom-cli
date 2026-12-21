"""Path sandboxing shared by the filesystem and shell tools.

All tool file access is confined to a *root* directory (the project root).
This keeps a write agent from wandering outside the project, and makes the
tools safe to hand to a local model.

The one way out is an approval: a file-tool call that names a path elsewhere on
the machine (``/etc/nginx/nginx.conf``, ``/tmp/crop.png``) is put to the user
by the policy gate, as Claude Code and opencode do, and runs only once it is
approved (or yolo approves it). See :func:`approve_external`.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path, PurePosixPath

from loom.core.slot import Slot

# The active sandbox root. A process-global Slot, like the approval callback
# and the undo turn id (see loom.core.slot): path normalisation and the diff
# preview run inside tool calls, which LangGraph executes on worker threads,
# and a contextvar set on the main thread is not reliably the one a worker
# reads. With `--root /elsewhere` that left the workers resolving paths against
# the directory Loom was *started* in, so approval prompts lost their diff.
# One Loom process works on one project; a single root is the correct scope.
_ROOT: Slot[Path] = Slot(Path.cwd().resolve())


def set_root(path: str | Path) -> None:
    _ROOT.set(Path(path).resolve())


def get_root() -> Path:
    return _ROOT.get()


class OutsideProjectError(PermissionError):
    """A file-tool path that names the machine's own tree, not the project's.

    A ``PermissionError`` so deepagents' backends, which catch ``OSError``,
    hand it to the model as an ordinary tool error instead of a crash.
    ``path`` is the real file it names.
    """

    def __init__(self, message: str, path: Path) -> None:
        super().__init__(message)
        self.path = path


# Paths outside the project the policy gate has approved this process, each
# covering itself and everything under it. Only ever added to: an approval is
# the user's (or yolo's) "yes", and the file backend serves a path outside the
# project only when one covers it — so a run with no policy gate (the bare
# LoomConfig path) still cannot leave the project at all.
_EXTERNAL: set[Path] = set()
_EXTERNAL_LOCK = threading.Lock()


def approve_external(path: Path) -> None:
    with _EXTERNAL_LOCK:
        _EXTERNAL.add(Path(path))


def external_approved(path: Path) -> bool:
    path = Path(path)
    with _EXTERNAL_LOCK:
        return any(p == path or p in path.parents for p in _EXTERNAL)


def forget_external() -> None:
    with _EXTERNAL_LOCK:
        _EXTERNAL.clear()


def external_path(key: str, root: Path | None = None) -> Path | None:
    """The real path ``key`` names when it is outside the project, else None."""
    try:
        project_key(key, root)
    except OutsideProjectError as exc:
        return exc.path
    return None


# Top-level directories that are the machine's, never a project's by
# convention. A new path under one of these is outside the project; a new path
# under any other top-level name (``lib``, ``bin``, ``include``, ``src``) is the
# project's, even where the machine happens to have one too.
SYSTEM_ROOTS = frozenset({
    "tmp", "etc", "var", "usr", "opt", "home", "root", "dev", "proc", "sys",
    "mnt", "media", "srv", "run", "boot", "private", "nix", "snap",
    "Users", "Volumes", "Library", "System", "Applications",
})


def project_key(key: str, root: Path | None = None) -> str:
    """Map a file-tool path onto the project's virtual tree, where ``/`` is the root.

    The model sees two spellings of every file: the virtual one the file tools
    print (``/src/app.py``) and the real one every shell command prints
    (``/app/src/app.py`` when the project lives at ``/app``). deepagents'
    virtual mode joins *any* absolute path onto the root, so the real spelling
    became ``/app/app/src/app.py``: "not found" on a read, and on a write a
    silent second copy in the wrong place. A Terminal-Bench run read
    ``/app/personal-site/_includes/about.md``, got "not found", guessed
    ``/includes/about.md``, and fell back to ``cat``.

    Rules, in order:

    * relative paths, and any path when the root is ``/``, are unchanged;
    * when the first component exists in the project, the path is virtual and
      unchanged, so a project with its own ``app/`` directory keeps working;
    * a real absolute path inside the root becomes its virtual spelling;
    * a path into the machine's own tree raises :class:`OutsideProjectError`
      instead of creating ``<root>/etc/...``: one that already exists there
      (``/etc/nginx/nginx.conf``), or one under a directory no project root
      has by convention (``/tmp``, ``/etc``, ``/usr`` — :data:`SYSTEM_ROOTS`);
    * anything else is a new virtual path, unchanged — ``/src/new.py`` in a
      project with no ``src/`` yet, and ``/lib/parser.py`` or ``/bin/cli.js``
      too: ``/lib`` and ``/bin`` exist on most machines, but a write that names
      a new file there means the project's ``lib/``, and in a root container a
      wrong guess would land in the system's.
    """
    root = (root or get_root()).resolve()
    if not key.startswith("/") or root == Path("/"):
        return key
    parts = PurePosixPath(key).parts
    if len(parts) < 2 or ".." in parts:
        return key  # "/" itself, or traversal: the backend's own checks apply
    top = parts[1]
    if (root / top).exists():
        return key
    for candidate in (Path(key), Path(key).resolve()):
        try:
            rel = candidate.relative_to(root)
        except ValueError:
            continue
        return "/" + rel.as_posix() if rel.parts else "/"
    real = Path(os.path.normpath(key))
    if top in SYSTEM_ROOTS or real.exists() or real.is_symlink():
        raise OutsideProjectError(
            f"{key} is outside the project ({root}), and reaching it was not "
            "approved. Use a project path (relative, like `src/app.py`), or "
            "`execute` for files elsewhere on the machine.",
            Path(os.path.normpath(key)),
        )
    return key


def resolve_in_sandbox(relative_or_abs: str) -> Path:
    """Resolve a tool-supplied path and assert it stays under the sandbox root.

    Supports both ordinary relative paths and *virtual absolute* paths
    (e.g. ``/cs_ai_quiz/quiz.py``) produced by deepagents' filesystem tools,
    mapped by :func:`project_key` — the same mapping the file backend applies,
    so the permission check, the /undo snapshot and the diff preview all name
    the file the tool actually touches.

    Raises ``ValueError`` on traversal outside the root, or on a path into the
    machine's own tree — surfaced back to the model as a tool error so it can
    correct course.
    """
    root = get_root()
    try:
        key = project_key(relative_or_abs, root)
    except OutsideProjectError as exc:
        raise ValueError(str(exc)) from None
    full = (root / key.lstrip("/")).resolve()
    if root not in full.parents and full != root:
        raise ValueError(
            f"Path {relative_or_abs!r} escapes the sandbox root {root}. "
            "Tools may only touch files under the project root."
        )
    return full
