"""Shell backend whose ``execute`` returns when the *shell* exits.

deepagents' ``LocalShellBackend.execute`` captures output through pipes
(``subprocess.run(capture_output=True)``). A pipe stays open as long as *any*
process holds it, so ``python3 -m http.server &`` or ``nginx &`` — the shell is
long gone, the backgrounded child still holds stdout — blocks the call for the
full timeout, reports "Command timed out", and leaves the model believing its
server never started. Terminal-Bench is full of tasks whose fix *is* a running
service (a PyPI mirror, an SSH-able VM, a git web server), and that pattern
broke every one of them.

Writing the output to a temporary file instead of a pipe removes the coupling:
``run`` waits for the shell only, background children keep the file handle (it
is unlinked, harmless), and their later output simply never reaches the tool.
Each command runs in its own session so a timeout can stop the whole process
group rather than orphaning a busy child that keeps the CPU.

POSIX only; elsewhere the deepagents implementation is used unchanged.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path

from deepagents.backends import FilesystemBackend, LocalShellBackend
from deepagents.backends.protocol import (
    EditResult,
    ExecuteResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)

from loom.tools.sandbox import OutsideProjectError, external_approved, project_key

_POSIX = os.name == "posix"
# Models write bash. Debian's and Ubuntu's sh refuses `&>`, `[[` and `<( )`, and
# each refusal costs another round.
_SHELL = (shutil.which("bash") if _POSIX else None) or "/bin/sh"

# Commands `execute` is waiting on right now. They run in their own session, so
# a terminal's Ctrl-C never reaches them: without this, interrupting a turn left
# `pytest` or a `sleep 600` running to its timeout.
_running: set[subprocess.Popen] = set()
_running_lock = threading.RLock()  # kill_running() also runs in a signal handler


def kill_running() -> int:
    """Kill every command `execute` is waiting on; returns how many there were."""
    with _running_lock:
        procs = list(_running)
    for proc in procs:
        _kill_group(proc)
    return len(procs)


class LoomShellBackend(LocalShellBackend):
    """The project's file tools and shell.

    File paths are virtual — ``/`` is the project root — with two additions.
    The real spelling of a project path (``/app/src/x.py``) is the same file as
    its virtual one (``/src/x.py``). And a path elsewhere on the machine is
    served from the real filesystem once the policy gate has approved it, and
    refused until then. See :mod:`loom.tools.sandbox`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._outside = FilesystemBackend(root_dir="/", virtual_mode=False)

    def _resolve_path(self, key: str) -> Path:
        if self.virtual_mode:
            key = project_key(key, self.cwd)
        return super()._resolve_path(key)

    def _outside_key(self, key: str | None) -> str | None:
        """The real path to serve from outside the project, or None for a
        project path. Raises OutsideProjectError for an unapproved one."""
        if not key or not self.virtual_mode:
            return None
        try:
            project_key(key, self.cwd)
        except OutsideProjectError as exc:
            if external_approved(exc.path):
                return str(exc.path)
            raise
        return None

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        try:
            real = self._outside_key(file_path)
        except OutsideProjectError as exc:
            return ReadResult(error=str(exc))
        if real is not None:
            return self._outside.read(real, offset, limit)
        return super().read(file_path, offset, limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        try:
            real = self._outside_key(file_path)
        except OutsideProjectError as exc:
            return WriteResult(error=str(exc))
        if real is not None:
            return self._outside.write(real, content)
        return super().write(file_path, content)

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:  # noqa: FBT001, FBT002
        try:
            real = self._outside_key(file_path)
        except OutsideProjectError as exc:
            return EditResult(error=str(exc))
        if real is not None:
            return self._outside.edit(real, old_string, new_string, replace_all)
        return super().edit(file_path, old_string, new_string, replace_all)

    def ls(self, path: str) -> LsResult:
        try:
            real = self._outside_key(path)
        except OutsideProjectError as exc:
            return LsResult(error=str(exc), entries=None)
        if real is not None:
            return self._outside.ls(real)
        return super().ls(path)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        try:
            real = self._outside_key(path)
        except OutsideProjectError as exc:
            return GlobResult(error=str(exc), matches=None)
        if real is not None:
            return self._outside.glob(pattern, real)
        return super().glob(pattern, path)

    def grep(self, pattern: str, path: str | None = None, *args, **kwargs) -> GrepResult:
        # The base grep reads a bad path as "no matches", which for a system
        # path would read as an answer. Say why instead.
        try:
            real = self._outside_key(path)
        except OutsideProjectError as exc:
            return GrepResult(error=str(exc), matches=None)
        if real is not None:
            return self._outside.grep(pattern, real, *args, **kwargs)
        return super().grep(pattern, path, *args, **kwargs)

    async def agrep(self, pattern: str, path: str | None = None, *args, **kwargs) -> GrepResult:
        try:
            real = self._outside_key(path)
        except OutsideProjectError as exc:
            return GrepResult(error=str(exc), matches=None)
        if real is not None:
            return await self._outside.agrep(pattern, real, *args, **kwargs)
        return await super().agrep(pattern, path, *args, **kwargs)

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        if not _POSIX:
            return super().execute(command, timeout=timeout)
        if not command or not isinstance(command, str):
            return ExecuteResponse(
                output="Error: Command must be a non-empty string.", exit_code=1, truncated=False
            )
        effective_timeout = timeout if timeout is not None else self._default_timeout
        if effective_timeout <= 0:
            raise ValueError(f"timeout must be positive, got {effective_timeout}")

        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            try:
                proc = subprocess.Popen(  # noqa: S603 — LLM-driven shell, by design
                    [_SHELL, "-c", command],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env=self._env,
                    cwd=str(self.cwd),
                    start_new_session=True,
                )
            except Exception as exc:  # noqa: BLE001 — same contract as upstream
                return ExecuteResponse(
                    output=f"Error executing command ({type(exc).__name__}): {exc}",
                    exit_code=1,
                    truncated=False,
                )
            with _running_lock:
                _running.add(proc)
            try:
                returncode = proc.wait(timeout=effective_timeout)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                hint = (
                    "(custom timeout). The command may be stuck or require more time."
                    if timeout is not None
                    else "For long-running commands, re-run using the timeout parameter."
                )
                partial = _read(out, self._max_output_bytes)
                errors = _read(err, self._max_output_bytes).strip()
                if errors:
                    partial = "\n".join([*([partial] if partial else []), *(f"[stderr] {line}" for line in errors.split("\n"))])
                tail = f"\nOutput before the timeout:\n{partial}" if partial else ""
                return ExecuteResponse(
                    output=(
                        f"Error: Command timed out after {effective_timeout} seconds {hint} "
                        "To leave a server or other long-lived process running, start it "
                        "in the background with its output redirected, e.g. "
                        "`nohup cmd > /tmp/cmd.log 2>&1 &`." + tail
                    ),
                    exit_code=124,
                    truncated=False,
                )
            finally:
                with _running_lock:
                    _running.discard(proc)
            stdout = _read(out, self._max_output_bytes + 1)
            stderr = _read(err, self._max_output_bytes + 1)

        parts = []
        if stdout:
            parts.append(stdout)
        if stderr:
            parts.extend(f"[stderr] {line}" for line in stderr.strip().split("\n"))
        output = "\n".join(parts) if parts else "<no output>"
        truncated = False
        encoded = output.encode("utf-8")
        if len(encoded) > self._max_output_bytes:
            output = encoded[: self._max_output_bytes].decode("utf-8", errors="ignore")
            output += f"\n\n... Output truncated at {self._max_output_bytes} bytes."
            truncated = True
        if returncode != 0:
            output = f"{output.rstrip()}\n\nExit code: {returncode}"
        return ExecuteResponse(output=output, exit_code=returncode, truncated=truncated)


def _read(fh, limit: int) -> str:
    fh.seek(0)
    return fh.read(limit).decode("utf-8", errors="replace")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
