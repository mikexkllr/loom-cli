"""Custom slash commands — markdown prompt files, the Claude Code / opencode way.

A command is a markdown file whose body is a prompt template; its file name is
the command (``review.md`` → ``/review``) and a subdirectory becomes a
namespace (``frontend/component.md`` → ``/frontend:component``). Optional YAML
frontmatter carries ``description`` (shown in ``/help``) and ``argument-hint``.

Loom reads its own directories and, so a team's existing commands work without
copying them, the ones Claude Code and opencode use. Later layers win on a name
collision, project over user, Loom over the others:

    ~/.claude/commands/              Claude Code, user
    ~/.config/opencode/command/      opencode, user
    $LOOM_HOME/commands/             Loom, user (default ~/.loom)
    <project>/.claude/commands/      Claude Code, project
    <project>/.opencode/command/     opencode, project
    <project>/.loom/commands/        Loom, project

Template syntax, as both tools spell it:

    $ARGUMENTS     everything typed after the command
    $1 … $9        one shell-style word of it each
    !`cmd`         the output of a shell command, run in the project root when
                   the command is invoked (gated by the same permission rules
                   as the agent's own ``execute``)
    @path          a file attached to the prompt (Loom's usual ``@`` mentions)

A template with no ``$ARGUMENTS`` and no ``$1``… still receives what was typed:
it is appended as an ``ARGUMENTS:`` line, which is what Claude Code does.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from loom.core.config import USER_CONFIG_DIR

_ARG_TOKEN = re.compile(r"\$ARGUMENTS|\$[1-9]")
_TOKEN = re.compile(r"!`(?P<shell>[^`\n]+)`|\$ARGUMENTS|\$[1-9]")
_SHELL_TIMEOUT = 30
_SHELL_OUTPUT_LIMIT = 20_000


@dataclass(frozen=True)
class CustomCommand:
    name: str
    description: str
    body: str
    source: Path
    origin: str  # "loom" | "claude" | "opencode", plus "user"/"project"
    argument_hint: str = ""


def command_dirs(cwd: str | Path = ".") -> list[tuple[str, Path]]:
    """(origin label, directory) for every layer, lowest precedence first."""
    home = Path.home()
    proj = Path(cwd).resolve()
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    return [
        ("claude · user", home / ".claude" / "commands"),
        ("opencode · user", xdg / "opencode" / "command"),
        ("user", USER_CONFIG_DIR / "commands"),
        ("claude · project", proj / ".claude" / "commands"),
        ("opencode · project", proj / ".opencode" / "command"),
        ("project", proj / ".loom" / "commands"),
    ]


def _split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    import yaml

    try:
        meta = yaml.safe_load(text[3:end]) or {}
    except Exception:
        meta = {}
    body = text[end + 4 :].lstrip("\n")
    return (meta if isinstance(meta, dict) else {}), body


def _first_line(body: str) -> str:
    for line in body.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:80]
    return ""


def discover(cwd: str | Path = ".") -> dict[str, CustomCommand]:
    """Every custom command, keyed by name; later layers shadow earlier ones."""
    found: dict[str, CustomCommand] = {}
    for origin, root in command_dirs(cwd):
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.md")):
            rel = path.relative_to(root).with_suffix("")
            name = ":".join(rel.parts)
            if not name or any(part.startswith(".") for part in rel.parts):
                continue
            try:
                meta, body = _split_frontmatter(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
            found[name] = CustomCommand(
                name=name,
                description=str(meta.get("description") or _first_line(body)),
                body=body,
                source=path,
                origin=origin,
                argument_hint=str(meta.get("argument-hint") or meta.get("argument_hint") or ""),
            )
    return found


# A shell gate answers (command) -> output to substitute, or None to refuse.
ShellRunner = Callable[[str], "str | None"]


def run_shell(command: str, cwd: str | Path) -> str:
    """Run one ``!`cmd``` substitution and return what it printed."""
    try:
        proc = subprocess.run(  # noqa: S602 — the user's own command file, by design
            command,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=_SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return f"[`{command}` timed out after {_SHELL_TIMEOUT}s]"
    except OSError as exc:
        return f"[`{command}` could not run: {exc}]"
    out = (proc.stdout or "") + (proc.stderr or "")
    if len(out) > _SHELL_OUTPUT_LIMIT:
        out = out[:_SHELL_OUTPUT_LIMIT] + f"\n[… truncated at {_SHELL_OUTPUT_LIMIT} characters]"
    if proc.returncode:
        out = f"{out.rstrip()}\n[exit code {proc.returncode}]"
    return out.rstrip()


def expand(command: CustomCommand, args: str, shell: ShellRunner) -> str:
    """The prompt ``command`` stands for, given what was typed after it.

    One pass over the template, so nothing substituted is read again: typed
    arguments can never become a ``!`…``` of their own, and a command's output
    that happens to contain ``$1`` stays as printed. Inside ``!`…``` the
    arguments are shell-quoted — they are data there, not more shell.
    """
    try:
        words = shlex.split(args)
    except ValueError:
        words = args.split()

    def arg(token: str) -> str:
        if token == "$ARGUMENTS":
            return args
        n = int(token[1:])
        return words[n - 1] if n <= len(words) else ""

    def in_shell(cmd: str) -> str:
        return _ARG_TOKEN.sub(lambda m: shlex.quote(arg(m.group(0))), cmd)

    used_args = False

    def sub(match: re.Match) -> str:
        nonlocal used_args
        if match.group("shell") is not None:
            cmd = match.group("shell").strip()
            used_args = used_args or bool(_ARG_TOKEN.search(cmd))
            out = shell(in_shell(cmd))
            return f"[`{cmd}` was not run: refused]" if out is None else out
        used_args = True
        return arg(match.group(0))

    body = _TOKEN.sub(sub, command.body)
    if args.strip() and not used_args:
        body = f"{body.rstrip()}\n\nARGUMENTS: {args}"
    return body.strip()
