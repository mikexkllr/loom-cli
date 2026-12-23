"""Loom CLI — Typer app with Rich streaming output (build step 5).

    loom "refactor the auth module to use JWT"
    loom --plan "add pagination to all list endpoints"
    loom --local-only "explain this function"
    loom --advisor-threshold high "redesign the DB schema"
    loom config set orchestrator gpt-4o
    loom config show
    loom agents list
    loom models status | list | pull

Heavy deps (deepagents/langchain) are imported lazily inside the run path so
inspection commands (config / agents / models) work without the full stack.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.markup import escape
from rich.text import Text

from loom.core import config as cfg
from loom.core import settings as settings_mod
from loom.core.settings import UISettings
from loom.tools import sandbox
from loom.ui import render
from loom.ui.render import ink
from loom.ui.theme import make_console

# Themed from the start: subcommands print `loom.*` markup long before any
# settings are loaded, and an unthemed Console can't resolve those names.
console = make_console(UISettings())


def _retheme(root: str = ".") -> None:
    """Adopt the project's theme once we know which project we're in."""
    global console
    try:
        console = make_console(settings_mod.load_settings(root).ui)
    except Exception:
        pass  # a broken settings.json is the loader's problem to report, not ours


class _PromptOrCommandGroup(typer.core.TyperGroup):
    """Let the root command take either a free-form task or a subcommand.

    Click parses the group's ``[PROMPT]`` argument before resolving
    subcommands, so ``loom models status`` would otherwise become the task
    "models". If the first non-option token names a known subcommand, insert
    an empty prompt placeholder so the subcommand resolves normally.

    Otherwise we are in prompt form, and options are allowed to follow the task
    text. Click switches that off for groups so a subcommand's own flags survive
    to be parsed by the subcommand (``loom models pull --all``) — but in prompt
    form there is no subcommand to shield, and leaving it off made the natural
    ``loom "fix the tests" --yolo`` fail with "No such command '--yolo'".
    """

    def parse_args(self, ctx, args):
        first = next((a for a in args if not a.startswith("-")), None)
        if first is not None and first in self.commands:
            idx = args.index(first)
            args = [*args[:idx], "", *args[idx:]]
        else:
            ctx.allow_interspersed_args = True
        return super().parse_args(ctx, args)


app = typer.Typer(
    cls=_PromptOrCommandGroup,
    add_completion=False,
    help="Loom — hybrid local/cloud multi-agent CLI coding assistant.",
    no_args_is_help=False,  # no args -> launch the interactive REPL
)
config_app = typer.Typer(help="View and edit model-routing configuration.")
settings_app = typer.Typer(help="View and edit settings.json (permissions/hooks/env/ui).")
agents_app = typer.Typer(help="Inspect registered subagents.")
models_app = typer.Typer(help="Manage local Ollama models.")
playwright_app = typer.Typer(help="Set up the Playwright MCP browser (used by the tester subagent).")
app.add_typer(config_app, name="config")
app.add_typer(settings_app, name="settings")
app.add_typer(agents_app, name="agents")
app.add_typer(models_app, name="models")
app.add_typer(playwright_app, name="playwright")


# ----------------------------------------------------------------------------
# Main task entry
# ----------------------------------------------------------------------------


def _subcommand_names(ctx: typer.Context) -> set[str]:
    """Every command name registered on the top-level app.

    Taken off the live Click group rather than a hand-kept list, so a command
    added later is covered without anyone remembering to update this.
    """
    lister = getattr(ctx.command, "list_commands", None)
    if lister is None:
        return set()
    try:
        return set(lister(ctx))
    except Exception:
        return set()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: Optional[str] = typer.Argument(None, help="The task to run. Omit to open the interactive REPL."),
    plan: bool = typer.Option(False, "--plan", help="Plan-first, read-only exploration before any writes."),
    local_only: bool = typer.Option(False, "--local-only", help="No cloud calls — local models only."),
    airgap: bool = typer.Option(False, "--airgap", help="Raw code never reaches the cloud: local subagents read files, the cloud orchestrator sees only summaries."),
    yolo: bool = typer.Option(False, "--yolo", help="Auto-approve tools that would otherwise ask."),
    accept_edits: bool = typer.Option(False, "--accept-edits", help="Auto-approve file edits only; shell still asks."),
    loop: int = typer.Option(0, "--loop", help="Loop mode: iterate on the task up to N times until done."),
    until: Optional[str] = typer.Option(None, "--until", help="Loop stop condition: shell command that must exit 0."),
    advisor_threshold: Optional[str] = typer.Option(
        None, "--advisor-threshold", help="When to auto-consult the advisor: low | medium | high."
    ),
    root: str = typer.Option(".", "--root", help="Project root the agents are sandboxed to."),
    continue_: bool = typer.Option(
        False, "--continue", "-c", help="Continue this project's most recent session."
    ),
    resume: Optional[str] = typer.Option(
        None, "--resume", "-r", help="Continue a past session: its number in /resume, or its thread id."
    ),
    output_format: str = typer.Option(
        "text", "--output-format",
        help="With a task: text, or json — the answer, session id and cost receipt as one JSON object on stdout.",
    ),
    effort: Optional[str] = typer.Option(
        None, "--effort", help="How hard the models think: none | low | medium | high | xhigh (Splash and OpenAI models)."
    ),
    version: bool = typer.Option(False, "--version", "-V", help="Print Loom's version and exit."),
) -> None:
    """Run a task, or (with no task and no subcommand) open the interactive UI."""
    if version:
        from loom import __version__

        typer.echo(f"loom {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is not None:
        return

    # `loom --root /x doctor` fills this callback's positional `prompt` with
    # "doctor" before Click ever looks for a subcommand — only when the option
    # is written with a separated value (`--root .`, not `--root=.`), which is
    # the natural way to type it. Left alone it silently bills a model call for
    # the word "doctor". `loom doctor` already declines to read that as a
    # prompt, so refusing here matches existing behaviour rather than adding a
    # restriction.
    if prompt and prompt in _subcommand_names(ctx):
        render.note(console, f"`{prompt}` is a command, not a task.", kind="bad")
        console.print(f"  [loom.muted]run it as:[/loom.muted] loom {prompt} …")
        console.print(
            "  [loom.muted]global options go after the command, or write them as[/loom.muted] --root=…"
        )
        raise typer.Exit(2)

    if advisor_threshold is not None:
        advisor_threshold = advisor_threshold.strip().lower()
        if advisor_threshold not in ("low", "medium", "high"):
            render.note(console, "--advisor-threshold takes low, medium or high", kind="bad")
            raise typer.Exit(2)
    if not prompt and (loop or until):
        # These describe a task, and the REPL has none yet — silently dropping
        # them left `loom --loop 5` looking as though it had armed something.
        render.note(console, "--loop and --until need a task: loom --loop 5 \"fix the tests\"", kind="bad")
        console.print("  [loom.muted]inside the REPL, use[/loom.muted] /loop [N] <task> [--until \"cmd\"]")
        raise typer.Exit(2)

    output_format = output_format.strip().lower()
    if output_format not in ("text", "json"):
        render.note(console, "--output-format takes text or json", kind="bad")
        raise typer.Exit(2)
    if output_format == "json" and not prompt:
        render.note(console, '--output-format json needs a task: loom --output-format json "fix the tests"', kind="bad")
        raise typer.Exit(2)

    if output_format == "text":
        _maybe_offer_update()

    sandbox.set_root(root)

    def prepare() -> tuple:
        settings = _load_settings_or_exit(root)
        if effort is not None:
            from loom.core.config import EFFORTS

            wanted = effort.strip().lower()
            if wanted not in EFFORTS:
                render.note(console, f"--effort takes {', '.join(EFFORTS)}", kind="bad")
                raise typer.Exit(2)
            settings.models.effort = wanted
        return settings, _thread_to_resume(root, continue_=continue_, resume=resume)

    if output_format == "json":
        _run_task_json(
            prepare, prompt, plan=plan, local_only=local_only, airgap=airgap, yolo=yolo,
            accept_edits=accept_edits, loop=loop, until=until,
            advisor_threshold=advisor_threshold, root=root,
        )
        return
    settings, thread = prepare()

    if not prompt:
        from loom.ui import repl

        repl.run(
            settings,
            cwd=root,
            plan=plan,
            local_only=local_only,
            yolo=yolo,
            airgap=airgap,
            accept_edits=accept_edits,
            advisor_threshold=advisor_threshold,
            resume=thread,
        )
        raise typer.Exit()

    _run_task(
        settings, prompt, plan=plan, local_only=local_only, airgap=airgap, yolo=yolo,
        accept_edits=accept_edits, loop=loop, until=until,
        advisor_threshold=advisor_threshold, root=root, resume=thread,
    )


def _run_task_json(prepare, prompt: str, **kw) -> None:
    """`--output-format json`: the run renders as usual, but to stderr, and
    stdout carries exactly one JSON object — the answer, the session to `-r`
    back into, and the cost receipt — whatever the outcome. The exit code is the
    one a text run would give. ``prepare`` returns the settings and the thread
    to resume; it can fail too, and that has to come out as JSON as well."""
    import contextlib
    import json
    import sys
    import time

    out = sys.stdout
    started = time.monotonic()
    holder: dict = {}
    code = 0
    try:
        with contextlib.redirect_stdout(sys.stderr):
            settings, thread = prepare()
            _run_task(settings, prompt, _holder=holder, resume=thread, **kw)
    except typer.Exit as exc:
        code = exc.exit_code
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:
        from loom.core import telemetry

        print(f"{type(exc).__name__}: {settings_mod.explain(exc)}", file=sys.stderr)
        telemetry.report("task.json", exc)
        code = 1
    session = holder.get("session")
    final = getattr(session, "last_answer", None)
    result = task_result(session, final, code=code, seconds=time.monotonic() - started)
    out.write(json.dumps(result, ensure_ascii=False) + "\n")
    out.flush()
    if code:
        raise typer.Exit(code)


def task_result(session, final: Optional[str], *, code: int, seconds: float) -> dict:
    """The JSON a `--output-format json` run prints."""
    result: dict = {
        "type": "result",
        "is_error": code != 0,
        "exit_code": code,
        "result": final,
        "duration_s": round(seconds, 1),
        "thread_id": getattr(session, "thread_id", None),
    }
    tracker = getattr(session, "tracker", None)
    if tracker is None:
        return result
    usage = tracker.session
    reference = tracker.cloud_reference()
    li, lo = usage.tokens(usage.local)
    ci, co = usage.tokens(usage.cloud)
    roles: dict[str, dict] = {}
    for actor, u in usage.rows():
        row = roles.setdefault(actor.role, {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cost_usd": 0.0, "local": True})
        row["input_tokens"] += u.input_tokens
        row["output_tokens"] += u.output_tokens
        row["calls"] += u.calls
        row["cost_usd"] = round(row["cost_usd"] + usage.cost_of(actor, u), 6)
        row["local"] = row["local"] and actor.is_local
    result.update(
        cost_usd=round(usage.cloud_cost, 6),
        cost_is_estimate=usage.has_estimates(),
        saved_usd=round(usage.savings(reference), 6),
        saved_vs=reference,
        local_share=round(usage.local_share(), 4),
        usage={
            "local": {"input_tokens": li, "output_tokens": lo},
            "cloud": {"input_tokens": ci, "output_tokens": co, "cache_read_tokens": usage.cache_read_tokens},
            "by_role": roles,
        },
    )
    return result


def _thread_to_resume(root: str, *, continue_: bool, resume: Optional[str]) -> Optional[str]:
    """The thread `-c`/`-r` name, or None when neither was given. Naming one
    that doesn't exist is an error, not a silent fresh session: the user asked
    for a conversation the agent would then not remember."""
    if not continue_ and resume is None:
        return None
    if continue_ and resume is not None:
        render.note(console, "--continue and --resume each pick a session: give one", kind="bad")
        raise typer.Exit(2)
    from loom.core import sessions as sessions_mod

    thread = sessions_mod.find(root, resume or "")
    if thread is None:
        what = f"no session {resume!r} in this project" if resume else "no past session in this project"
        render.note(console, f"{what} — `loom` then /resume lists them", kind="bad")
        raise typer.Exit(2)
    return thread


@app.command("chat")
def chat(
    plan: bool = typer.Option(False, "--plan"),
    local_only: bool = typer.Option(False, "--local-only"),
    airgap: bool = typer.Option(False, "--airgap"),
    yolo: bool = typer.Option(False, "--yolo"),
    accept_edits: bool = typer.Option(False, "--accept-edits"),
    root: str = typer.Option(".", "--root"),
) -> None:
    """Open the interactive Loom REPL (same as running `loom` with no task)."""
    # "same as running `loom` with no task" has to include the update check —
    # this is a subcommand, so the callback returns before reaching it.
    _maybe_offer_update()
    sandbox.set_root(root)
    from loom.ui import repl

    repl.run(
        _load_settings_or_exit(root),
        cwd=root,
        plan=plan,
        local_only=local_only,
        yolo=yolo,
        airgap=airgap,
        accept_edits=accept_edits,
    )


@app.command("desktop")
def desktop(
    browser: bool = typer.Option(False, "--browser", help="Open in the default browser instead of a window of its own."),
    port: int = typer.Option(0, "--port", help="Loopback port to use (default: any free one)."),
    install: bool = typer.Option(False, "--install", help="Add Loom to your applications (macOS, Linux) and exit."),
) -> None:
    """Open Loom AI Desktop: chats and code sessions in a window."""
    from loom.desktop import app as desktop_app

    if install:
        try:
            made = desktop_app.install_launcher()
        except (RuntimeError, OSError) as exc:
            render.note(console, escape(str(exc)), kind="bad")
            raise typer.Exit(1)
        render.note(console, f"added {escape(str(made))}", kind="good")
        return
    if not browser and not desktop_app.has_window():
        render.note(console, "opening in your browser — for a window of its own: `uv sync --extra desktop`", kind="tip")
    try:
        desktop_app.run(browser=browser, port=port)
    except desktop_app.AlreadyOpen as exc:
        render.note(console, str(exc), kind="warn")
        raise typer.Exit(1)
    except OSError as exc:
        render.note(console, f"could not open the desktop app: {escape(str(exc))}", kind="bad")
        raise typer.Exit(1)


@app.command("desktop-engine", hidden=True)
def desktop_engine(root: str, options: str) -> None:
    """One desktop conversation over stdin/stdout (started by `loom desktop`)."""
    from loom.desktop.engine import main as engine_main

    raise typer.Exit(engine_main(root, options))


def _load_settings_or_exit(root: str):
    """The merged settings, or a readable error naming the broken file.

    A stray comma in a hand-edited settings.json used to surface as
    "cli:repl crashed — JSONDecodeError: Expecting ',' delimiter: line 12
    column 3" with no hint of *which* of the four layered files it was in, and
    a crash report sent for what is the user's typo.
    """
    import json

    try:
        return settings_mod.load_settings(root)
    except (json.JSONDecodeError, ValueError) as exc:
        culprit = _broken_settings_file(root)
        where = f" in {culprit}" if culprit else ""
        render.note(console, f"settings could not be loaded{where}", kind="bad")
        console.print(f"  [loom.muted]{escape(' '.join(settings_mod.explain(exc).split())[:400])}[/loom.muted]")
        raise typer.Exit(2)


def _broken_settings_file(root: str) -> str | None:
    """The first settings layer that isn't valid JSON, if that is the problem."""
    import json

    for path in (settings_mod.USER_SETTINGS_PATH, *settings_mod.project_settings_paths(root)):
        try:
            if path.exists():
                json.loads(path.read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError):
            return str(path)
    return None


def _maybe_offer_update() -> None:
    """Startup-only, throttled update check for binary installs (see
    loom/core/update.py). Only reached for the REPL / one-shot task paths —
    subcommands like `doctor` or `config show` return before this runs, so
    they stay fast and offline-safe. A broken network never blocks startup:
    check_for_startup() swallows its own errors and returns None."""
    import sys as _sys

    from loom.core import update as update_mod

    result = update_mod.check_for_startup()
    if result is None:
        return

    if not _sys.stdin.isatty():
        console.print(f"[loom.warn]update available[/loom.warn] ({result.asset}) — run [loom.bright]loom update[/loom.bright]")
        return

    console.print(f"[loom.warn]a newer loom build is available[/loom.warn] for {result.asset}.")

    try:
        want_update = render.confirm(console, "Update now before continuing?", default=False)
    except (KeyboardInterrupt, EOFError):
        console.print()
        want_update = False

    if not want_update:
        console.print("[loom.muted]continuing with the current version — run `loom update` anytime[/loom.muted]")
        return

    try:
        update_mod.apply_and_relaunch(result, console=console, argv=_sys.argv[1:])
    except SystemExit:
        raise
    except Exception as exc:
        console.print(
            f"[loom.bad.b]update failed:[/loom.bad.b] {escape(str(exc))} — continuing with the current version"
        )


def _run_task(
    settings,
    prompt: str,
    *,
    plan: bool,
    local_only: bool,
    airgap: bool = False,
    yolo: bool,
    accept_edits: bool = False,
    loop: int = 0,
    until: Optional[str] = None,
    advisor_threshold,
    root: str,
    resume: Optional[str] = None,
    _holder: Optional[dict] = None,
) -> None:
    """Headless task run — same Session engine (rendering, receipts, loop) as
    the REPL, minus the input loop. ``_holder`` receives the session, for
    `--output-format json`."""
    from loom.core import telemetry
    from loom.ui.repl import Session

    settings.apply_env()

    # Same consent, same reporting as the REPL. This used to be REPL-only, so
    # every crash in a headless run — CI, scripts, `loom "task"`, and every
    # `--loop` iteration — was dropped on the floor no matter what mode the
    # user had chosen. Consent is *read* here and never asked for: a
    # non-interactive run has nobody to answer, and an unanswered store still
    # means "none".
    try:
        telemetry.activate(root)
    except Exception:
        pass

    if not plan:  # a plan run never holds MCP tools
        from loom.core.mcp import start_in_background

        start_in_background(settings)

    session = Session(
        settings,
        cwd=root,
        plan=plan,
        local_only=local_only,
        yolo=yolo,
        airgap=airgap,
        accept_edits=accept_edits,
        advisor_threshold=advisor_threshold,
        headless=True,
    )
    if resume:
        session.resume(resume)
    if _holder is not None:
        _holder["session"] = session

    try:
        bundle = session.ensure_bundle()
    except ModuleNotFoundError as exc:
        from loom.core import update

        fix = "reinstall Loom" if update.is_frozen() else "install with `uv sync`"
        render.note(session.console, f"missing dependency: {escape(str(exc))} — {fix}", kind="bad")
        telemetry.report("startup.dependency", exc)
        telemetry.flush()
        raise typer.Exit(1)
    except ImportError as exc:
        # The parent class, deliberately: an optional provider that isn't
        # installed raises ImportError with its own guidance already attached.
        # Catching only ModuleNotFoundError let those escape as a traceback.
        render.note(session.console, escape(str(exc)), kind="bad")
        telemetry.report("startup.import", exc)
        telemetry.flush()
        raise typer.Exit(1)
    except RuntimeError as exc:  # e.g. local-only without Ollama
        render.note(session.console, escape(str(exc)), kind="bad")
        telemetry.report("startup.runtime", exc)
        telemetry.flush()
        raise typer.Exit(1)
    except KeyboardInterrupt:
        render.note(session.console, "interrupted", kind="warn")
        raise typer.Exit(130)

    out = session.console
    if settings.ui.show_fleet_panel:
        out.print()
        render.rule(out, f"fleet {ink(out).dot} {bundle.mode}")
        out.print(render.fleet_table(out, _fleet_rows(session), header=False))
    out.print()
    render.rule(out, "task")
    out.print(render.kv([("", Text(prompt, style="loom.bright"))]))
    out.print()

    try:
        if loop > 0:
            session.run_loop(prompt, max_iters=loop, until=until)
        else:
            session.run_turn(prompt)
    except KeyboardInterrupt:
        render.note(session.console, "interrupted", kind="warn")
        raise typer.Exit(130)
    except Exception as exc:
        # A headless crash printed a bare traceback and exited 0-ish through
        # Typer. Report it, say it plainly, and fail the exit code so a script
        # or CI job notices.
        render.note(session.console, f"task failed: {type(exc).__name__}: {escape(str(exc))}", kind="bad")
        telemetry.report("task", exc)
        raise typer.Exit(1)
    finally:
        telemetry.flush()
    if session._interrupted:
        # Ctrl-C inside a turn is caught there (it has subagents to stop), so
        # it never reaches the handler above. A script must still be able to
        # tell an interrupted run from a finished one.
        raise typer.Exit(130)
    if session.last_turn_failed:
        # The turn already said why; the exit code is for the script or CI job
        # that ran it, which otherwise saw a failed run exit 0.
        raise typer.Exit(1)


def _fleet_rows(session):
    """(role, model, is_local, note) for the roster a headless run prints
    before it starts.

    Asked of the session, which reports what each role is *running on*: the
    model a role inherited, the stand-in for a tag that isn't pulled, the
    billed fallback when Ollama is down. This used to read the settings map,
    so it printed the configured local model next to a run that was about to
    bill every one of those roles to the cloud.
    """
    bundle = session.bundle
    rows = []
    for role in ("orchestrator", *bundle.subagent_names):
        origin = session.model_origin(role)
        if origin is None:
            continue
        note = ""
        if role in (bundle.fallbacks or {}):
            note = "cloud fallback"
        elif role in (bundle.substitutions or {}):
            note = "stand-in"
        rows.append((role, origin[0], origin[1], note))
    if getattr(bundle, "has_advisor", True):
        origin = session.model_origin("advisor")
        if origin is not None:
            rows.append(("advisor", origin[0], origin[1], "on demand"))
    return rows


# ----------------------------------------------------------------------------
# config subcommands
# ----------------------------------------------------------------------------


@config_app.command("show")
def config_show(root: str = typer.Option(".", "--root")) -> None:
    """Print the effective model routing (config.yaml defaults + settings.json overrides)."""
    import yaml
    from rich.syntax import Syntax

    _retheme(root)
    models = settings_mod.load_settings(root).models
    console.print()
    console.print(
        render.card(
            console,
            Syntax(
                yaml.safe_dump(models.model_dump(), sort_keys=False),
                "yaml",
                theme="ansi_dark",
                background_color="default",
            ),
            title="model routing",
            subtitle="config.yaml + settings.json, merged",
        )
    )


@config_app.command("set")
def config_set(key: str, value: str, root: str = typer.Option(".", "--root")) -> None:
    """Set a model-routing value, e.g. `loom config set orchestrator claude-opus-4-8`.

    Writes to ``~/.loom/settings.json`` — the layer that overrides
    ``config.yaml`` — so the change takes effect and isn't shadowed by a
    ``models`` block a prior ``/setup`` wrote there. Same destination as
    ``/model`` and ``loom settings set models.<key>``.
    """
    try:
        settings_mod.set_value(f"models.{key}", value, root)
    except Exception as exc:
        console.print(f"[loom.bad.b]invalid:[/loom.bad.b] {escape(str(exc))}")
        raise typer.Exit(1)
    console.print(f"[loom.good]set[/loom.good] {key} = {value} [loom.muted]in {settings_mod.USER_SETTINGS_PATH}[/loom.muted]")


@config_app.command("path")
def config_path() -> None:
    """Print the config files: config.yaml (defaults) and settings.json (overrides)."""
    cfg.ensure_user_config()
    console.print(f"defaults:  {cfg.USER_CONFIG_PATH}")
    console.print(f"overrides: {settings_mod.USER_SETTINGS_PATH}")


# ----------------------------------------------------------------------------
# settings subcommands (permissions / hooks / env / ui)
# ----------------------------------------------------------------------------


@settings_app.command("show")
def settings_show(
    section: Optional[str] = typer.Argument(None, help="Only show one section: permissions|hooks|env|ui"),
    root: str = typer.Option(".", "--root"),
) -> None:
    """Print the merged settings (all layers), or one section."""
    import json

    from rich.syntax import Syntax

    _retheme(root)
    settings = settings_mod.load_settings(root)
    data = settings.model_dump(exclude={"models"})
    if section:
        if section not in data:
            render.note(console, f"unknown section: {section} (try permissions|hooks|env|ui)", kind="bad")
            raise typer.Exit(1)
        data = {section: data[section]}
    console.print()
    console.print(
        render.card(
            console,
            Syntax(json.dumps(data, indent=2), "json", theme="ansi_dark", background_color="default"),
            title=section or "settings.json",
            subtitle="all layers, merged",
        )
    )


@settings_app.command("set")
def settings_set(key: str, value: str, root: str = typer.Option(".", "--root")) -> None:
    """Set a settings value, e.g. `loom settings set ui.theme light`
    or `loom settings set permissions.default_mode allow`."""
    try:
        settings_mod.set_value(key, value, root)
    except Exception as exc:
        console.print(f"[loom.bad.b]invalid:[/loom.bad.b] {escape(str(exc))}")
        raise typer.Exit(1)
    console.print(
        f"[loom.good]set[/loom.good] {escape(key)} = {escape(value)} "
        f"[loom.muted]in {settings_mod.USER_SETTINGS_PATH}[/loom.muted]"
    )


@settings_app.command("path")
def settings_path() -> None:
    """Print the path to the user settings.json file."""
    console.print(str(settings_mod.USER_SETTINGS_PATH))


@settings_app.command("init")
def settings_init(root: str = typer.Option(".", "--root")) -> None:
    """Write a starter .loom/settings.json into the current project."""
    import json

    target = settings_mod.project_settings_paths(root)[0]
    if target.exists():
        console.print(f"[loom.warn]exists:[/loom.warn] {target}")
        raise typer.Exit()
    target.parent.mkdir(parents=True, exist_ok=True)
    starter = settings_mod._read_json(settings_mod.DEFAULT_SETTINGS_PATH)
    target.write_text(json.dumps(starter, indent=2), encoding="utf-8")
    console.print(f"[loom.good]created[/loom.good] {target}")


# ----------------------------------------------------------------------------
# agents subcommands
# ----------------------------------------------------------------------------


def _models(root: str) -> cfg.LoomConfig:
    """The model routing in force for ``root`` — every settings layer merged.

    `loom agents list` and the `loom models …` commands read ``config.yaml``
    on its own, a layer that ``/setup``, ``/model`` and ``loom config set`` all
    write *over*. After any of those they listed, checked and pulled the
    packaged defaults instead of the models actually configured.
    """
    return _load_settings_or_exit(root).models


@agents_app.command("list")
def agents_list(root: str = typer.Option(".", "--root")) -> None:
    """Show registered subagents and their assigned models."""
    from loom.subagents import describe_subagents

    _retheme(root)
    config = _models(root)
    console.print()
    render.rule(console, "fleet")
    table = render.table(
        console,
        ("agent", {"no_wrap": True}),
        ("", {"justify": "center", "no_wrap": True}),
        ("model", {"overflow": "ellipsis"}),
        ("can", {"no_wrap": True}),
        ("tools", {"overflow": "fold"}),
    )
    for row in describe_subagents(config):
        is_local = row["scope"] == "local"
        table.add_row(
            Text(row["name"], style="loom.text"),
            render.where(console, is_local),
            Text(row["model"], style="loom.local" if is_local else "loom.cloud"),
            Text(row["mode"], style="loom.muted" if row["mode"] == "read-only" else "loom.warn"),
            Text(row["tools"], style="loom.muted"),
        )
    console.print(table)


# ----------------------------------------------------------------------------
# models subcommands
# ----------------------------------------------------------------------------


@models_app.command("status")
def models_status(root: str = typer.Option(".", "--root")) -> None:
    """Check the Ollama daemon and which required models are installed."""
    from loom.core import ollama

    _retheme(root)
    config = _models(root)
    st = ollama.status(config)
    # What matters is a reachable daemon at the configured endpoint — the
    # binary is optional (the endpoint may be a remote host).
    if not st.running:
        render.note(console, ollama.daemon_hint(st.endpoint) if st.installed else ollama.INSTALL_HINT, kind="bad")
        raise typer.Exit(1)
    binary = "installed" if st.installed else "no local binary (remote daemon is fine)"
    render.note(console, f"ollama running at {st.endpoint} {ink(console).dot} {binary}", kind="good")
    missing = ollama.missing_models(config)
    if missing:
        render.note(console, f"missing: {', '.join(missing)} — run `loom models pull`", kind="warn")
    else:
        render.note(console, "all required local models are installed", kind="good")


@models_app.command("list")
def models_list(root: str = typer.Option(".", "--root")) -> None:
    """List required local models and whether each is installed."""
    from loom.core import ollama

    _retheme(root)
    config = _models(root)
    st = ollama.status(config)
    have = set(st.models)
    g = ink(console)
    console.print()
    render.rule(console, "local models")
    table = render.table(
        console,
        ("", {"no_wrap": True}),
        ("model", {"overflow": "ellipsis"}),
        ("", {"overflow": "fold"}),
    )
    for tag in ollama.required_local_models(config):
        installed = ollama.is_served(tag, have)  # `qwen3` and `qwen3:latest` are one model
        table.add_row(
            Text(g.ok if installed else g.fail, style="loom.good" if installed else "loom.bad"),
            Text(tag, style="loom.local" if installed else "loom.muted"),
            Text("" if installed else "not pulled", style="loom.muted"),
        )
    console.print(table)


@models_app.command("install")
def models_install(root: str = typer.Option(".", "--root")) -> None:
    """Install Ollama if missing, start its daemon, and pull the configured
    local models — the whole local side of a Loom setup in one command."""
    from loom.ui import onboarding

    _retheme(root)
    settings = settings_mod.load_settings(root)
    if not onboarding.ensure_ollama(console, settings.models):
        raise typer.Exit(1)
    models_pull(None, root)


@models_app.command("serve")
def models_serve(root: str = typer.Option(".", "--root")) -> None:
    """Start the Ollama daemon in the background and wait for it to answer."""
    from loom.core import ollama_setup

    _retheme(root)
    endpoint = settings_mod.load_settings(root).models.ollama_endpoint
    if ollama_setup.is_up(endpoint):
        render.note(console, f"already running at {endpoint}", kind="good")
        return
    with render.Working(console, "starting the Ollama daemon"):
        ok = ollama_setup.serve(endpoint)
    if not ok:
        render.note(console, f"didn't come up — see {ollama_setup.log_path()}", kind="bad")
        raise typer.Exit(1)
    render.note(console, f"daemon running at {endpoint}", kind="good")


@models_app.command("rm")
def models_rm(
    model: str = typer.Argument(..., help="Model tag to delete, e.g. gemma4:e4b"),
    root: str = typer.Option(".", "--root"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Delete a downloaded local model and free its disk space."""
    from loom.core import ollama

    _retheme(root)
    config = settings_mod.load_settings(root).models
    sizes = ollama.installed_sizes(config)
    size = next((v for k, v in sizes.items() if k == model or k.split(":")[0] == model), 0)
    if size:
        render.note(console, f"{model} is using [loom.local]{ollama.human_size(size)}[/loom.local]")
    # Deleting weights is slow to undo (a multi-gigabyte re-download), so it
    # asks first unless told not to.
    if not yes and not render.confirm(console, f"  delete `{model}`?", default=False):
        render.note(console, "kept")
        return
    ok, message = ollama.remove(model, config.ollama_endpoint)
    render.note(console, message, kind="good" if ok else "bad")
    if not ok:
        raise typer.Exit(1)
    for role, configured in config.all_models().items():
        if config.is_local(configured) and configured.endswith(model):
            render.note(
                console,
                f"[loom.warn]{role}[/loom.warn] still points at it — "
                f"`loom config set {role} <model>` or `loom models pull {model}`",
                kind="warn",
            )
            break


@models_app.command("pull")
def models_pull(
    model: Optional[str] = typer.Argument(None, help="Specific model tag; omit to pull all missing."),
    root: str = typer.Option(".", "--root"),
) -> None:
    """Pull local models through the Ollama daemon's HTTP API (works with
    remote endpoints; no ollama binary needed)."""
    from loom.core import ollama

    _retheme(root)
    config = _models(root)
    if model:
        # Accept the config spelling too: `loom models pull ollama/qwen3.5:9b`
        # is what the config file shows, and the daemon only knows the tag.
        from loom.core.model_router import resolve

        resolved = resolve(model)
        if resolved.provider == "splash":
            from loom.core import splash

            # Splash has no pull: its server downloads the model (and its
            # draft) on first start. Sending the id to Ollama would fail with a
            # manifest error that explains nothing.
            render.note(
                console,
                f"Splash models aren't pulled — {splash.serve_hint(resolved.name, config.splash_endpoint)}, "
                "which downloads it on first start",
                kind="tip",
            )
            return
        model = resolved.name if resolved.is_local else model
    targets = [model] if model else ollama.missing_models(config)
    if not targets:
        render.note(console, "nothing to pull — all required models present", kind="good")
        return
    for tag in targets:
        render.note(console, f"pulling [loom.local]{tag}[/loom.local] from {config.ollama_endpoint}", kind="tip")
        code = ollama.pull(tag, config.ollama_endpoint, console)
        if code != 0:
            render.note(console, f"pull failed for {tag}", kind="bad")
            raise typer.Exit(code)
        render.note(console, tag, kind="good")
    render.note(console, f"{len(targets)} model(s) ready — all free from here on", kind="good")


@playwright_app.command("status")
def playwright_status() -> None:
    """Check for npx and whether Playwright's browser binaries are installed."""
    from loom.core import playwright_setup

    st = playwright_setup.status()
    if not st.npx_available:
        render.note(console, playwright_setup.INSTALL_HINT, kind="bad")
        raise typer.Exit(1)
    if st.browsers_installed:
        render.note(console, f"playwright browser installed ({st.browsers_dir})", kind="good")
    else:
        render.note(
            console,
            f"no browser installed at {st.browsers_dir} — run `loom playwright install`",
            kind="warn",
        )
        raise typer.Exit(1)


@playwright_app.command("install")
def playwright_install(
    browser: str = typer.Argument("chromium", help="Browser to install: chromium, firefox, or webkit.")
) -> None:
    """Download the browser binary the Playwright MCP server (and `tester`
    subagent) drives — a one-time step `npx @playwright/mcp` doesn't do for
    you."""
    from loom.core import playwright_setup

    code = playwright_setup.install_browsers(console, browser)
    if code != 0:
        render.note(console, "install failed", kind="bad")
        raise typer.Exit(code)
    render.note(console, f"{browser} installed", kind="good")


@app.command("doctor")
def doctor(
    root: str = typer.Option(".", "--root"),
    probe: bool = typer.Option(
        False, "--probe", help="Also call every configured model once to prove it answers."
    ),
) -> None:
    """Health-check the Loom setup: python, ollama, API keys, npx, MCP.

    ``--probe`` adds a real round-trip per configured model. The offline
    checks prove a key is present; only a call proves it is accepted for that
    model — a distinction that otherwise surfaces mid-task.
    """
    from loom.ui import doctor as doctor_mod

    _retheme(root)
    settings = _load_settings_or_exit(root)
    doctor_mod.checkup(console, settings, root)
    if not probe:
        render.note(console, "`loom doctor --probe` also calls every configured model", kind="tip")
        return
    failed = doctor_mod.probe(console, settings)
    if failed:
        render.note(console, f"{failed} model(s) won't answer", kind="warn")
        raise typer.Exit(1)
    render.note(console, "every configured model answered", kind="good")


def _update_splash() -> None:
    """Offer a newer Splash when one is installed. Never fails `loom update`.

    Runs before Loom's own update on purpose: swapping in a new Loom binary is
    the last thing that process does (see ``update.apply``), so anything after
    it would never run.
    """
    from loom.core import splash_setup
    from loom.ui import onboarding

    if splash_setup.installed_version() is None:
        return
    console.print("[loom.warp]checking[/loom.warp] latest Splash release …")
    info = splash_setup.update_info(use_cache=False)
    if info.latest is None:
        render.note(console, "couldn't reach GitHub to check for a newer Splash", kind="warn")
        return
    if not info.available:
        console.print(f"[loom.good]✓ Splash {info.installed} is up to date[/loom.good]")
        return
    try:
        onboarding.offer_splash_upgrade(console, info)
    except (KeyboardInterrupt, EOFError):
        console.print()
        render.note(console, "Splash update skipped — /splash update any time")


@app.command("update")
def update() -> None:
    """Check for and install a newer build (frozen binary installs only —
    source installs get a `git pull && uv sync` hint instead). Splash, when it
    is installed, is offered its own update first."""
    from loom.core import update as update_mod

    _update_splash()
    if not update_mod.is_frozen():
        console.print(
            "[loom.warn]running from source[/loom.warn] — update with:\n"
            "  [loom.bright]git pull && uv sync[/loom.bright]"
        )
        raise typer.Exit()

    console.print(f"[loom.warp]checking[/loom.warp] latest release of {update_mod.REPO} …")
    try:
        result = update_mod.check()
    except Exception as exc:
        console.print(f"[loom.bad.b]update check failed:[/loom.bad.b] {escape(str(exc))}")
        raise typer.Exit(1)

    if result.up_to_date:
        console.print(f"[loom.good]✓ up to date[/loom.good] ({result.asset}, sha256 {result.current_sha256[:12]}…)")
        raise typer.Exit()

    console.print(f"[loom.warn]update available[/loom.warn] for {result.asset}")
    try:
        update_mod.apply(result, console=console)
    except Exception as exc:
        console.print(f"[loom.bad.b]update failed:[/loom.bad.b] {escape(str(exc))}")
        raise typer.Exit(1)


@app.command("uninstall")
def uninstall(
    root: str = typer.Option(".", "--root"),
    purge: bool = typer.Option(
        False, "--purge", help="Also delete ~/.loom — settings, provider keys, privacy choice, skills."
    ),
    keep_data: bool = typer.Option(False, "--keep-data", help="Keep ~/.loom; remove only the binary."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask — take the flags as the answer."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be removed and stop."),
) -> None:
    """Remove Loom from this machine — the counterpart to `loom update`.

    Deletes the standalone binary, and with ``--purge`` the user directory
    (``$LOOM_HOME``, default ``~/.loom``) too. A project's own ``.loom/`` and
    anything belonging to Ollama are reported but never touched: they aren't
    part of the install.
    """
    from loom.core import uninstall as un

    _retheme(root)
    if purge and keep_data:
        render.note(console, "--purge and --keep-data contradict each other", kind="bad")
        raise typer.Exit(2)

    the_plan = un.plan(root)
    _print_uninstall_plan(the_plan, root)

    if the_plan.empty:
        render.note(console, "nothing to uninstall — no standalone binary and no ~/.loom on this machine")
        if not the_plan.frozen:
            console.print(
                "  [loom.muted]this is a source checkout — remove it with[/loom.muted] "
                "rm -rf .venv [loom.muted]and delete the repo[/loom.muted]"
            )
        raise typer.Exit()

    if dry_run:
        render.note(console, "dry run — nothing removed", kind="tip")
        raise typer.Exit()

    # Every question is asked before anything is deleted, so a change of mind
    # halfway through can't leave a half-removed install.
    try:
        take_binaries = bool(the_plan.binaries) and (
            yes or render.confirm(console, f"  remove {len(the_plan.binaries)} binary file(s)?", default=True)
        )
        if purge or keep_data or yes:
            # Unattended runs keep your keys and privacy choice unless --purge
            # says otherwise; deleting those because nobody was asked is the
            # wrong way to be wrong.
            take_data = purge
        else:
            take_data = the_plan.data is not None and render.confirm(
                console, "  also delete ~/.loom (settings, provider keys, privacy choice, skills)?", default=False
            )
    except (KeyboardInterrupt, EOFError):
        console.print()
        render.note(console, "cancelled — nothing removed")
        raise typer.Exit(1)

    if not take_binaries and not take_data:
        render.note(console, "nothing removed")
        raise typer.Exit()

    failures = 0

    def report(ok: bool, detail: str) -> None:
        nonlocal failures
        render.note(console, f"removed {detail}" if ok else f"couldn't remove {detail}", kind="good" if ok else "bad")
        failures += not ok

    if take_data and the_plan.data is not None:
        report(*un.remove(the_plan.data))

    # The binary this process is running from is deleted last of all and takes
    # the process with it, so everything worth saying is said (and flushed)
    # first — including its own "removed" line.
    running = the_plan.running if take_binaries else None
    if take_binaries:
        for path in the_plan.binaries:
            if path != running:
                report(*un.remove(path))
        if the_plan.unpacked is not None and running is None:
            report(*un.remove(the_plan.unpacked))
    if running is not None:
        render.note(console, f"removed {running}", kind="good")

    # Then what is left over, which is only worth reading after the removals.
    if the_plan.data is not None and not take_data:
        render.note(console, f"kept {the_plan.data} — delete it yourself to finish the job", kind="tip")
    if take_binaries:
        hint = un.path_hint(the_plan.binaries)
        if hint:
            render.note(console, hint, kind="tip")
        console.print(f"  [loom.muted]reinstall anytime:[/loom.muted] {un.reinstall_hint()}")
    render.note(console, "thanks for weaving. bye", kind="muted")

    if running is not None:
        try:
            console.file.flush()
        except Exception:
            pass
        # Does not return on POSIX: the unlink is the last thing this process
        # can safely do, so the exit code goes in rather than being raised
        # after. See uninstall.delete_running_and_exit.
        un.delete_running_and_exit(running, code=1 if failures else 0, unpacked=the_plan.unpacked)
        # Windows only — the file is locked, so a detached helper removes it
        # once we exit.
        console.print("  [loom.muted]the binary is removed a moment after this exits[/loom.muted]")
    if failures:
        raise typer.Exit(1)


def _print_uninstall_plan(the_plan, root: str) -> None:
    """What an uninstall would touch, before it touches any of it."""
    rows = []
    if the_plan.binaries:
        for i, path in enumerate(the_plan.binaries):
            label = "binary" if i == 0 else ""
            suffix = "  (running)" if path == the_plan.running else ""
            rows.append((label, Text(f"{path}{suffix}", style="loom.text")))
        if the_plan.unpacked is not None:
            rows.append(("", Text(f"{the_plan.unpacked}  (unpacked)", style="loom.text")))
    else:
        detail = (
            "none found on PATH"
            if the_plan.frozen
            else "source install — `uv sync` owns it, nothing to delete here"
        )
        rows.append(("binary", Text(detail, style="loom.muted")))

    if the_plan.data is not None:
        from loom.core.uninstall import human_bytes

        rows.append(
            ("user data", Text(f"{the_plan.data}  ({human_bytes(the_plan.data_size)})", style="loom.text"))
        )
        for name, blurb in the_plan.data_contents:
            rows.append(("", Text(f"{ink(console).tip} {name}", style="loom.muted") + Text(f"  {blurb}", style="loom.muted")))
    else:
        rows.append(("user data", Text(f"{cfg.USER_CONFIG_DIR} — not present", style="loom.muted")))

    if the_plan.project is not None:
        rows.append(("this project", Text(f"{the_plan.project} — kept (sessions, undo, artifacts)", style="loom.muted")))

    try:
        count, size = _ollama_disk(root)
    except Exception:
        count = 0  # a plan is not the place to fail over an unreachable daemon
    if count:
        from loom.core.ollama import human_size

        rows.append(
            (
                "ollama",
                Text(f"{count} model(s), {human_size(size)} — kept; `loom models rm <tag>` frees them", style="loom.muted"),
            )
        )

    console.print()
    render.rule(console, "uninstall")
    console.print(render.kv(rows, justify="right"))
    console.print()


def _ollama_disk(root: str) -> tuple[int, int]:
    """Ollama's disk footprint, resolved against this project's settings."""
    from loom.core import uninstall as un

    return un.ollama_disk(settings_mod.load_settings(root).models)


@app.command("privacy")
def privacy_cmd(
    action: Optional[str] = typer.Argument(
        None,
        help="Nothing: show state. `set <none|errors|full>`, `here`, `setup` "
        "(interactive, collects keys), or `test` (send one real event end to end).",
    ),
    mode: Optional[str] = typer.Argument(None, help="Mode for `set`: none | errors | full."),
    root: str = typer.Option(".", "--root"),
) -> None:
    """Inspect or change what Loom may share off this machine.

    Consent lives in ~/.loom/telemetry.json (never in a project's committable
    settings.json) and has two gates: the global mode, and a per-project
    answer asked the first time Loom runs in a repo. Default is none — nothing
    is sent anywhere without both.
    """
    from loom.ui import privacy as privacy_mod

    _retheme(root)
    verb = (action or "").strip()
    try:
        if verb == "set":
            if not privacy_mod.set_mode(console, (mode or "").strip(), root):
                raise typer.Exit(1)
        elif verb == "here":
            privacy_mod.ask_project(console, root)
        elif verb == "setup":
            privacy_mod.run(console, root, force_credentials=True)
        elif verb == "test":
            if not privacy_mod.send_test_event(console, root):
                raise typer.Exit(1)
        elif verb in ("", "status"):
            privacy_mod.describe(console, root)
        else:
            console.print(f"[loom.bad.b]unknown action:[/loom.bad.b] {verb} (set | here | setup | test)")
            raise typer.Exit(1)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[loom.muted]cancelled — privacy left as it was[/loom.muted]")
        raise typer.Exit(1)


@app.command("setup")
def setup(
    root: str = typer.Option(".", "--root"),
    scope: Optional[str] = typer.Option(None, "--scope", help="Skip the scope prompt: user | project."),
) -> None:
    """Run the interactive setup wizard: pick providers/models for every role."""
    from loom.ui import onboarding

    try:
        settings = onboarding.run(console, root=root, scope=scope)
        onboarding.maybe_setup_playwright(console, settings)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[loom.muted]setup cancelled[/loom.muted]")
        raise typer.Exit(1)


def _crashed_command() -> str:
    """The subcommand being run, as a fixed label for the crash tag.

    Matched against the app's own registered names — both flat commands and
    the `add_typer` groups — so that a prompt, which is the user's own words,
    can never become a Sentry tag. Anything unrecognised is the implicit task
    path; no argument at all is the REPL.

    Group subcommands are included (`config:set`, `models:pull`) because
    "something in `models` broke" is rarely specific enough to act on.
    """
    try:
        return _command_label()
    except Exception:
        # This runs *inside* the crash handler. A label is a nicety; losing
        # the exception it was meant to describe is not.
        return "unknown"


def _command_label() -> str:
    import sys as _sys

    flat = {command.name for command in app.registered_commands if command.name}
    groups: dict[str, set[str]] = {}
    for group in app.registered_groups:
        instance = getattr(group, "typer_instance", None)
        name = group.name or (instance.info.name if instance is not None else None)
        if not name:
            continue
        groups[name] = {
            command.name
            for command in (instance.registered_commands if instance is not None else [])
            if command.name
        }

    # Scanned rather than read positionally: a separated option value
    # (`--root .`) occupies a positional slot without being one, which is the
    # same trap `main()` already guards against for prompts.
    words = [arg for arg in _sys.argv[1:] if not arg.startswith("-")]
    for index, word in enumerate(words):
        if word in groups:
            tail = words[index + 1] if index + 1 < len(words) else ""
            return f"{word}:{tail if tail in groups[word] else '?'}"
        if word in flat:
            return word
    return "task" if words else "repl"


def run() -> None:
    """Process entry point: the one place every command's crash is caught.

    Click only handles its own exceptions, so anything else escaping a
    subcommand printed a raw traceback and reached no reporter — `loom
    doctor`, `loom setup`, `loom models pull` and every other command had no
    handler at all, and telemetry was never even activated for them. The REPL
    loop and the headless task path each had their own net; nothing else did.

    Telemetry is activated here rather than at startup so that inspection
    commands stay fast and offline: a crash is the only moment the reporter is
    needed, and `activate` is what initialises the SDK.
    """
    try:
        app()
    except (KeyboardInterrupt, EOFError):
        console.print("\n[loom.muted]interrupted[/loom.muted]")
        raise SystemExit(130)
    except SystemExit:
        raise  # typer.Exit and friends — a chosen exit code, not a crash
    except Exception as exc:
        from loom.core import telemetry
        from loom.core import update as update_mod

        where = f"cli:{_crashed_command()}"
        try:
            telemetry.activate(".")
            telemetry.report(where, exc)
            telemetry.flush()
        except Exception:
            pass  # a failure to report must not replace the error being reported

        # Escaped: this is somebody else's text going through a markup parser,
        # and a `[/…]` in it raises from inside the handler meant to report it.
        render.note(console, f"{where} crashed — {type(exc).__name__}: {escape(str(exc))}", kind="bad")
        if telemetry.current_mode() == "none":
            console.print(
                f"  [loom.muted]report it at https://github.com/{update_mod.REPO}/issues "
                "(or /privacy to send crashes automatically)[/loom.muted]"
            )
        raise SystemExit(1)


if __name__ == "__main__":
    run()
