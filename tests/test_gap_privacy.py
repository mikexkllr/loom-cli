"""Consent under pressure: cancelled prompts, a Sentry CLI that half works, and
a test event that must say which link of the chain is missing."""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.prompt import Confirm, Prompt
from typer.testing import CliRunner

from loom.core import telemetry as tel
from loom.core import telemetry_setup as tsetup
from loom.ui import privacy


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    path = tmp_path / "telemetry.json"
    monkeypatch.setattr(tel, "store_path", lambda: path)
    for key in ("SENTRY_DSN", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", tel.ENV_OVERRIDE):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(tsetup, "sentry_cli", lambda: None)
    monkeypatch.setattr(tsetup, "langfuse_verify", lambda *a: (True, "verified"))
    return path


@pytest.fixture
def console():
    return Console(file=io.StringIO(), width=300)


@pytest.fixture
def answers(monkeypatch):
    """Scripts rich's own prompts, below render.confirm, so a Ctrl-C in one
    takes the route it takes in a terminal."""
    queue: list = []

    def ask(*a, **k):
        answer = queue.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(Prompt, "ask", staticmethod(ask))
    monkeypatch.setattr(Confirm, "ask", staticmethod(ask))
    return queue


def _said(console):
    return " ".join(console.file.getvalue().split())


def _consent(root, mode, *, share=None, **kw):
    consent = tel.Consent(mode=mode, decided=True, **kw)
    if share is not None:
        consent.projects[tel.project_key(root)] = {"share": share, "at": 1}
    tel.save(consent)
    return consent


# ------------------------------------------------------------------- cancelled


def test_cancelling_the_mode_question_records_nothing(store, console, answers, tmp_path):
    answers.append(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        privacy.run(console, tmp_path)
    assert not store.exists()


def test_ctrl_c_at_the_full_tracing_warning_consents_to_nothing(store, console, answers, tmp_path, monkeypatch):
    monkeypatch.setattr(tel, "DEFAULT_SENTRY_DSN", "https://fake@example.invalid/1")
    answers += ["3", KeyboardInterrupt()]
    try:
        privacy.run(console, tmp_path)
    except KeyboardInterrupt:
        pass
    assert tel.active_mode(tmp_path) == "none"


@pytest.mark.parametrize("exc", [KeyboardInterrupt, EOFError])
def test_a_project_question_nobody_answered_is_asked_again(console, answers, tmp_path, exc):
    _consent(tmp_path, "errors")
    answers.append(exc())
    privacy.maybe_ask_project(console, tmp_path)
    assert tel.needs_project_decision(tmp_path)


def test_an_unanswered_project_never_shares(console, answers, tmp_path):
    _consent(tmp_path, "errors")
    answers.append(KeyboardInterrupt())
    privacy.maybe_ask_project(console, tmp_path)
    assert tel.active_mode(tmp_path) == "none"


# ----------------------------------------------------------------- credentials


@pytest.fixture
def cli(monkeypatch):
    state = SimpleNamespace(
        logged_in=True, orgs=[{"slug": "acme", "name": "Acme"}], projects=[{"slug": "web", "org": "acme"}],
        dsn="https://k@o1.ingest.example/2", created=[],
    )
    monkeypatch.setattr(tsetup, "sentry_cli", lambda: "/usr/bin/sentry")
    monkeypatch.setattr(tsetup, "sentry_logged_in", lambda: state.logged_in)
    monkeypatch.setattr(tsetup, "sentry_orgs", lambda: state.orgs)
    monkeypatch.setattr(tsetup, "sentry_projects", lambda: state.projects)
    monkeypatch.setattr(tsetup, "sentry_dsn", lambda org, slug: state.dsn and f"{state.dsn}?{org}/{slug}")
    monkeypatch.setattr(tsetup, "sentry_create_project", lambda org, name: state.created.append((org, name)) or name)
    return state


def test_an_existing_project_is_picked_by_number(console, answers, cli):
    answers.append("1")
    assert privacy.prompt_sentry_dsn(console).endswith("?acme/web")
    assert cli.created == []


def test_only_the_chosen_organizations_projects_are_offered(console, answers, cli):
    cli.orgs = [{"slug": "acme", "name": "Acme"}, {"slug": "home", "name": "Home"}]
    cli.projects = [{"slug": "web", "org": "acme"}, {"slug": "blog", "org": "home"}]
    answers += ["2", "1"]
    assert privacy.prompt_sentry_dsn(console).endswith("?home/blog")


@pytest.mark.parametrize(("yes", "created"), [(True, [("acme", "loom")]), (False, [])])
def test_a_project_is_only_created_in_someones_account_after_a_yes(console, answers, cli, yes, created):
    answers += ["2", "loom", yes, "https://typed@x/1"]
    dsn = privacy.prompt_sentry_dsn(console)
    assert cli.created == created
    assert dsn.endswith("?acme/loom") if yes else dsn == "https://typed@x/1"


@pytest.mark.parametrize("problem", ["logged-out", "no-orgs", "no-dsn", "out-of-range"])
def test_a_cli_that_cannot_help_falls_back_to_typing(console, answers, cli, problem):
    if problem == "logged-out":
        cli.logged_in = False
    elif problem == "no-orgs":
        cli.orgs = []
    elif problem == "no-dsn":
        cli.dsn = ""
        answers.append("1")
    else:
        answers.append("9")
    answers.append(" https://typed@x/1 ")
    assert privacy.prompt_sentry_dsn(console) == "https://typed@x/1"


def test_keys_that_cannot_be_verified_are_kept_with_a_warning(console, answers, tmp_path, monkeypatch):
    """An offline laptop is the usual cause; dropping a correctly typed key
    over it would be worse."""
    monkeypatch.setattr(tsetup, "langfuse_verify", lambda *a: (False, "could not reach the host"))
    answers += ["https://lf.example", "pk-1", "sk-1"]
    assert privacy.prompt_langfuse(console, tel.Consent()) == ("pk-1", "sk-1", "https://lf.example")
    assert "could not reach the host" in _said(console)


def test_secrets_are_never_shown_in_full(console, answers, tmp_path):
    secret = "sk-lf-very-secret-value"
    _consent(
        tmp_path, "full", share=True, sentry_dsn="https://dsnkey1234@o1.ingest.example/2",
        langfuse_public_key="pk-lf-public-value", langfuse_secret_key=secret, langfuse_host="https://lf.example",
    )
    privacy.describe(console, tmp_path)
    answers += ["https://lf.example", True]
    privacy.prompt_langfuse(console, tel.load())
    out = _said(console)
    assert "o1.ingest.example" in out and "https://lf.example" in out
    assert "dsnkey1234" not in out and secret not in out and "pk-lf-public-value" not in out


# -------------------------------------------------------------- state and test


def test_describe_says_when_the_choice_is_not_in_effect_here(console, tmp_path):
    _consent(tmp_path, "errors", share=False)
    privacy.describe(console, tmp_path)
    out = _said(console)
    assert "not sharing" in out and "in effect" in out and "crashes go nowhere" in out


@pytest.fixture
def sdk(monkeypatch):
    state = SimpleNamespace(sentry=True, sent=[])
    monkeypatch.setattr(tel, "activate", lambda root: tel.active_mode(root))
    monkeypatch.setattr(tel, "status", lambda: {"sentry": state.sentry})
    monkeypatch.setattr(tel, "capture_exception", lambda exc, where: state.sent.append(where))
    monkeypatch.setattr(tel, "flush", lambda timeout=0: None)
    return state


KEYS = dict(langfuse_public_key="pk", langfuse_secret_key="sk", langfuse_host="https://lf.example")


@pytest.mark.parametrize(
    ("mode", "share", "sentry", "keys", "verified", "ok", "sent", "says"),
    [
        ("none", None, True, {}, True, False, 0, "nothing is sent, by design"),
        ("errors", None, True, {}, True, False, 0, "has not opted in"),
        ("errors", False, True, {}, True, False, 0, "has not opted in"),
        ("errors", True, False, {}, True, False, 0, "did not start"),
        ("errors", True, True, {}, True, True, 1, "sent a test crash report"),
        ("full", True, True, {}, True, False, 1, "no Langfuse keys"),
        ("full", True, True, KEYS, False, False, 1, "traces rejected by https://lf.example"),
        ("full", True, True, KEYS, True, True, 1, "traces accepted"),
    ],
)
def test_the_test_event_names_the_missing_link(
    console, tmp_path, sdk, monkeypatch, mode, share, sentry, keys, verified, ok, sent, says
):
    _consent(tmp_path, mode, share=share, **keys)
    sdk.sentry = sentry
    monkeypatch.setattr(tsetup, "langfuse_verify", lambda *a: (verified, "401"))
    assert privacy.send_test_event(console, tmp_path) is ok
    assert len(sdk.sent) == sent and says in _said(console)


def test_loom_privacy_exit_codes(store, tmp_path, answers):
    import loom.cli.main as main_mod

    def loom(*args):
        return CliRunner().invoke(main_mod.app, ["privacy", *args, f"--root={tmp_path}"])

    assert loom("set", "everything").exit_code == 1 and not store.exists()
    assert loom("nonsense").exit_code == 1
    assert loom("test").exit_code == 1  # nothing consented to, nothing sent
    answers.append(KeyboardInterrupt())
    cancelled = loom("setup")
    assert cancelled.exit_code == 1 and "left as it was" in cancelled.output and not store.exists()
