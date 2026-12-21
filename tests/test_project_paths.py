"""File tools accept the real spelling of a project path, and refuse system paths.

Found on Terminal-Bench with the project at ``/app``: a subagent called
``read_file("/app/personal-site/_includes/about.md")`` — the path every shell
command had just printed — and deepagents' virtual mode read it as
``/app/app/personal-site/...``: "not found". It then guessed
``/includes/about.md`` and fell back to ``cat``. The same mapping turned a write
to ``/etc/...`` into a silent copy at ``<root>/etc/...``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from types import SimpleNamespace

from loom.core import settings as st
from loom.middleware import policy
from loom.middleware.policy import PolicyMiddleware
from loom.tools import sandbox
from loom.tools.sandbox import OutsideProjectError, project_key
from loom.tools.shell import LoomShellBackend


@pytest.fixture
def root(tmp_path):
    proj = tmp_path / "proj"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "app.py").write_text("print('hi')\n")
    sandbox.set_root(proj)
    sandbox.forget_external()
    yield proj.resolve()
    sandbox.forget_external()
    sandbox.set_root(Path.cwd())


@pytest.fixture
def outside(tmp_path):
    """A directory outside the project, under the machine's real `/`."""
    d = tmp_path / "elsewhere"
    d.mkdir()
    (d / "notes.txt").write_text("outside notes\n")
    return d.resolve()


def test_relative_and_virtual_paths_are_unchanged(root):
    assert project_key("src/app.py", root) == "src/app.py"
    assert project_key("/src/app.py", root) == "/src/app.py"
    # A new top-level directory that exists nowhere is a new project path.
    assert project_key("/brand_new_dir/x.py", root) == "/brand_new_dir/x.py"


def test_a_real_absolute_path_inside_the_root_becomes_virtual(root):
    assert project_key(f"{root}/src/app.py", root) == "/src/app.py"
    assert project_key(f"{root}/new.txt", root) == "/new.txt"
    assert project_key(str(root), root) == "/"


def test_a_first_component_the_project_has_keeps_the_virtual_reading(tmp_path):
    # `/tmp` exists on the machine too, but this project has its own `tmp/`:
    # the virtual reading names something real, so it wins.
    proj = tmp_path / "work"
    (proj / "tmp").mkdir(parents=True)
    assert project_key("/tmp/scratch.py", proj.resolve()) == "/tmp/scratch.py"


def test_a_system_path_is_refused_not_created(root):
    with pytest.raises(OutsideProjectError, match="outside the project"):
        project_key("/etc/hosts", root)
    with pytest.raises(OutsideProjectError):
        project_key("/usr/bin/env", root)


def test_a_new_file_under_a_shared_top_level_name_is_the_projects(root):
    # /bin and /lib exist on the machine, but a write naming a new file there
    # means the project's bin/ — in a root container a wrong guess would put it
    # into the system's.
    assert project_key("/bin/loom-test-cli.js", root) == "/bin/loom-test-cli.js"
    assert project_key("/lib/parser.py", root) == "/lib/parser.py"
    assert project_key("/include/x.h", root) == "/include/x.h"


def test_an_existing_system_file_is_outside_whatever_its_directory(root):
    with pytest.raises(OutsideProjectError):
        project_key("/bin/sh", root)


def test_a_new_path_under_a_system_root_is_outside(root):
    with pytest.raises(OutsideProjectError):
        project_key("/tmp/loom-test-does-not-exist/out.png", root)
    with pytest.raises(OutsideProjectError):
        project_key("/etc/loom-test/new.conf", root)


def test_traversal_is_left_to_the_backend(root):
    assert project_key("/../etc/passwd", root) == "/../etc/passwd"


def test_a_root_of_slash_maps_nothing():
    assert project_key("/etc/hosts", Path("/")) == "/etc/hosts"


def test_resolve_in_sandbox_agrees_with_the_backend(root):
    assert sandbox.resolve_in_sandbox(f"{root}/src/app.py") == root / "src" / "app.py"
    assert sandbox.resolve_in_sandbox("/src/app.py") == root / "src" / "app.py"
    with pytest.raises(ValueError, match="outside the project"):
        sandbox.resolve_in_sandbox("/etc/hosts")


def _backend(root: Path) -> LoomShellBackend:
    return LoomShellBackend(root_dir=root, virtual_mode=True, inherit_env=True)


def test_backend_reads_a_real_absolute_path(root):
    b = _backend(root)
    r = b.read(f"{root}/src/app.py")
    assert r.error is None and r.file_data is not None
    assert "print('hi')" in r.file_data["content"]


def test_backend_writes_a_real_absolute_path_in_place(root):
    b = _backend(root)
    w = b.write(f"{root}/src/new.py", "x = 1\n")
    assert w.error is None
    assert (root / "src" / "new.py").read_text() == "x = 1\n"
    assert not (root / root.relative_to("/")).exists()


def test_backend_refuses_to_write_a_system_path_into_the_project(root):
    b = _backend(root)
    w = b.write("/etc/loom-test.conf", "nope\n")
    assert w.error and "outside the project" in w.error
    assert not (root / "etc").exists()
    assert not Path("/etc/loom-test.conf").exists()


def test_backend_grep_says_why_instead_of_no_matches(root):
    b = _backend(root)
    g = b.grep("root", "/etc")
    assert g.error and "outside the project" in g.error
    ok = b.grep("print", f"{root}/src")
    assert ok.error is None and ok.matches


# ---------------------------------------------------------------------------
# Outside the project: refused until the policy gate approves, then served.
# ---------------------------------------------------------------------------


def test_an_unapproved_outside_path_is_refused_by_every_file_tool(root, outside):
    b = _backend(root)
    f = str(outside / "notes.txt")
    assert "not approved" in b.read(f).error
    assert "not approved" in b.write(f, "x").error
    assert "not approved" in b.edit(f, "outside", "inside").error
    assert "not approved" in b.ls(str(outside)).error
    assert "not approved" in b.glob("*.txt", str(outside)).error
    assert (outside / "notes.txt").read_text() == "outside notes\n"


def test_the_async_file_tools_refuse_an_unapproved_outside_path_too(root, outside):
    """deepagents' async tool path calls a*-methods; each must reach the same
    checks (the protocol's defaults run the sync method in a thread, and agrep
    is overridden separately)."""
    import asyncio

    from deepagents.backends import CompositeBackend

    b = CompositeBackend(default=_backend(root), routes={})
    f = str(outside / "notes.txt")

    async def calls():
        return [
            (await b.aread(f)).error,
            (await b.awrite(f, "x")).error,
            (await b.aedit(f, "outside", "inside")).error,
            (await b.als(str(outside))).error,
            (await b.aglob("*.txt", str(outside))).error,
            (await b.agrep("outside", str(outside))).error,
        ]

    errors = asyncio.run(calls())
    assert all(e and "not approved" in e for e in errors), errors
    assert (outside / "notes.txt").read_text() == "outside notes\n"


def test_an_approved_outside_path_is_served_from_the_real_filesystem(root, outside):
    b = _backend(root)
    sandbox.approve_external(outside)
    f = str(outside / "notes.txt")
    r = b.read(f)
    assert r.error is None and "outside notes" in r.file_data["content"]
    assert b.edit(f, "outside", "edited").error is None
    assert (outside / "notes.txt").read_text() == "edited notes\n"
    assert b.write(str(outside / "new.txt"), "n\n").error is None
    assert (outside / "new.txt").exists()
    ls = b.ls(str(outside))
    assert ls.error is None and any(str(e["path"]).endswith("new.txt") for e in ls.entries)
    g = b.grep("edited", str(outside))
    assert g.error is None and g.matches


def _req(name, args):
    return SimpleNamespace(call={"name": name, "args": args, "id": "x"})


def _run(mw, name, args):
    ran = []
    result = mw.wrap_tool_call(_req(name, args), lambda _r: ran.append(True) or "ran")
    return bool(ran), str(getattr(result, "content", result))


@pytest.fixture
def gate():
    asked = []
    policy.auto_approve.set(False)
    policy.auto_approve_edits.set(False)
    policy.confirm_callback.set(lambda n, i, r: asked.append((n, r)) or True)
    yield asked
    policy.auto_approve.set(False)
    policy.auto_approve_edits.set(False)
    policy.confirm_callback.set(lambda n, i, r: False)


def test_rules_written_for_the_project_do_not_cover_outside_paths(root, outside, gate):
    perms = st.Permissions(default_mode="allow", allow=["*"])
    mw = PolicyMiddleware(st.Settings(permissions=perms), cwd=str(root))
    ran, _ = _run(mw, "ls", {"path": str(outside)})  # ls is always-allowed in the project
    assert ran and gate == [("ls", policy.OUTSIDE_LOOK)]
    assert sandbox.external_approved(outside)
    # Looking inside what was approved does not ask again; writing does.
    ran, _ = _run(mw, "read_file", {"file_path": str(outside / "notes.txt")})
    assert ran and len(gate) == 1
    ran, _ = _run(mw, "edit_file", {"file_path": str(outside / "notes.txt"), "old_string": "a", "new_string": "b"})
    assert ran and gate[-1] == ("edit_file", policy.OUTSIDE_WRITE)


def test_a_declined_outside_path_stays_unapproved(root, outside):
    policy.auto_approve.set(False)
    policy.confirm_callback.set(lambda n, i, r: False)
    mw = PolicyMiddleware(st.Settings(permissions=st.Permissions(default_mode="allow", allow=["*"])), cwd=str(root))
    ran, msg = _run(mw, "read_file", {"file_path": str(outside / "notes.txt")})
    assert not ran and "declined" in msg
    assert not sandbox.external_approved(outside / "notes.txt")


def test_yolo_approves_outside_paths_without_asking(root, outside, gate):
    policy.auto_approve.set(True)
    mw = PolicyMiddleware(st.Settings(), cwd=str(root))
    ran, _ = _run(mw, "write_file", {"file_path": str(outside / "x.conf"), "content": "y"})
    assert ran and gate == []
    assert sandbox.external_approved(outside / "x.conf")


def test_accept_edits_never_covers_an_edit_outside_the_project(root, outside, gate):
    policy.auto_approve_edits.set(True)
    mw = PolicyMiddleware(st.Settings(permissions=st.Permissions(default_mode="ask")), cwd=str(root))
    _run(mw, "edit_file", {"file_path": str(outside / "notes.txt"), "old_string": "a", "new_string": "b"})
    assert gate == [("edit_file", policy.OUTSIDE_WRITE)]


def test_absolute_path_rules_decide_outside_paths(root, outside, gate):
    perms = st.Permissions(
        default_mode="ask",
        allow=[f"read_file({outside}/**)"],
        deny=[f"edit_file({outside}/**)"],
    )
    mw = PolicyMiddleware(st.Settings(permissions=perms), cwd=str(root))
    ran, _ = _run(mw, "read_file", {"file_path": str(outside / "notes.txt")})
    assert ran and gate == []
    ran, msg = _run(mw, "edit_file", {"file_path": str(outside / "notes.txt"), "old_string": "a", "new_string": "b"})
    assert not ran and "denied" in msg
    # Even yolo does not override a deny.
    policy.auto_approve.set(True)
    ran, _ = _run(mw, "edit_file", {"file_path": str(outside / "notes.txt"), "old_string": "a", "new_string": "b"})
    assert not ran


def test_dont_ask_again_in_the_project_is_not_a_yes_outside_it(tmp_path):
    from loom.ui.repl import Session

    assert Session._allow_key("edit_file", "requires approval") == "edit_file"
    assert Session._allow_key("edit_file", policy.OUTSIDE_WRITE) != "edit_file"
