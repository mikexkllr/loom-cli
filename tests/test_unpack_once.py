"""The macOS binary: one file that unpacks itself on its first start only."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from loom.core import uninstall as un
from loom.core import update

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="a shell script")

_spec = importlib.util.spec_from_file_location(
    "unpack_once", Path(__file__).parents[1] / "packaging" / "unpack_once.py")
unpack_once = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unpack_once)


def _binary(tmp_path, says="one", name="loom"):
    folder = tmp_path / f"folder-{says}"
    (folder / "_internal").mkdir(parents=True)
    (folder / "_internal" / "data").write_bytes(os.urandom(200_000))
    program = folder / "loom"
    program.write_text(f'#!/bin/sh\necho "{says} from $0"\nfor a in "$@"; do echo "[$a]"; done\nexit 7\n')
    program.chmod(0o755)
    out = tmp_path / "bin dir" / name
    out.parent.mkdir(exist_ok=True)
    unpack_once.build(folder, out)
    return out


def _run(binary, home, *args, **kw):
    return subprocess.run([str(binary), *args], capture_output=True, text=True,
                          env={"HOME": str(home), "PATH": os.environ["PATH"]}, **kw)


def _builds(home):
    return home / "Library" / "Application Support" / "loom-cli" / "builds"


def test_unpacks_on_the_first_start_and_reuses_it(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    binary = _binary(tmp_path)
    first = _run(binary, home, "a b", "", "$x")
    assert first.returncode == 7 and first.stderr == ""
    assert first.stdout.splitlines()[1:] == ["[a b]", "[]", "[$x]"]
    [build] = _builds(home).iterdir()
    assert (build / "launcher").read_text() == str(binary)
    (build / "kept").touch()
    assert _run(binary, home).stdout == first.stdout.splitlines()[0] + "\n"
    assert (build / "kept").exists()


def test_a_new_build_gets_its_own_folder_and_old_ones_go(tmp_path):
    home = tmp_path / "home"
    old, recent = _builds(home) / "old", _builds(home) / "recent"
    old.mkdir(parents=True)
    recent.mkdir()
    os.utime(old, (0, 0))
    assert _run(_binary(tmp_path, "one"), home).stdout.startswith("one")
    assert _run(_binary(tmp_path, "two"), home).stdout.startswith("two")
    assert not old.exists() and recent.exists()
    assert len(list(_builds(home).iterdir())) == 3


def test_starts_together_do_not_disturb_each_other(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    binary = _binary(tmp_path)
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}
    running = [subprocess.Popen([str(binary)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for _ in range(8)]
    for p in running:
        out, err = p.communicate(timeout=30)
        assert (p.returncode, out[:3], err) == (7, "one", "")
    [build] = _builds(home).iterdir()
    assert sorted(x.name for x in build.iterdir()) == ["_internal", "launcher", "loom"]


def test_still_runs_when_the_home_folder_cannot_be_written(tmp_path):
    home = tmp_path / "home"
    home.write_text("a file, so nothing can be created below it")
    result = _run(_binary(tmp_path), home)
    assert result.returncode == 7 and result.stdout.startswith("one")


def test_found_on_the_path_and_through_a_relative_one(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    binary = _binary(tmp_path)
    assert _run("./loom", home, cwd=binary.parent).returncode == 7
    result = subprocess.run(["/bin/sh", "-c", "loom"], capture_output=True, text=True,
                            env={"HOME": str(home), "PATH": f"{binary.parent}:{os.environ['PATH']}"})
    assert result.returncode == 7
    [build] = _builds(home).iterdir()
    assert (build / "launcher").read_text() == str(binary)


def test_an_update_replaces_the_installed_file_not_the_unpacked_one(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    binary = _binary(tmp_path)
    _run(binary, home)
    [build] = _builds(home).iterdir()
    monkeypatch.setattr(sys, "executable", str(build / "loom"))
    assert update.executable() == binary.resolve()
    monkeypatch.setattr(sys, "executable", str(binary))
    assert update.executable() == binary.resolve()


def test_uninstall_knows_the_binary_and_its_unpacked_builds(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv(un.INSTALL_DIR_ENV, str(binary.parent))
    (tmp_path / "home").mkdir()
    _run(binary, tmp_path / "home")
    plan = un.plan(tmp_path)
    assert binary.resolve() in plan.binaries
    assert plan.unpacked == _builds(tmp_path / "home")


def test_uninstalling_itself_takes_the_unpacked_builds_along(tmp_path, monkeypatch):
    binary = _binary(tmp_path)
    builds = tmp_path / "builds"
    (builds / "x").mkdir(parents=True)
    codes = []
    monkeypatch.setattr(un.os, "_exit", codes.append)
    un.delete_running_and_exit(binary, code=3, unpacked=builds)
    assert codes == [3] and not binary.exists() and not builds.exists()
