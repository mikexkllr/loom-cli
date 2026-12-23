"""The desktop page's scripts, tested in node: see tests/web/*.test.mjs.

They run against a small DOM of their own (tests/web/dom.mjs), so this needs
node and nothing from npm. Without node the tests are skipped.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parent / "web"
NODE = shutil.which("node")


def _node_major() -> int:
    if NODE is None:
        return 0
    out = subprocess.run([NODE, "--version"], capture_output=True, text=True, timeout=30).stdout
    return int(out.strip().lstrip("v").split(".")[0] or 0)


@pytest.mark.skipif(_node_major() < 20, reason="needs node 20 or newer")
@pytest.mark.parametrize("file", sorted(WEB.glob("*.test.mjs")), ids=lambda p: p.name.removesuffix(".test.mjs"))
def test_web(file: Path) -> None:
    # Set by a surrounding node, either would change how the tests run or report.
    env = {k: v for k, v in os.environ.items() if k not in ("NODE_OPTIONS", "NODE_TEST_CONTEXT")}
    run = subprocess.run(
        [NODE, "--test", "--test-reporter=spec", str(file)],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=60,
    )
    if run.returncode:
        pytest.fail(f"node --test {file.name}\n{run.stdout}{run.stderr}", pytrace=False)
