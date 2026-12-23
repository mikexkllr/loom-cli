"""One file that unpacks itself once, instead of on every start.

PyInstaller's own one-file mode unpacks to a new temporary folder each time. macOS
checks every library it sees for the first time, about 0.1 s each, and there are 90
of them: 7 s before `loom` did anything. This wraps the folder build in a shell
script with the folder as its tail. The first start unpacks it, the next ones run it
from there, and install.sh and `loom update` still handle a single file.
"""

import hashlib
import io
import tarfile
from pathlib import Path

# loom.core.update.unpacked_dir() names the same folder. Not plain "loom": the file
# system ignores case, and the Loom screen recorder has a folder of that name.
SCRIPT = """#!/bin/sh
# loom-unpack-once
case $0 in */*) self=$0 ;; *) self=$(command -v -- "$0") ;; esac
case $self in /*) ;; *) self=$PWD/$self ;; esac
unpack() { tail -c +@OFFSET@ "$self" | tar -xzf - -C "$1"; }
builds="${HOME:-/nonexistent}/Library/Application Support/loom-cli/builds"
dir="$builds/@ID@"
if [ ! -x "$dir/loom" ]; then
    new="$dir.$$"
    if mkdir -p "$new" 2>/dev/null && unpack "$new"; then
        mv "$new" "$dir" 2>/dev/null
        rm -rf "$new" "$dir/@ID@.$$"
        find "$builds" -mindepth 1 -maxdepth 1 -type d -mtime +2 ! -name @ID@ -exec rm -rf {} +
    else
        rm -rf "$new" 2>/dev/null
        new=$(mktemp -d) && unpack "$new" || { echo "loom: could not unpack to $dir or a temporary folder" >&2; exit 1; }
        printf %s "$self" > "$new/launcher"
        "$new/loom" "$@"
        code=$?
        rm -rf "$new"
        exit $code
    fi
fi
[ "$(cat "$dir/launcher" 2>/dev/null)" = "$self" ] || printf %s "$self" > "$dir/launcher"
touch "$dir"
exec "$dir/loom" "$@"
"""


def build(folder: Path, out: Path) -> None:
    """Write `folder`, which holds the executable `loom`, as the single file `out`."""
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as tar:
        for path in sorted(folder.iterdir()):
            tar.add(path, arcname=path.name)
    payload = packed.getvalue()
    script = SCRIPT.replace("@ID@", hashlib.sha256(payload).hexdigest()[:16])
    # The offset is part of the script whose length it depends on: padded to a
    # fixed width, with spaces because `tail` on macOS reads leading zeros as octal.
    offset = len(script.replace("@OFFSET@", "0" * 8).encode()) + 1
    out.write_bytes(script.replace("@OFFSET@", f"{offset:<8d}").encode() + payload)
    out.chmod(0o755)
