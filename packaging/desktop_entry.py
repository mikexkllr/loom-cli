"""Entry point of Loom.app.

Opened from the Dock it shows the window. Its engines are this same executable
started with arguments, so with any it is the CLI.
"""

import sys

if __name__ == "__main__":
    if len(sys.argv) > 1:
        from loom.cli.main import run

        run()
    else:
        from loom.desktop.app import AlreadyOpen, run as open_window

        try:
            open_window()
        except AlreadyOpen:
            pass  # macOS brings the open window to the front itself
