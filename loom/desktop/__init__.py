"""Loom AI Desktop: the same engine as the CLI, in a window.

* :mod:`loom.desktop.engine` — one conversation in one process. A
  :class:`~loom.ui.repl.Session` that emits events instead of drawing a weave,
  spoken to in JSON lines.
* :mod:`loom.desktop.store` — what the app remembers: chats and transcripts.
* :mod:`loom.desktop.server` — the host: starts engines, serves the page and
  its API on the loopback interface.
* :mod:`loom.desktop.app` — the native window.

One process per conversation because a Session's sandbox root, approval mode
and confirm callback are process-wide (see loom.middleware.policy): two chats
in one process would share them.
"""
