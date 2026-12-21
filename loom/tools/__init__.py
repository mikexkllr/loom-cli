"""Additional tools that deepagents does not provide out of the box.

Filesystem, shell, and todo tools are supplied by deepagents'
``FilesystemMiddleware`` and ``TodoListMiddleware``; Loom only defines the
``web_search`` and ``web_fetch`` tools here.
"""

from loom.tools.fetch import web_fetch
from loom.tools.search import web_search

__all__ = ["web_fetch", "web_search"]
