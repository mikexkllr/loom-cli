"""Host-rewriting proxy so Docker task containers can reach a host Splash server.

Splash answers only requests whose Host header is localhost; from a container
the host is ``host.docker.internal``, which gets a 403 ("restart the server
with --allowed-host"). Rather than restart the user's server, run this next to
it: it listens on 127.0.0.1:<listen> and forwards to 127.0.0.1:<target> with
the Host rewritten, one request per connection, streaming bodies untouched.

    python3 evals/splash_proxy.py 18001 18000   # listen, Splash's port

The ``*-local`` configs in tbench.py reach it at
``http://host.docker.internal:18001`` (``LOOM_EVAL_SPLASH_PROXY`` overrides).
"""

import asyncio
import sys

LISTEN_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18001
TARGET = ("127.0.0.1", int(sys.argv[2]) if len(sys.argv) > 2 else 18000)
HOST = f"{TARGET[0]}:{TARGET[1]}".encode()


async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def handle(cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
    try:
        head = await cr.readuntil(b"\r\n\r\n")
    except Exception:
        cw.close()
        return
    lines = head[:-4].split(b"\r\n")
    out = [lines[0]]
    for line in lines[1:]:
        k = line.split(b":", 1)[0].strip().lower()
        if k in (b"host", b"connection", b"origin"):
            continue
        out.append(line)
    out += [b"Host: " + HOST, b"Connection: close"]
    try:
        sr, sw = await asyncio.open_connection(*TARGET)
    except OSError:
        cw.close()
        return
    sw.write(b"\r\n".join(out) + b"\r\n\r\n")
    await sw.drain()
    await asyncio.gather(pipe(cr, sw), pipe(sr, cw))


async def main() -> None:
    server = await asyncio.start_server(handle, "127.0.0.1", LISTEN_PORT)
    print(f"proxy :{LISTEN_PORT} -> {TARGET}", flush=True)
    async with server:
        await server.serve_forever()


asyncio.run(main())
