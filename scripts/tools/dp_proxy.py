#!/usr/bin/env python3
"""Stdlib-only async least-inflight streaming reverse proxy for vLLM backends."""
import argparse, asyncio, contextlib, json, logging, signal, sys
from http import HTTPStatus

LOG = logging.getLogger("dp_proxy")
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade"}

class Backend:
    def __init__(self, host, port):
        self.host, self.port, self.inflight = host, port, 0
        self.name = f"{host}:{port}"

class Pool:
    def __init__(self, backends):
        self.backends, self.rr = backends, 0
    def pick(self, exclude):
        cands = [b for b in self.backends if b.name not in exclude]
        if not cands: return None
        mn = min(b.inflight for b in cands)
        n = len(self.backends)
        for _ in range(n):
            self.rr = (self.rr + 1) % n
            b = self.backends[self.rr]
            if b.name not in exclude and b.inflight == mn:
                return b
        return cands[0]

def parse_headers(raw):
    lines = raw.split(b"\r\n")
    first = lines[0].decode("latin1")
    hdrs = []
    for line in lines[1:]:
        if not line: continue
        k, sep, v = line.partition(b":")
        if not sep: raise ValueError("bad header")
        hdrs.append((k.decode("latin1").strip(), v.decode("latin1").strip()))
    return first, hdrs

def get_hdr(hdrs, name):
    return [v for k, v in hdrs if k.lower() == name.lower()]

async def read_chunked(reader, timeout):
    out = bytearray()
    while True:
        line = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout)
        size = int(line.split(b";",1)[0].strip(), 16)
        if size == 0:
            while True:
                tr = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout)
                if tr == b"\r\n": return bytes(out)
        chunk = await asyncio.wait_for(reader.readexactly(size + 2), timeout)
        out.extend(chunk[:-2])

async def read_request(reader, timeout):
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout)
    start, hdrs = parse_headers(head)
    parts = start.split(" ")
    if len(parts) != 3: raise ValueError("bad request line")
    method, path, _ = parts
    te = get_hdr(hdrs, "transfer-encoding")
    cl = get_hdr(hdrs, "content-length")
    if te and "chunked" in te[0].lower():
        body = await read_chunked(reader, timeout)
    elif cl:
        n = int(cl[0])
        body = await asyncio.wait_for(reader.readexactly(n), timeout) if n else b""
    else:
        body = b""
    return method, path, hdrs, body

def build_upstream(method, path, hdrs, body, b):
    lines = [f"{method} {path} HTTP/1.1".encode("latin1")]
    for k, v in hdrs:
        if k.lower() in HOP or k.lower() in ("host", "content-length", "transfer-encoding", "expect"):
            continue
        lines.append(f"{k}: {v}".encode("latin1"))
    lines.append(f"Host: {b.host}:{b.port}".encode("latin1"))
    if body or method.upper() in ("POST", "PUT", "PATCH"):
        lines.append(f"Content-Length: {len(body)}".encode("ascii"))
    lines.append(b"Connection: close")
    return b"\r\n".join(lines) + b"\r\n\r\n" + body

def build_response(status_line, hdrs, b):
    lines = [status_line.encode("latin1")]
    for k, v in hdrs:
        if k.lower() in HOP:
            continue
        lines.append(f"{k}: {v}".encode("latin1"))
    lines.append(f"X-DP-Backend: {b.name}".encode("ascii"))
    lines.append(b"Connection: close")
    return b"\r\n".join(lines) + b"\r\n\r\n"

async def send_json(writer, status, obj):
    body = json.dumps(obj, separators=(",", ":")).encode()
    phrase = HTTPStatus(status).phrase
    head = (f"HTTP/1.1 {status} {phrase}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
    writer.write(head + body)
    with contextlib.suppress(Exception):
        await writer.drain()

async def handle(reader, writer, pool, args):
    try:
        try:
            method, path, hdrs, body = await read_request(reader, args.client_timeout)
        except Exception as e:
            await send_json(writer, 400, {"error": {"message": f"bad request: {e}", "type": "bad_request"}})
            return
        if path.split("?",1)[0] == "/ready":
            await send_json(writer, 200, {"status": "ok", "backends": [{"name": b.name, "inflight": b.inflight} for b in pool.backends]})
            return
        last_err = "no backend"
        tried = set()
        headers_sent = False
        for _ in range(len(pool.backends)):
            b = pool.pick(tried)
            if b is None: break
            tried.add(b.name)
            b.inflight += 1
            uw = None
            try:
                ur, uw = await asyncio.wait_for(asyncio.open_connection(b.host, b.port, limit=65536), args.connect_timeout)
                uw.write(build_upstream(method, path, hdrs, body, b))
                await uw.drain()
                raw_head = await asyncio.wait_for(ur.readuntil(b"\r\n\r\n"), args.upstream_timeout)
                status_line, rh = parse_headers(raw_head)
                parts = status_line.split(None, 2)
                status = int(parts[1])
                writer.write(build_response(status_line, rh, b))
                await writer.drain()
                headers_sent = True
                while True:
                    chunk = await asyncio.wait_for(ur.read(65536), args.stream_idle_timeout)
                    if not chunk: break
                    writer.write(chunk)
                    await writer.drain()
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                last_err = f"{b.name}: {type(e).__name__}: {e}"
                LOG.warning("backend %s failed %s %s: %s", b.name, method, path, last_err)
                if headers_sent: return
            finally:
                b.inflight -= 1
                if uw is not None:
                    with contextlib.suppress(Exception):
                        uw.close(); await uw.wait_closed()
        if not headers_sent:
            await send_json(writer, 502, {"error": {"message": last_err, "type": "proxy_error"}})
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        pass
    except Exception:
        LOG.exception("handler error")
    finally:
        with contextlib.suppress(Exception):
            writer.close(); await writer.wait_closed()

async def run(args):
    backends = []
    for item in args.backends.split(","):
        host, port = item.strip().rsplit(":",1)
        backends.append(Backend(host, int(port)))
    pool = Pool(backends)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    server = await asyncio.start_server(lambda r,w: asyncio.create_task(handle(r,w,pool,args)), args.host, args.port, reuse_address=True, backlog=256)
    LOG.info("listening %s:%s backends=%s", args.host, args.port, [b.name for b in backends])
    try:
        await stop.wait()
    finally:
        server.close()
        await server.wait_closed()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--backends", default="127.0.0.1:8001,127.0.0.1:8002")
    p.add_argument("--connect-timeout", type=float, default=5.0)
    p.add_argument("--upstream-timeout", type=float, default=600.0)
    p.add_argument("--stream-idle-timeout", type=float, default=300.0)
    p.add_argument("--client-timeout", type=float, default=30.0)
    p.add_argument("--log-level", default="info")
    args = p.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run(args))

if __name__ == "__main__":
    main()
