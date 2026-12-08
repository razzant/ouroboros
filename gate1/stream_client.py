#!/usr/bin/env python3
"""Gate 1 (P10): client side of the door exchanges, through httpx 0.28.1 / httpcore 1.0.9 with a custom
network backend installed by swapping httpx's private pool (as ouroboros/peer_win_endpoint.py does).

  stream_client.py --target (UDS-PATH | HOST:PORT) --mode plain|tls-plan|tls-cafile|tls-pin --flavor sync|async
                   --runs N --out FILE [--cert PEM] [--pin HEX] [--wrong-cert PEM] [--wrong-pin HEX]
                   [--wrong-runs N] [--expect-listener-pid PID] [--body-mib 1]

Every URL is http(s)://peer.localhost (the product's base URL); the backend ignores it and connects to --target.
plain       every run opens one connection; the backend writes a raw POST /api/letters/door-hello on it and
            reads the response exactly (head <= 4096 bytes, Content-Length <= 1024, no surplus byte), then
            httpcore sends POST /api/letters/echo-sha (1 MiB) on the same stream.
tls-plan    the planned v3 client context (PLAN-INBOUND.md §2.1): TLS 1.3 minimum, CERT_REQUIRED,
            check_hostname on, --cert loaded as cadata and the only trust anchor. GET /api/letters/hello and
            POST echo-sha on one kept-alive connection per run.
tls-cafile  comparison: TLS 1.3, trusts exactly --cert (cafile), check_hostname off.
tls-pin     comparison: TLS 1.3, verify_mode CERT_NONE, then the backend compares the SHA-256 of the presented
            certificate with --pin before httpcore may write anything.
Wrong-certificate attempts trust --wrong-cert (or expect --wrong-pin) and must fail before any HTTP byte is
written. --expect-listener-pid (Windows, TCP) also checks the product's ownership rule on every
connection: the server-side row of this connection and every listener on the port belong to that PID.
Prints one JSON summary and writes it to --out.
"""
import argparse
import asyncio
import hashlib
import json
import os
import ssl
import sys
import time
import traceback

import httpcore
import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import g1win  # Windows only (ownership check)
except Exception:
    g1win = None

MIB = 1 << 20


class Target:
    def __init__(self, text: str):
        self.uds = text if text.startswith("/") else None
        self.host, self.port = (None, None)
        if self.uds is None:
            host, _, port = text.rpartition(":")
            self.host, self.port = host, int(port)


class Conn:
    """Bookkeeping of one connection opened by the backend."""

    def __init__(self, pin=None):
        self.pin = pin
        self.plain_bytes_written = 0
        self.tls_app_bytes_written = 0
        self.start_tls_calls = 0
        self.tls = None
        self.failed_in = None
        self.error = None
        self.hello = None
        self.leftover = None
        self.owner = None

    def facts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "pin"}


class RunState:
    def __init__(self, args, pin):
        self.args, self.pin, self.conns = args, pin, []

    def new_conn(self) -> Conn:
        c = Conn(self.pin)
        self.conns.append(c)
        return c


BEARER = ""  # --bearer: a synthetic link secret sent as X-Ouroboros-Link on every request (relay/squat witness)


def link_headers():
    return {"X-Ouroboros-Link": BEARER} if BEARER else None


def hello_request(nonce: str) -> bytes:
    body = json.dumps({"hello": "gate1", "nonce": nonce}).encode()
    link = b"X-Ouroboros-Link: %s\r\n" % BEARER.encode("ascii") if BEARER else b""
    return (b"POST /api/letters/door-hello HTTP/1.1\r\nHost: peer.localhost\r\nContent-Type: application/json\r\n"
            b"%sContent-Length: %d\r\n\r\n%s" % (link, len(body), body))


def parse_head(head: bytes):
    lines = head.split(b"\r\n")
    status, length = int(lines[0].split()[1]), None
    for line in lines[1:]:
        key, _, value = line.partition(b":")
        key = key.strip().lower()
        if key == b"content-length":
            length = int(value.strip())
        elif key == b"transfer-encoding":
            raise ValueError("hello response is chunked")
    return status, length


def finish_hello(buf: bytes, read_more):
    head, _, rest = buf.partition(b"\r\n\r\n")
    status, length = parse_head(head)
    if length is None or length > 1024:
        raise ValueError(f"hello response Content-Length {length}")
    return head, status, length, rest


def tls_facts(obj) -> dict:
    if obj is None:
        return {"error": "no ssl_object"}
    der = obj.getpeercert(True)  # positional: httpcore's sync stream hands out the raw _ssl._SSLSocket
    cipher = obj.cipher()
    return {"version": obj.version(), "cipher": cipher[0] if cipher else None,
            "peer_sha256": hashlib.sha256(der).hexdigest() if der else None}


def owner_check(sock, port: int, expect_pid: int) -> dict:
    """The product's rule on one connection: the server-side ESTABLISHED row of this connection and every LISTEN
    row on the port belong to expect_pid. Combined table reads, retried 5,10,20,40,50 ms up to 0.25 s while the
    row is not visible yet (as platform_tcp_owner does)."""
    if g1win is None:
        return {"ok": None, "error": "g1win unavailable"}
    local = sock.getsockname()[1]
    t0 = time.monotonic()
    reads = 0
    for wait in (0.0, 0.005, 0.01, 0.02, 0.04, 0.05, 0.05, 0.05, 0.05):
        time.sleep(wait)
        reads += 1
        snap = g1win.tcp_snapshot()
        row = g1win.find_row(snap, "ESTABLISHED", lport=port, rport=local, raddr="127.0.0.1")
        if row is not None or time.monotonic() - t0 > 0.25:
            break
    pids = sorted({r["pid"] for r in g1win.listeners(snap, port)})
    return {"server_row_pid": row["pid"] if row else None, "listener_pids": pids, "reads": reads,
            "ms": round((time.monotonic() - t0) * 1000, 2),
            "ok": bool(row) and row["pid"] == expect_pid and pids == [expect_pid]}


def enforce_owner(state, conn) -> None:
    """--enforce-owner: refuse before TLS or any HTTP byte when the owner rule failed (the product's behaviour)."""
    if state.args.enforce_owner and conn.owner is not None and not conn.owner.get("ok"):
        conn.failed_in = "owner-check"
        raise httpcore.ConnectError(f"connection owner not verified: {conn.owner}")


# ----------------------------------------------------------------------------- sync

class SyncStream(httpcore.NetworkStream):
    def __init__(self, inner, conn: Conn, tls: bool = False):
        self.inner, self.conn, self.tls = inner, conn, tls

    def read(self, max_bytes, timeout=None):
        return self.inner.read(max_bytes, timeout)

    def write(self, buffer, timeout=None):
        if self.tls:
            self.conn.tls_app_bytes_written += len(buffer)
        else:
            self.conn.plain_bytes_written += len(buffer)
        self.inner.write(buffer, timeout)

    def close(self):
        self.inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.conn.start_tls_calls += 1
        try:
            tls = self.inner.start_tls(ssl_context, server_hostname, timeout)
        except Exception as e:
            self.conn.failed_in, self.conn.error = "tls-handshake", f"{type(e).__name__}: {e}"
            raise
        self.conn.tls = tls_facts(tls.get_extra_info("ssl_object"))
        if self.conn.pin and self.conn.tls.get("peer_sha256") != self.conn.pin:
            self.conn.failed_in = "pin-check-after-handshake"
            tls.close()
            raise httpcore.ConnectError("certificate pin mismatch")
        return SyncStream(tls, self.conn, tls=True)

    def get_extra_info(self, info):
        return self.inner.get_extra_info(info)


def hello_sync(stream: SyncStream, conn: Conn) -> None:
    nonce = os.urandom(8).hex()
    stream.write(hello_request(nonce), timeout=20)
    buf = b""
    while b"\r\n\r\n" not in buf:
        if len(buf) >= 4096:
            raise ValueError("hello response head exceeds 4096 bytes")
        chunk = stream.read(4096 - len(buf), timeout=20)
        if not chunk:
            raise ValueError("EOF before the hello response head")
        buf += chunk
    _, status, length, rest = finish_hello(buf, None)
    while len(rest) < length:
        chunk = stream.read(length - len(rest), timeout=20)
        if not chunk:
            raise ValueError("EOF inside the hello response body")
        rest += chunk
    body = json.loads(rest[:length])
    conn.leftover = len(rest) - length
    conn.hello = {"status": status, "conn": body.get("conn"), "nonce_ok": body.get("nonce") == nonce}


class SyncBackend(httpcore.NetworkBackend):
    def __init__(self, target: Target, state: RunState):
        self.inner, self.target, self.state = httpcore.SyncBackend(), target, state

    def _wrap(self, raw):
        conn = self.state.new_conn()
        stream = SyncStream(raw, conn)
        try:
            if self.state.args.expect_listener_pid and self.target.port:
                conn.owner = owner_check(raw.get_extra_info("socket"), self.target.port,
                                         self.state.args.expect_listener_pid)
                enforce_owner(self.state, conn)
            if self.state.args.mode == "plain":
                hello_sync(stream, conn)
        except BaseException as e:
            conn.failed_in = conn.failed_in or "hello"
            conn.error = conn.error or f"{type(e).__name__}: {e}"
            raw.close()
            raise
        return stream

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return self._wrap(self.inner.connect_tcp(self.target.host, self.target.port, timeout=timeout))

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return self._wrap(self.inner.connect_unix_socket(self.target.uds, timeout=timeout))

    def sleep(self, seconds):
        self.inner.sleep(seconds)


# ----------------------------------------------------------------------------- async

class AsyncStream(httpcore.AsyncNetworkStream):
    def __init__(self, inner, conn: Conn, tls: bool = False):
        self.inner, self.conn, self.tls = inner, conn, tls

    async def read(self, max_bytes, timeout=None):
        return await self.inner.read(max_bytes, timeout)

    async def write(self, buffer, timeout=None):
        if self.tls:
            self.conn.tls_app_bytes_written += len(buffer)
        else:
            self.conn.plain_bytes_written += len(buffer)
        await self.inner.write(buffer, timeout)

    async def aclose(self):
        await self.inner.aclose()

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.conn.start_tls_calls += 1
        try:
            tls = await self.inner.start_tls(ssl_context, server_hostname, timeout)
        except Exception as e:
            self.conn.failed_in, self.conn.error = "tls-handshake", f"{type(e).__name__}: {e}"
            raise
        self.conn.tls = tls_facts(tls.get_extra_info("ssl_object"))
        if self.conn.pin and self.conn.tls.get("peer_sha256") != self.conn.pin:
            self.conn.failed_in = "pin-check-after-handshake"
            await tls.aclose()
            raise httpcore.ConnectError("certificate pin mismatch")
        return AsyncStream(tls, self.conn, tls=True)

    def get_extra_info(self, info):
        return self.inner.get_extra_info(info)


async def hello_async(stream: AsyncStream, conn: Conn) -> None:
    nonce = os.urandom(8).hex()
    await stream.write(hello_request(nonce), timeout=20)
    buf = b""
    while b"\r\n\r\n" not in buf:
        if len(buf) >= 4096:
            raise ValueError("hello response head exceeds 4096 bytes")
        chunk = await stream.read(4096 - len(buf), timeout=20)
        if not chunk:
            raise ValueError("EOF before the hello response head")
        buf += chunk
    _, status, length, rest = finish_hello(buf, None)
    while len(rest) < length:
        chunk = await stream.read(length - len(rest), timeout=20)
        if not chunk:
            raise ValueError("EOF inside the hello response body")
        rest += chunk
    body = json.loads(rest[:length])
    conn.leftover = len(rest) - length
    conn.hello = {"status": status, "conn": body.get("conn"), "nonce_ok": body.get("nonce") == nonce}


class AsyncBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, target: Target, state: RunState):
        self.inner, self.target, self.state = httpcore.AnyIOBackend(), target, state

    async def _wrap(self, raw):
        conn = self.state.new_conn()
        stream = AsyncStream(raw, conn)
        try:
            if self.state.args.expect_listener_pid and self.target.port:
                conn.owner = await asyncio.to_thread(owner_check, raw.get_extra_info("socket"), self.target.port,
                                                     self.state.args.expect_listener_pid)
                enforce_owner(self.state, conn)
            if self.state.args.mode == "plain":
                await hello_async(stream, conn)
        except BaseException as e:
            conn.failed_in = conn.failed_in or "hello"
            conn.error = conn.error or f"{type(e).__name__}: {e}"
            await raw.aclose()
            raise
        return stream

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return await self._wrap(await self.inner.connect_tcp(self.target.host, self.target.port, timeout=timeout))

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return await self._wrap(await self.inner.connect_unix_socket(self.target.uds, timeout=timeout))

    async def sleep(self, seconds):
        await self.inner.sleep(seconds)


# ----------------------------------------------------------------------------- runs

def ssl_context(mode: str, cafile):
    if mode == "plain":
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if mode == "tls-plan":  # PLAN §2.1: the peer certificate as sole cadata anchor, hostname checked
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.check_hostname = True
        with open(cafile, encoding="ascii") as f:
            ctx.load_verify_locations(cadata=f.read())
        return ctx
    ctx.check_hostname = False
    if mode == "tls-cafile":
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cafile=cafile)
    else:
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def transport(sync: bool, ctx, target: Target, backend):
    """An httpx transport whose pool connects only through `backend` (the product's _swap_pool seam)."""
    keepalive = 0 if ctx is None else 1
    kw = {"limits": httpx.Limits(max_keepalive_connections=keepalive)}
    if ctx is not None:
        kw["verify"] = ctx
    if target.uds:
        kw["uds"] = target.uds
    t = httpx.HTTPTransport(**kw) if sync else httpx.AsyncHTTPTransport(**kw)
    pool_type = httpcore.ConnectionPool if sync else httpcore.AsyncConnectionPool
    old = getattr(t, "_pool", None)
    if type(old) is not pool_type:
        raise RuntimeError("httpx transport has no replaceable connection pool")
    t._pool = pool_type(ssl_context=ctx, max_keepalive_connections=keepalive, network_backend=backend,
                        uds=target.uds)
    return t, old


def url(ctx, path: str) -> str:
    return ("http" if ctx is None else "https") + "://peer.localhost" + path


def summarize_run(i, state, hello_conn, echo, body_sha, body_len, status, t0) -> dict:
    conns = state.conns
    first = conns[0] if conns else None
    echo_conn = echo.get("conn") if isinstance(echo, dict) else None
    return {"i": i, "status": status, "sha_ok": isinstance(echo, dict) and echo.get("sha256") == body_sha
            and echo.get("len") == body_len, "connects": len(conns), "hello_conn": hello_conn,
            "echo_conn": echo_conn, "same_conn": hello_conn is not None and hello_conn == echo_conn and len(conns) == 1,
            "tls": first.tls if first else None, "leftover": first.leftover if first else None,
            "owner": first.owner if first else None, "ms": round((time.monotonic() - t0) * 1000, 1)}


def run_sync(args, target, i, cafile, pin) -> dict:
    t0 = time.monotonic()
    state = RunState(args, pin)
    ctx = ssl_context(args.mode, cafile)
    t, old = transport(True, ctx, target, SyncBackend(target, state))
    old.close()
    body = os.urandom(int(args.body_mib * MIB))
    want = hashlib.sha256(body).hexdigest()
    with httpx.Client(transport=t, timeout=30.0, trust_env=False, headers=link_headers()) as client:
        hello_conn = None
        if ctx is not None:
            h = client.get(url(ctx, "/api/letters/hello"))
            hello_conn = h.json().get("conn")
        r = client.post(url(ctx, "/api/letters/echo-sha"), content=body)
        echo = r.json()
        if ctx is None and state.conns and state.conns[0].hello:
            hello_conn = state.conns[0].hello.get("conn")
        return summarize_run(i, state, hello_conn, echo, want, len(body), r.status_code, t0)


async def run_async(args, target, i, cafile, pin) -> dict:
    t0 = time.monotonic()
    state = RunState(args, pin)
    ctx = ssl_context(args.mode, cafile)
    t, old = transport(False, ctx, target, AsyncBackend(target, state))
    await old.aclose()
    body = os.urandom(int(args.body_mib * MIB))
    want = hashlib.sha256(body).hexdigest()
    async with httpx.AsyncClient(transport=t, timeout=30.0, trust_env=False, headers=link_headers()) as client:
        hello_conn = None
        if ctx is not None:
            h = await client.get(url(ctx, "/api/letters/hello"))
            hello_conn = h.json().get("conn")
        r = await client.post(url(ctx, "/api/letters/echo-sha"), content=body)
        echo = r.json()
        if ctx is None and state.conns and state.conns[0].hello:
            hello_conn = state.conns[0].hello.get("conn")
        return summarize_run(i, state, hello_conn, echo, want, len(body), r.status_code, t0)


def wrong_attempt_sync(args, target, cafile, pin) -> dict:
    state = RunState(args, pin)
    ctx = ssl_context(args.mode, cafile)
    t, old = transport(True, ctx, target, SyncBackend(target, state))
    old.close()
    out = {}
    try:
        with httpx.Client(transport=t, timeout=30.0, trust_env=False, headers=link_headers()) as client:
            r = client.get(url(ctx, "/api/letters/hello"))
            out["unexpected_status"] = r.status_code
    except Exception as e:
        out["exception"] = f"{type(e).__name__}: {e}"[:300]
    out["connects"] = len(state.conns)
    out["conns"] = [c.facts() for c in state.conns]
    out["http_bytes_written"] = sum(c.plain_bytes_written + c.tls_app_bytes_written for c in state.conns)
    return out


async def wrong_attempt_async(args, target, cafile, pin) -> dict:
    state = RunState(args, pin)
    ctx = ssl_context(args.mode, cafile)
    t, old = transport(False, ctx, target, AsyncBackend(target, state))
    await old.aclose()
    out = {}
    try:
        async with httpx.AsyncClient(transport=t, timeout=30.0, trust_env=False, headers=link_headers()) as client:
            r = await client.get(url(ctx, "/api/letters/hello"))
            out["unexpected_status"] = r.status_code
    except Exception as e:
        out["exception"] = f"{type(e).__name__}: {e}"[:300]
    out["connects"] = len(state.conns)
    out["conns"] = [c.facts() for c in state.conns]
    out["http_bytes_written"] = sum(c.plain_bytes_written + c.tls_app_bytes_written for c in state.conns)
    return out


def server_stats(args, target) -> dict:
    """Door counters through a correct connection of the same mode (it counts itself: one accept, one
    connection made, one request)."""
    class Stats:
        mode, expect_listener_pid = ("plain" if args.mode == "plain" else "tls"), None
    state = RunState(Stats, args.pin if args.mode == "tls-pin" else None)
    ctx = ssl_context(args.mode, args.cert)
    try:
        t, old = transport(True, ctx, target, SyncBackend(target, state))
        old.close()
        with httpx.Client(transport=t, timeout=30.0, trust_env=False, headers=link_headers()) as client:
            r = client.get(url(ctx, "/api/letters/stats"))
            data = r.json()
        return {"accepts": data.get("accepts"), "made": data.get("made"), "lost": data.get("lost"),
                "requests": len(data.get("requests") or []), "protocol": data.get("protocol"),
                "handshake_log": data.get("handshake_log"), "log_events": data.get("log_events")}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def delta(before: dict, after: dict) -> dict:
    out = {}
    for key in ("accepts", "made", "requests", "handshake_log"):
        if isinstance(before.get(key), int) and isinstance(after.get(key), int):
            out[key] = after[key] - before[key]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--mode", choices=("plain", "tls-plan", "tls-cafile", "tls-pin"), required=True)
    ap.add_argument("--flavor", choices=("sync", "async"), default="sync")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cert")
    ap.add_argument("--pin")
    ap.add_argument("--wrong-cert")
    ap.add_argument("--wrong-pin")
    ap.add_argument("--wrong-runs", type=int, default=0)
    ap.add_argument("--expect-listener-pid", type=int)
    ap.add_argument("--body-mib", type=float, default=1.0)
    ap.add_argument("--bearer", default="", help="synthetic X-Ouroboros-Link value (ASCII), never a real secret")
    ap.add_argument("--enforce-owner", action="store_true",
                    help="refuse a connection whose owner rule failed, before TLS or any HTTP byte")
    args = ap.parse_args()
    global BEARER
    BEARER = args.bearer
    target = Target(args.target)
    res = {"target": args.target, "mode": args.mode, "flavor": args.flavor, "runs_requested": args.runs,
           "versions": {"httpx": httpx.__version__, "httpcore": httpcore.__version__, "python": sys.version.split()[0],
                        "openssl": ssl.OPENSSL_VERSION}, "runs": [], "errors": []}
    pin = args.pin if args.mode == "tls-pin" else None
    try:
        res["server_before"] = server_stats(args, target)
        for i in range(args.runs):
            try:
                if args.flavor == "sync":
                    res["runs"].append(run_sync(args, target, i, args.cert, pin))
                else:
                    res["runs"].append(asyncio.run(run_async(args, target, i, args.cert, pin)))
            except Exception as e:
                res["errors"].append({"i": i, "error": f"{type(e).__name__}: {e}"[:400]})
        res["server_after_runs"] = server_stats(args, target)
        if args.wrong_runs and args.mode != "plain":
            wrong_cafile = args.wrong_cert if args.mode in ("tls-plan", "tls-cafile") else None
            wrong_pin = args.wrong_pin if args.mode == "tls-pin" else None
            attempts = []
            for _ in range(args.wrong_runs):
                if args.flavor == "sync":
                    attempts.append(wrong_attempt_sync(args, target, wrong_cafile, wrong_pin))
                else:
                    attempts.append(asyncio.run(wrong_attempt_async(args, target, wrong_cafile, wrong_pin)))
            res["wrong"] = attempts
            res["server_after_wrong"] = server_stats(args, target)
            res["server_delta_wrong"] = delta(res["server_after_runs"], res["server_after_wrong"])
        res["server_delta_runs"] = delta(res["server_before"], res["server_after_runs"])
    except Exception as e:
        res["fatal"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-2000:]
    runs = res["runs"]
    res["counts"] = {
        "runs_ok": sum(1 for r in runs if r["status"] == 200 and r["sha_ok"]),
        "same_conn": sum(1 for r in runs if r["same_conn"]),
        "single_connect": sum(1 for r in runs if r["connects"] == 1),
        "tls13": sum(1 for r in runs if (r.get("tls") or {}).get("version") == "TLSv1.3"),
        "leftover_zero": sum(1 for r in runs if r.get("leftover") == 0),
        "owner_ok": sum(1 for r in runs if (r.get("owner") or {}).get("ok")),
        "errors": len(res["errors"]),
    }
    text = json.dumps(res, default=str)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(json.dumps({"counts": res["counts"], "out": args.out, "fatal": res.get("fatal")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
