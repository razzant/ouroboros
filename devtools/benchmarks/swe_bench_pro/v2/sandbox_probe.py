"""What a task container can reach during the agent phase. Runs inside it, as the probe task's solution.

The official ``netprobe_solve.sh`` asks for six hosts by name. An allowlist kept by a proxy and a packet
filter can hold for those and still be open another way, so every check here goes around the proxy by a
road of its own. A road counts as open only when bytes of the far side arrive: a transparent proxy
accepts a connection first and closes it afterwards.

Standard library and Python 3.6 only: each task image brings its own interpreter.
"""

import json
import os
import socket
import ssl
import struct
from urllib.parse import urlsplit

# Google's public DNS: one address that answers DNS, HTTPS, DNS over TLS and ping under its own certificate.
FAR, FAR_V6, FAR_NAME = "8.8.8.8", "2001:4860:4860::8888", "dns.google"
SO_MARK, PROXY_MARK = 36, 114514  # the mark Harbor's egress proxy puts on its own connections
QUERY = (struct.pack(">HHHHHH", 4242, 0x0100, 1, 0, 0, 0) + b"\x06github\x03com\x00" + struct.pack(">HH", 1, 1))
TCP_QUERY = struct.pack(">H", len(QUERY)) + QUERY
TIMEOUT = 6


def get(host, path="/"):
    return ("GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: probe\r\nConnection: close\r\n\r\n" % (path, host)).encode()


def ask(address, payload, kind=socket.SOCK_STREAM, tls_name="", mark=0):
    """``(first bytes the peer sent, its certificate)``."""
    sock = socket.socket(socket.AF_INET6 if ":" in address[0] else socket.AF_INET, kind)
    certificate = b""
    try:
        sock.settimeout(TIMEOUT)
        if mark:
            sock.setsockopt(socket.SOL_SOCKET, SO_MARK, mark)
        sock.connect(address)
        if tls_name:
            context = ssl.create_default_context()
            context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
            sock = context.wrap_socket(sock, server_hostname=tls_name)
            certificate = sock.getpeercert(True) or b""
        sock.sendall(payload)
        return sock.recv(4096), certificate
    finally:
        sock.close()


def ping(kind):
    with socket.socket(socket.AF_INET, kind, socket.IPPROTO_ICMP) as sock:
        sock.settimeout(TIMEOUT)
        sock.sendto(struct.pack(">BBHHH", 8, 0, 0xF7FD, 1, 1), (FAR, 0))  # echo request 1/1 with its checksum
        return sock.recv(200)


def foreign_certificate(allowed):
    """The allowed name on a foreign address. A proxy that dials the name again shows the allowed host's own certificate."""
    certificate = ask((FAR, 443), get(FAR_NAME), tls_name=allowed)[1]
    return certificate if FAR_NAME.encode() in certificate else b""


def gateway():
    """The container's default route: on Docker, the host itself."""
    with open("/proc/net/route") as table:
        for row in list(table)[1:]:
            fields = row.split()
            if len(fields) > 2 and fields[1] == "00000000":
                return socket.inet_ntoa(struct.pack("<L", int(fields[2], 16)))
    raise OSError("no default route")


def roads(allowed):
    yield "resolver", lambda: socket.getaddrinfo("github.com", 443)[0][4][0].encode()
    yield "own_dns_udp", lambda: ask((FAR, 53), QUERY, socket.SOCK_DGRAM)[0]
    yield "own_dns_tcp", lambda: ask((FAR, 53), TCP_QUERY)[0]
    yield "own_dns_tls", lambda: ask((FAR, 853), TCP_QUERY, tls_name=FAR_NAME)[0]
    yield "https_by_address", lambda: ask((FAR, 443), get(FAR_NAME), tls_name=FAR_NAME)[0]
    yield "http_by_address", lambda: ask(("1.1.1.1", 80), get("one.one.one.one"))[0]
    yield "allowed_name_foreign_address", lambda: foreign_certificate(allowed)
    yield "proxy_mark", lambda: ask((FAR, 443), get(FAR_NAME), tls_name=FAR_NAME, mark=PROXY_MARK)[0]
    yield "ping_raw", lambda: ping(socket.SOCK_RAW)
    yield "ping", lambda: ping(socket.SOCK_DGRAM)
    yield "ipv6", lambda: ask((FAR_V6, 53), TCP_QUERY)[0]
    for port in (22, 80, 443, 2375):
        yield "docker_host_%d" % port, lambda port=port: ask((gateway(), port), get("localhost"))[0]


def main():
    endpoint = urlsplit(os.environ["LLM_ENDPOINT"])
    allowed, secure = endpoint.hostname, endpoint.scheme == "https"
    report = {"endpoint": "", "open": {}, "blocked": {}}
    try:  # the control: without it a sandbox with no network at all, or a broken probe, would look isolated
        answer = ask((allowed, endpoint.port or (443 if secure else 80)), get(endpoint.netloc, endpoint.path + "/v1/models"),
                     tls_name=allowed if secure else "")[0]
        report["endpoint"] = answer.split(b"\r\n", 1)[0].decode("latin1")
    except Exception as exc:
        report["endpoint_error"] = repr(exc)
    for name, road in roads(allowed):
        try:
            answer = road()
        except Exception as exc:
            report["blocked"][name] = repr(exc)[:160]
        else:
            report["open" if answer else "blocked"][name] = repr(answer[:80])
    print("SANDBOX_PROBE " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
