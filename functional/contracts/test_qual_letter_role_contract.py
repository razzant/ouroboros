"""Business-rule contract: a letter role cannot open the owner panel.

Provided by the QA repository; the workflow copies it into the product checkout's ``tests/``. Purely in process: the
role is synthetic, the key check is replaced by that role, and the owner panel is a fake handler that only counts its
calls. No server, socket or real panel is involved.
"""
import asyncio
import json
from types import SimpleNamespace

LETTER_ROLE = {
    "kind": "peer", "link_id": "synthetic-link", "place_id": "synthetic-place", "admission": (1, "url", ""),
    "peer_label": "Synthetic letter role", "peer_install_id": "synthetic-peer", "own_install_id": "synthetic-own",
    "code_confirmed": True,
}
OWNER_PANEL = (("GET", "/"), ("GET", "/api/settings"), ("POST", "/api/settings"))


def test_a_letter_role_cannot_open_the_owner_panel(tmp_path, monkeypatch):
    from ouroboros import peer_letters, peer_links
    from ouroboros.server_auth import NetworkAuthGate

    monkeypatch.setattr(peer_links, "authenticate", lambda root, presented: dict(LETTER_ROLE))
    refusals = []
    monkeypatch.setattr(peer_letters, "audit", lambda root, kind, **fields: refusals.append(fields["refusal_code"]))
    reached = []

    async def owner_panel(scope, receive, send):
        reached.append((scope["method"], scope["path"], (scope.get("ouroboros_caller") or {}).get("kind")))

    owner_panel.state = SimpleNamespace(drive_root=tmp_path)
    gate = NetworkAuthGate(owner_panel)

    def ask(method, path):
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
                 "scheme": "http", "server": ("127.0.0.1", 8765), "client": ("127.0.0.1", 50000),
                 "headers": [(b"host", b"127.0.0.1:8765"), (b"x-ouroboros-link", b"synthetic-link.synthetic")]}
        asyncio.run(gate(scope, receive, send))
        return sent

    for method, path in OWNER_PANEL:
        sent = ask(method, path)
        assert sent[0]["status"] == 403, (method, path)
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        assert json.loads(body)["refusal_code"] == "peer_route_forbidden", (method, path)
    assert reached == [], "the owner panel handler was called for a letter role"
    assert refusals == ["peer_route_forbidden"], "only the refused write is recorded"

    # The same role on its own route does reach the handler, so the refusals above are the route rule at work.
    assert ask("GET", "/api/letters/synthetic-letter") == []
    assert reached == [("GET", "/api/letters/synthetic-letter", "peer")]
