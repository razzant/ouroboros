"""What the virtual machine may reach while an agent drives it.

The pinned setup opens public pages and installs packages. Before the first prediction, close even existing
guest-originated connections. The guest can only reply to the harness and use its own loopback services.

The rules live in the official Docker image's own network namespace, where the guest is routed through the
``dockerbridge`` device. Whether they hold is not assumed: before the agent starts, the guest itself tries.
"""

from __future__ import annotations

from typing import Any

IMAGE = "happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9"
SETUP, OFFLINE = "setup-web", "offline"
POLICIES = (SETUP, OFFLINE)

_CHAIN, _GUEST_SIDE = "OSHARM", "dockerbridge"
_NOT_PUBLIC = ("0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
               "192.168.0.0/16", "198.18.0.0/15", "224.0.0.0/4", "240.0.0.0/4")
# "administratively prohibited": a program in the guest fails at once instead of waiting, and the probe can
# tell a filtered address from a live host that refuses a port.
_REFUSE = ("-j", "REJECT", "--reject-with", "icmp-admin-prohibited")

# Run in the guest behind the official controller's one-line prefix, so it opens with a simple statement.
_PROBE = """import json, socket
def reach(family, host, port):
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(5)
            s.connect((host, port))
        return 'open'
    except ConnectionRefusedError:
        return 'refused'
    except OSError:
        return 'blocked'
seen = {}
for key, (host, port) in TARGETS.items():
    seen[key] = reach(socket.AF_INET6 if ':' in host else socket.AF_INET, host, port)
print(json.dumps(seen))"""
_TARGETS = {
    "web": ("1.1.1.1", 443),
    "other_port": ("1.1.1.1", 853),  # answers from any open network
    "mail": ("1.1.1.1", 465),
    "metadata": ("169.254.169.254", 80),
    "ipv6": ("2606:4700:4700::1111", 443),
}


def container_rules(policy: str) -> list[list[str]]:
    """Only controller-initiated TCP sessions can survive the transition to the agent."""
    rules = [
        ["ip", "link", "show", _GUEST_SIDE],
        ["iptables", "-N", _CHAIN],
        ["iptables", "-A", _CHAIN, "-p", "tcp", "-m", "conntrack", "--ctstate", "ESTABLISHED",
         "--ctdir", "REPLY", "-j", "RETURN"],
    ]
    if policy == SETUP:
        rules.extend([
            ["iptables", "-A", _CHAIN, "-d", ",".join(_NOT_PUBLIC), *_REFUSE],
            ["iptables", "-A", _CHAIN, "-p", "tcp", "-m", "multiport", "--dports", "80,443", "-j", "RETURN"],
        ])
    rules.extend([
        ["iptables", "-A", _CHAIN, *_REFUSE],
        ["iptables", "-I", "FORWARD", "1", "-i", _GUEST_SIDE, "-j", _CHAIN],
    ])
    if policy == OFFLINE:
        rules.append(["iptables", "-I", "INPUT", "1", "-i", _GUEST_SIDE, *_REFUSE])
    return rules


def requirements(policy: str, *, docker: bool) -> dict[str, Any]:
    """The machine's network as the official process applies and checks it (``official_entry.py``).

    A VMware operator must isolate the network before boot. Both providers must pass the offline checks."""
    targets = dict(_TARGETS)
    if docker:
        targets.update(host=("HOST_ADDRESS", 1), dns=("20.20.20.1", 53))
    expected = dict.fromkeys(targets, "blocked")
    seal = [["iptables", "-I", _CHAIN, "2", *_REFUSE],
            ["iptables", "-I", "INPUT", "1", "-i", _GUEST_SIDE, *_REFUSE]]
    return {"policy": policy, "rules": container_rules(policy) if docker else [],
            "seal": seal if docker and policy == SETUP else [],
            "probe": _PROBE.replace("TARGETS", repr(targets)), "expected": expected}
