"""The HTTP entries of ``GET /api/contract`` and the check that an answer is one its entry binds, shared by every
suite that holds a real endpoint's answer to the contract; ``tests/test_client_contract_bindings.py`` binds the routes.
"""
from __future__ import annotations

import typing

from ouroboros.gateway.schema import contract_document, contract_typed_dict, validate_ingress

DOCUMENT = contract_document()
BY_TOKEN = {f"{entry['method']} {entry['path']}": entry for entry in DOCUMENT["http"]}


def declared(name: str) -> set:
    return set(typing.get_type_hints(contract_typed_dict(name), include_extras=True))


def assert_bound(token: str, response, *, closed: bool = True) -> str:
    """The shape name the answer matched; fails when the status or the body is not the contract's."""
    entry = BY_TOKEN[token]
    status = str(response.status_code)
    assert status in entry["responses"], f"{token} answered {status}; its contract lists {sorted(entry['responses'])}"
    names = entry["responses"][status]["schemas"]
    if not names:
        return entry["responses"][status]["content_type"]
    payload = response.json()
    failures = []
    for name in names:
        errors = validate_ingress(payload, contract_typed_dict(name))
        extra = (set(payload) - declared(name)) if closed and status.startswith("2") else set()
        if not errors and not extra:
            return name
        failures.append((name, errors[:4], sorted(extra)))
    raise AssertionError(f"{token} {status} matches none of its shapes: {failures}\n{payload}")
