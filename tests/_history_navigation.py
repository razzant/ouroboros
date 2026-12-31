"""Read a chat history page and check the exact row selected by its address."""

import asyncio
import json
from types import SimpleNamespace

from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.history_contracts import ChatHistoryResponse
from ouroboros.gateway.schema import validate_ingress


def _read(root, **params):
    query = {"chat_id": "1", **{key: str(value) for key, value in params.items()}}
    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params=query)))
    return response.status_code, json.loads(response.body)


def _found(root, address, chat_id=1):
    status, page = _read(root, chat_id=chat_id, around=address, n_human=8, n_progress=8)
    assert status == 200, page
    assert not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
    assert page["anchor"]["state"] == "found", page
    assert page["anchor"]["row_address"] == address
    assert page["anchor"]["chat_id"] == chat_id
    row = next(row for row in page["messages"] if row.get("row_address") == address)
    assert row["history_id"] == page["anchor"]["history_id"]
    return page
