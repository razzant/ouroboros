"""Read one private library page or one document. Never accept a path or a raw blob reference."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import request_json_or
from ouroboros.server_auth import RECALL_PEER, is_loopback_host
from ouroboros.server_web import TELEGRAM_MINIAPP_HEADER

_HEADERS = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'}


def _problem(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({'error': message, 'code': code}, status_code=status, headers=_HEADERS)


def _selection(body: dict) -> bool:
    if not isinstance(body, dict) or body.get('acknowledged') is not True:
        return False
    if body.get('kind') not in ('context', 'memory'):
        return False
    fields = body.keys() - {'kind', 'acknowledged'}
    if 'id' in fields:
        return fields == {'id'} and isinstance(body['id'], str) and 0 < len(body['id']) <= 8192
    if 'group' in fields:
        if body['kind'] != 'memory' or body['group'] not in ('Core', 'People', 'Knowledge', 'Chronicle'):
            return False
        fields.remove('group')
    limits = {'query': 512, 'cursor': 4096}
    return fields <= limits.keys() and all(
        isinstance(body[key], str) and len(body[key]) <= limits[key] for key in fields)


def _read(drive: Path, body: dict) -> JSONResponse:
    from ouroboros import reader_context, reader_memory

    source = reader_context if body['kind'] == 'context' else reader_memory
    try:
        options = {key: body[key] for key in ('query', 'cursor', 'group') if key in body}
        result = source.read_item(drive, body['id']) if 'id' in body else source.list_items(drive, **options)
        return JSONResponse(result, headers=_HEADERS)
    except FileNotFoundError:
        return _problem(404, 'library_missing', 'This saved document is not available.')
    except ValueError:
        return _problem(400, 'library_selection', 'Select a document from a fresh list.')
    except (OSError, sqlite3.Error, RuntimeError):
        return _problem(503, 'library_unavailable', 'The library could not be read. Try again.')


def make_library_endpoint(data_dir: Path):
    async def library(request: Request) -> JSONResponse:
        # The outer peer stamp predates proxy rewriting. The Mini App bridge is itself local.
        if (request.scope.get(RECALL_PEER) is not True or TELEGRAM_MINIAPP_HEADER in request.headers
                or not is_loopback_host(request.url.hostname)):
            return _problem(403, 'library_local_only', 'Open this library directly on the computer running Ouroboros.')
        if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
            return _problem(400, 'library_selection', 'Send a JSON selection.')
        body = await request_json_or(request, None)
        if not _selection(body):
            return _problem(400, 'library_selection', 'Acknowledge the privacy notice and select a library.')
        return await asyncio.to_thread(_read, data_dir, body)

    return library
