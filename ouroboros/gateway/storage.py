"""Dashboard Storage routes over the one ``ouroboros.storage.count`` owner of this server and the one
``ouroboros.storage_free.free`` owner of the Temporary space tray. Every owner call runs in the threadpool:
an owner's lock can be held across a disk read, and this event loop also carries a browser Panic."""

from __future__ import annotations

import pathlib
from typing import Any, List, Optional

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros import storage, storage_free

_NO_STORE = {"Cache-Control": "no-store"}


def storage_routes(data_dir: pathlib.Path, *, repo_dir: Optional[Any] = None,
                   owner: Optional[storage.StorageCounter] = None,
                   free_owner: Optional[storage_free.FreeSpace] = None) -> List[Route]:
    counter = owner or storage.count
    tray = free_owner or storage_free.free

    def repo() -> pathlib.Path:
        if repo_dir is not None:
            return pathlib.Path(repo_dir)
        from ouroboros.config import REPO_DIR

        return pathlib.Path(REPO_DIR)

    async def api_storage(request: Request) -> JSONResponse:
        """Passive: the saved count, the running count's progress, fresh free space; never
        walks, never writes. ``?count=<finished_at>`` omits a count the client already holds."""
        token = request.query_params.get("count") or None
        return JSONResponse(await run_in_threadpool(counter.projection, data_dir, count_token=token, free=tray),
                            headers=_NO_STORE)

    async def answer(**extra: Any) -> JSONResponse:
        projection = await run_in_threadpool(counter.projection, data_dir, free=tray)
        return JSONResponse({**projection, **extra}, status_code=202, headers=_NO_STORE)

    async def body_of(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:
            body = None
        return body if isinstance(body, dict) else {}

    async def api_storage_measure(_request: Request) -> JSONResponse:
        """Start one complete count in the child, or join the running one; the body is ignored."""
        return await answer(started=await run_in_threadpool(counter.start, data_dir, repo()))

    async def api_storage_measure_cancel(_request: Request) -> JSONResponse:
        """Kill the running count; the saved count stays. Nothing running answers the same way."""
        await run_in_threadpool(counter.cancel)
        return await answer()

    async def api_storage_free_preview(_request: Request) -> JSONResponse:
        """List, without side effects, what the app's own retirers would remove now, ready without sizes; a second
        preview joins the running one and nothing starts while a count or a run runs."""
        return await answer(started=await run_in_threadpool(tray.preview, data_dir, repo()))

    async def api_storage_free_measure(request: Request) -> JSONResponse:
        """Count the sizes of the ready plan ``{"plan": "<id>"}`` names, nothing else: its objects, ids and the owner's
        choices stay, and a complete count is its next revision. ``started: false`` with ``reason`` (``busy``,
        ``preview_outdated``, ``start_failed``: no thread now, ``free.error`` says so) touches nothing."""
        body = await body_of(request)
        return await answer(**await run_in_threadpool(tray.measure, data_dir, repo(), body.get("plan")))

    async def api_storage_free(request: Request) -> JSONResponse:
        """Free exactly the previewed objects: ``{"plan": "<id>", "items": [...]}`` of the pool,
        ``{"plan": "<id>", "groups": [...]}``, or ``{"plan": "<id>", "manual": [...], "accept_loss": true}``
        of ``view=manual`` with the ``version`` its pages were read at (``free.version``; a copy whose loss names a
        counted folder needs it, another one is ``view_changed``); a refusal touches nothing and answers
        ``started: false`` with ``reason``. A missing or replaced plan is ``preview_outdated``."""
        body = await body_of(request)
        outcome = await run_in_threadpool(tray.start, data_dir, repo(), body.get("plan"), body.get("groups"), body.get("items"),
                                          manual=body.get("manual"), accept_loss=body.get("accept_loss"),
                                          version=body.get("version"))
        return await answer(**outcome)

    async def api_storage_free_cancel(request: Request) -> JSONResponse:
        """Stop the listing (nothing is kept), the count (the plan stays as it was) or the run (what was freed stays
        freed) that ``{"operation": "<free.operation>"}`` names; another one is never stopped, and ``{}`` stops
        whatever runs."""
        # Only an empty legacy request is unqualified. A malformed id (including JSON null)
        # must never turn a Stop from an old screen into a Stop of the current operation.
        try:
            body = await request.json() if await request.body() else {}
        except ValueError:
            body = None
        if isinstance(body, dict) and (not body or isinstance(body.get("operation"), str)):
            await run_in_threadpool(tray.cancel, body.get("operation"))
        return await answer()

    async def api_storage_free_items(request: Request) -> JSONResponse:
        """One page of the held plan's pool, exclusions or the run's outcomes; never walks a disk."""
        query = request.query_params

        def number(name: str, fallback: int) -> Any:
            text = query.get(name)
            return fallback if text is None else int(text) if text.isdigit() else None

        answer = await run_in_threadpool(tray.items, data_dir, query.get("plan"), query.get("view"), number("cursor", 0),
                                         number("limit", 100), query.get("version"))
        reason = answer.get("error")
        if reason:
            return JSONResponse({"error": reason, "reason_code": reason}, status_code=400 if reason == "bad_view" else 409,
                                headers=_NO_STORE)
        return JSONResponse(answer, headers=_NO_STORE)

    return [
        Route("/api/storage", endpoint=api_storage, methods=["GET"]),
        Route("/api/storage/measure", endpoint=api_storage_measure, methods=["POST"]),
        Route("/api/storage/measure/cancel", endpoint=api_storage_measure_cancel, methods=["POST"]),
        Route("/api/storage/free/preview", endpoint=api_storage_free_preview, methods=["POST"]),
        Route("/api/storage/free/measure", endpoint=api_storage_free_measure, methods=["POST"]),
        Route("/api/storage/free", endpoint=api_storage_free, methods=["POST"]),
        Route("/api/storage/free/cancel", endpoint=api_storage_free_cancel, methods=["POST"]),
        Route("/api/storage/free/items", endpoint=api_storage_free_items, methods=["GET"]),
    ]
