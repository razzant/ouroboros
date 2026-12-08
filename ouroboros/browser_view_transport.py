"""Private request/reply channel for ephemeral frames from a custodied browser worker."""

from __future__ import annotations

import json
import threading
import weakref

MAX_FRAME = 4 * 1024 * 1024
MESSAGE_LIMIT = 8192
_REPLY_WAIT = 5


class WorkerView:
    def __init__(self, pipe):
        self.pipe = pipe
        self.lock = threading.Lock()
        weakref.finalize(self, pipe.close)

    def close(self):
        self.pipe.close()

    def request(self, task, room, viewer, message):
        if not self.lock.acquire(timeout=_REPLY_WAIT):
            return {"state": "busy"}, b""
        try:
            self.pipe.send_bytes(json.dumps([task, room, viewer, message], ensure_ascii=False).encode())
            if not self.pipe.poll(_REPLY_WAIT):
                raise TimeoutError
            reply = json.loads(self.pipe.recv_bytes(MESSAGE_LIMIT))
            frame = b""
            if reply.pop("frame", False):
                if not self.pipe.poll(_REPLY_WAIT):
                    raise TimeoutError
                frame = self.pipe.recv_bytes(MAX_FRAME)
            return reply, frame
        except (EOFError, OSError, ValueError):
            self.close()
            return {"state": "unavailable"}, b""
        finally:
            self.lock.release()


def start_worker_view(pipe):
    threading.Thread(target=_serve, args=(pipe,), name="browser-view-worker", daemon=True).start()


def _serve(pipe):
    with pipe:
        while True:
            try:
                task, room, viewer, message = json.loads(pipe.recv_bytes(MESSAGE_LIMIT))
                from ouroboros.tools.browser_view import request as local_request

                reply, frame = local_request(task, room, viewer, message)
                pipe.send_bytes(json.dumps({**reply, "frame": bool(frame)}).encode())
                if frame:
                    pipe.send_bytes(frame)
            except (EOFError, OSError, ValueError):
                return


def request(task, room, viewer, message):
    """Use the current pool slot; inline work shares the server's own view registry."""
    from ouroboros.tools.browser_view import request as local_request
    from supervisor import workers

    for worker in workers.WORKERS.copy().values():
        if worker.busy_task_id == task and not worker.reaping:
            link = getattr(worker.proc, "_ouroboros_browser_view", None)
            if link is not None:
                return link.request(task, room, viewer, message)
    return local_request(task, room, viewer, message)
