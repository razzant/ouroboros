"""A disposable supervisor host for ``supervisor.events._handle_task_done``: what it reads and writes, recorded.

``sent`` gets each owner send (chat id, text, its progress meta as sent); ``pushed`` each live log frame as pushed
(a later mutation never counts); ``deliver`` optionally carries the send on."""
import json


def task_done_host(tmp_path, sent, pushed, deliver=None):
    class Bridge:
        @staticmethod
        def push_log(data):
            # snapshot the dict AT PUSH TIME (later mutation would not count)
            pushed.append(json.loads(json.dumps(data)))

    class Ctx:
        DRIVE_ROOT = tmp_path
        RUNNING = {}
        WORKERS = {}
        PENDING = []
        bridge = Bridge()

        @staticmethod
        def persist_queue_snapshot(reason=""):
            pass

        @staticmethod
        def send_with_budget(chat_id, text, **kw):
            sent.append((chat_id, text, json.loads(json.dumps(kw.get("progress_meta") or {}))))
            if deliver is not None:
                deliver(chat_id, text, **kw)

        @staticmethod
        def load_state():
            return {}

        @staticmethod
        def save_state(st):
            pass

        @staticmethod
        def append_jsonl(path, data):
            from ouroboros.utils import append_jsonl
            append_jsonl(path, data)

        @staticmethod
        def sort_pending():
            pass

    return Ctx()
