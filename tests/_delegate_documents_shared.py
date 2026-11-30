"""Shared C505 keyed-import engine double and fixture constants."""
from __future__ import annotations

import copy
import hashlib
import json
from urllib.parse import unquote

# As on server boot, bind the remote subclass before any test replaces its base name with an instance factory.
from ouroboros import remote_engines  # noqa: F401
from ouroboros.config import CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable

STORE = "11111111-2222-4333-8444-555555555555"
IMPORT_DESCRIPTOR = {"id": "post:uploads.imports", "method": "POST", "path": "/v2/uploads/imports",
                     "requestSchema": "ControlUploadImportRequest"}
BRIEF = b"# Brief\nThe attached plan is version one.\n"


class DocumentEngine:
    """The C505 keyed import over one store, with explicit fault points."""

    engine_version = CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION
    start_run = ClaudexorGateway.start_run
    import_upload = ClaudexorGateway.import_upload
    put_upload_bytes = ClaudexorGateway.put_upload_bytes
    _upload_request = ClaudexorGateway._upload_request  # the timed control request put_upload_bytes sends through

    def __init__(self, store=STORE, *, catalog=True, mimes=("text/plain", "text/markdown", "application/json")):
        self.store_identity = store
        self.catalog = [dict(IMPORT_DESCRIPTOR)] if catalog else []
        self.inputs = [{"kind": "file", "mime_types": list(mimes), "max_bytes": 65_536, "max_count": 4,
                        "transport": "file_path"}]
        self.bindings, self.uploads, self.resources, self.runs = {}, {}, {}, {}
        self.calls, self.faults = [], []

    def handshake(self, **_kw): return {}
    def operations(self, **_kw):
        self.calls.append(("operations",))
        return copy.deepcopy(self.catalog)
    def agent_capabilities(self, **_kw):
        return {"runControlKeys": ["continueFrom"], "harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                               "accessProfilesSupported": ["readonly", "workspace_write"],
                               "attachmentInputs": copy.deepcopy(self.inputs)}]}
    def quota_snapshots(self): return []
    def find_project_id(self, root): return "prj-existing"
    def register_project(self, root): return "prj-new"
    def close(self): pass

    def of(self, kind):
        return [call for call in self.calls if call[0] == kind]

    def _take(self, kind):
        if self.faults and self.faults[0][0] == kind:
            return self.faults.pop(0)[1]
        return ""

    def _request(self, method, path, *, json_body=None, headers=None, content_body=None, **_kw):
        key = (headers or {}).get("Idempotency-Key", "")
        if (method, path) == ("POST", "/v2/uploads/imports"):
            return self._import(copy.deepcopy(json_body), key)
        if method == "PUT" and path.startswith("/v2/uploads/") and path.endswith("/bytes"):
            assert headers == {"Content-Type": "application/octet-stream"}
            return self._bytes(unquote(path.split("/")[3]), content_body)
        if (method, path) == ("POST", "/v2/runs"):
            return self._run(copy.deepcopy(json_body), key)
        raise AssertionError(f"unexpected engine call {method} {path}")

    def _import(self, body, key):
        self.calls.append(("import", key, body))
        fault = self._take("import")
        if fault == "drop":
            raise ClaudexorUnavailable("daemon_unreachable", "the request never reached the daemon")
        if body.get("expectedStoreId") != self.store_identity:
            raise ClaudexorUnavailable("store_mismatch", "another store", status_code=409)
        semantic = {name: body.get(name) for name in ("kind", "mime", "name", "source")}
        binding = self.bindings.get(key)
        if binding is None:
            if "content" not in body:
                raise ClaudexorUnavailable("upload_import_not_found", "no retained binding", status_code=404)
            upload = f"upl_{len(self.uploads) + 1}"
            binding = self.bindings[key] = {"semantic": semantic, "content": dict(body["content"]),
                                            "upload": upload, "state": "open", "resource": None}
            self.uploads[upload] = key
        elif binding["semantic"] != semantic:
            raise ClaudexorUnavailable("idempotency_conflict", "other arguments", status_code=409)
        elif "content" in body and body["content"] != binding["content"]:
            raise ClaudexorUnavailable("upload_import_content_conflict", "other content", status_code=409)
        if binding["state"] == "uploaded":  # complete verified bytes publish inside the replay
            rid = f"res_{len(self.resources) + 1}"
            self.resources[rid] = dict(binding["content"])
            binding.update(state="ready", resource={"resourceId": rid, **{k: semantic[k] for k in ("kind", "mime", "name")},
                                                    "sha256": binding["content"]["sha256"],
                                                    "sizeBytes": binding["content"]["sizeBytes"],
                                                    "createdAt": "2026-10-27T00:00:00Z", "deduplicated": False})
        answer = {"storeId": self.store_identity, "state": binding["state"], "uploadId": binding["upload"],
                  "content": dict(binding["content"]), "receivedBytes": 0,
                  **({"resource": dict(binding["resource"])} if binding["resource"] else {})}
        if fault == "lose":
            raise ClaudexorUnavailable("daemon_unreachable", "the answer was lost")
        return answer

    def _bytes(self, upload, data):
        self.calls.append(("put", upload, bytes(data)))
        fault = self._take("put")
        if fault == "drop":
            raise ClaudexorUnavailable("daemon_unreachable", "the bytes never reached the daemon")
        binding = self.bindings[self.uploads[upload]]
        if binding["state"] != "open":
            raise ClaudexorUnavailable("upload_not_open", binding["state"], status_code=409)
        if ("sha256:" + hashlib.sha256(data).hexdigest(), len(data)) != (
                binding["content"]["sha256"], binding["content"]["sizeBytes"]):
            raise ClaudexorUnavailable("digest_mismatch", "bytes differ", status_code=409)
        binding["state"] = "uploading" if fault == "stall" else "uploaded"  # stall: still verifying the bytes
        if fault == "lose":
            raise ClaudexorUnavailable("daemon_unreachable", "the answer was lost")
        return {"uploadId": upload, "state": "uploaded", "receivedBytes": len(data), "expectedBytes": len(data)}

    def _run(self, body, key):
        self.calls.append(("run", key, body))
        for ref in body.get("attachments") or []:
            if set(ref) != {"resourceId"} or ref["resourceId"] not in self.resources:
                raise ClaudexorUnavailable("resource_not_found", json.dumps(ref), status_code=404)
        if key in self.runs and self.runs[key]["body"] != body:
            raise ClaudexorUnavailable("idempotency_conflict", "a retry changed the run body", status_code=409)
        run = self.runs.setdefault(key, {"run": f"run-{len(self.runs) + 1}", "body": body})["run"]
        if self._take("run") == "lose":
            raise ClaudexorUnavailable("daemon_unreachable", "the answer was lost")
        return {"runId": run, "runDir": f"/tmp/{run}"}
