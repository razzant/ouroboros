#!/usr/bin/env python3
"""Restore loose evidence from the xz packs beside this script (stdlib only, idempotent).

  python3 unpack_evidence.py <task_id>     one task's blobs (observability/blobs/<sha>.<kind>.gz, gzip)
                                           and its context-checkpoint handles, sha256-verified
  python3 unpack_evidence.py --all         every task
  python3 unpack_evidence.py --usage-archive   archive/usage_ledger/*.jsonl.xz -> .jsonl
"""
import gzip, hashlib, json, lzma, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _write(path, data):
    if os.path.exists(path):
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)
    return True


def unpack(sidecar_path):
    with open(sidecar_path, encoding="utf-8") as handle:
        sidecar = json.load(handle)
    task, members = sidecar["task_id"], sorted(sidecar["members"], key=lambda m: m["offset"])
    pack = sidecar_path[:-len(".members.json")] + ".xz"
    with lzma.open(pack, "rb") as stream:
        position, written = 0, 0
        for member in members:
            stream.read(member["offset"] - position)
            raw = stream.read(member["size"])
            position = member["offset"] + member["size"]
            if hashlib.sha256(raw).hexdigest() != member["sha256"]:
                raise SystemExit("evidence_corrupt: %s in %s" % (member["sha256"], os.path.basename(pack)))
            if member["kind"] == "checkpoint":
                target = os.path.join(ROOT, "task_results", "artifacts", task, *member["path"].split("/"))
                written += _write(target, raw)
            else:
                target = os.path.join(ROOT, "observability", "blobs", "%s.%s.gz" % (member["sha256"], member["kind"]))
                written += _write(target, gzip.compress(raw, compresslevel=1))
    return written


def main(argv):
    if argv == ["--usage-archive"]:
        archive, count = os.path.join(ROOT, "archive", "usage_ledger"), 0
        for name in sorted(os.listdir(archive)) if os.path.isdir(archive) else []:
            if not name.endswith(".jsonl.xz"):
                continue
            with open(os.path.join(archive, name + ".json"), encoding="utf-8") as handle:
                meta = json.load(handle)
            with lzma.open(os.path.join(archive, name), "rb") as stream:
                raw = stream.read()
            if len(raw) != meta["size"] or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
                raise SystemExit("evidence_corrupt: %s" % name)
            count += _write(os.path.join(archive, name[:-3]), raw)
        print("restored %d usage segment(s)" % count)
        return 0
    if len(argv) != 1:
        print(__doc__)
        return 2
    sidecars = [os.path.join(HERE, n) for n in sorted(os.listdir(HERE)) if n.endswith(".members.json")]
    if argv != ["--all"]:
        sidecars = [p for p in sidecars if json.load(open(p, encoding="utf-8"))["task_id"] == argv[0]]
    print("restored %d file(s) from %d pack(s)" % (sum(unpack(p) for p in sidecars), len(sidecars)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
