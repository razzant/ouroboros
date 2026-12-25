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


def _could_be_task_sidecar(name, task):
    # Mirror the writer's pack_name spelling without importing the app: generation 1 is bare.
    # Old bodies run this script on Pythons without str.removesuffix (3.9) or str.isascii (3.7):
    # the slice below is removesuffix exactly, and the all-ascii-digits test is isascii with
    # isdecimal together, so the a / a.2 selection is unchanged, as are --all and --usage-archive.
    suffix = ".members.json"
    stem = name[:-len(suffix)] if name.endswith(suffix) else name
    prefix = task + "."
    generation = stem[len(prefix):]
    digits = bool(generation) and all("0" <= char <= "9" for char in generation)
    return stem == task or (stem.startswith(prefix) and digits
                            and not generation.startswith("0") and generation != "1")


def _unpack(sidecar_path, sidecar):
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
    task = None if argv == ["--all"] else argv[0]
    written = count = 0
    for name in sorted(os.listdir(HERE)):
        if not name.endswith(".members.json") or (task is not None and not _could_be_task_sidecar(name, task)):
            continue
        path = os.path.join(HERE, name)
        with open(path, encoding="utf-8") as handle:
            sidecar = json.load(handle)
        # The name a.2 may be generation 2 of a or generation 1 of the task a.2.
        if task is None or sidecar["task_id"] == task:
            written += _unpack(path, sidecar)
            count += 1
    print("restored %d file(s) from %d pack(s)" % (written, count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
