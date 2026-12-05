#!/usr/bin/env python3
"""Bind the QA selection to one final product commit and regenerate its checksums.

Edit qa_binding.json nodes/frames first when a new selected test must be added.
Then run this once, from the repository root:

    python scripts/bind_archive_qa.py \
        --product-commit <PRODUCT_COMMIT> \
        --base <BASE_COMMIT> \
        --qa-branch <QA_BRANCH> \
        [--reader <V7_6_0_COMMIT>] [--reader-ref v7.6.0] \
        [--add-node '<full nodeid>'] [--add-qa-file '<new/file.py>']

The values are written into qa_binding.json, the workflow's push branch, and
QA-SHA256SUMS. No test is run. Commit exactly the files listed in qa_binding.json
qa_files; the run refuses a different added-file set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "qa_binding.json"
CHECKSUMS = ROOT / "QA-SHA256SUMS"
WORKFLOW = ROOT / ".github/workflows/archive-ordinary.yml"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def commit(rev):
    try:
        return git("rev-parse", f"{rev}^{{commit}}")
    except subprocess.CalledProcessError:
        raise SystemExit(f"not a commit in this repository: {rev}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-commit", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--qa-branch", required=True)
    parser.add_argument("--reader", default="")
    parser.add_argument("--reader-ref", default="")
    parser.add_argument("--add-node", action="append", default=[])
    parser.add_argument("--add-qa-file", action="append", default=[])
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    product = commit(args.product_commit)
    base = commit(args.base)
    reader_ref = args.reader_ref or config["binding"].get("reader_ref", "v7.6.0") or "v7.6.0"
    reader = commit(args.reader or reader_ref)
    branch = args.qa_branch.strip()
    if not branch or any(ch in branch for ch in "\n\r[]"):
        raise SystemExit("qa branch must be non-empty and contain no newline or square brackets")

    nodes = list(config["nodes"])
    for node in args.add_node:
        if node not in nodes:
            nodes.append(node)
    config["nodes"] = nodes

    qa_files = list(config["qa_files"])
    for name in args.add_qa_file:
        if name not in qa_files:
            qa_files.append(name)
    config["qa_files"] = qa_files

    missing = [name for name in qa_files if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("qa_files are missing from the working tree:\n" + "\n".join(missing))

    config["binding"] = {
        "status": "BOUND",
        "qa_branch": branch,
        "product_commit": product,
        "product_tree": git("rev-parse", f"{product}^{{tree}}"),
        "base": base,
        "reader": reader,
        "reader_ref": reader_ref,
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    workflow = WORKFLOW.read_text(encoding="utf-8")
    workflow, count = re.subn(r"(?m)^(\s*branches: )\[[^\]]*\]", rf"\g<1>[{branch}]", workflow, count=1)
    if count != 1:
        raise SystemExit("could not find the workflow push branch")
    WORKFLOW.write_text(workflow, encoding="utf-8")

    checksums = []
    for name in qa_files:
        if name == "QA-SHA256SUMS":
            continue  # a checksum file cannot bind its own bytes
        data = (ROOT / name).read_bytes()
        checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    CHECKSUMS.write_text("\n".join(checksums) + "\n", encoding="utf-8")

    print(json.dumps({
        "bound": config["binding"],
        "ordinary_nodes": len(config["nodes"]),
        "browser_nodes": len(config["browser_nodes"]),
        "frames": sum(len(frames) for frames in config["frames"].values()),
        "qa_files": qa_files,
        "checksums": len(checksums),
    }, indent=2))


if __name__ == "__main__":
    main()
