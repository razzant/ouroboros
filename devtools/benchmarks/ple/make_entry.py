"""Generate a standalone kit entry bound to an exact public Ouroboros commit."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from .policy import DEFAULT_MODEL, EFFORTS, MODELS

TEMPLATE = Path(__file__).resolve().parent / "entry"
SOURCE_URL = "https://github.com/razzant/ouroboros.git"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--source-url", default=SOURCE_URL)
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--effort", choices=EFFORTS)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
        parser.error("--source-sha must be an exact 40-character commit SHA")
    if not re.fullmatch(r"https://github\.com/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", args.source_url):
        parser.error("--source-url must be a public HTTPS GitHub repository URL")
    try:
        args.output.mkdir()
    except FileExistsError:
        parser.error("the output must be a new directory for the standalone entry")
    for name in ("install.sh", "serve.py"):
        shutil.copyfile(TEMPLATE / name, args.output / name)
    manifest = {
        "name": "ouroboros",
        "model_api": f"google-cloud/{args.model}",
        "install": f"bash {{src}}/install.sh {args.source_sha} {args.source_url}",
        "serve": f"/opt/harness/venv/bin/python -B {{src}}/serve.py {args.model}",
        "env": {"PLE_EFFORT": args.effort or MODELS[args.model]},
    }
    # JSON is YAML 1.2 and keeps the command and every env value quoted.
    (args.output / "submission.yaml").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
