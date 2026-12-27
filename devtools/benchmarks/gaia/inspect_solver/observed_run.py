"""``ouroboros run`` for one GAIA attempt, sent only to a server that serves the planned settings.

The solver starts this file in place of ``-m ouroboros.cli``, with the same arguments and behind an
answer-cache mask. The launch's own server is already up (``launch_server``). This file asks it what
it runs, writes the answer beside the attempt's result file, and only then lets the ordinary CLI send
the task. A refused server gets no task.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

if __name__ == "__main__":
    sys.path[0] = str(pathlib.Path(__file__).resolve().parents[4])  # the checkout, not this folder

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.run_profile import (
    REFUSED_EXIT,
    UNOBSERVED_EXIT,
    expected_values,
    observe_server,
)

OBSERVATION = "server_observation.json"
PLANNED_SETTINGS = "GAIA_PLANNED_SETTINGS"  # run_gaia's credential-free copy; the server may rewrite its own file
NO_WEB_TOOLS_ENV = "GAIA_NO_WEB_TOOLS"  # set only by a profile whose method forbids the web


def bound_argv(argv: list[str], base_url: str) -> list[str]:
    """The same command, bound to the endpoint this wrapper observed.

    ``cli.main`` resolves its own client a second time. With ``--start`` and no pinned address that
    second resolution may start — or attach to — a server other than the observed one, and the
    observation would then describe a server the task never reached. Dropping ``--start`` costs
    nothing: the server is already up, and ``_run_task`` attaches to this very address.
    """
    kept: list[str] = []
    skip = False
    for token in argv:
        if skip:
            skip = False
            continue
        if token == "--url":
            skip = True
        elif not (token.startswith("--url=") or token == "--start"):
            kept.append(token)
    return ["--url", base_url, *kept]


def main(argv: list[str]) -> int:
    from ouroboros import cli

    args = cli.build_parser().parse_args(argv)
    try:
        client = cli._client(args, start=args.start)
    except cli.CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    planned, data_root = os.environ.get(PLANNED_SETTINGS, ""), os.environ.get("OUROBOROS_DATA_DIR", "")
    document = json.loads(pathlib.Path(planned).read_text(encoding="utf-8")) if planned else {}
    expected = expected_values(document, os.environ) if planned else {}
    root = pathlib.Path(data_root) if data_root else None
    seen = observe_server(client.base_url, expected=expected,
                          chosen=[key for key in expected if key in document or key in os.environ],
                          data_root=root,
                          # A withheld tool list closes the task's doors; the SERVED settings and the
                          # server's own installed skills can still leave a web route open.
                          no_web=os.environ.get(NO_WEB_TOOLS_ENV) or None, skills_root=root)
    write_json(pathlib.Path(args.result_json_out).with_name(OBSERVATION), seen)
    if seen["refuse"]:
        print(f"server refused before the task: {', '.join(seen['refuse'])}", file=sys.stderr)
        return REFUSED_EXIT if seen["available"] else UNOBSERVED_EXIT
    return cli.main(bound_argv(argv, client.base_url))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
