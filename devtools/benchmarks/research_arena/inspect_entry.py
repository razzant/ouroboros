"""Start Inspect in the port interpreter, tied to the lifetime of the launcher."""

import pathlib
import runpy
import signal
import sys


def main() -> None:
    # A background launcher can inherit SIG_IGN for SIGINT. In this separate process group
    # the launcher's forwarded SIGINT is Inspect's request to flush logs and tear down Docker.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # Only the standard-library process watchdog comes from the Ouroboros checkout.
    # Keep the repository off Inspect's search path, as with python -I -m inspect_ai.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
    try:
        from ouroboros.process_custody import start_parent_lifeline

        start_parent_lifeline(label="research-arena-inspect")
    finally:
        sys.path.pop(0)
    runpy.run_module("inspect_ai", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
