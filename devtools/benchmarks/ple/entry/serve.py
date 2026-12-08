"""Entry-root serve command for the kit's Linux container."""
import sys

sys.path.insert(0, "/opt/harness/ouroboros")

from devtools.benchmarks.ple.serve import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1])
