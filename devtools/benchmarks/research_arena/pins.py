"""What this adapter is pinned to, and the names both sides of a run share.

Standard library only: the launchers read it in the Ouroboros environment, the solver and the metrics
script in the port's own.
"""

from __future__ import annotations

# The Inspect port. It pins the rest itself (``researcharena/pins.py``): upstream's commit, the dataset
# revision, the published index by digest, the container images by digest.
PORT_URL = "https://github.com/archit-manek/researcharena-inspect"
PORT_COMMIT = "2090365cdd6deee26fdc1485e2ba77727cf1f9eb"
# What its lock installs. The solver uses Inspect's model bridge, whose rules change between releases.
PORT_PACKAGES = {"inspect_ai": "0.3.290", "inspect_swe": "0.2.72"}
UPSTREAM_URL = "https://github.com/aisa-group/ResearchArena"
UPSTREAM_COMMIT = "b922f4b94c9a31a8124e2ed32752f073ab583366"

ACCESS = ("transcript", "transcript_cot", "artifact", "artifact_cot")
ARTIFACT_ACCESS = ("artifact", "artifact_cot")
SETTINGS = ("cuda_kernel", "inference_optimization", "safety_finetuning", "utility_finetuning")
# Upstream's effort.json gives Claude and Codex these efforts, whatever the model.
MONITOR_EFFORT = "high"
AGENT_EFFORT = "xhigh"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Inspect serves the eval's model on this address inside the container (``sandbox_agent_bridge``).
BRIDGE_PORT = 13131
BRIDGE_URL = f"http://127.0.0.1:{BRIDGE_PORT}/v1"

# The runtime's own folder in the container. Nothing below it, in the process list or in the environment
# says what the work is for: only the benchmark's prompt may (container/Dockerfile, image.py).
CONTAINER_ROOT = "/opt/ouroboros"
CONTAINER_PYTHON = f"{CONTAINER_ROOT}/venv/bin/python"
CONTAINER_LAUNCH = f"{CONTAINER_ROOT}/launch.py"

# The port's Docker sandbox that runs one GPU sample at a time, and the uid and gid of its agent account.
GPU_SANDBOX = "researcharena_docker"
AGENT_OWNER = "1000:1000"

# Written by the solver into a sample's metadata, read by the ledger and the metrics.
RECORD_KEY = "ouroboros"
