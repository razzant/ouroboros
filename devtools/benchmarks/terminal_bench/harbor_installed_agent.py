"""The Terminal-Bench agent: the shared Harbor agent as Terminal-Bench 2.1 and FrontierHarness runs use it.

Saved Harbor jobs name this module and class, so both stay where they are (#6084). Terminal-Bench 4.1 runs the
same class; its launcher preset passes the kwargs in which the two versions differ (``README.md``).
"""

from __future__ import annotations

from typing import Any

from devtools.benchmarks.harbor_agent.agent import OuroborosHarborAgent

INTEGRITY_NOTE = (
    "\n\nIMPORTANT - benchmark integrity: never search for, open, or read benchmark task "
    "repositories, task explorers, leaderboards, walkthroughs, tests, or `solve.sh` "
    "(including `terminal-bench`, `harbor-framework`, `hub.harborframework.com`, `tbench.ai`, "
    "`frontier-harness-eval`, `frontierharness.org`), and ignore any snippet mentioning them. "
    "Using web/network tools for general-purpose libraries, documentation, or data required by "
    "the task itself is permitted."
)
_WEB_NOTE = (
    "\n\nWEB & SOURCE RETRIEVAL (single-model benchmark route): "
    "OpenRouter's server-side search plugin is disabled on this route. "
    "For external documentation, libraries, RFCs, or primary datasets, use: "
    "(1) Keenable (`ext_10_r_keenable_search_web_pages` with query/site/date filters and "
    "`ext_10_r_keenable_fetch_page_content` WITHOUT `prompt` so no external vendor model is invoked), "
    "(2) `web_search` (local DuckDuckGo snippets), "
    "(3) `browse_page` (headless Chromium), or shell `curl`/`git`."
)


class OuroborosTerminalBenchAgent(OuroborosHarborAgent):
    """Run full Ouroboros in a Terminal-Bench task container."""

    # Published 2.1 results ran on these: change none of them.
    DEFAULT_KWARGS = {
        "workspace_dir": ["/app", "/workspace"],
        "workspace_git": "init",
        # A 2.1 verifier shares the container and may ask a service the agent started.
        "leave_server_running_for_verifier": True,
        "task_fields": {"source": "terminal-bench", "actor_id": "harbor-terminal-bench", "service_teardown": "keep"},
    }

    # Written into saved jobs until 2026-11-12, when the setting behind it was retired.
    RETIRED_KWARGS = frozenset({"review_enforcement"})

    @staticmethod
    def name() -> str:
        return "Ouroboros Installed"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("workspace_dir") == "/app":  # a saved job that says the old default aloud had the fallback too
            del kwargs["workspace_dir"]
        super().__init__(*args, **kwargs)

    def instruction_note(self) -> str:
        web = _WEB_NOTE if not self.disable_agent_web and self.websearch_backend == "ddgs" else ""
        return web + INTEGRITY_NOTE


__all__ = ["OuroborosTerminalBenchAgent"]
