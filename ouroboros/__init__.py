"""
Runs before the other modules: finishes an ordered change of the body and gives the version.

Philosophy: BIBLE.md
Architecture: agent.py (orchestrator), tools/ (plugin tools),
              llm.py (LLM client), memory.py (memory), review.py (deep review),
              utils.py (shared utilities).
"""

# IMPORTANT: Do NOT import agent/loop/llm/etc here!
# Eager imports here persist in worker processes as stale code,
# preventing hot-reload. Workers import make_agent directly.

__all__ = ['agent', 'tools', 'llm', 'memory', 'review', 'utils']


def _body_adoption_hook() -> None:
    """Finish an ARMED body adoption before any other body module is imported.

    Standard library only, and the first thing every entry reaches (server.py,
    the module CLI, the source/Android launcher, a packaged launcher starting
    repo/server.py). An ordinary boot pays one failed ``open``. When the pointer
    ``body_adoption.arm`` published in this checkout's Git dir exists, the switch
    helper CAPTURED outside the tree at authorize time runs — never the tree's own
    copy, which may be mid-switch. A pending transition whose helper is unreadable
    stops the boot: a possibly mixed tree is not imported. Under a deployment policy
    no captured helper runs: the tree's own copy, read as a file, takes its managed
    entry (``body_switch.managed_entry``). This text must stay
    compatible across versions; ``body_adoption`` refuses a body without it.
    """
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git_dir = os.path.join(root, ".git")
    try:
        if os.path.isfile(git_dir):  # a linked worktree: ".git" is a pointer file
            with open(git_dir, encoding="utf-8") as fh:
                line = fh.readline().strip()
            git_dir = line[len("gitdir:"):].strip() if line.startswith("gitdir:") else ""
            if git_dir and not os.path.isabs(git_dir):
                git_dir = os.path.normpath(os.path.join(root, git_dir))
        with open(os.path.join(git_dir, "ouroboros-body-adoption"), encoding="utf-8") as fh:
            helper = os.path.join(fh.read().strip(), "switch.py")
    except OSError:
        return
    managed = {}
    if os.environ.get("OUROBOROS_DEPLOYMENT_POLICY", "").strip():
        # A managed deployment's program is its administrator's (deployment_policy.body_replacement_refusal): no
        # captured helper runs. This tree's own switch module, read as a file and never imported, takes the record
        # (body_switch.managed_entry): an armed adoption closes untouched and the start goes on; a possibly mixed
        # tree stops it. A copy without that entry finds no record beside itself and stops the boot too.
        managed = {"MANAGED_HELPER_DIR": os.path.dirname(helper)}
        helper = os.path.join(root, "ouroboros", "body_switch.py")
    try:
        with open(helper, "rb") as fh:
            code = compile(fh.read(), helper, "exec")
    except (OSError, SyntaxError, ValueError) as exc:
        sys.stderr.write("[ouroboros] a body adoption is pending in %s but its helper %s is unusable (%s); "
                         "refusing to import a possibly mixed tree.\n" % (git_dir, helper, exc))
        sys.exit(3)
    exec(code, {"__name__": "__ouroboros_body_switch__", "__file__": helper, "SERVING_ROOT": root, **managed})


_body_adoption_hook()
del _body_adoption_hook


def _git_head(git_dir):
    """One bounded ``git rev-parse`` of HEAD's commit (any ref store, reftable included); ``""`` when unknown."""
    import subprocess

    try:
        return subprocess.run(["git", "--git-dir", str(git_dir), "rev-parse", "--verify", "HEAD^{commit}"], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5, text=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _direct_server_source():
    """The server entry's checkout, witnessed before any serving code it did not already load.

    Entries: ``-m ouroboros.cli [--url URL] server`` and the installed scripts load this package first;
    ``server.py`` and an ``ouroboros-web`` script of an earlier install compiled ``server.py`` before importing it,
    so that already loaded module code must equal ``server.py`` at the witnessed commit. Multiprocessing children replaying a
    main module did not enter through any of these commands. An unrelated import need not inspect Git at all.
    """
    import json
    import os
    import sys

    def _server_subcommand(tokens):
        """``ouroboros [--url URL] server ...``: the subcommand after the CLI's one global option (argparse prefixes too)."""
        while tokens and tokens[0].startswith("--") and len(tokens[0].split("=", 1)[0]) > 2 \
                and "--url".startswith(tokens[0].split("=", 1)[0]):
            tokens = tokens[1 if "=" in tokens[0] else 2:]
        return tokens[:1] == ["server"]

    args = sys.argv
    original = getattr(sys, "orig_argv", None)  # Python's own command, not the argv a spawned worker restores
    if original is None:  # an older interpreter (a tool's import, never a server here) proves no entry
        return None
    module = ["-m", "ouroboros.cli", *args[1:]]
    cli_server = _server_subcommand(args[1:]) and original[-len(module):] == module
    program = os.path.basename(args[0]) if args and original[-len(args):] == args else ""
    if not (cli_server or program in ("server.py", "ouroboros-web")
            or (program == "ouroboros" and _server_subcommand(args[1:]))):
        return None
    root = os.path.realpath(os.path.dirname(os.path.dirname(__file__)))
    git_dir = os.path.join(root, ".git")
    try:
        with open(os.path.join(git_dir, "ouroboros-managed.json"), encoding="utf-8") as fh:
            if json.load(fh).get("colab_source_mode") is not True:
                return None
    except (OSError, ValueError, AttributeError):
        return None
    sha = _git_head(git_dir)
    if not sha:
        return None
    server = os.path.join(root, "server.py")
    frame = sys._getframe(1)
    while frame is not None and not (frame.f_code.co_name == "<module>"
                                     and os.path.realpath(frame.f_code.co_filename) == server):
        frame = frame.f_back
    if frame is None:
        return root, sha  # server.py is not loaded yet: it and every handler come after this witness
    import subprocess

    try:
        blob = subprocess.run(["git", "--git-dir", git_dir, "cat-file", "blob", f"{sha}:server.py"], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5).stdout
        same = compile(blob, frame.f_code.co_filename, "exec", dont_inherit=True) == frame.f_code
    except (OSError, subprocess.SubprocessError, SyntaxError, ValueError):
        same = False
    return (root, sha) if same else None  # loaded from another commit: no witness, the update stays pending


_SERVER_ENTRY_SOURCE = _direct_server_source()
del _direct_server_source

from .version import get_version

__version__ = get_version()
