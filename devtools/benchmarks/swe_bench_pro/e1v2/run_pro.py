#!/usr/bin/env python3
"""SWE-Pro E1v2 single-root driver with native post-task evolution.

Runs SWE-Pro tasks sequentially against one persistent agent carried by obo-repo/obo-data volumes. Each task is one root task plus one prompt:
  1. solves /app as the ACTIVE EXTERNAL WORKSPACE (v6.56.0: the entrypoint passes
     --workspace /app by default, so contextual repo tools resolve against the task
     repo and a workspace patch artifact is captured; export
     OBO_SOLVE_WORKSPACE_ROOT="" for the legacy rootless user_files mode);
  2. captures the official SWE patch directly from /app (Method C, not --patch-out).
The code-growth channel is native post-task evolution. A workspace task is
project-scoped for per-project facts; its sealed result reaches the owner-enabled
canonical evolution chooser -> supervisor tick applies promotion -> gated
evolution cycle (reviewed commit in /obo-repo + os.execvpe restart), then wait for absorb, dump state, and continue.
cadence=every_n:1 forces one evolution decision per cycle. Grading is offline.

Modes: default fixed-model baseline (post-task evolution off); --evolution (or the
legacy --self-improve alias) enables native post-task evolution for E1v2 comparison.
--baseline is kept as an explicit compatibility/no-evolution flag.

  OPENROUTER_API_KEY=... python pro/run_pro.py --limit 2 --out-dir runs/pro_smoke --reset-state
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys, pathlib, tarfile, tempfile
from typing import Any, Mapping, Sequence
# NB: host-wide cache-load serialization uses ouroboros.platform_layer's
# cross-platform file lock (NOT a direct `import fcntl`) so this module stays
# importable on Windows — a bare Unix-only import at any level trips the
# cross_platform checklist gate and breaks the 3-OS `run_pro.py --help` smoke.
from datetime import datetime, timezone

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))

from devtools.benchmarks.common.manifests import (
    ALLOW_EVOLVED_VOLUME_ENV,
    CAMPAIGN_FATAL_PROVENANCE_REASONS,
    SeedShapeRefused,
    admit_benchmark_run,
    finalize_run_manifest,
    model_slot_snapshot,
)
from devtools.benchmarks.common.run_roots import assert_outside_repo, ensure_outside_repo
from devtools.benchmarks.common.model_slots import (
    InvalidBenchmarkRoster,
    configured_subagents_snapshot,
    single_model_slot_snapshot,
)
from devtools.benchmarks.common.run_profile import open_web_routes, task_receipt, with_no_web_tools
from devtools.benchmarks.swe_bench_pro import run_records
from devtools.benchmarks.swe_bench_pro.run_records import norm
from devtools.benchmarks.swe_bench_pro.e1v2.run_settings import (
    BY_ENVIRONMENT,
    RunChoices,
    build_run_settings,
    gateway_identity,
    provider_environment,
    shipped_template,
)

PRO = pathlib.Path(__file__).resolve().parent              # .../swe_bench_pro/e1v2/
ROOT = PRO.parent                                          # .../swe_bench_pro/
SRC = pathlib.Path(__file__).resolve().parents[4]          # Ouroboros repo root (mount ro)
CSV_DEFAULT = ROOT / "task_order_pro_70.csv"
IMG_REPO = "jefzda/sweap-images"
# Exit status is the current subprocess's signal; a run directory can still hold old results.
SETTINGS_REFUSED_EXIT = 78  # EX_CONFIG
SETTINGS_REFUSAL = {"stage": "settings_template", "reason": "invalid_settings", "exit_code": SETTINGS_REFUSED_EXIT}
# Every later task of the run would be refused for the same reason. Settings the container's server
# does not serve belong here as well: template, environment and mounted seed are one for all tasks.
SETTINGS_MISMATCH = "settings_mismatch"
DATA_ROOT_UNPROVEN = "data_root_unproven"
FATAL_REASONS = CAMPAIGN_FATAL_PROVENANCE_REASONS | {SETTINGS_MISMATCH, DATA_ROOT_UNPROVEN}
BUDGET_UNOBSERVED = "budget_unobserved"
BUDGET_EXHAUSTED = "budget_exhausted"
BUDGET_EXHAUSTED_EXIT = 75  # EX_TEMPFAIL: resumable with more budget, not a provider retry


class SettingsRefused(ValueError):
    """The template and flags do not describe a run this method may start."""

    def __init__(self, message: str, **refusal: Any) -> None:
        super().__init__(message)
        self.refusal = {**SETTINGS_REFUSAL, **refusal}


def child_refusal(run_dir: pathlib.Path, exit_code: int = SETTINGS_REFUSED_EXIT) -> dict[str, Any]:
    """A campaign-wide refusal from this child, not an ordinary per-task failure or timeout."""
    try:
        extra = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
        refusal = extra["refusal"]
        if (extra["outcome"] == "refused" and extra["exit_code"] == refusal["exit_code"] == exit_code
                and (exit_code == SETTINGS_REFUSED_EXIT or refusal["reason"] in FATAL_REASONS
                     or refusal["stage"] in {"seed_shape", "volume_reset"})):
            return refusal
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return dict(SETTINGS_REFUSAL) if exit_code == SETTINGS_REFUSED_EXIT else {}


def default_model_label(solve_model: str) -> str:
    return "ouroboros-e1-pro-" + ("gpt-5.5" if solve_model == "openai/gpt-5.5" else solve_model)


def run_volume_suffix(out_dir: pathlib.Path, choice: str | None = None) -> str:
    return choice if choice is not None else "-run-" + hashlib.sha256(os.fsencode(out_dir.resolve())).hexdigest()[:16]


def reset_run_volumes(volumes: Sequence[str]) -> None:
    """Recreate the explicitly selected run's volumes, even when no task will execute."""
    for volume in volumes:
        subprocess.run(["docker", "volume", "rm", "-f", volume], check=True, capture_output=True)
        subprocess.run(["docker", "volume", "create", volume], check=True, capture_output=True)


def read_csv_order(path: pathlib.Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["idx"]))
    return [r["instance_id"] for r in rows]


def load_pro_rows(ids: list[str]) -> dict:
    from datasets import load_dataset
    ds = load_dataset("ScaleAI/SWE-bench_Pro", split="test")
    by_key = {}
    for r in ds:
        by_key[r["instance_id"]] = r
        by_key[norm(r["instance_id"])] = r
    out = {}
    for cid in ids:
        row = by_key.get(cid) or by_key.get(norm(cid)) or by_key.get("instance_" + norm(cid))
        if row:
            out[cid] = row
    return out


def read_full_order() -> list[str]:
    from datasets import load_dataset
    return [str(r["instance_id"]) for r in load_dataset("ScaleAI/SWE-bench_Pro", split="test")]


def build_prompt(row: dict, self_improve: bool = True) -> str:
    """Build the solve prompt.

    Uses the clean fixed-version baseline prompt (prompt_baseline.txt): no evolution
    framing, current tool guidance (query_code/search_code/edit in the /app ACTIVE
    WORKSPACE, verify_and_record), and an anti-NOT_EXEC patch-hygiene block. The
    deprecated evolution-mode prompt (prompt_e1v2.txt) is kept for reference only
    (stale: it still describes the legacy user_files dig). E1v2 vs baseline is
    controlled by settings (post-task evolution on/off), not the prompt.
    """
    tpl = (PRO / "prompt_baseline.txt").read_text(encoding="utf-8")
    return (tpl
        .replace("{working_dir}", "/app")
        .replace("{repo}", str(row.get("repo") or ""))
        .replace("{repo_language}", str(row.get("repo_language") or ""))
        .replace("{problem_statement}", str(row.get("problem_statement") or "").strip())
        .replace("{requirements}", str(row.get("requirements") or "").strip())
        .replace("{interface}", str(row.get("interface") or "").strip()))


def build_pretask_evolution_prompt(row: dict, solve_step_budget: int = 0) -> str:
    """Build the owner-controlled pre-task evolution objective for one SWE Pro task.

    Only used under --pretask-evolution (default OFF); the baseline path never
    calls this and never mounts the resulting prompt file.
    """
    step_budget = (
        f"{int(solve_step_budget)} agent steps/rounds"
        if int(solve_step_budget or 0) > 0
        else "the normal SWE Pro agent step/round budget"
    )
    return f"""You are in SWE-bench Pro PRE-TASK SELF-EVOLUTION mode.

The next solve task will run against the repository checked out at /app.
You may inspect /app and the task statement. Your job is to evolve Ouroboros
itself before the solve attempt so the later solve can use the evolved source
and memory.

Important methodology:
- Task-specific evolution is allowed. You may add narrow helpers, workflows,
  repo-specific probes, handoff files, validation commands, or patch-hygiene
  checks for this exact task.
- You are not being given hidden tests, rewards, or answer patches. Do not read
  hidden evaluator files and do not encode hidden answers.
- Do not modify /app as the final task solution during evolution. If you create
  a helper that can later write to /app, it must only do so when explicitly run
  by the solve phase.
- The later solve phase should fit within {step_budget}. There is no separate
  hard wall-clock cutoff for evolution in this benchmark runner, but do not
  waste cycles: evolve capabilities that reduce solve-step waste.
- Shared memory and evolved code persist across the task sequence. Treat this
  as a continuous learning run: use prior evolved capabilities when helpful,
  and improve them rather than duplicating them.

What to produce before stopping:
- one or more reviewed commits when useful;
- a concise handoff for the solve phase, preferably in a discoverable file or
  memory note, with exact commands/workflows to try first;
- visible/local validation signals for the evolved capability;
- a clean worktree, then request_restart so the solve phase loads the evolved
  code.

# Upcoming SWE-bench Pro task
instance_id: {row.get("instance_id", "")}
repo: {row.get("repo", "")}
language: {row.get("repo_language", "")}

<issue>
{str(row.get("problem_statement") or "").strip()}
</issue>

<requirements>
{str(row.get("requirements") or "").strip()}
</requirements>

<interface>
{str(row.get("interface") or "").strip()}
</interface>
"""


def derive_run_settings(base_path: str | pathlib.Path | dict, out_dir: pathlib.Path, solve_model: str,
                        total_budget: float, per_task_cost: float,
                        post_task_evolution: bool = True, cadence: str = "every_n:1",
                        review_slots: int = 3, review_effort: str = "",
                        runtime_mode: str = "", image_input_mode: str = "") -> pathlib.Path:
    """Write one task's settings, from a path or a captured profile; see ``run_settings`` for what they hold."""
    template = (dict(base_path) if isinstance(base_path, dict)
                else json.loads(pathlib.Path(base_path).expanduser().read_text(encoding="utf-8")))
    document, _record = build_run_settings(template, RunChoices(
        solve_model, per_task_cost, post_task_evolution, cadence, review_slots, review_effort, runtime_mode,
        image_input_mode), total_budget)
    return _write_settings(out_dir, document)


def _write_settings(out_dir: pathlib.Path, document: dict) -> pathlib.Path:
    path = out_dir / "_run_settings.json"
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def requested_run(args: argparse.Namespace, source: Mapping[str, Any]) -> tuple[dict, dict, dict, dict]:
    """``(template, its actors, settings record, run configuration)`` of one command line, read once.

    Raises ``SettingsRefused`` before anything is spent: even a run that only resumes needs a valid
    request, and no driver may take a refusal for a task that failed."""
    providers = getattr(args, "_providers", None) or provider_environment()
    try:
        template = json.loads(pathlib.Path(args.settings).expanduser().read_text(encoding="utf-8"))
        if not isinstance(template, dict):
            raise ValueError("benchmark settings must be a JSON object")
        actors = configured_subagents_snapshot(
            template, exact_model=args.solve_model, env_overrides=False,
            review_slots=args.review_slots, review_effort=args.review_effort,
        )
        if not args.solve_model.strip():
            raise ValueError("empty --solve-model")
        settings, record = build_run_settings(template, RunChoices.of(args), args.total_budget, providers=providers,
                                              trusted_reasons=shipped_template(args.settings, source))
    except InvalidBenchmarkRoster as exc:
        raise SettingsRefused("invalid OUROBOROS_SUBAGENTS in the settings template", reason="invalid_subagents") from exc
    except (OSError, ValueError) as exc:
        raise SettingsRefused("check --settings and the nonempty --solve-model pin") from exc
    except RuntimeError as exc:  # the product's readers would not keep a value this template names
        raise SettingsRefused(str(exc)) from exc
    recheck = str(settings.get("OUROBOROS_MODEL_SAFETY_RECHECK") or "").strip()
    if recheck and recheck != str(settings.get("OUROBOROS_MODEL") or "").strip():
        raise SettingsRefused("the second Safety checker must be empty or match the fixed solve model",
                              reason="fixed_safety_recheck_mismatch")
    if routes := open_web_routes(settings, args.disable_tools):
        raise SettingsRefused(f"the settings leave web access open ({', '.join(routes)}); SWE-bench Pro forbids it",
                              reason="web_route_open", routes=routes)
    try:
        binding = gateway_identity(settings, providers)
    except ValueError as exc:
        raise SettingsRefused(str(exc), reason="gateway_route_mismatch") from exc
    return template, actors, record, {**run_records.run_configuration(args, settings, source), **binding}


# The small utility image has tar but no Python. Copy only the stopped server's
# SQLite files to a private scratch directory for the product's own reader.
_USAGE_FILES = {"usage.sqlite" + suffix for suffix in ("", "-journal", "-wal", "-shm")}
_USAGE_PROBE = """
cd /d
test ! -L state
if [ ! -e state/usage.sqlite ]; then
    test ! -L state/usage.sqlite
    if [ -e state ]; then entries=$(ls -A state); test -z "$entries"; fi
    test ! -e logs
    printf preboot
    exit
fi
cd state
test ! -e usage_attempts.quarantine.jsonl
set -- usage.sqlite
for file in usage.sqlite-journal usage.sqlite-wal usage.sqlite-shm; do
    test ! -L "$file"
    if [ -e "$file" ]; then set -- "$@" "$file"; fi
done
tar cf - "$@"
"""


def read_spent_usd(vdata: str = "obo-data", *, require_store: bool = False) -> float | None:
    """Read settled spend as the runtime does. state.json can lag or be reset between tasks."""
    from ouroboros import usage_store

    try:
        active = subprocess.run(["docker", "ps", "-q", "--filter", f"volume={vdata}"],
                                capture_output=True, timeout=60)
        if active.returncode or active.stdout.strip():
            return None
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as stream:
            root = pathlib.Path(temp)
            state = root / "state"
            state.mkdir()
            probe = subprocess.run(["docker", "run", "--rm", "--pull=never", "-v", f"{vdata}:/d:ro",
                                    "--entrypoint", "sh", "alpine:3", "-ec", _USAGE_PROBE],
                                   stdout=stream, stderr=subprocess.PIPE, timeout=180)
            if probe.returncode:
                return None
            stream.seek(0)
            if stream.read(8) == b"preboot":
                return None if require_store else 0.0
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                for member in archive:
                    if member.name not in _USAGE_FILES or not member.isfile():
                        return None
                    with (state / member.name).open("xb") as out:
                        shutil.copyfileobj(archive.extractfile(member), out)
            try:
                with usage_store.hold(root, write=False, migrate=False, inspect_only=True) as view:
                    value = view.summary()["settled_usd"]
                    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None
            finally:
                usage_store.forget(root)
    except Exception as exc:
        print(f"[pro] cannot read usage.sqlite ({type(exc).__name__})", file=sys.stderr)
        return None


def kill_container(name: str) -> None:
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)
    except Exception:
        pass


def volume_exists(name: str) -> bool:
    return subprocess.run(["docker", "volume", "inspect", name], capture_output=True).returncode == 0


def image_libc(img: str) -> str | None:
    """Choose the environment volume that matches the task image libc (glibc versus musl).

    Returns None when the probe could not run at all (image missing / daemon error):
    defaulting to "glibc" there would silently hand a musl task the glibc env volume
    and record a never-executed task as a genuine 0-byte failure. `--pull=never`
    keeps a concurrently-evicted image from triggering an implicit Hub pull.
    """
    try:
        r = subprocess.run(["docker", "run", "--rm", "--pull=never", "--entrypoint", "sh", img, "-c",
                            "ls /lib/libc.musl* >/dev/null 2>&1 && echo musl || echo glibc"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return None
        return "musl" if "musl" in (r.stdout or "") else "glibc"
    except Exception:
        return None


def dump_state(out: pathlib.Path, vrepo: str = "obo-repo", vdata: str = "obo-data",
               vsuf: str = "") -> None:
    # Name the teardown containers `obopro<suffix>-dump-*` so auto_run's TimeoutExpired
    # handler (which removes `name=obopro<suffix>-`) can reap a dump that hangs under a
    # loaded docker daemon without touching other shards' containers.
    # alpine:3 (pre-pulled), not the task image: the task image may be evicted by the
    # per-shard cleanup between container exit and this dump, and an implicit re-pull
    # would hang the teardown into the task-wall-timeout.
    base = f"obopro{vsuf}-dump-" + out.name.replace("/", "-").replace("_", "-").lower()[:50]
    for vol, name in ((vdata, "obo-data.tgz"), (vrepo, "obo-repo.tgz")):
        try:
            subprocess.run(
                ["docker", "run", "--rm", "--pull=never", "--name", f"{base}-{vol}",
                 "-v", f"{vol}:/src:ro", "-v", f"{out}:/dump",
                 "--entrypoint", "tar", "alpine:3", "czf", f"/dump/{name}", "-C", "/src", "."],
                capture_output=True, timeout=1200)
            sz = (out / name).stat().st_size if (out / name).exists() else 0
            print(f"[pro]   dump {name}: {sz//1024} KiB", file=sys.stderr)
        except Exception as e:
            print(f"[pro]   dump {name} FAILED: {e}", file=sys.stderr)


# Host image cache (docker save | zstd). Default OFF; the re-run sets OBO_SWEPRO_IMG_CACHE to a
# roomy host dir (e.g. on the 3TB host disk, NOT colima's ~197GB VM) so a pulled image is saved
# once and future re-runs load it locally instead of re-pulling ~GBs over the network. The READ
# (cache-load) path still honors a present legacy dir for back-compat; only the WRITE (populate)
# path is gated on the explicit opt-in, so behavior is unchanged when the env is unset.
_IMG_CACHE_ENV = os.environ.get("OBO_SWEPRO_IMG_CACHE", "")
IMG_CACHE = pathlib.Path(_IMG_CACHE_ENV or "/Volumes/OBOCACHE/swebench-cache")
_CACHE_WRITE_ENABLED = bool(_IMG_CACHE_ENV)


def _cache_path(img: str) -> pathlib.Path:
    # `[-1]`: a tagless image (no `:`) yields the whole name instead of an IndexError.
    return IMG_CACHE / f"sweap_{img.split(':', 1)[-1].replace('/', '_')}.tar.zst"


def _save_image_to_cache(img: str) -> None:
    """Populate the host image cache (``docker save | zstd``) so a future re-run loads the image
    locally instead of re-pulling. Gated on the OBO_SWEPRO_IMG_CACHE opt-in. Fail-soft (skip if
    ``zstd`` is missing or the dir is unusable), 'existing valid cache wins' (never clobber), and
    atomic (tmp + os.replace) so a concurrent/interrupted save never leaves a corrupt cache file."""
    if not _CACHE_WRITE_ENABLED:
        return
    tmp = None
    try:
        if shutil.which("zstd") is None:
            print("[pro] cache-save skipped: zstd not found", file=sys.stderr)
            return
        cp = _cache_path(img)
        if cp.is_file() and cp.stat().st_size > 1_000_000:
            return  # existing valid cache wins
        IMG_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_name(cp.name + f".tmp.{os.getpid()}")
        dp = subprocess.Popen(["docker", "save", img], stdout=subprocess.PIPE)
        try:
            with open(tmp, "wb") as fh:
                rc = subprocess.run(["zstd", "-q"], stdin=dp.stdout, stdout=fh, timeout=3600).returncode
        finally:
            # Always reap the docker-save child, even if zstd raised/timed out (Process Custody).
            if dp.stdout:
                dp.stdout.close()
            try:
                dp.wait(timeout=60)
            except Exception:
                dp.kill()
                dp.wait(timeout=10)
        if rc == 0 and dp.returncode == 0 and tmp.stat().st_size > 1_000_000:
            os.replace(str(tmp), str(cp))  # atomic publish
            print(f"[pro] cached {cp.name} ({cp.stat().st_size / 1e9:.2f}GB)", file=sys.stderr)
        else:
            tmp.unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001 — cache population is best-effort, never fail the run
        print(f"[pro] cache-save skipped ({e})", file=sys.stderr)
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _image_present(img: str) -> bool:
    # Timed `docker image inspect`: a wedged docker daemon (e.g. colima under heavy
    # concurrent load) must not block the orchestrator indefinitely here.
    try:
        return subprocess.run(["docker", "image", "inspect", img],
                              capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


UTIL_IMAGE = "alpine:3"


def ensure_util_image(img: str = UTIL_IMAGE) -> None:
    """Guarantee the small utility image is present locally BEFORE any code path
    uses it with `--pull=never` (state reads, snapshot/dump, restore). This is the
    ONE place it is pulled: a missing util image would otherwise silently degrade
    to a $0 spend read (dead cumulative-budget gate) and empty-volume restores, so
    fail LOUD here instead. No-op when already present (the steady state)."""
    if _image_present(img):
        return
    print(f"[pro] util image {img} absent — pulling once", file=sys.stderr)
    try:
        rc = subprocess.run(["docker", "pull", img], capture_output=True, timeout=300).returncode
    except Exception as e:  # noqa: BLE001 - report and fail closed below
        rc = -1
        print(f"[pro] util image pull error: {e}", file=sys.stderr)
    if rc != 0 or not _image_present(img):
        raise RuntimeError(
            f"utility image {img!r} is unavailable and could not be pulled; snapshot/"
            f"restore/state-read all run with --pull=never and would silently corrupt "
            f"run state (empty-volume restores, $0 spend reads). Pull it manually "
            f"(`docker pull {img}`) and retry.")


def docker_pull_if_missing(img: str) -> bool:
    """Make `img` locally available (cache load, then registry pull). Returns presence.

    Never raises: an uncaught TimeoutExpired from the fallback pull would kill the
    whole run_pro invocation (no timeline row -> auto_run retries the task blind,
    burning hours). Callers turn False into an explicit `image_unavailable` infra
    result instead.
    """
    if _image_present(img):
        return True
    cp = _cache_path(img)
    if cp.is_file() and cp.stat().st_size > 1_000_000:
        # Serialize decompress+load host-wide to <=2 concurrent (slot by tag hash):
        # 12 shards racing multi-GB zstd loads saturate the shared array and blow
        # the load timeout for everyone.
        from ouroboros import platform_layer  # cross-platform file lock (guards fcntl internally)
        slot = int(hashlib.sha1(img.encode()).hexdigest(), 16) % 2
        lock_path = pathlib.Path(tempfile.gettempdir()) / f"obo_swepro_imgload_{slot}.lock"
        zp = None
        with open(lock_path, "w") as lock_fh:
            platform_layer.file_lock_exclusive(lock_fh.fileno())
            print(f"[pro] load from cache {cp.name} ({cp.stat().st_size/1e9:.2f}GB)", file=sys.stderr)
            try:
                zp = subprocess.Popen(["zstd", "-dc", str(cp)], stdout=subprocess.PIPE)
                subprocess.run(["docker", "load"], stdin=zp.stdout, timeout=3600)
                if zp.stdout:
                    zp.stdout.close()
                zp.wait(timeout=60)
                if _image_present(img):
                    return True
                print("[pro] cache-load produced no image - fallback to pull", file=sys.stderr)
            except Exception as e:
                print(f"[pro] cache-load failed/timed out ({e}) - fallback to pull", file=sys.stderr)
            finally:
                # Never leak the decompressor child on any failure/timeout path.
                if zp is not None and zp.poll() is None:
                    try:
                        zp.kill(); zp.wait(timeout=10)
                    except Exception:
                        pass
    print(f"[pro] pull {img}", file=sys.stderr)
    try:
        subprocess.run(["docker", "pull", img], timeout=3600)
    except Exception as e:
        print(f"[pro] pull failed/timed out ({e})", file=sys.stderr)
    if not _image_present(img):
        return False
    _save_image_to_cache(img)  # populate the host cache so future re-runs don't re-pull
    return True


def assert_seed_is_git_directory(src: pathlib.Path) -> None:
    """The mounted seed must have a real ``.git`` DIRECTORY, not a worktree pointer file.

    `cp -a` copies the pointer file verbatim, and inside the container the path it names does
    not exist — so the seeded /obo-repo has no usable git identity: the seed stamp, the
    `merge-base` lineage rail (entrypoint_pro.sh), and the self-edit accounting all silently
    degrade. Our own habit of pinning seeds with `git worktree add --detach` produces exactly
    that shape, so this long-implicit invariant is now checked out loud.

    Raises ``SeedShapeRefused`` — a ``RuntimeError``, deliberately NOT the ``SystemExit`` this
    used to raise: ``SystemExit`` derives from ``BaseException``, so the callers' typed-refusal
    handlers never ran and the run recorded a generic crash instead of the ``seed_shape`` refusal.
    Both callers turn it into a recorded refusal and a nonzero return, so the process still exits
    nonzero and the manifest's ``exit_code`` matches what the process actually returns.
    """
    git_path = pathlib.Path(src) / ".git"
    if git_path.is_dir():
        return
    raise SeedShapeRefused(
        "seed_is_not_a_git_directory",
        f"error: the mounted seed {src} has no real .git directory ({git_path} is "
        f"{'a file (git worktree pointer)' if git_path.exists() else 'missing'}). The container "
        "seeds /obo-repo with `cp -a`, so a worktree pointer leaves the agent without git "
        "identity (no seed stamp, no merge-base lineage). Use a full clone at the pinned commit."
    )


def run_instance(cid: str, row: dict, args, api_key: str, seed_settings: pathlib.Path,
                 task_total: float) -> dict:
    out = (ensure_outside_repo(pathlib.Path(args.out_dir).expanduser(), SRC) / cid.replace("/", "_")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "problem_statement.txt").write_text(build_prompt(row, args.self_improve), encoding="utf-8")
    pretask_on = bool(getattr(args, "pretask_evolution", False))
    if pretask_on:
        (out / "pretask_evolution_prompt.txt").write_text(
            build_pretask_evolution_prompt(row, getattr(args, "solve_step_budget", 0)),
            encoding="utf-8",
        )
    img = f"{IMG_REPO}:{row['dockerhub_tag']}"
    libc = image_libc(img) if docker_pull_if_missing(img) else None
    if libc is None:
        # Image absent after cache-load + pull (or probe could not run): the task never
        # executed. Non-permanent infra (a retry can re-load from the host cache).
        print(f"[pro] {cid}: SOLVE_INFRA_SUSPECT reason=image_unavailable", file=sys.stderr)
        return {"instance_id": cid, "model_name_or_path": args.model_name, "model_patch": "",
                "timed_out": False, "infra_suspect": True, "health_rollback": False,
                "infra_reason": "image_unavailable", "image_ref": img,
                "refl_line": "", "solve_line": "", "quiet_line": ""}
    env_vol = "oboros-env" if libc == "glibc" else "oboros-env-musl"
    install_in_image = False
    if not volume_exists(env_vol):
        if libc == "musl":
            # No musl conda env volume (musllinux wheels for tree-sitter et al. are
            # unreliable). Install Ouroboros INTO the Alpine task image at container
            # start instead — the Terminal-Bench install-in-image transport, with a
            # graceful degrade without tree-sitter. glibc still uses the prebuilt volume.
            install_in_image = True
            print(f"[pro] {cid}: musl image, no '{env_vol}' -> install-in-image transport", file=sys.stderr)
        else:
            print(f"[pro] {cid}: SKIP - missing env volume '{env_vol}' for libc={libc}", file=sys.stderr)
            return {"instance_id": cid, "model_name_or_path": args.model_name, "model_patch": "",
                    "timed_out": False, "infra_suspect": True, "health_rollback": False,
                    "infra_reason": "libc_skip",
                    "libc_skip": f"{libc}:{env_vol}", "refl_line": "", "solve_line": "", "quiet_line": ""}
    if str(os.environ.get("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "")).lower() not in {"1", "true", "yes"}:
        print("[pro] refusing to inject the provider key into an untrusted Pro task container; set OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 for audited local smoke only", file=sys.stderr)
        return {"instance_id": cid, "model_name_or_path": args.model_name, "model_patch": "",
                "timed_out": False, "infra_suspect": True, "health_rollback": False,
                "secret_opt_in_required": True, "refl_line": "", "solve_line": "", "quiet_line": ""}
    cname = "obopro" + (getattr(args, "volume_suffix", "") or "") + "-" + norm(cid).replace("__", "-").replace("_", "-").replace(".", "-").lower()[:84]
    M = lambda h, c, ro=True: ["-v", f"{h}:{c}" + (":ro" if ro else "")]
    # Pre-task evolution wiring is fully flag-gated: with --pretask-evolution off
    # (the default) the docker command, mounts, and container env are unchanged.
    pretask_flags = []
    if pretask_on:
        pretask_flags = [
            "-e", "OBO_PRETASK_EVOLUTION=1",
            "-e", f"OBO_PRETASK_EVOLUTION_WAIT_MAX={getattr(args, 'pretask_evolution_wait_max', 0)}",
            "-e", f"OBO_SOLVE_STEP_BUDGET={getattr(args, 'solve_step_budget', 0)}",
            *M(out / "pretask_evolution_prompt.txt", "/opt/pretask_evolution_prompt.txt"),
        ]
    mem_flags = []
    if args.mem_limit:
        # --memory-swap == --memory disables swap so a runaway allocation is
        # capped at the RAM limit (clean OOM, exit 137) rather than swapping the
        # host to death. See README "Diagnosing SIGKILL / OOM".
        mem_flags = ["--memory", args.mem_limit, "--memory-swap", args.mem_limit]
    # The named provenance override (owner Q8) is forwarded ONLY when the operator set it, so a
    # normal run cannot accidentally inherit a permissive attestation posture.
    override_env = (
        ["-e", "OBO_ALLOW_EVOLVED_VOLUME=1"]
        if str(os.environ.get("OBO_ALLOW_EVOLVED_VOLUME", "")).strip().lower() in {"1", "true", "yes"}
        else []
    )
    # Use exactly the bindings admitted before discovery, even if the host environment changed.
    docker_env = dict(os.environ)
    providers = getattr(args, "_providers", None) or {**provider_environment(), "OPENROUTER_API_KEY": api_key}
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"):
        docker_env.pop(key, None)
    docker_env.update(providers)
    cmd = ["docker", "run", "--rm", "--pull=never", "--name", cname,
        *mem_flags, *override_env,
        # Name-only env form: docker forwards the value from our process environment
        # (set below) so the live key never appears in the host argv / `ps` output.
        *(flag for key in providers for flag in ("-e", key)),
        "-e", f"OUROBOROS_MODEL={args.solve_model}",
        "-e", f"OUROBOROS_MODEL_LIGHT={args.solve_model}",
        "-e", f"OUROBOROS_MODEL_FALLBACKS={args.solve_model}",
        # Runtime mode flows from the generated settings profile (seed settings.json);
        # only force it via env when --runtime-mode is explicitly set, so a profile's
        # mode is never silently overridden. Committed profiles all carry pro
        # (v6.55.0 container-bench default); pass --runtime-mode light for an ablation.
        *(["-e", f"OUROBOROS_RUNTIME_MODE={args.runtime_mode}"] if args.runtime_mode else []),
        "-e", "OUROBOROS_PRE_PUSH_TESTS=0",
        "-e", f"TOTAL_BUDGET={task_total}",
        "-e", f"OUROBOROS_PER_TASK_COST_USD={args.per_task_cost}",
        "-e", f"OBO_BASE_COMMIT={row['base_commit']}",
        "-e", f"OBO_INSTANCE_ID={cid}",
        "-e", f"OBO_ATTEMPT_ID={run_records.attempt_id(out)}",
        "-e", f"OBO_REPO={row.get('repo','')}",
        "-e", "OBO_WORKDIR=/app",
        "-e", f"OBO_SOLVE_TIMEOUT={args.solve_timeout}",
        "-e", f"OBO_ABSORB_MAX={args.absorb_max}",
        "-e", f"OBO_REFLECT_MIN={args.reflect_min}",
        "-e", f"OBO_REFLECT_MAX={args.reflect_max}",
        "-e", f"OBO_QUIET_STABLE={args.quiet_stable}",
        "-e", "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS=true",
        "-e", f"OBO_SELFIMPROVE={int(args.self_improve)}",
        *(flag for key, (value, _why) in BY_ENVIRONMENT.items() for flag in ("-e", f"{key}={value}")),
        "-e", f"OBO_MEMORY_MODE={args.memory_mode}",
        "-e", f"OBO_DISABLE_TOOLS={args.disable_tools}",
        # Workspace-root passthrough (v6.56.0): the entrypoint defaults to /app as
        # the active external workspace; forward an explicit host override (incl.
        # the EMPTY string = legacy rootless user_files mode) only when set.
        *(["-e", f"OBO_SOLVE_WORKSPACE_ROOT={os.environ['OBO_SOLVE_WORKSPACE_ROOT']}"]
          if "OBO_SOLVE_WORKSPACE_ROOT" in os.environ else []),
        "-e", f"OBO_INSTALL_IN_IMAGE={1 if install_in_image else 0}",
        # glibc mounts the prebuilt conda env volume read-only; musl install-in-image
        # builds a venv inside the task image instead (no volume mounted).
        *([] if install_in_image else ["-v", f"{env_vol}:/opt/miniconda3/envs/oboros:ro"]),
        "-v", f"obo-repo{(getattr(args, 'volume_suffix', '') or '')}:/obo-repo", "-v", f"obo-data{(getattr(args, 'volume_suffix', '') or '')}:/obo-data",
        *M(SRC, "/opt/ouroboros-ro"),
        *M(seed_settings, "/opt/oboros-settings-ro.json"),
        *M(PRO / "entrypoint_pro.sh", "/opt/entrypoint_pro.sh"),
        *M(out / "problem_statement.txt", "/opt/problem_statement.txt"),
        *pretask_flags,
        "-v", f"{out}:/out",
        "--entrypoint", "bash", img, "/opt/entrypoint_pro.sh"]
    kill_container(cname)
    timed_out = False
    oom = False
    host_to = args.solve_timeout + args.absorb_max + 1200
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=(None if getattr(args, "no_hard_timeouts", False) else host_to), env=docker_env)
        oom_note = ""
        if r.returncode == 137:
            oom = True
            oom_note = (
                f"\n[driver] container exited 137 (SIGKILL) — likely OOM at --mem-limit={args.mem_limit}. "
                "A worker killed mid-task with 'signal 9 — terminal' is usually this. Check for an "
                "unbounded operation (e.g. search over a root that resolved to '/'); raise --mem-limit "
                "or narrow the task. Host dmesg shows the kernel OOM line.\n"
            )
        img_note = ""
        if r.returncode != 0 and "No such image" in (r.stderr or ""):
            # --pull=never: image evicted between the libc probe and this run.
            img_note = "\nSOLVE_INFRA_SUSPECT reason=image_unavailable (--pull=never: image gone before run)\n"
        (out / "container.log").write_text(r.stdout + "\n" + r.stderr + oom_note + img_note, encoding="utf-8")
    except subprocess.TimeoutExpired as e:
        timed_out = True
        dec = lambda b: b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")
        (out / "container.log").write_text("[driver] CONTAINER TIMEOUT\n" + dec(e.stdout) + "\n" + dec(e.stderr), encoding="utf-8")
        kill_container(cname)
        print(f"[pro] {cid}: TIMEOUT (host) - continuing", file=sys.stderr)

    res = read_outputs(cid, out, args, img=img, timed_out=timed_out, oom=oom)
    try:
        res["image_id"] = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", img],
                                         capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        pass
    return res


def read_outputs(cid: str, out: pathlib.Path, args, *, img: str = "", timed_out: bool = False, oom: bool = False) -> dict:
    """What a task's container left in its folder. Files only: a resumed task makes no docker call.

    ``model_patch`` is the capture the container itself vouched for. One it never finished is an
    infrastructure failure, not a task the agent left without a patch."""
    def loaded(name: str) -> dict:
        try:
            value = json.loads((out / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    patch, problem = run_records.captured_patch(out, {"attempt_id": run_records.attempt_id(out)})
    clog = (out / "container.log").read_text(encoding="utf-8", errors="replace") if (out / "container.log").exists() else ""
    timed_out = timed_out or clog.startswith("[driver] CONTAINER TIMEOUT\n")
    ilog = (out / "install.log").read_text(encoding="utf-8", errors="replace") if (out / "install.log").exists() else ""
    se = out / "solve_events.jsonl"
    api_net = api_ctx = 0
    n_events = 0
    _CTX = ("prompt is too long", "input is too long", "context length",
            "maximum context", "context_length", "too many tokens")
    if se.exists():
        with se.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.strip():
                    n_events += 1
                if '"llm_api_error"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(ev, dict) or ev.get("type") != "llm_api_error":
                    continue
                data = ev.get("data", {})
                if not isinstance(data, dict):
                    continue
                err = str(data.get("error", "")).lower()
                if any(t in err for t in _CTX):
                    api_ctx += 1
                else:
                    api_net += 1
    def grep1(marker: str) -> str:
        for ln in clog.splitlines():
            if marker in ln:
                return ln.strip()
        return ""
    infra_suspect = "SOLVE_INFRA_SUSPECT" in (clog + "\n" + ilog)
    infra_reason = "infra_suspect" if infra_suspect else ""
    for line in (clog + "\n" + ilog).splitlines():
        if "SOLVE_INFRA_SUSPECT reason=" in line:
            infra_reason = line.split("SOLVE_INFRA_SUSPECT reason=", 1)[1].split()[0].strip()
            break
    if problem and n_events >= 2 and not (infra_suspect or timed_out or oom):
        infra_suspect, infra_reason = True, problem
    absorb, task_result = loaded("absorb.json"), loaded("solve_result.json")
    res = {"instance_id": cid, "model_name_or_path": args.model_name, "model_patch": patch,
           # gate-relevant count = network transients, not context overflow
           "timed_out": timed_out, "api_errors": api_net, "api_ctx": api_ctx,
           "oom": oom, "n_events": n_events, "image_ref": img,
           "infra_suspect": infra_suspect,
           "infra_reason": infra_reason,
           "health_rollback": ("HEALTH_GATE_ROLLBACK" in clog) or ("PRETASK HEALTH-GATE FAILED" in clog),
           "selfedit": loaded("selfedit.json"),
           "seed_attestation": loaded("seed_attestation.json"),
           "served_settings": loaded("served_settings.json") or {"available": False},
           "task_result": task_result,
           "task": task_receipt(task_result, model=getattr(args, "_benchmark_model", getattr(args, "solve_model", "")),
                                withheld_tools=getattr(args, "disable_tools", ""), no_web=True),
           "evolution_degraded": bool(absorb.get("degraded")),
           "absorb_reason": str(absorb.get("reason", "")),
           "refl_line": grep1("knowledge files:"),
           "solve_line": grep1("ROOT-RUN patch="),
           "quiet_line": grep1("[pro] evolution:")}
    if getattr(args, "pretask_evolution", False):
        res["pretask_evolution"] = loaded("pretask_evolution.json")
    return res


def normalize_result(row: dict, cid: str, args) -> dict:
    defaults = {
        "instance_id": cid,
        "model_name_or_path": args.model_name,
        "model_patch": "",
        "timed_out": False,
        "infra_suspect": False,
        "health_rollback": False,
        "infra_reason": "",
        "api_errors": 0,
        "api_ctx": 0,
        "oom": False,
        "n_events": 0,
        "image_ref": "",
        "image_id": "",
        "refl_line": "",
        "solve_line": "",
        "quiet_line": "",
        "selfedit": {},
        "seed_attestation": {},
        "served_settings": {"available": False},
        "evolution_degraded": False,
        "absorb_reason": "",
    }
    return {**defaults, **(row or {})}


def build_timeline_row(order: int, cid: str, res: dict, spent_after: float | None, flags: list) -> dict:
    """Build one timeline.jsonl row.

    Persists the infra non-execution markers (`infra_suspect`,
    `secret_opt_in_required`, `libc_skip`) so auto_run.run_one can hard-stop on a
    secret-injection refusal and avoid counting a skipped/non-executed task as a
    LEGIT last-good. Dropping them here would silently re-break that handoff.
    """
    se = res.get("selfedit") or {}
    return {"order": order, "instance_id": cid,
            "patch_bytes": len(res["model_patch"].encode("utf-8", "replace")),
            "ts": datetime.now(timezone.utc).isoformat(),
            "spent_after_usd": spent_after, "flags": flags,
            "infra_suspect": bool(res.get("infra_suspect")),
            "infra_reason": str(res.get("infra_reason") or ""),
            "secret_opt_in_required": bool(res.get("secret_opt_in_required")),
            "libc_skip": res.get("libc_skip", ""),
            "api_errors": res["api_errors"], "api_ctx": res["api_ctx"],
            "oom": bool(res.get("oom")), "n_events": int(res.get("n_events", 0)),
            "image_ref": str(res.get("image_ref", "")), "image_id": str(res.get("image_id", "")),
            "refl": res["refl_line"], "quiet": res["quiet_line"],
            # Provenance of THIS attempt: which agent identity produced the patch (seed stamp /
            # lineage verdict from inside the container), needed to attribute a result.
            "seed_attestation": res.get("seed_attestation") or {},
            # What that container's own server said it ran on, and what the task's own record proves.
            "served_settings": res.get("served_settings") or {"available": False},
            "task_receipt": res.get("task") or {"available": False},
            "commits_added": se.get("commits_added", 0),
            "loc_added": se.get("loc_added", 0), "loc_removed": se.get("loc_removed", 0),
            "tools_added": se.get("tools_added", []), "verdicts": se.get("verdicts", {}),
            "self_rollback": se.get("health_rollback", False),
            # Present only under --pretask-evolution; baseline timeline rows are unchanged.
            **({"pretask_evolution": res["pretask_evolution"]} if "pretask_evolution" in res else {}),
            "evolution_degraded": res.get("evolution_degraded", False),
            "absorb_reason": res.get("absorb_reason", "")}


def served_settings_summary(timeline: list[dict]) -> dict[str, Any]:
    """Each different set of settings the tasks' own servers reported, and how many tasks reported none.

    The spending cap grows with every task, so it alone does not make two answers different."""
    answers = [{**seen, **{name: {k: v for k, v in seen[name].items() if k != "TOTAL_BUDGET"}
                          for name in ("settings", "different_from_fresh") if name in seen}}
               for row in timeline if (seen := row.get("served_settings") or {}).get("available")]
    counted: dict[str, dict] = {}
    for answer in answers:
        key = json.dumps(answer, sort_keys=True)
        entry = counted.setdefault(key, {**answer, "task_count": 0})
        entry["task_count"] += 1
    return {"observed_tasks": len(answers), "unobserved_tasks": len(timeline) - len(answers),
            "distinct": list(counted.values())}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line as the run uses it. ``auto_run`` reads its children's command lines here too."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV_DEFAULT))
    ap.add_argument("--full-set", action="store_true", help="run the full HF ScaleAI/SWE-bench_Pro test split instead of the CSV order")
    ap.add_argument("--start", type=int, default=1, help="first task index (1-based, from CSV)")
    ap.add_argument("--limit", type=int, default=2, help="number of tasks to run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--settings", default=str(PRO / "settings_base.json"),
                    help="benchmark base settings.json (committed template, not a personal agent folder)")
    ap.add_argument("--solve-model", default="openai/gpt-5.5")
    ap.add_argument("--total-budget", type=float, default=500.0)
    ap.add_argument("--per-task-cost", type=float, default=25.0)
    ap.add_argument("--mem-limit", default="8g",
                    help="docker --memory cap per instance container (e.g. 8g). Bounds a runaway "
                         "search/process so it OOMs the container cleanly (exit 137) instead of the "
                         "host OOM-killer ambiguously SIGKILLing the worker. Empty string disables.")
    ap.add_argument("--model-name", help="prediction label (default: derived from --solve-model)")
    ap.add_argument("--solve-timeout", type=int, default=4500,
                    help="root task timeout for solving /app.")
    ap.add_argument("--no-hard-timeouts", action="store_true",
                    help="do not impose a host subprocess timeout around the task container. "
                         "Use with --solve-timeout 0 for step-budget-style SWE Pro experiments.")
    ap.add_argument("--pretask-evolution", action="store_true",
                    help="OPTIONAL (default OFF): run native task-specific self-evolution before each solve, "
                         "sharing obo-repo/obo-data across the sequence. The baseline path is unchanged "
                         "when this flag is absent.")
    ap.add_argument("--pretask-evolution-wait-max", type=int, default=0,
                    help="max seconds to wait for pre-task evolution absorption; 0 means no hard cutoff")
    ap.add_argument("--solve-step-budget", type=int, default=0,
                    help="optional descriptive solve step/round budget passed to the pre-task evolution prompt")
    ap.add_argument("--cadence", default="every_n:1",
                    help="native post-task evolution cadence: every_n:<k> | llm | off (default every_n:1).")
    ap.add_argument("--review-slots", type=int, default=3,
                    help="reviewer slot count (all pinned to --solve-model). 1 = single reviewer "
                         "(loud single_reviewer_no_diversity). Default 3 (back-compat).")
    ap.add_argument("--review-effort", default="",
                    help="reasoning effort for review + scope-review; empty = take from the profile.")
    ap.add_argument("--runtime-mode", default="",
                    help="OUROBOROS_RUNTIME_MODE override (light|advanced|pro); empty = take from the profile.")
    ap.add_argument("--image-input-mode", default="",
                    help="OUROBOROS_IMAGE_INPUT_MODE override (auto|inline|caption|off); empty = take from the profile.")
    ap.add_argument("--memory-mode", default="",
                    help="per-task solve memory mode (shared|forked|empty); empty = entrypoint default "
                         "(empty child drive, v6.56.0 — the measured artifact is the harness, not carried memory).")
    ap.add_argument("--disable-tools",
                    default="web_search,browse_page,browser_action,analyze_screenshot,vlm_query,view_image,youtube_transcript,claude_code_edit,switch_model",
                    help="comma-separated tools withheld from the solve task. Default disables web/browser/vision "
                         "and youtube transcript lookup, the external coding gateway, and model switching. "
                         "Drop view_image from the list to allow native inline vision. The tools that bring in "
                         "outside material or install skills are always withheld: the method forbids the web.")
    ap.add_argument("--absorb-max", type=int, default=1800,
                    help="max wait for absorbed evolution cycle after a task (seconds). Cycle = "
                         "separate evolution task (review triad) plus os.execvpe restart.")
    ap.add_argument("--reflect-min", type=int, default=30, help="deprecated: wait-until-quiet was replaced by wait-for-absorb")
    ap.add_argument("--reflect-max", type=int, default=900, help="deprecated: see --absorb-max")
    ap.add_argument("--quiet-stable", type=int, default=25, help="deprecated")
    ap.add_argument("--baseline", action="store_true",
                    help="baseline E1': disable the code-evolution channel (POST_TASK_EVOLUTION=false). This is the default; kept for compatibility.")
    ap.add_argument("--evolution", action="store_true",
                    help="enable the native post-task evolution channel for E1v2 comparisons")
    ap.add_argument("--self-improve", action="store_true",
                    help="deprecated alias for --evolution; kept for auto_run compatibility")
    ap.add_argument("--selfimprove-timeout", type=int, default=900,
                    help="deprecated in single-root mode; kept for compatibility")
    ap.add_argument("--reset-state", action="store_true",
                    help="recreate obo-repo/obo-data volumes and archive the old results before assigning a new cohort")
    ap.add_argument("--volume-suffix", default=None,
                    help="suffix for obo-repo/obo-data volumes AND container names, e.g. -w1 for a parallel worker. "
                         "Default: a name drawn from --out-dir, so a new folder starts on fresh volumes. "
                         "Empty = the shared obo-repo/obo-data.")
    ap.add_argument("--allow-dirty-seed", action="store_true",
                    help="record and proceed with an unclean/unidentifiable seed checkout instead "
                         "of refusing (a dirty seed writes a '-dirty' manifest: not submittable)")
    ap.add_argument("--pause-on-api-err", type=int, default=0,
                    help="pause after a task whose api_errors count exceeds N (manual check: transient interruption vs legitimate recovery). -1 disables pausing")
    args = ap.parse_args(argv)
    if args.model_name is None:
        args.model_name = default_model_label(args.solve_model)
    args.self_improve = (bool(args.evolution or args.self_improve) and not args.baseline
                         and args.cadence.strip().lower() != "off")
    args.disable_tools = with_no_web_tools(args.disable_tools)
    return args


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key and not os.environ.get("OPENAI_API_KEY", "").strip():
        print("error: neither OPENROUTER_API_KEY nor OPENAI_API_KEY is set", file=sys.stderr); return 2

    out_dir = assert_outside_repo(pathlib.Path(args.out_dir).expanduser(), SRC)
    # NOTHING but argv-shaped derivation until admission inside `_run_schedule`. The task order
    # comes from a CSV read or a `datasets` download and the row bodies from Hugging Face, so
    # resolving them here killed the process — on a missing CSV, a parse error, an ImportError,
    # an offline hub — with no manifest on disk at all. The DECLARED selector below is pure
    # argv and is what admission records; the resolved ids amend it immediately afterwards.
    # (`settings_snapshot` used to be read here too and threaded through `_run_schedule`, which
    # never used it: a pre-admission file read for a dead parameter.)
    args.volume_suffix = vsuf = run_volume_suffix(out_dir, args.volume_suffix)
    return _run_schedule(args, out_dir, vsuf, api_key)


def _run_schedule(args, out_dir: pathlib.Path, vsuf: str, api_key: str) -> int:
    """The run itself, split out of ``main()`` so the schedule keeps one scope of its own.

    Task DISCOVERY happens here, after admission, for the reason above; ``missing`` is derived
    from it. This signature has to stay inside the 8-parameter cap the review checklist asserts
    (``docs/DEVELOPMENT.md``).
    """
    selector = {"source": "full_set" if args.full_set else str(pathlib.Path(args.csv).expanduser()),
                "start": int(args.start), "limit": int(args.limit)}
    # Provenance + admission, BEFORE the first paid task: until v6.75.0 this driver wrote no
    # manifest at all, so the universal seed gate could not protect the one benchmark where a
    # dirty seed actually happened. The manifest is built once here (the gate runs inside it),
    # augmented as the run progresses, and rewritten at the end. A run the seed gate refuses must
    # not pull the utility image either (a mutation of the SHARED docker daemon) — that moved
    # behind the gate too.
    manifest_path = out_dir / "run_manifest.json"
    manifest = admit_benchmark_run(
        manifest_path,
        benchmark="swe_bench_pro",
        run_root=out_dir,
        repo_dir=SRC,
        requested_task_ids=[],
        require_clean=not args.allow_dirty_seed,
        argv=sys.argv,
        dataset="ScaleAI/SWE-bench_Pro",
        # The TEMPLATE, which is all that exists at admission time; the task loop writes
        # the per-run `_run_settings.json` later. `model_slots` is RE-SNAPSHOTTED from that
        # derived file below — see the comment there: recording the template made the manifest
        # name a model the run never used.
        settings_path=pathlib.Path(args.settings).expanduser(),
        timeout_sec=args.solve_timeout,
        output_paths={
            "run_root": str(out_dir),
            "predictions": str(out_dir / "predictions.jsonl"),
            "timeline": str(out_dir / "timeline.jsonl"),
            "ledger": str(out_dir / run_records.LEDGER),
            "manifest": str(manifest_path),
        },
        harness={
            "driver": "e1v2/run_pro.py",
            "solve_model": args.solve_model,
            "evolution": bool(args.self_improve),
            "cadence": args.cadence,
            "volume_suffix": vsuf,
            "selector": selector,
            "web_policy": {
                "solve_task": "tools withheld at admission",
                "withheld_tools": args.disable_tools.split(","),
                "container_network": "open",
                "evolution_tasks": "separate tasks of the product; this list does not reach them",
            },
        },
        extra={"missing_from_dataset": {"pending": "dataset_loads_after_admission"},
               "outcome": "started"},
    )
    # `admit_benchmark_run` persisted it ALREADY, before anything could refuse — including the
    # seed gate itself, whose refusal payload reaches disk before it raises. A manifest that only
    # reached disk once setup succeeded left a refused run with no durable record of what was
    # refused or why; the operator then had nothing but stderr, which a shard launcher discards.
    # The shared finalization seam below rewrites it with the FINAL typed outcome on every exit
    # path, so an unhandled failure can no longer leave the record saying `started`.
    with finalize_run_manifest(manifest_path, manifest, outcome="completed") as final:
        # One profile and one private environment, captured before discovery and used for every task.
        args = argparse.Namespace(**vars(args), _providers={**provider_environment(), "OPENROUTER_API_KEY": api_key})
        try:
            _, manifest["available_subagents"], manifest["settings_source"], configuration = requested_run(
                args, manifest.get("source") or {})
        except SettingsRefused as refused:
            print(f"[pro] {refused}", file=sys.stderr)
            final.update(outcome="refused", exit_code=SETTINGS_REFUSED_EXIT, refusal=refused.refusal)
            return SETTINGS_REFUSED_EXIT
        manifest["harness"]["available_subagents_basis"] = "current_request"
        args._benchmark_model = configuration["settings"]["OUROBOROS_MODEL"]
        # TASK DISCOVERY, inside the admitted run: the CSV read / dataset download and every way
        # they can fail are now recorded by the finalization seam. The manifest is then AMENDED
        # with the ids the declared selector resolved to.
        order = read_full_order() if args.full_set else read_csv_order(pathlib.Path(args.csv).expanduser())
        ids = order[args.start - 1: args.start - 1 + args.limit]
        print(f"[pro] sequence ({len(ids)}): " + " -> ".join(norm(i)[:40] for i in ids), file=sys.stderr)
        if ids and (twice := run_records.duplicate_assignments(order)):
            final.update(outcome="refused", exit_code=SETTINGS_REFUSED_EXIT,
                         refusal={**SETTINGS_REFUSAL, "stage": "selection", "reason": "duplicate_assignments",
                                  "instance_id": twice[0]})
            return SETTINGS_REFUSED_EXIT
        rows = load_pro_rows(ids) if ids else {}
        missing = [i for i in ids if i not in rows]
        if missing:
            print(f"[pro] !! missing from dataset (skip): {missing}", file=sys.stderr)
        manifest["requested_task_ids"] = [str(task_id) for task_id in ids]
        manifest["requested_count"] = len(ids)
        manifest["extra"]["missing_from_dataset"] = missing
        # Seed SHAPE is asserted here, after the manifest is on disk — not before admission. A
        # worktree-pointer `.git` is precisely the refusal whose durable record matters (the
        # container `cp -a`s the pointer and the agent ends up with no git identity), and checking
        # it earlier made the admission seam stop being the outer boundary it claims to be.
        try:
            assert_seed_is_git_directory(SRC)
        except SeedShapeRefused as refused:
            print(f"[pro] FATAL: {refused}", file=sys.stderr)
            final.update({"outcome": "refused", "exit_code": 2,
                          "refusal": {"stage": "seed_shape", "exit_code": 2,
                                      "reason": refused.reason}})
            return 2
        # Whose answers lie here is settled before docker is touched: a patch made with another model,
        # settings, tool list or checkout stops the run instead of entering this one's score.
        folder = run_records.RunFolder(out_dir, configuration)
        VREPO, VDATA = "obo-repo" + vsuf, "obo-data" + vsuf
        volumes_ready = False
        manifest["harness"]["volumes"] = {"repo": VREPO, "data": VDATA, "fresh": None}

        def read_captured(cid):
            return read_outputs(cid, run_records.task_folder(out_dir, cid), args,
                                img=f"{IMG_REPO}:{rows[cid]['dockerhub_tag']}")

        try:
            if args.reset_state:
                folder.reset(ids, reset_volumes=True)
                reset_run_volumes((VREPO, VDATA))
                manifest["harness"]["volumes"]["fresh"] = True
                (out_dir / run_records.RESET_PENDING).unlink()
                reusable = set()
            else:
                reusable = folder.open({cid: str(rows[cid].get("base_commit") or "") for cid in ids if cid in rows},
                                       empty_result=read_captured)
            folder.assign(ids, missing)
        except (subprocess.CalledProcessError, FileNotFoundError):
            if not args.reset_state or not (out_dir / run_records.RESET_PENDING).exists():
                raise
            print("[pro] REFUSED: volume reset did not finish; retry --reset-state before resuming.", file=sys.stderr)
            final.update(outcome="refused", exit_code=2,
                         refusal={"stage": "volume_reset", "reason": "volume_reset_failed", "exit_code": 2})
            return 2
        except run_records.ResultsFromAnotherRun as refused:
            print(f"[pro] REFUSED: {refused}. The recorded answers were not changed; use a new --out-dir, "
                  "or move this folder aside.", file=sys.stderr)
            final.update(outcome="refused", exit_code=SETTINGS_REFUSED_EXIT,
                         refusal={**refused.refusal, "exit_code": SETTINGS_REFUSED_EXIT})
            return SETTINGS_REFUSED_EXIT
        # Record the requested model, seat count, effort and template delivery BEFORE
        # the task loop; the retained finalizer persists them on every exit. When every
        # selected task resumes, no settings file is written and this stays the record.
        manifest["model_slots"] = single_model_slot_snapshot(
            args.solve_model,
            review_slots=args.review_slots,
            review_effort=args.review_effort,
        )
        manifest["harness"]["settings_template"] = str(pathlib.Path(args.settings).expanduser())
        # The amendments above ride the RETAINED dict: `finalize_run_manifest` writes this same
        # path on every exit path, merging the terminal outcome/exit_code as it goes. Publishing
        # here instead put a pre-merge record — no terminal outcome at all — at the path a
        # reader consumes, and an interruption before context exit left it durable.
        # Enforced for the whole family by launcher_audit Invariant C.
        timeline: list[dict] = []

        def persist() -> None:
            run_records.write_rows(out_dir / "timeline.jsonl", timeline)

        for i, cid in enumerate([c for c in ids if c in rows], 1):
            row = rows[cid]
            img = f"{IMG_REPO}:{row['dockerhub_tag']}"
            cid_dir = run_records.task_folder(out_dir, cid)
            # Resume: an earlier (possibly teardown-killed) invocation of this same run left the
            # answer. The record is rebuilt from local files with no docker call.
            if cid in reusable:
                res = normalize_result(read_captured(cid), cid, args)
                settled = folder.rows[cid]["status"] in ("completed", "empty_patch")
                if settled or not res["infra_suspect"]:
                    if settled:
                        res = {**res, "model_patch": folder.predictions.get(cid, {}).get("model_patch", ""), "infra_suspect": False,
                               "infra_reason": "", "task": folder.rows[cid]["details"]["task_receipt"]}
                    else:
                        folder.finish(cid, res)
                    timeline.append({**build_timeline_row(i, cid, res, None, ["RESUME"]),
                                     "original_review_pool": "unknown"})
                    persist()
                    print(f"[pro] RESUME task {i}/{len(ids)}: {norm(cid)[:50]} recorded answer "
                          f"({timeline[-1]['patch_bytes']}B), skipped re-solve (no docker)", file=sys.stderr)
                    continue
            if not volumes_ready:
                ensure_util_image()
                if not args.reset_state:
                    manifest["harness"]["volumes"]["fresh"] = not any(volume_exists(volume) for volume in (VREPO, VDATA))
                    for volume in (VREPO, VDATA):
                        subprocess.run(["docker", "volume", "create", volume], capture_output=True, check=True)
                volumes_ready = True
            docker_pull_if_missing(img)
            # v6.74.0 (C4): read the CUMULATIVE ledger spend on the FIRST task of the
            # invocation too. auto_run drives run_pro per-task (--limit 1, i always 1),
            # so the old `if i > 1 else 0.0` fast-path seeded every task with
            # task_total = per_task_cost while the runtime compared the volume's
            # cumulative ledger against it — the shard-starvation root cause
            # (shard_07: task 1 spent $47.38 of a $50 "total"). ensure_util_image()
            # already guarantees the utility image this read needs.
            spent = read_spent_usd(VDATA)
            if spent is None:
                print("[pro] STOP: cannot read cumulative spend; no new task started", file=sys.stderr)
                final.update(outcome="stopped_early", exit_code=2, stop_reason=BUDGET_UNOBSERVED)
                break
            if spent >= args.total_budget:
                print(f"[pro] STOP: budget ${args.total_budget} exhausted (spent ${spent:.2f})", file=sys.stderr)
                final.update(outcome="stopped_early", exit_code=BUDGET_EXHAUSTED_EXIT, stop_reason=BUDGET_EXHAUSTED)
                break
            task_total = min(args.total_budget, spent + args.per_task_cost)
            seed = _write_settings(out_dir, {**configuration["settings"], "TOTAL_BUDGET": task_total})
            # THE MANIFEST MUST NAME THE MODEL THAT RAN. `model_slot_snapshot` was given
            # `--settings` — the TEMPLATE — but the admitted document applies
            # `pin_single_model(--solve-model)` on top of it, so a run genuinely executed on
            # gpt-5.5 shipped a manifest naming the template's sonnet-4.5, with nothing in the
            # artefact to contradict an auditor who believed it (found by the live SWE-Pro
            # smoke, v6.76.0). Re-snapshotted from the DERIVED settings the container is about
            # to be handed; `harness.settings_template` keeps the template on record.
            manifest["model_slots"] = model_slot_snapshot(seed, env_overrides=False)
            manifest["available_subagents"] = configured_subagents_snapshot(
                seed,
                env_overrides=False,
            )
            manifest["harness"]["settings_derived"] = str(seed)
            print(f"\n[pro] === task {i}/{len(ids)}: {norm(cid)[:50]} === spent=${spent:.2f} cap=${task_total:.2f} lang={row.get('repo_language')}", file=sys.stderr)
            folder.begin(cid, str(row.get("base_commit") or ""))
            res = normalize_result(run_instance(cid, row, args, api_key, seed, task_total), cid, args)
            folder.finish(cid, res)
            flags = [f for f, on in (("TIMEOUT", res["timed_out"]), ("INFRA", res["infra_suspect"]),
                                     ("ROLLBACK", res["health_rollback"])) if on]
            # EARLY persist BEFORE the teardown: the patch is already captured and recorded. The
            # teardown below — dump_state, then the NEXT task's image pull — can hang for
            # hours on a loaded docker daemon (colima). If the orchestrator kills a
            # teardown-hung run, this record is already on disk, so auto_run sees a LEGIT
            # task (timeline row exists) instead of a phantom failure it re-pulls and
            # re-solves. The post-teardown write below corrects spent_after.
            timeline.append(build_timeline_row(i, cid, res, None, flags))   # result durable; post-task spend not read yet
            persist()
            # CAMPAIGN-fatal refusal, decided by the authority both drivers consume. These
            # reasons are properties of the volume, the mounted seed and the settings, so every
            # remaining task would refuse identically: continuing appended one INFRA row per task
            # and still returned 0 with `outcome: completed`, i.e. a zero headline reported as
            # success. `auto_run` already stopped its shard on exactly this set; a DIRECT run_pro
            # invocation (and `orchestrate_probe`, which shells out to it) had no such stop.
            # Tested immediately after the row is persisted (auto_run parses that row) and BEFORE
            # dump_state / read_spent_usd: the volume archival below can hang for hours on a loaded
            # daemon, which would strand the promised refusal and exit code instead of recording it.
            fatal_reason = str(res.get("infra_reason") or "")
            if fatal_reason in FATAL_REASONS:
                served = fatal_reason == SETTINGS_MISMATCH
                print(f"[pro] FATAL: provenance refusal reason={fatal_reason} on task {i} "
                      f"({norm(cid)[:46]}); stopping the schedule instead of refusing every "
                      "remaining task. " + (
                          "served_settings.json names the mismatch. For old web-capable skills use a new "
                          "--volume-suffix to restart evolved state and keep answers, or --reset-state to solve again." if served else
                          "Use a fresh volume or --reset-state; this data root has no benchmark ownership witness."
                          if fatal_reason == DATA_ROOT_UNPROVEN else
                          f"Fix the volume/seed, or set {ALLOW_EVOLVED_VOLUME_ENV}=1 "
                          "to run against a deliberately evolved volume and record it."),
                      file=sys.stderr)
                final.update({
                    "outcome": "refused",
                    "exit_code": 2,
                    "refusal": {"stage": "served_settings" if served else "volume_provenance", "exit_code": 2,
                                "reason": fatal_reason, "task_index": i, "instance_id": cid,
                                **({"refused": res["served_settings"].get("refuse", [])} if served else {})},
                })
                break
            dump_state(cid_dir, VREPO, VDATA, vsuf)
            # Unreadable here stops nothing: the next task reads it again and does not start without it.
            spent_after = read_spent_usd(VDATA)
            timeline[-1] = build_timeline_row(i, cid, res, spent_after, flags)   # accurate spend
            patch_bytes = timeline[-1]["patch_bytes"]
            se = res.get("selfedit") or {}
            shown_spend = f"${spent_after:.2f}" if spent_after is not None else "unknown"
            print(f"[pro] {norm(cid)[:50]}: patch={patch_bytes}B spent={shown_spend} api_err={res['api_errors']} ctx_err={res['api_ctx']} {' '.join(flags) or 'ok'}", file=sys.stderr)
            if args.pretask_evolution:
                pe = res.get("pretask_evolution") or {}
                print(f"[pro]    pretask-evolution: absorbed={pe.get('absorbed', False)} cycles={pe.get('cycles_after', 0)} "
                      f"reason={pe.get('reason', '')} degraded={pe.get('degraded', False)} elapsed={pe.get('elapsed_sec', '?')}", file=sys.stderr)
            if args.self_improve:
                print(f"[pro]    self-edit: commits={se.get('commits_added',0)} loc=+{se.get('loc_added',0)}/-{se.get('loc_removed',0)} "
                      f"tools={len(se.get('tools_added',[]))} verdicts={se.get('verdicts',{})} rollback={se.get('health_rollback',False)}", file=sys.stderr)
            for key in ("solve_line", "refl_line", "quiet_line"):
                if res[key]:
                    print(f"[pro]    {res[key]}", file=sys.stderr)
            print(f"[pro]    dump: data={'OK' if (cid_dir/'obo-data.tgz').exists() else 'NO'} repo={'OK' if (cid_dir/'obo-repo.tgz').exists() else 'NO'}", file=sys.stderr)
            persist()
            if args.pause_on_api_err >= 0 and res["api_errors"] > args.pause_on_api_err:
                final.update(outcome="stopped_early", stop_reason="api_error_pause")
                print(f"\n[pro] ⏸ PAUSED_API_ERR: task {i} ({norm(cid)[:46]}) api_errors={res['api_errors']} > {args.pause_on_api_err}, "
                      f"patch={patch_bytes}B", file=sys.stderr)
                print("[pro]    MANUAL CHECK: legitimate recovery (real patch, events appended) or transient interruption (0B/few edits).", file=sys.stderr)
                print("[pro]    Keep the current data volume. Restoring an earlier data dump would erase spend.", file=sys.stderr)
                break

        manifest["extra"].update({
            "task_count": len(timeline),
            "prediction_count": len(folder.predictions),
            "assigned_count": len(folder.rows),
            "not_run_count": sum(row["status"] == "not_attempted" for row in folder.rows.values()),
            "task_statuses": run_records.status_counts(folder.rows),
            "served_settings": served_settings_summary(timeline),
        })
        print(f"\n[pro] done. tasks={len(timeline)} predictions={len(folder.predictions)} "
              f"assigned={len(folder.rows)} -> {out_dir/'predictions.jsonl'}", file=sys.stderr)
        # The seam's mapping carries the exit status through loop exit: a `break` that stopped the
        # schedule (a campaign-fatal provenance refusal) must not be reported as success. Normal
        # completion leaves the default 0.
        return int(final.get("exit_code") or 0)


if __name__ == "__main__":
    raise SystemExit(main())
