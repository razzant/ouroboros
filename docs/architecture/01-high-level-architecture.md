# 1. High-Level Architecture

I map my launcher, server, client, supervisor and agent core across desktop, systemd, Android and the platform substrate. This chapter maps their topology, gateway, CLI/headless and devtools boundaries and data root. Launcher recovery needs an importable shell (§2). The server admits, routes, observes and kills with work bounded by logical change. Every focus runs in a custodied worker (§5 Conversation lane). Curated module directory: §1.1 (`docs/architecture/01-module-directory.md`).

### Code navigation

`query_code` returns source evidence and local syntax facts, never semantic binding. Operations, limits and rationale: [code navigation contract](../code-navigation.md).

### Devtools boundary

`devtools/` stays outside runtime imports and package discovery; review applies and outputs stay external. Throwaway benchmarks stamp `.ouroboros_isolated_benchmark` in their data root to disable JSONL rotation (`supervisor/state.py`). Each devtool's README keeps its module map and methodology: `devtools/benchmarks/cybergym/` pauses dispatch on typed gates (`cybergym_dispatch.py`); `devtools/benchmarks/cowork_bench/` keeps scoring authority in its audit (`METHODOLOGY.md`); `devtools/benchmarks/osworld/` splits runners from their owner leaves; `devtools/macos_wkwebview/` is the optional system-WKWebView composer check. `devtools/e2e_live/` is the live E2E stand (DEVELOPMENT "Live E2E stand").

The [PLE adapter](../../devtools/benchmarks/ple/README.md) runs the same server and native task tree in an evaluator container, with fresh trial state, one injected model route and task-side MCP tools. Its entry builder exports a pinned source snapshot; runtime code never imports the adapter.

### Gateway Boundary v1

`ouroboros/gateway/` is the sole inbound browser/CLI boundary and `ouroboros/gateways/` holds thin outbound adapters without business logic; `files.py` and `host_service.py` stay separate trust boundaries. Handlers call runtime owners and never duplicate queue/review/settings/lifecycle policy, keeping UI free of agent-body imports and runtime free of ad-hoc browser contracts. `GET /api/contract` publishes endpoint/shape indexes (`docs/CLIENT_CONTRACT.md`) so replacement UIs need no core source. Owner settings writes go through `gateway/owner_settings.py::_owner_update_settings` (lock acquisition is a precondition; timeout refuses before writing) and `CommitBoundary` marks `saved` on both sides so post-commit failures name their step (§7). Frontend: `web/modules/api_client.js` (§11); extensions: `/api/extensions/<skill>/…` and namespaced WS.

### CLI / Headless Boundary

`ouroboros/cli.py` is a gateway client: streaming keeps answers, patches, results and JSONL on stdout, progress on stderr. `POST /api/tasks` admits managed roots (§4); the CLI requires `delegation_role=root`, and `schedule_subagent` alone creates children. Admission reserves id and slot off-loop under one queue lock; cancelling a waiter does not cancel admitted work. Unconfirmed persistence gives 503 `unconfirmed` and keeps the row. Attachments copy into the drive before enqueue; refs grant no host-path authority. Source `run` submits caller-relative paths through the checked numeric `cli_local_http` client (no proxy or redirect), including when `localhost` names the recorded IPv4 port. Unverified connections keep server-side path semantics; a fresh source start without that proof refuses relative task inputs.

Workspace tasks default to `memory_mode=forked`; `shared` refuses external workspaces and runs forked in project scope. Stored `memory_mode` records the request and `drive_root` where it runs, so isolation never relies on relabelling. Forked/empty drives live at `data/state/headless_tasks/<task_id>/data`: forks copy `identity.md`, `WORLD.md` and `registry.md`, plus global knowledge topics and index only for non-project forks; never dialogue, scratchpad, mailbox or history; identity/world/scratchpad writes still land on the canonical root, context keeps repo governance and canonical shared memory, and `memory_export.json` is explicit (never auto-merged).

`--detach` returns on admission; `--no-stream` polls. `run` exits 0 only on `_is_terminal_success`: completed, clean execution, no failed/degraded objective, artifacts finished. `--patch`/`--patch-out` read `workspace_patch.json` (omitted, no-op and failed stay distinct, §6). `--prompt-file`, `--patch-out` and `--result-json-out` name files of the folder the command was called from, in the packaged command too; an output that fails is named and hides neither the answer nor the other files. Files of this task that its result does not hold are named on stderr after it, in the words of the card (`workspace_patch_rules.left_out_line`); attachments the task did not take, as it starts (`cli_receipts.rejected_files`). A command that stops before the answer names the task it leaves, for a second run pays again. Only the outputs that carry the cost wait for it (`--jsonl`, `--result-json-out`; `_await_cost_finality`). Schedules enqueue ordinary tasks (§5); skill `scheduled_tasks` only suggest (`skill_schedule_suggestions.py`). Blank timezones use the DST-aware system zone (else fixed offset); the digest reaches tasks and consciousness.

`packaged_cli` binds the launch tuple and explicit work-root paths to the caller before bootstrap or launch; it runs `ouroboros.cli` in the managed repo via embedded Python (explicit URLs win). Packaged `server` cannot bypass lifecycle; loopback `run --start` and `interactive --start` open the app if its data-root server is not ready. Linux launches it outside the terminal's process session. Builds may bundle Node, ripgrep and Git; launch-time selection never downloads: skills wait for reviewed Node (§6), generic launches stay PATH-first (`process_interpreters.resolve_process_node`: healthy PATH keeps argv/env; missing/dead PATH permits attested bundled prepend, never in a non-local executor), and `search_code` enumerates policy-approved files before ripgrep. Bundled consumers share `bundled_resource_bases()` order (`OUROBOROS_BUNDLE_DIR`, frozen root, interpreter ancestors, source checkout); server/CLI children run managed code, and ancestor lookup lets older launchers start newer checkouts. `embedded_python_env()` protects signed bundles: bytecode goes to `data/state/pycache.noindex`, user installs to `data/state/python-userbase` (`pip_install_target_args()` adds `--user` only there), outranking bundle `site-packages` and never pruned (recovery: delete and relaunch).

The terminal joins app rooms over `/api` and `/ws` ([client contract](../CLIENT_CONTRACT.md#2-where-the-client-lives); module directory §1.1). `cli_rooms.py` uses the recorded main binding (`cli_local_http`) by default. Only verified loopback can match or attach a folder; nested checkouts require a choice. `cli_receipts.py` distinguishes a save receipt from routing feedback on the addressed row; room history resolves uncertain membership. The gateway still owns dialogue, decisions and work. [Terminal use and limits](../../README.md#talk-in-a-terminal).

Workspace binding switches the contextual repo, never the system repo (BIBLE, prompts, review governance); `/api/tasks` and promotion share `workspace_admission.validate_workspace_root()`. Ordinary folders support file/process work; Git needs a worktree. Binding updates defaults, memory, lease, preflight and finalization without dropping top-level tools or the resident Body Map. The workspace executor routes processes, not a sandbox (`executor_ref` is host-owned/inherited; `docker_exec` refuses unmapped cwds; processes enter custody). Preflight writes `workspace_preflight.json` (`tools_on_path`/`tools_missing_from_path` record `shutil.which` presence, not executability, frozen in durable task metadata; the starting commit is read first, and a late or failed report keeps what was measured beside its error, never a fictitious artifact).

Directory delegated sessions submit `execution.workspaceKind=directory` on `agent` mode after negotiating `mutability.workspaceKinds` (`directory_strategy=direct|copy`, optional `scope_paths`): the engine owns copy/CAS/apply/discard; the host keeps before/after closure on its custody path (no second file engine; `delegate_directory.py`, §6), never judging file/GUI work from an empty text diff. Complete inputs live in the artifact store (`attachment_manifest` preview never substitutes for unreadable full immutable `attachment_manifest_ref`). A new task names no predecessor; only Continue links one task to another (`predecessor_task_id`, §6.2). Self-modification, external workspace and genesis stay distinct; genesis `deliverable_manifest.json` gaps never fail a task; copy/ZIP captures need stable bytes; global/system installs stay policy-reviewed, and `sudo` runs non-interactively (`sudo -n`).

### Runtime topology

Host sign-in startup is an owner opt-in (Host computer, §3) whose only authority is the OS registration (`desktop_autostart.py`: Windows HKCU `Run`; macOS LaunchAgent with `--launch-intent automatic` and no `KeepAlive`; Linux systemd unit for deb/rpm, XDG autostart for AppImage/tar; only packaged launchers exporting a new enough `OUROBOROS_APP_VERSION`; states `unavailable`, `off`, `on`, `other_copy`, `disabled_by_os`; Panic and saved-pause keep authority; `context.py` records `runtime_env.autostart` and `keep_running_after_close`). `OUROBOROS_DESKTOP_KEEP_RUNNING` is offered when `OUROBOROS_DESKTOP_BACKGROUND=1` (Windows/macOS); both on gives a hidden sign-in start with an indicator (§9).

The host measures at every start where the app runs, because an app may have been moved or reinstalled since the last one. The sign-in entry follows such a move: when the copy it names no longer exists, it is pointed at the copy that runs now (`desktop_autostart.py`). A dead command-line link is not repaired at a start but when the link is installed again (`packaged_cli_install.py`).

The computer is asked not to idle-sleep while there is unfinished work (`stay_awake.py`: a macOS power assertion, a Windows power request, `gnome-session-inhibit` in a GNOME session; no other Linux desktop, no server, never the computer under a container). It is one named request per process, no setting: the screen goes dark, a closed lid or Sleep still sleeps, and Windows ends it on battery on Modern Standby laptops. It ends with its process and at most 600 s after its last renewal. The server's `stay_awake` duty decides (§5); the launcher holds one through each restart, whose old server took its own with it. `runtime_env.unattended` tells the mind what work left alone meets here.

`launcher.py` owns PID lock, bootstrap, server, presentation, restart and cleanup outside the managed repo; `server.py` is the self-editable inner runtime (readiness wait has no clock, §2). `loopback_http.open_url` reaches this computer past the environment's and the system's proxy, and any other address through it. The Linux window's engine reads the environment's proxy by itself, so `desktop_media.prepare_linux_bundle` adds this computer to the environment's exceptions before the window exists. Opt-in systemd passes `--launch-intent automatic` so Panic survives, with no restart policy: the launcher owns restarts and the crash fuse ([packaging/systemd/README.md](../../packaging/systemd/README.md)). Spawn custody: POSIX starts a new session/group; Windows creates the server suspended in a kill-on-close Job and refuses without Job custody (only the shared daemon requests breakaway). `data/state/server_process.json` pins birth/command identity: signals re-prove identity, a birth that cannot be compared is settled by the holder of the data lock (`root_is_served_by`), an unmeasurable or unconfirmed predecessor keeps its record and blocks the next generation, and forced cleanup/`kill_worker_tree` spare the daemon subtree (§9).

Every server entry (`server.main`, imported app lifespan) holds `<data>/state/server.lock` for life (`server_entrypoint.admit_data_root`), enforcing one server per data root regardless of repo, PID file or port (records and bindings stay evidence; pre-lock servers go undetected). Under the PID lock, each generation first runs `launcher_server_reaper.py` to reap this install's launcher-started strays on `/proc` hosts only (elsewhere it names the same-install candidates it cannot prove, kills none and stays silent when there are none; Windows does not sweep), never on panic or close.

Durable custody (`process_custody.py`; §9): `spawn_supervised()` ledgers `task|session|daemon` in `process_ledger.jsonl`; the reaper ends an entry whose owner is gone only where the process's birth or its launch identity proves it is the recorded one, never by command class, so dev and packaged installs coexist (daemons stay; companions reap on uninstall or foreign generation; log-only default: `process_would_reap`). `start_parent_lifeline()` group-suicides Python entrypoints on spawner death; multiprocessing children await the parent sentinel. At start (`_orphaned_at_start`), `ppid` 1 is live for a multiprocessing child only as a direct `spawn`/`fork` child of PID 1 (ignoring env, so forkserver adoption stays orphaned), and for a plain subprocess only when `OUROBOROS_PARENT_PID` names it.

Lifecycle: each generation resolves its predecessor, checks Panic and starts the server; ready means the child's published endpoint, proven against its handle, answers health. `RESTART_EXIT_CODE` refreshes metadata/deps (§2); `MAX_CRASH_RESTARTS` within `CRASH_WINDOW_SEC` stops auto-restart; Panic cleans up and exits. Before pywebview Linux checks `DISPLAY`/`WAYLAND_DISPLAY` and packaged GTK's host `libGLESv2.so.2` (libepoxy aborts without it); GTK needs a live display, Qt trusts env alone: probing constructs `QGuiApplication`, which can abort. On failure the launcher still supervises the server, prints the authoritative URL and tries the system browser, which (even a surviving console one) is outside its custody and Emergency Stop; GTK renderer recovery: §2.

#### Android host (experimental)

`android/` shares this repo, Python core, SPA and update channels: the full core runs in an ARM64 GNU/Linux chroot on a Magisk-rooted device with remote LLM APIs (physical qualification limited to Pixel 10a; install/recovery/bridge: `docs/ANDROID_INSTALL.md`).

`android/install.py` provisions `/data/local/ouroboros-phone/rootfs`; `android/provision/` pins upstream inputs and installed dependencies. Inside Linux, `/opt/ouroboros/{repo,data,venv,tools,signing,launcher}` separates mutable source, personal state, venv, tools, personal APK key and immutable seed. `bootstrap/enter-linux` creates private mounts in Android's network namespace and sets `oom_score_adj=0` so root survives and the kernel can recover from OOM. `core-control` is a one-shot start/status entry, never another restart loop: it starts the common launcher with `--host-update` and `--seed-bundle` (§2), keeping any Panic marker on automatic entry.

`bootstrap/update-host` builds the APK (`host/build.py`, persistent `signing/host.keystore`), writes `data/state/android_host.json`, serializes under `android_host.lock` and keeps candidates in `data/android-builds/`. First it calls `provision/runtime.py::ensure_platform`, marking groups `platform_preparing` in `android-sdk/installation.json` before mutating and clearing only after success so an interrupted run or rolled-back Git tree never reads as prepared. `launcher_bootstrap.update_external_host` applies its own `runtime_limits.py` timeout (independent of tool/harness timeouts); the launcher's HTTP readiness window starts only after core spawn, and core health alone claims no native success. Failed or stale native evidence leaves adoption unresolved; ordinary startup keeps the available core and logs `native_update_failed`. Delegated access follows §6: a requested access profile does not prove the kernel can execute its sandbox, so the observed route is qualified.

APK `MainActivity` hosts the SPA while `CoreService` and `BootReceiver` run in `:native` at the same app UID so a WebView renderer replacement never owns the SDK bridge; `BOOT_COMPLETED` uses automatic core entry after unlock (no second core supervisor). `AndroidBridge` exposes typed, bounded operations (packages, Intents, ContentResolver, location, opt-in accessibility, notifications) over a root/host-UID socket. An answer is built whole in the app's memory, so one `content.read` carries at most 2 MiB of a file and says where the next page starts; `android-call --output FILE` follows the pages and writes a file of any size. `android-exec` keeps arbitrary owner-root argv capability. Locally built, personally signed APKs sit outside publisher-artifact attestation.

#### Platform substrate

`platform_layer.py` owns OS observations and lock/process primitives; callers own policy. Probes may be read-only; enforced owner-aware POSIX sidecars prefer writable descriptors for `LOCK_EX`. `kernel_file_locks_enforced` probes each directory once, never on a failed live hold: unsupported locks/`ENOLCK` select a recorded name tier (`O_EXCL` + identity recheck, no kernel exclusion; callers may refuse). Unprobeable directories stay enforced for that call; technical refusals fail closed. A hold needs matching readable descriptor/path identities. Only enforced owner-aware POSIX recovery under a fresh same-inode flock uses the completion marker: evidence of an earlier hold, never present ownership. Confirmed death skips age grace for owner-aware stamps; a denied check is no proof (format, legacy: [PERSISTENCE](../PERSISTENCE.md)). Refresh reports lost ownership (abandon work); release unlinks only the held identity (POSIX under hold; Windows after `LockFileEx` unlock and close, bounded retry). Windows denies access mid-deletion: no-wait calls retry 4 denials; a stale file open elsewhere is contention.

A process is known by its birth, not by its PID (`process_start_time`): the kernel's own start on macOS, ticks qualified by the boot id on Linux, the creation FILETIME on Windows. Where none of them can be read, `ps`'s date is asked in the C locale without `TZ`, so every asker gets one text. The ledger keeps the birth as `start_time_boot` and, beside it, `start_time`: the date an older release compares after a rollback. `process_custody._recorded_identity` answers yes, no or "cannot tell". Two births of one kind settle it alone, because an `exec` changes the command and never the birth; only ticks without a boot id, which come round again after a reboot, need the command beside them. On macOS a row of an older release holds only the date, which another language or time zone spells differently, so it proves or refutes the process only together with the command. A process that cannot be told is spared, its row stays, and nothing signals it. Win32 HANDLEs are full-width; false Job termination BOOL is failure. `shell_process.contained_popen` births Windows children suspended in non-breakaway Jobs; POSIX `WNOWAIT` retains leaders until `retire_tracked` measures no live members (Linux filters `/proc` via kernel `getpgid` and opens `stat` only for candidate members; `unsettled_tracked_children` batches exited held groups on Linux). Root results return; owner/idle/stop retire; Linux `tracked_start` retries pending retirements; unknown retains custody and blocks idle-worker exit. Panic uses held groups/Jobs; group records transfer no Job handle. Bundles: CLI / Headless Boundary; Node: `node_runtime` (lazy export); TCP keepalive: §6 Context fitting.

### Data layout (`~/Ouroboros/`)

Default root (overrides: §7). This tree orients; `docs/PERSISTENCE.md` registers each durable entity's writer, format, schema, retention and reset.

```
~/Ouroboros/
├── .test-evidence/ ← taskless repo tests
├── repo/ ← self-modifying git repo (§2)
│   ├── ouroboros/
│   ├── supervisor/
│   ├── web/ ← SPA (`web/modules/`)
│   ├── docs/ ← books, CHECKLISTS.md, contracts, guides, inventories/
│   └── prompts/ ← SYSTEM.md, SAFETY.md, CONSCIOUSNESS.md
├── data/ ← runtime data root
│   ├── settings.json ← (§7)
│   ├── task_results/ ← `<id>.json` import/export (store-authoritative); artifacts/<task_id>/.artifact_manifest.json, source_handles/delegated_readonly_inputs/, source_handles/previous_versions/ (a person's file before a file tool changed it) (§6)
│   │   └── artifact_versions/<task_id>/ ← a result's own earlier versions
│   ├── task_drives/<task_id>/ ← scratch/manifests
│   ├── task_trees/<root>/blackboard.jsonl ← pruned at root end
│   ├── state/
│   │   ├── state.json ← runtime state and cost projection (not monetary authority)
│   │   ├── queue_snapshot.json ← PENDING/RUNNING projection, `worker_pool_disabled_reason` (§5)
│   │   ├── peer_links.json ← links; peer_links/<id>/ receipts, peer/ sockets
│   │   ├── current.sqlite ← current-facts authority (`.exported-<UTC>` retired)
│   │   ├── usage.sqlite ← monetary authority (docs/USAGE_STORE.md)
│   │   ├── usage_attempts.jsonl ← imported journal/downgrade export
│   │   ├── usage_attempts.quarantine.jsonl ← proven-corrupt rows
│   │   ├── usage_import_watermark.json
│   │   ├── storage_measurement.json ← last two counts (not deletion authority)
│   │   ├── test-durations.json
│   │   ├── request_wire_compatibility.json ← exact-route wire evidence
│   │   ├── capability_evidence.json
│   │   ├── openrouter_models.json
│   │   ├── extra-ca-bundle/<digest>.pem ← merged extra CA
│   │   ├── process_ledger.jsonl ← (Runtime topology)
│   │   ├── installation_scope.json
│   │   ├── task_scopes/
│   │   ├── panic_sweep_pending.json
│   │   ├── obligations/ ← set import/export
│   │   ├── migrations.json ← schema generations, dep fingerprint
│   │   ├── body_adoption/ ← handoff, switch.py, installation_stop.py, lock
│   │   ├── owned_processes.json ← ownership set, pending stops (§9)
│   │   ├── server.lock ← server-lifetime DATA lock; never unlinked
│   │   ├── server_port ← HTTP port handoff
│   │   ├── server_port.bindings.json ← endpoint snapshot (not grant/custody)
│   │   ├── server_process.json
│   │   ├── advisory_review.json ← retired rows kept as stored
│   │   ├── code_intel/<repo_key>/inventory.json ← no source
│   │   ├── evolution_metrics_cache.json
│   │   ├── evolution_campaign.json ← objective, progress, budget
│   │   ├── evolution_checkpoints.jsonl
│   │   ├── post_task_evolution_request.json ← idle-tick promotion signal
│   │   ├── post_task_evolution_counter.json ← per-drive `every_n` counter
│   │   ├── scheduled_tasks.json ← cron/one-shot, `kind:"notify"` (§5)
│   │   ├── claudexor_rotation_provisioning.json
│   │   ├── claudexor_route_health.json
│   │   ├── route_health.json ← revision-bound API connection refusal episodes (§6)
│   │   ├── subscription_census.json ← `.request` triggers read
│   │   ├── subagent_last_delegation.json ← not dispatch authority
│   │   ├── update_letter.json
│   │   ├── update_material.json ← checked range for writer
│   │   ├── projects.json ← durable tombstones
│   │   ├── projects.json.committed ← witness/copy; freshness: `projects.json.lock` (§6)
│   │   ├── project_task_bindings.json ← an older body's bindings (rows: current.sqlite); imported at boot
│   │   ├── ui_preferences.json ← layout prefs, seen-revision ACKs
│   │   ├── i18n/<tag>.json ← beside `<tag>.pending.json`
│   │   ├── cancel_intents.json
│   │   ├── terminal_deliveries.json ← dedupe, receipts, outbox
│   │   ├── extension_companions.json
│   │   ├── extension_reconcile/
│   │   ├── review_continuations/ ← + corrupt/, archived/
│   │   ├── review_migrations/ ← `<ts>-slots-to-pool.json` rollback snapshots
│   │   ├── workspace_executor_processes/
│   │   ├── headless_tasks/<task_id>/data ← forked/empty child drives
│   │   ├── custody_staging/ ← unserved settlement copies
│   │   ├── custody_trash/ ← settled drives, released files, older skill copies
│   │   ├── betterleaks/ ← explicit installer
│   │   ├── cx/ ← Claudexor: immutable `<version>-<sha12>/`, retained `node/<version>-<platform>.g-*`, install.lock
│   │   ├── skill_grant_receipts.json ← (§13)
│   │   └── skills/<name>/ ← per-skill state (PERSISTENCE.md)
│   ├── claudexor/ ← owned Claudexor home (`CLAUDEXOR_CONFIG_DIR`)
│   ├── memory/
│   │   ├── identity.md
│   │   ├── scratchpad.md ← rendered from `scratchpad_blocks.json`
│   │   ├── dialogue_blocks.json ← with `dialogue_summary.md`
│   │   ├── dialogue_meta.json ← chronicle import cursor, nominations
│   │   ├── chronicle/ ← append-only `records.jsonl` authority, disposable `index.sqlite3`
│   │   ├── WORLD.md
│   │   ├── knowledge/ ← `patterns.md`, `improvement-backlog.md`
│   │   ├── deep_review.md
│   │   ├── registry.md ← optional hand-written source registry (`memory_map`); absent means nothing was recorded
│   │   └── owner_mailbox/
│   ├── projects/<id>/knowledge/
│   ├── observability/ ← private CAS: `call_containers/<task>.sqlite` then `blobs/`; `calls/<task>/`, `packs/<task>.xz`
│   ├── services/<task_id>/ ← `<service>.log`, `kept_outputs/` (§9)
│   ├── logs/
│   │   ├── chat.jsonl ← frozen at cutover
│   │   ├── progress.jsonl ← frozen at cutover
│   │   ├── chat_annotations.jsonl
│   │   ├── events.jsonl ← lifecycle, `llm_round`/`llm_usage`, errors
│   │   ├── tools.jsonl
│   │   ├── supervisor.jsonl ← workers/supervisor, cancel trail
│   │   └── task_reflections.jsonl ← early reflections, late-settlement rows
│   ├── archive/ ← rotated logs, rescue snapshots, archived repos; never GC'd
│   ├── uploads/
│   └── opened_files/ ← chat documents opened in other programs, the person's edits included
├── projects/ ← genesis (`OUROBOROS_SUBAGENT_PROJECTS_ROOT`), never GC'd
├── subagent_worktrees/ ← (`OUROBOROS_SUBAGENT_WORKTREE_ROOT`), GC'd; `copies.noindex/`
├── Deliverables/ ← bare `user_files` (`OUROBOROS_DELIVERABLES_ROOT`), never GC'd
└── ouroboros.pid ← auto-released on crash
```

`scripts/regenerate_inventories.py --show data-layout` probes each entry's last literal segment against repository paths and runtime literals, not full path ownership.

---
