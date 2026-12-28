# Delegated-run admission — threat model

**Schema floor is enforced at admission; the boundary is read back per attempt and
DISCLOSED, never required.** Owner: `ouroboros/config.py` (the two floors),
`ouroboros/subagent_route_health.route_health` (the admission decision),
`ouroboros/gateways/claudexor.attempt_containment` (the applied-fact reader) and
`ouroboros/tools/delegate_terminal_evidence.py` and
`ouroboros/delegate_start_instructions.py` (the three-place disclosure). This document is the reason
those numbers and that predicate are what they are; change it in the same commit as the code.

Claudexor owns the mirror document, `docs/DELEGATED_CONFINEMENT.md` in its own tree, which
describes the MECHANISM. This one describes what Ouroboros can know about that mechanism from
the outside, and what it says when the answer is "nothing was applied".

## 1. The asset

The token named by the selected daemon's `control-api.json` is a bearer for
the entire `/v2` control API. A process that reads it can request runs at other
access levels on registered projects. Child-scope instructions do not restrict
what a holder of the daemon token can ask the control API to do.

Ouroboros owns a daemon under `DATA_DIR/claudexor/`:
`CLAUDEXOR_CONFIG_DIR` relocates its complete config, credential, run and daemon
state. A separately configured daemon may use its own runtime home instead.
In either case, changing a child's `HOME` redirects home-relative lookups; it
does not make the actual token path inaccessible.

## 2. The actor

A write-capable `/v2/runs` start sends `agent`, `full` or `workspace_write` access, and
`execution.delegated: true` (`subagents.delegated_run_shape`). Git and skill payloads use `live` in the supplied
snapshot. Git uses a linked worktree at a commit of the target files (`subagent_worktrees.snapshot_commit`, also
for investigations and task copies): shallow/partial clones work, and concurrent target edits do not affect it.
A result commit awaits explicit integration; release retains named evidence, with native disposition leaving
cleanup to custody GC. `workspace: in_place` (Git writers only) uses the starter's write root: edits land
immediately, writers mix, undo uses Git, and no capture is owed. An omitted `workspace` means it only where
that root already is the starter's own private copy (a `self_worktree` helper's, whose whole result its parent
decides on), the engine runs on this computer, no other direct writer may be live there, the continued run had no copy,
and it is no copy of the body whose starter may not write protected paths; everywhere else it means the snapshot, and it refuses nothing
(`delegate_directory.placed_workspace`). The receipt and `resource_ref` record it.
Ordinary folder writers default to `direct` (`live`), identical to explicit `direct` without a scope.
`copy` uses `envelope` and needs nonempty scope (`.` for all).

An ordinary `continue_from` reuses an undisposed snapshot's root, baseline and binding. A released checkout
is restored at handover (captured files, HEAD at baseline); only the successor owes the cumulative patch. A disposed
Git patch means a fresh snapshot. Payload writers need the original snapshot and live baseline: omit the selector
or name the recorded bucket/name, and start fresh explicitly after disposition or drift. Omitted access keeps the
narrower profile; explicit access cannot widen it. Lowering to readonly preserves read scope and separates the prior
patch, replacing live execution with the nondelegated envelope (no workspace override; empty auxiliary roots where negotiated).
Only explicit plan implementation by its recorded starter can widen access under the original and still-current
ceiling (`delegate_plan.py`); legacy plans without one confer nothing.
Plan answers and clarifications stay read-only. `/v2/threads/:id/turns` uses the workspace bound at thread creation;
the turn can carry folder geometry, not `execution.delegated` or a workspace override (`review_thread_continuity`).
Git/payload plans keep their private snapshot; ordinary folders can implement in place under write admission.
A different workspace, including a new scoped copy, needs a fresh executor.
A plan thread refuses a directory copy before registration or trust checks.

The harness can execute model-generated commands under the operator's OS
identity. It is not assumed hostile, but the host cannot review each command
before it runs.

When a private snapshot exists, the host appends a separate typed execution
binding after the immutable inherited work order: the snapshot is the root of the
run's work product and the stable project root is a read-only identity until
explicit integration. Legacy engines exposing only the snapshot as `scope.root` get
the same binding. A resumed session may keep earlier instructions, so each access
line scopes run facts (access; edit, evidence, scratch, copy-local places; a copy's
read-only target) to one run and finds the current binding by identity, not position:
this turn's host facts, at the harness's starting directory; quoted ones are history.
Ordinary Continue restates access and binding (or directory). The binding, `workspace_write` access
line and boundary disclosure share the rule for verification output: disposable process state (test
scratch, package-manager temporaries, build or dependency output that only serves
checks) goes outside every Git working tree: into the run's own scratch, else, where the assignment
allows temporary files, a new directory the run creates exclusively in an allowed location, never
clearing or reusing an existing path; otherwise the dependent check returns unverified
(`UNOWNED_SCRATCH`). safe_test's default parent, named by the launcher's own predicate, is mentioned
only as possibly shared; only a body copy's facts name safe_test itself, which makes its own;
output a tool must keep in the project tree stays only in new files Git ignores: generated
build/dependency output is not automatically excluded from the result-commit capture, Git
ignore rules keep new untracked files out, and tracking overrides them;
durable package downloads go only to the shared download cache the environment facts
name; evidence (reports, logs, sources, repro scripts, intended binaries of any size) goes
under the copy's `.review-evidence/`, whose retention applies no cache, binary, size or
ignore filter. Where the route's catalog row
negotiates `accessControl.auxiliaryWritableRoots` (never a guess from a harness name or
write mechanism) and the start is an Agent `workspace_write` one, the host makes the run's
short scratch at `<container>/w`, under `test_environment.session_scratch_parent()` (`/var/tmp/obs-<random>`
on macOS/Linux); [PERSISTENCE](PERSISTENCE.md) owns its lifecycle. Release spends the nonce last;
a local empty-shell permission refusal gets one identity-checked retry. Unknown shells stay held.
Scratch and `uv`/`pip`/`npm` caches are real, outside Git and reached without links. Only those
workspaces, never containers, markers or records, enter `execution.auxiliaryWritableRoots`;
the binding, seat text and facts name the scratch (`workspace_preflight.session_service_directories`).
A `full` Agent start, whose rights already reach such a folder, gets the same owned scratch with nothing
sent: a private copy's (keyed by its snapshot), an in-place run's (`in-place-<invocation>`), or a reviewer seat's,
never a review thread's turn (its thread owns its clone: by design none is made or fails, `UNOWNED_SCRATCH`).
The binding declares scratch disposable before use (`DISPOSABLE_SCRATCH`). Create one-off measurement
snapshots there. Return the report, script, results, source and hash; explicitly return needed exact
bytes as evidence. Scratch follows its seat or task and parent decision through Continue.
Native profile rights are unchanged; the managed allocator makes only new container/marker metadata
service-readable, widening no grant. IPC or process inspection may still refuse;
keep its command and diagnostics. After inspecting the candidate, the integrating mind may run it through
existing host tools under its own authority, with ordinary OS-user rights (safe_test isolates
environment and process custody, not the OS). No automatic Full, network change,
new verifier or weakened check follows from a refusal.
Any other route gets no such field and a typed limitation in its facts; read-only, a `workspace_write` `tool_policy`
route, an in-place `workspace_write` run, an engine folder copy and a thread's `workspace_write` turns (a review
seat's, a promoted plan's: `thread_turns_carry_no_grant`) keep their on-demand behavior, with no owned scratch. A
remote engine's staged copy leaves the shared cache and default parent on this computer; granted folders and a
`full` run's scratch become the run's own on its host, but a `full` seat has none (`UNOWNED_SCRATCH`). A preparation
that fails (`PREPARATION_FAILURES`: `scratch_unavailable` at full access, `service_directories_unavailable` for a
grant) stops no start: the facts and the binding, in a Continue's turn too, state that start's typed cause. A
`delegate_start` records the bare code on START_REQUESTED (`service_gap`, never sent to the engine); its start and
lookup answers, a restarted caller's saved or still-unbound facts, terminal `delegate_wait` and a refusal returning
its known `pending_invocation_id` repeat it; an argument, binding or fresh refusal repeats none. A review seat keeps
it apart, in its `work_order_source_request`, repeated in `review_source_delivery`. Legacy replay keeps its
recorded request and recreates no path the OS or the original task's drive may have retired. A continuation binds its own start's
rights; one from another task need not reuse prior scratch; a new start replaces scratch removed by OS aging, never
a directory with a different identity. No temp-root sweep or retry fallback is provided.
Capture keeps files new there since the baseline, untracked, staged or committed, out of
the result commit, disclosed, and retains them whole beside it before the copy is
released. Baseline-owned entries, including symlinks, stay product and are neither
followed nor retained as host evidence; a link or special entry in the folder is
recorded and never followed. Only bytes a legacy budget left behind keep the
undisposed copy in custody as their last copy
(`subagent_integration_delegated.run_named_evidence`). A skill-payload
or engine directory product copy is captured whole and names no evidence folder; a
folder investigation's copy is itself its retained evidence. A writable Git copy or
reviewer seat also gets candidate-derived environment facts
(`workspace_preflight.session_environment_facts`), never an install; a read-only
session gets neither a write place nor those facts. Full native access does not make the
binding enforceable by itself; the locked apply check of the saved patch decides whether
integration is safe, and a result that holds exactly the files its copy started from
closes itself as `no_changes`. Excluded nested repositories remain outside the snapshot
inventory, are named on the start receipt and disclosed as an untracked residual
(an ignored clone is not inventoried, and a tracked submodule is not populated). What a
result cannot hold (a Git repository or a submodule the run checked out inside its copy, a
folder Git cannot open) is named, and the writer's checkout stays until apply or reject.

A non-acting write-capable session is an evidence-only investigation (`authority_source: investigation`).
Git-subdirectory investigations start in the matching folder of the linked worktree; refs, stash, hooks and config
are shared because independent clones failed on shallow and partial sources. A directory investigation only supports
`copy` (`envelope`); omitted or empty scope selects the entire prepared folder. Save the full capture
as evidence, then discard the copy without applying it.
Folderless scopes select staged paths (`resource_ref.source_root`), `.` for all. Before staging,
`folderless_scope_refusal` rejects other selectors naming existing entries or unverifiable paths in this task's
scratch, not parent or artifact roots. New outputs may have existing parents. Syntax checks remain separate.
Nonempty `input_files` replaces lineage; narrow scopes keep `inputs/selected` and its `inputs.json` map (without
source layout), but may omit automatic copies or their map. A whole copy without a nonempty selection sends
eligible lineage under `inputs/task_drive/<n>/` and `inputs/artifact_store/<n>/` with layout intact.
On either engine each new or changed file becomes a task file before discard, with a byte-bound name
(`<stem>-<12 hex>` and its suffix, longer where a file has it there) that no write to the task's files
(`artifact_store`, in any mode) or copy-back changes (`returned_file_block`: a changed version takes a name of its own;
another writer's file is never taken for the result, whatever its bytes), its row's `read` naming those exact bytes for
any reader (`delegate_folder_results.publish_results`; a clone where the volume makes one, else a verified stream
that skips zero blocks in the fresh POSIX file, with admission by logical size: a remote copy's within this Mac's
free-space floor, a local one's where they fit; where the task's
files' volume makes neither a hard link nor an exclusive rename, no name is taken over one found free: each result
stays in the capture, not published, its row naming why and its `capture` address). Its one home is the task's
canonical store: a forked run's store gets no copy, that run's result review and stored row read it there (an unread
list a named gap: `result_material`, `returned_files`), and a file of the run's own at that name comes home beside it
where the bytes differ, even once the owner freed it, never over another file (`returned_file_home`).
A hidden path stays in the capture only; an env, cache or junk path and, where the mode keeps that rule (not Cyber Pro), a dotenv name are no result: a local
capture keeps them, a remote host keeps them only with its copy. On a remote engine without a declared
workspace what of that prepared folder its scope selects travels as plain files (`remote_directory`, no Git made of
it; the host marks the copy staged last, once its files, links, folders and executable bits are those sent) and the
engine copies it there; only the files the run created or whose content it changed come home (the kept
engine listing names the rest by digest). One that did not come home only for a reason that may pass (over the
session's allowance, refused) holds that copy, named, until the owner lets it go, and is then never asked for or placed
again; a withheld (this installation's
settings), unavailable (gone from the engine) or rule-named one is a final gap: it ends any debt an earlier try named
of it (a listing gone from the engine ends them all) and goes with the copy. A return whose listing came home gives
the session's card its receipt (`returned.json`), beside what still waits, before any debt it settles ends. A
listing that did not come home (refused, or holding this installation's settings) names none of its files (a local
copy's capture stays partial): its one debt is that copy's whole unnamed rest, and Let them go lets all of them go,
not one excluded file; then, as when the listing is gone from the engine or the run ended without success and made
none (`ended`), the card's last receipt (`unlisted`) says how its return ended, with no file count or delivery time. Any other folder run, a writer or an ordinary folder's investigation (which has no Apply),
still refuses remotely (`remote_directory_unsupported`). Folderless readonly and
investigation starts stage eligible lineage files, including a scheduled origin's
`task_drive`/`artifact_store` files (`tool_access_reads.scheduled_origin`). The attachment selector
excludes ancestor attachment copies (§3a). A nonempty `input_files` selection replaces the automatic
walk (§3b). Staging copies bytes only (`artifacts.copy_artifact_file`): an APFS or reflink clone
taken at one instant, else a full copy by bounded stream. An uncompressed record in `record_compression.in_scope` where
compression is supported, a store file and an immutable or append-only source always stream. One
unreadable or unavailable eligible file (including a slot a Free moved without settling), a nonregular entry such as an
`artifact_store` socket, a Free crossing the walk, or an unreadable schedule receipt refuses the start
(`readonly_inputs_unavailable`). A `task_drive` entry must resolve to the path the walk found: a rewritten name
could mistake a file for a socket. The walk's `InputUnavailable` errors and space refusals (3b) suggest a nonempty
`input_files` selection; other I/O errors may report only their cause. Failed staging removes the invocation
folder when it can still verify ownership. Denied or released entries and admitted `task_drive` sockets are left out.
On POSIX, streaming into fresh staging and capture files skips zero ranges in one pass; the filesystem
can still allocate around writes (observed for short holes on APFS). This includes local or remote
folder captures, named evidence, residual staging, mapped work-file preimages and the loose fallback for a verified
capture when its public source container is damaged.
Size and SHA-256 cover every logical byte; the scanner reads the full stream.
Other platforms write those bytes without sparse staging.

A folder no private copy serves (data-drive subfolder or ignored folder) refuses and names `access='readonly'`.
Fresh direct starts derive omitted mode from effective access: `ask` for readonly (explicit, Observe or a
Presence ceiling without a write grant), `agent` otherwise. Fresh assigned starts use their assigned mode if
set. Follow-ups without a mode retain Plan or, for an assigned session, a readonly Agent; otherwise access
decides. Ask/Plan are readonly. The parent-selected folder is the session project root, not a read boundary;
omission keeps inherited/folderless behavior. Read-only workers and reviewers read within the parent's authority
(`READONLY_SOURCE_SCOPE`); frozen reviews stay on their snapshots. The host reads effective access back;
delegated HOME/boundary checks below apply only to marker-carrying runs.

## 2a. Stable project identity and persistent registration

For Git and skill payload work, fresh mutating starts on an engine satisfying the workspace-root release
contract (`CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION = "3.8.1"`) register and retain
the user's actual target project in `scope.root`, while the child's writable filesystem
rides separately as the private snapshot (for `in_place`, the target itself) in
`execution.workspaceRoot`. That registration
is the USER'S identity, not a disposable snapshot: it is marked `project_persistent`
(`delegate_registration_policy.persistent_registration` — stable execution workspace
plus `workspace_write`), and retirement honours the marker at settlement and for an unsent
start, which never entered its POST or has the proof in ARCHITECTURE §6.9. Otherwise
the registration stays: accepted-work lookup may bind its run or job for settlement;
a failed or missing lookup proves nothing. The ownership duty is discharged durably
(`PROJECT_RETIRED` with `project_kept: true`) without
deleting the project, and any persistent sharer makes the shared project undeletable for
its non-persistent siblings. Durable records written before the marker existed fall back
to the immutable stored request (`execution.workspaceRoot` + `access`) at recovery time
(`record_persistent`); rows that carry the key are authoritative and are never
recomputed from a live engine. Older engines keep the legacy snapshot-in-`scope.root`
shape: that host-minted snapshot declares `scope.ephemeral` and registers nothing where
the engine accepts the field (`CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION`). A target Ouroboros minted itself
(`delegate_registration_policy.minted_root`: a folder inside a task's own drive, a review
tree, a registry copy) is no user identity either and declares `scope.ephemeral` the same
way; a sticky thread on such a root does so from `CLAUDEXOR_EPHEMERAL_THREAD_MIN_VERSION`,
the engine release that sweeps the lanes those threads leave, and below it keeps the
registration the thread is bound to.

A disposable registration's keyed POST records store, project id, canonical root and `created`.
The historical walk needs a minted folder and a registry receipt binding its creation to this store
and folder. Creator custody can supply the ownership bit, never the store of a handshake or run.
Adoption or a completed release grants nothing. Automatic release needs catalog `POST /v2/projects/:id/release` and
`GET /v2/projects/:id/registration`, both bound by `expectedStoreId` and `expectedRoot`.
A lost send closes on a matching `absent` read, on a repeated bound release returning `released`/`absent`, or, on this
computer's engine, on its `project_has_active_run`; `present`, 404 or changed binding keep the intent pending until a definite
addressed answer, and never authorize a second START.
Missing proof or routes opens no release intent. A later engine upgrade does not give the host ownership of an old entry: registrations left without creation evidence stay for manual resolution.

Each start holds its registration until its run binds or is refused, without keeping it from other starts while it imports.
A reviewer's bound run, whether it created the registration or adopted it, goes on holding it until its terminal answer
is saved, because a release can archive every run under that registration. A live review may release right after its
save; an answer still to be read keeps the registration for whoever collects it later (ARCHITECTURE §6.9). Any other
run registered there holds it too while its answer is still to be read from the engine (`answer_unread`).

Another project's work in the folder needs nothing of the registration: a release archives only the runs registered
there, and a start asks only that its folder exists. The engine refuses the release while accepted work or a reserved
message of anyone names the folder, or a folder it cannot tell apart (`project_has_active_run`). Nothing was released
then, and the registration asks again after as long as it has waited already.

Creations and releases share one lock per engine route (`delegate_workspace_hold`). After legacy lookup and scope
locking, a possibly creating POST holds it until the duty and the start's own preparation stand. A release decides off
that lock, revalidates behind the Keep and Continue gates of the registration's own tasks, and holds the lock only for
its marks; a busy lock defers to the next pass. Project and folder marks commit with any walk intent. Creation, claim
and release drain the archive synchronously off-lock; claims after admission and retries. Reread uncertain checkpoint
commits. Deferring cleanup cannot undo a definite nonstart.

The one-time walk of old registrations decides the same way. A pending start, Keep or Continue of a candidate's own runs
ends it as held; `project_has_active_run` defers it to a later pass. Session waits defer separately. Unanswered intent
ends the pass.

## 3. What Ouroboros actually controls

`claudexor_runtime.py` installs immutable builds under `DATA_DIR/state/cx`, apart from
credentials and daemon state (`DATA_DIR/claudexor`). The reviewed `claudexor_runtime_pin.json`
selects the next spawn. Admission uses the connected daemon's handshake, even when it still
serves an earlier pin.

Claudexor applies the harness boundary. Ouroboros uses the control API for admission,
execution roots, custody and reporting. A child with a worktree shell already runs as the
operator; the daemon token adds control-plane authority. To keep delegation useful on hosts
without confinement, check request support and report what each attempt actually received (§8).

New sessions and catalog seats default to full (no OS sandbox); an explicit owner row
or invocation may lower access. Task constraints still apply. A private snapshot delivers the patch;
`in_place` delivers edits directly. Reviews use seat access in a private checking copy.
Explicit read-only seats and tasks retain readonly/ask. Older snapshots without access keep
workspace_write; retries keep their exact request. Scoped HOME and actual access have separate receipts.

The owned gateway grants full access only where scoped trust is absent. Written denials
stand. Grants persist without automatic cleanup. From 5.1.0 (§4), preparation reads trust
without granting it for host-made one-use delegated scopes. Ordinary projects keep their initial grant check.
Reused full review threads must prove their checking copy (`thread_binding_unproven`);
read both the current and original scopes if different, even for ordinary projects.
Recheck full delegated trust without writing before claim create or permitted replay.
Once a claim is issued, a new denial, expiry or stop can bar creation; only the engine
can resolve a filled slot. Looking up accepted work needs no new grant or trust check.

## 3a. Selected task attachments

Owner: `ouroboros/delegate_documents.py`, transport `ouroboros/gateways/claudexor_uploads.py`.
A task's retained inputs become native agent attachments only when a start names
them: `attachment_paths` on `delegate_start`, or on an agent-session `schedule_subagent`
for the first start of that child's work order. Each entry is an exact manifest relpath
(`attachments/<name>`) of a staged row of the task's own inputs. Rejected or unknown rows refuse.
Omission keeps the work order's input paths and readonly
copies and a byte-identical run body; `[]` adds none. API children refuse the selection. A
`declared` child's scheduled attachment manifest contains only the selected attachments from the
parent's retained inputs (manifest and `owner_text` mail). Its work order lists them
(`subagent_work_order.py`). Without nonempty `input_files` (§3b), a folderless session start
can still copy other eligible files from ancestor attachment directories. Read rights stay.

With shared inputs, `schedule_subagent(inherited_attachment_paths=...)` selects opening
copies on either route. Omit it for the default, pass `[]` for none, or list up
to 32 distinct staged `attachments/<name>` paths, including images. Eligible sources are the
parent's initial inputs (including a late answer that starts a turn) and `owner_text` mail
(including late answers routed to that thread). A live task's `quiz_answer` mail is excluded.
Use `attachment_paths` to import attachments within the selected set. Missing, ambiguous or
changed selections refuse before queueing. `[]` reads neither the parent manifest nor document custody.

All inherited copies keep safe staged basenames, including with the selector omitted.
A dotfile's added prefix or a collision suffix can extend a name past the raw-name limit.
Copies now retain those full names where earlier versions truncated them again.

Owner words, references and marks stay. With an explicit shared selection, scheduling fixes one
exclusive chat boundary before reading words or copying files. An upload already received at that
point is an opening file, even if the caller has not seen it. The receipt counts selected copies
separately from `input_files` and engine imports. The first canonical occurrence of the exact row decides
whether a file is later, even if that row is already in the frozen session work order.
API children read room words at start, not at scheduling. The child view names verified selected copies
and marks uncopied openings `not given to this work`. Later room or addressed files can stage
there or through a relay, including after restore. Passive carriage, a missing boundary or an
unresolved original does not make a file later. A folderless first start skips ancestor
attachment directories and copies the child's eligible files plus verified files of later
owner text accepted by the parent or root, from their exact mailbox manifests. For a later
direct Web Reply the mailbox confirms the original upload; its size and digest bind the
already staged file under its upload name. START neither drains mail nor imports these files
as documents. If a helper already staged a late file too, both copies can count against the
destination reserve. Explicit `input_files` follow §3b. A named
workspace or separately delivered owner message keeps its own file behavior. This governs host copies. Existing read authority,
native filesystem reach, and files already in a workspace or engine thread still apply.
Each new `schedule_subagent` call makes its own choice. An image copied to the child
can appear in its native input and as a file in a folderless session. Those carriers
remain separate from the explicit engine attachment selection.

A scheduled selection, its `attachment_import` and the new-import intent saved for `new`
are scheduling intent (`SUBAGENT_INTENT_FIELDS`): they cross admission, the queue snapshot
and the worker payload to the host's first start. When that start is refused unrun with an
unknown, in-flight or busy import, the child is woken with the refusal instead of ending
unrun, and its route stays available. Independent runs do not count as starts of the work
order. Its first physical start, even after restore, uses the saved selection if it omits
`attachment_paths`. It then carries the saved choice and intent unless it names its
own `attachment_import`. The saved intent begins only the first import of an input the task
holds no import record for; an input already imported, under that intent or by one of the
child's own starts (its explicit `new` included), keeps its current key, so a start that does
not ask for `new` itself never mints a second key for an input.

What crosses into the engine: the retained staged copy's bytes, read only for a fresh
intent or while the engine reports the upload `open` and verified against the manifest's
size and sha256, never the owner's original filesystem path. The request uses the
manifest's kind (`image` or `file`), MIME and leaf name, with an opaque
`ouroboros-task-input:<task>/<relpath>` source and no model-operation `purpose`.
The route's advertised `attachmentInputs` (kind, MIME, size, count) decide host
admission for the whole selection. The adapter can enforce stricter per-turn limits.
A missing keyed-import catalog descriptor (`POST /v2/uploads/imports`), unknown handshake
`storeId` or non-admitting route yields a typed refusal before any import or run. The host rechecks the import recipient
before declaring or sending bytes. The canonical body carries `attachments:
[{resourceId}]` in selection order; `retry_of` keeps it (§3b).

Identity is one current host-minted random key per input, bound to the engine store it was
minted in: written with that store id, the input's manifest identity and the exact request
(including `expectedStoreId`) to the task's custody marks before any network call; a
possibly-sent mark precedes the first full declaration. Every later attempt, another run
included, replays lookup-only first, before any source read; the answer's `storeId`, bound
digest, kind, MIME and name must equal the recorded ones. An answer naming another store or
other bytes refuses as such; one too malformed to compare leaves the outcome unknown, so a
later start replays the same key. A default start never changes store or remote recipient:
reuse and managed release require the recorded connection, SSH address, engine home,
principal and store. Legacy receipts without a reference keep their non-remote store path;
a missing or incomplete remote binding does not authorize reuse on a remote connection.
Store or recipient mismatch refuses before reading the source or calling import, keeping its key.
A lookup 404 is a retained-binding gap and a cancelled, conflicting or content-rejected key
is finished: all refuse typed and never mint a key on their own. `attachment_import='new'`
is the explicit decision to begin another import in the serving store (another resource may
result); one new key per invocation, kept across a restarted host first start; earlier
records stay on the marks row and in the chain. Copied rows carry observed imports, gaps and
finished keys included (`engine_imports`, bound to the row's bytes, kind, MIME and name): children
keep the same identity and state, so only an explicit `new` can replace a finished import.
Copying staged inputs reads the parent's custody marks once. Missing marks due to a read
failure refuse file copies and explicit imports (`document_import_custody_unavailable`). An
ordinary image-only copy keeps its bytes and records the gap; later keyed reuse cannot mint
another resource from it without proof. Existing file keys stay unchanged.
Scheduling still copies each inherited input's retained staged copy, so a gone copy refuses
the schedule (`SUBTASK_ATTACHMENT_ERROR`) even when its ready receipt could serve the child;
only a direct `delegate_start` replays a ready receipt without that copy. A `continue_from`
continuation inherits no attachment refs and selects again; an owner Continue's successor copies
the work's inputs with its predecessor's observed receipts (unreadable marks refuse
`continuation_inputs_unavailable`), so its selection reuses them.
New stagings get the same Markdown and DOCX labels on every interpreter; rows recorded
earlier with an unprovable MIME (for example Markdown staged as `application/octet-stream`)
keep their label and refuse on routes that do not declare it.

Managed lifetime is the engine's opt-in, used only where its catalog lists the exact release
row (`POST /v2/resources/:id/release`, `ControlResourceReleaseRequest`); no version is
inferred, and without that row nothing sends `lifetime` or releases anything. There every
fresh intent declares `lifetime: "managed"`, bound into its key, so each replay (lookup-only
included) resends it; receipts keep it and name the task that owes the release
(`owner_task_id`), and earlier requests replay byte-unchanged. The intent's own REQUESTED
fact opens the obligation on the minting task's custody marks (`managed_imports`, by key,
never capped), so every explicit `new`, an unknown outcome and an import whose start never
ran stay owed until settled; a child, a successor or any other holder only replays the
receipt. The `runtime_retirement` pass reads the owner when its row is written terminal (or
its timeout retry's is), keeps it waiting while the release is held, and releases only when
nothing can name the resource in a new operation: the owner's tree has ended (no live,
unsettled or queued member, open review or pending delegated start), so has every root its
owner's Continue admitted after it with that root's tree, no Keep stands on the owner, and no
Continue is offered or still undecided. Unlike native registration retention, an author's
stop, a bound or unverifiable claim, an interruption whose cause is not recorded and an offer
whose budget close or deadline is unknown all hold; an ordinary completion is decided. An
obligation opened before that pass records a terminal-write floor consumed on its first pass;
an ended owner schedules the pass even without local files or START. Thread cutover keeps
the first pass's own time. After waits, closure is rechecked; release intent binds under
Keep's existing custody lock, HTTP runs outside it. Earlier Keep prevents release; later
Keep saves with `release_unconfirmed`. Managed imports remain Keep material without local
files. A key with no observed resource is looked up; an open upload is cancelled before its
obligation settles. Unknown cancellation keeps its identity for readback. Release names the
recorded store and digest; an unknown outcome, another serving store or an engine without the
row waits and is sent again unchanged on a later pass. A release closes future references
only: what an accepted command, turn, draft or export holds keeps its bytes. A `retry_of` that
re-sends the saved START key and body is that accepted operation, answered as such while the
engine keeps the command; a new operation naming the resource (a new start, `continue_from`,
the engine's Exact Retry, or that body once the command was pruned) refuses typed
(`resource_released`). An import replay of a released key answers `released`, finished like
`cancelled`, so only `attachment_import='new'` begins another import.

## 3b. Selected input files

All `input_files` entries are mandatory, on `delegate_start` and read-only
`schedule_subagent` (API or session). A nonempty selection replaces automatic folderless
task/artifact inputs; omitted, null and `[]` keep them. Only `[]` records an empty
receipt. Prompt paths select nothing. Native agent attachments: `attachment_paths` (§3a).

- `{path, root?}` selects a regular file under `active_workspace`, `system_repo`,
  `runtime_data`, `task_drive`, `artifact_store`, `user_files`, `subagent_projects` or
  `deliverables`. An absolute path infers its root as in `read_file`; the relative
  default is `active_workspace`. Other roots, including `skill_payload`, refuse.
  Packed checkpoint handles use normal read-back.
- `{"git_range":{"base":"HEAD","head":"[staged]","path":"src"}}` takes a local commit
  or `[staged]` at either end. Git peels commits once and serializes the selected
  index once per range in scratch, without changing staging or refs. No untracked
  or unstaged bytes enter the snapshot. A missing, unreadable or unmerged index
  refuses, as do caller tree ids. `root` defaults to `active_workspace` (also `system_repo`); `repository` picks
  a worktree within it, `path` a literal relative scope; empty uses the default/whole
  worktree. `range.json` binds endpoints, trees, statuses, paths (`path_base64` if
  needed), patch size/SHA-256 and any lossless UTF-8 view and inverse. The full binary
  patch uses full indexes, short gitlinks, names as they are written, no renames, textconv or external diff.
  Ambiguous Windows spellings refuse. Managed/Docker lacks equivalent path admission.
  Retained bytes survive ref movement or restaging; fresh rendering can differ.

Even a path-limited staged range needs a scratch copy of the entire index, its tree-id
file and new loose tree objects (the source object database serves as an alternate).
On a synthetic SHA-1 repo with four tracked files and staged edits in two directories
(Git 2.53, selecting one directory), these occupied 438, 41 and 250 logical bytes
respectively after tree capture: 729 bytes besides status, patch, manifest and any text
companion. Costs vary with index and diff size and add up per range: all ranges in one
selection share a temporary directory until the products are retained. The host removes
that directory on ordinary exit or error; a hard kill can leave it in system temp.

`delegate_readonly_inputs` resolves each reader's dispatch address; sharing a
source never shares a grant. The receiver may name it by the repository root it
actually holds: an author's candidate `system_repo` can be the child's inherited
`active_workspace`. For ordinary files the child's first input, work order and
retained `inputs.json` give its admitted root (`read_as`) and any address alias
(`read_path`) beside the selector's words if they differ. For Git ranges the child's
caption names its admitted root, absolute repository and frozen endpoints; the
original selectors remain in `range.json.requested`.
Both must admit read, copy and hash, including the receiver's project-journal scope
and the retained focus-source catalogue's role restriction. `delegate_git_range` also checks fixed VCS
scopes and introspection of exact historical entries. A receiver-relative protected
directory still covers its historical descendants when absent from the worktree.
Only a scheduled child's own read of each exact copy address, a fixed file binding included, is
admitted before publication. Pre-queue work grows with
changed paths times the readers' inheritance depth. An entry resolving outside its repository, a
symlink under a Presence ceiling, or a path outside a reader's narrowed read policy refuses the range. Admission adds no
size or count limit beyond the capture timeout. One range reads one repository and stages into one session
directory; multi-root is not offered.

Input refusals send nothing and precede queueing or the request row. For `delegate_start` they are all
`definitely_unrun` (`start_inputs`): `input_files_invalid` (wrong shape), `input_files_readonly_only`
(nonempty selection on a writing start), `input_files_unavailable` (denied, missing, non-regular, unsupported
root, changed during copy or not copied; one row per selector, then per Git-range product) and
`readonly_inputs_unavailable` (cannot stage scratch or retained folder, or the plan thread names no folder).
The pre-daemon check catches invalid or unavailable ordinary inputs; Git comparison waits for retention.
The early folderless check (§2) returns `directory_execution_unavailable`. `schedule_subagent` reports wrong
shape or `input_files_readonly_only` for an acting `write_surface` as `TOOL_ARG_ERROR`, and entry or staging
failure as `input_files_unavailable`. A read timeout bounds each Git capture; failure refuses its entry. A staged
tree write failure reports the stage, not Git diagnostics for paths outside the selection. An expired wait is
different: check for the late start result before requesting another.

The selecting task's artifact store retains verified bytes under
`source_handles/delegated_readonly_inputs/<invocation|scheduled-<child>>/inputs/selected/<sha256[:16]>/<name>`
with an `inputs.json` source map. Ordinary local selections and their restaged copies use the verified
copier with the source's permission bits and fresh timestamps. Immutable or append-only sources stream
without passing on flags that would block renaming or removal. A failed retention attempt removes its
incomplete folder when it can still verify ownership. During copying, an error removing an owned
staging file is logged if a copy refusal is already in flight, preserving its per-entry results.
A cleanup error on its own fails preparation.
A schedule receipt gives the caller its absolute
`read_file` address, subject to ordinary read policy. A colliding occupied address refuses. Long paths
can still fail on Windows. Source handles survive drive retirement, stay out of
deliverables and automatic lineage walks, and can themselves be selected explicitly.
An admitted source handle in a task artifact store keeps its address hash through the copy check.
One receipt row names each retained file, its full hash, size, source and local path.
A range has one row per product. Prepared is not read. Native `read_file` reads
and hashes the entire file per page; smaller pages bound delivery, not file I/O.

A folderless session verifies and restages retained bytes inside its scope (`carrier: scope`).
A failure after retention names the retained `inputs.json`, not scratch copies as delivered.
For a managed transfer with an unconfirmed process end, `cause: work_domain_unsettled`
distinguishes that preparation process; the model start itself was not sent.
Cleanup cannot decide that a managed process has ended.
`cause: work_domain_not_started` identifies a `RuntimeError` marked `process_not_started=True`,
for example during the `network: none` check. `FileNotFoundError` from `require_cli()` takes the
ordinary file-error path. Neither leaves a process to settle. A scheduled `input_files`
selection refuses either failure while copying as `input_files_unavailable`;
an unmarked runtime error still reaches the caller unchanged.
Separate selections retain separate sets, even for the same bytes; restaging copies them again. The host-only
`OUROBOROS_HELPER_INPUT_RESERVE_BYTES` sets a free-space floor for these copies, including scheduled selections
and automatic lineage. Unset or 0 skips measurements; a malformed value refuses actual copying, not in-place
verification or an empty lineage. `artifact_storage.FreeSpaceFloor` samples before each file, between batches
of written data (not holes or a clone's shared blocks), and after close and verification before publishing.
Samples reserve nothing against other writers. An unreadable sample, a step below the floor or the destination's
`ENOSPC`/`EDQUOT` refuses with the folder and any measured shortfall. Nothing is delivered; a new attempt copies again.
Range construction, spools and a managed start's full-byte tar and separate work copy (`work_domain.import_tree`)
are outside it: the tar's spool closes on exit, and the work copy follows the session scratch custodian
(PERSISTENCE). Staging's sparse layout is not a guarantee for that transport or for a remote engine's copy (§2).
A bound folder keeps its scope/cwd and gets verified absolute paths (`outside_scope_path`);
the harness determines native read reach. A plan-thread turn keeps its recorded
`repoRoot`, stages no lineage, names new copies outside it and refuses a missing
folderless thread root. Continue restates its own selection's map or narrow-scope warning,
even on an otherwise empty turn. A selection, unseen owner words or promotion also restates
typed access. `retry_of` keeps the original body and paths. Start and `invocation_already_started`
return `input_files` from `START_REQUESTED`, including `[]`, without rebuilding. Non-creating
reads can recover accepted work after withdrawal; only legacy starts can replay, under
recorded-store rules and current entitlement to saved note revisions and exact linked sources.

A fresh remote START or Continue rechecks linked sources after its last transfer,
before the posting mark. If it cannot confirm them, no run request or linked words
leave (`linked_inputs_withdrawn`), though the folder may have transferred. Unsent
cleanup retires the copy and closes the permission; without confirmed closure the
start stays pending. The sweep never resends linked words as work. A claimed start's own
prompt-bearing requests recheck its sources and recipient. A local start's lookup, and the
claim that decides an old one at its recorded store, carry the original body and key without
that recheck: neither creates work. [Settlement](architecture/06-9-delegated-runs.md#claimed-starts)
sends only the recorded claim identity, never creates work and never rereads the selection.

`prepared_input_files` crosses admission, snapshot and worker payload; native
first input names each copy. The parent's store is lineage; under Presence,
`prepared_copy_read` admits a handed copy matching its digest. New orders mark
original selection with `work_order_input_files_original_only`; legacy orders
keep exact wording for recovery. Start instructions name effective copies. The
first start verifies the originals unless replaced (including `[]`); later starts
select their own. `resource_intent` keeps its contract: `explicit_resource` for a chosen workspace_root,
`explicit_none` for folderless. The nanny's rights differ from the leaf's.

### Keep a child output for the root and Continue

1. Ask a native child that can run commands to declare a named output, such as
   `outputs=["handoff.json"]` on `run_command` in its authorized workspace. The
   host registers it in the child's `artifact_store`. A read-only child can
   return small text in its answer for the parent to save. Treat a file left
   only in `task_drive` or the child's disposable working folder as scratch.
   Dashboard → Storage → Free and ordinary drive settlement reclaim that
   folder once the child is finished and nothing live holds it; this handoff
   does not say when that happens.
2. Use `get_task_result(task_id=<child>, include_authority=True)` to find the
   saved file's path and SHA-256. Copy-back or settlement puts the child's
   saved file under `<data root>/task_results/artifacts/<child>/`. A parent whose
   `runtime_data` reaches that path can open it using `read_file` with
   `root="runtime_data"` and the saved path. The parent's `artifact_store`
   selects its own files. Save the input
   the root will need in the root's own `artifact_store` and check the copy's
   hash. `write_file` and `read_file` are text tools. For binary data or exact
   line endings, use an authorized byte copy and check the hash, or have the
   owner download the child artifact and attach it to the work.
3. Keep the filename, SHA-256 and canonical path in the root's saved notes or
   result. The canonical copy is under `<data root>/task_results/artifacts/<root>/`.
   For a split execution drive, confirm copy-back before relying on that address.
   An owner **Continue** can use `read_file` with `root="artifact_store"` and
   that absolute path for text in its immediate predecessor's store. Carry the
   needed file into the new root's own store if another Continue will need it.
   The address grants no write access or general access to other tasks' stores.

Ordinary drive retirement leaves the canonical artifact files in place. An
eligible heavy file can still be proposed for explicit owner release in
**Storage → Free → Heavy files of finished work**. Keep a file out of that
selection while the work still needs its bytes.

## 4. Compatibility floors and applied evidence

The constants in `ouroboros/config.py` answer request-compatibility questions:

| Engine version | Request support used by Ouroboros | Consequence |
| --- | --- | --- |
| Below `CLAUDEXOR_MIN_VERSION` (3.2.0) | Below the supported control transport | Handshake refuses the route |
| From 3.2.0, below `CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION` (3.3.0) | Read-only shape is supported; `execution.delegated` is not | Read-only delegation remains available; a mutating shape gets `engine_rejects_delegated_marker` |
| From 3.3.0 | Delegated marker is schema-compatible | Admission can proceed subject to route readiness; confinement is read from attempt evidence |
| From `CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION` (3.8.1) | Separate `execution.workspaceRoot` is supported | Stable target registration and private execution root stay distinct (§2a) |
| From `CLAUDEXOR_TRUST_SOURCE_MIN_VERSION` (5.1.0) | Scoped trust names `source` | Read `temporary_scope` and recheck full delegated sends by root (§3) |

These minima describe request support, not the current pin, serving version or platform.
Raising the marker floor cannot prove confinement on every host and would exclude older
engines that can report unconfined execution. Report the attempt evidence (§8).

## 5. Why a version at all, and why not a capability probe

`subagent_route_health.route_health` checks the marker floor before dispatch to prevent
a known request-schema failure. Neither the catalog's top-level `runControlKeys` nor per-harness `delegation` (MCP injection for
Claudexor's own delegates) establishes support for nested `execution.delegated`. Probing
the start endpoint would spend a run on success. The attempt record already answers the
separate question of what boundary actually applied (§8).

## 6. The rule

Two floors, because they gate two different lanes, and one evidence reader, because there is
one question left that a floor cannot answer:

- `CLAUDEXOR_MIN_VERSION` (3.2.0) — the TRANSPORT floor, checked at handshake. It gates
  read-only delegation and must be the lowest engine that serves it. Fresh read-only starts
  omit `execution`; lowering a writable continuation explicitly replaces it (§2).
- `CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION` (3.3.0) — the MARKER floor, checked in
  `route_health` against the run SHAPE, before a token is spent. An engine below it would
  reject the request with a 400, so the lane refuses it with a typed reason
  (`engine_rejects_delegated_marker`) instead of spending a dispatch on a certain failure.
- `attempt_containment` — the applied-evidence reader. Its boundary evidence
  feeds disclosure, never a boundary-required admission gate. Its HOME facts
  also feed the separate breach check in §8.
- `family_admission` — a selector only the engine resolves, `family/<key>` or (requested harness
  Cursor only; elsewhere an ordinary id, engine INV-104) `context/<window>/<level id>`, needs its
  declaration on the serving catalog's ONE models operation (`includeModelFamilies` /
  `includeModelContexts`, `claudexor_metadata`; two rows never combine): an older engine would run
  it as a native id. A window also needs `strictModel` in `runControlKeys` and on the request itself
  (`model_context_not_strict`), so no fallback runs another. Every send asks first (`route_health`,
  a continued review turn, a seat's recovery resend, the sweep's same-key replay) and refuses typed
  before the POST: `model_{family,context}_unsupported`, or `…_capability_unread` for a catalog
  unread, empty, or malformed (an unreadable answer is not kept, so the next read asks again). A
  lookup that finds the accepted run sends nothing and asks nothing. When a new helper continuation
  leaves a Cursor window, it clears inherited `strictModel` and names the successor model (`models: {}`
  for the engine default). A retry replays the recorded body unchanged. This gate neither reads nor
  restricts native models. A raw `claudexor::agy|cursor=…` API model keeps its native reading.

An engine between the two floors serves read-only delegation and refuses mutating delegation.
Keeping the marker floor separate preserves that serving read-only lane.

Both floors fail CLOSED: `engine_at_least` compares an absent or unparsable version as `(0,)`,
below every floor.

Refusal never degrades into metered native execution on a PIN. An explicit `executor="harness"`
request that cannot be served becomes `blocked` — `agent.executor_blocked_outcome` ends the
child unrun — because silently spending API money is the one outcome an explicit pin must
never produce. A child without a configured subagent row runs natively with no marker; `auto` is not a request
(owner decision D23).

## 7. What this does NOT cover

Stated plainly, because a floor described as total is worse than a narrow one.

- **Not the enforcement.** Ouroboros admits; the engine confines. The floor is a claim about a
  build, checked against a self-reported number, and it is used only for the schema
  question, where that is enough.
- **Not a lying or downgraded daemon.** The version is self-reported over loopback, and so are
  the applied facts on the attempt record. Anything that can forge either already runs as the
  operator and has the token.
- **Not the engine implementation.** Claudexor is built separately and selected
  by an exact reviewed runtime pin. Its release must actually implement the
  request shape its version promises. The compatibility floor checks that
  declared contract; it does not inspect the engine's code at dispatch.
- **Not a promise that anything is confined.** A delegated mutating run is allowed on a host
  with no boundary mechanism at all. What is guaranteed is that the run is not DESCRIBED as
  confined when it is not — the disclosure, not the boundary, is the invariant.
- **Not what the boundary itself leaves open where it does exist.** The vendor credential root
  stays readable to the child and the network is not fenced. Those are the engine's to state
  and it states them in `docs/DELEGATED_CONFINEMENT.md`. Ouroboros must not re-describe
  them as covered.
- **Not the read-only lane's confinement.** A read-only child is scoped by Claudexor's ordinary
  envelope. Ouroboros asks for no marker and verifies no boundary there.
- **Not an engine that applied a boundary and recorded nothing.** Silence is read as "no
  boundary", so such a run is disclosed as unconfined when it was in fact confined. That is
  the honest limit of an applied-fact reader, and it is the safe direction: the consequence is
  a disclosure, never a refusal.

## 8. Evidence, not intention — and the disclosure it feeds

What the run actually got is read back from the run's own artifacts
(`<runDir>/attempts/<id>/attempt.yaml`). The HOME pair is artifact-only — the engine projects it
onto no `/v2` response — while the boundary is also on the run detail, as
`candidates[].confinement` (`proven` / `mechanism` / `verifiedDeniedPath` / `unavailableReason`); the artifact stays the one reader here because it answers both halves at once.
Two facts, one reader (`gateways.claudexor.attempt_containment`):

- the HOME pair, `harness_home_isolated` / `harness_home_dir`;
- the boundary, `confinement_mechanism` together with `confinement_verified_denied_path` —
  the path the policy was executed against, and refused, on this host, for this attempt,
  before the harness ran.

**A mechanism without its proven path is not evidence.** The pair is read together and a
mechanism named alone reads as no boundary at all, because "confined: true" with nothing behind
it is exactly the promise the applied-fact block exists to replace.

**The mechanism is an opaque string.** Ouroboros keeps no list of mechanism names and no OS
test: the predicate is "did this attempt report a boundary it can prove", never "which platform
am I on". A boundary shipped for a second OS is therefore already handled, and a platform
branch would have gone on reporting "no boundary" forever after that day.

**The two halves take different rules about silence, on purpose.** A missing HOME fact stays
UNPROVEN rather than false, because the consequence of "false" there is a CANCELLATION, and an
attempt can legitimately record no `harness_home_isolated` — it is the one optional member of
the applied facts, omitted when the attempt died before its home was decided (and an older engine may omit
those facts from `attemptFailureRecord`). A missing mechanism
collapses to "no boundary", because the consequence there is a DISCLOSURE. Each silence is read
in the direction whose failure mode is recoverable.

**Confirmed HOME failures are distinct from missing evidence.** For attempts
that record the HOME isolation flag, `_home_isolation_breach` reports a breach
when that flag is false, or when the claimed isolated home resolves to the
operator's own home. A missing flag is skipped by this enforcement check and
remains unproven in the report. A scoped home nested under the operator's home
is not a breach, with or without an OS boundary: nesting is the engine's
ordinary layout and its absence of a boundary is disclosed rather than used
to cancel useful work. The engine's `confinement_unavailable_reason` amplifies
that disclosure; it never excuses a recorded false.

The run-level report also preserves partial evidence. `verified` remains false
unless every recorded attempt discloses its HOME fact, no HOME breach exists,
the HOME is not nested under the operator's, and all attempts name the same
proven boundary mechanism. `nested_under_operator_home` stays visible even if
a boundary was applied: the boundary is evidence of confinement; the HOME
redirect alone is not.

The disclosure reaches three places:

1. **the durable record** — a `delegate_run_unconfined` event when no boundary
   is reported or the HOME is nested under the operator's, once per run, carrying the
   note the parent was given, so the forensic trail of an integrated patch says where the
   work came from;
2. **the child's own prompt** — its instructions state that the boundary is a REQUEST and not
   a fact, that it must work as though there is none, and that it must not describe itself as
   sandboxed. It cannot be told which way it went, because nothing at start knows: the engine
   decides per attempt and records the fact afterwards;
3. **the parent-facing result** — `delegate_wait`'s terminal payload carries `containment`
   with `os_boundary`, `verified`, and `disclosed`/`attempts`, and a note naming what was
   reachable rather than merely saying a check failed.

## Independent runs under one focus

A root or nanny may own multiple runs on one row or several, without a concurrency
or quota-derived team limit. New independent prompts get immutable invocations;
`retry_of` keeps unresolved identity (§3b). Runs and patch debts don't block independent starts.

Bootstrap alone auto-starts; restart never retries. Under the actor lock an explicit start can
reclaim first inputs and mode only after the marked RUN claim's exact refusal, with no accepted
or pending sibling start of that assignment. Proven nonpublication restores the old pointer:
preparation or store entry can fail before the event write, regardless of its error type.
A possibly committed write keeps the new pointer. Retry policy and the old refusal's unknown cost stay unchanged.
`exact_start` binds assigned writer placement (empty footprint included), refusing engine-path
conflicts. Readonly and investigations inherit no writer placement; Ask, Plan and readonly reject
writer options when scheduled. Non-acting `direct` without scope is omission. Continue follows its
predecessor; a new selector and prompt start independent work. Empty replacement needs verified
settlement. Agents and Settings placements need no question. `computer` needs Run once and its
`computer_confirmation` for that job and trusted engine. Unconfirmed admission grants no start;
zero-run races and unreadable custody/billing still refuse. Same-snapshot continuation needs clear
predecessor disposition and one writer; in-place writers can mix edits.

Supervision schema 2 stores each run's cursor, pending wake and interaction ACKs
separately; mail and coordination cursors belong to the task. `delegate_wait` takes
one `run_id` or an exclusive `runs` array and wakes on any selected run. Exact
receipt incorporation alone ACKs a wake. An unknown-provider nanny hold may name
several positively live leaves, without resending the lost cognitive request.

Recovery schema 2 (root-direct too) holds all run and pending bindings; adoption
reports adopted/deferred/refused per holder, restoring settled wakes alongside live
and pending work. Saved cognition defers replay. `delegate_accepted.py` looks up
accepted work even for live/paused owners; lookup and replay are separate admissions,
both subject to process Stop. Publish STARTED once under the actor lock; a run held
only by its process accounts on that row. A fresh local credit START refused before
worker handoff tries once more to close local custody. If the lock or store is still busy,
or the decision changed, the START and its resources can stay held for good: no lookup
finds a command that never left. A fresh unclaimed local run or thread turn create,
credit-bearing too, closes itself if our client could not connect or gave up still writing,
unless its replay is on record first; any other failure, and any of a replay or review
Continue, proves nothing. For an old unclaimed run the sweep also needs `scope.ephemeral`,
the ended sender's receipt of that failure, no later run or repeat, even a refused one, in the
journal (read whole, once per server process, by `pending_invocations` or "Reset all data", and
only once the engine could refuse) and, after a miss, a refusal from the same store, which keeps
it 30 days unless configured (`delegate_unsent_start.py`). An engine release that cannot decide
or refuses the request itself is asked once; after a refusal of the moment, again. Its word that
it accepted the start bars this for good; a later lookup binds a run it named that could not be
recorded. Gaps stay unknown.
A fresh credit start checks money outside the launch lock, then controls and the
frozen cap inside. Contention retries these checks, never the start or the POST.
Preparation leaves a second of headroom on a narrowing clock when possible;
a cap that no longer fits is refused unsent, not shortened on the wire.
Legacy replay still needs its own admission, a plain miss and the admitting-store
receipt; explicit retry keeps that store rule. An unconfirmed credit-bearing START is never
sent again. It is looked up or, an old local one, claimed as above, its approval in the body.
Claimed starts use observation or settlement; neither resends the prompt.
Review continuation and copy retention use original request time and cap,
not STARTED publication or late collection.
Orphan protection and registration retention name exact handles, not every run of a
reserved task. Stop reaches all owned runs and late pending starts; no new POST.
Windows transfer needs observed parent exit 42 and measured parent/successor identity.
Schema-1 checkpoints migrate in memory, writing v2 on mutation without rewriting events
or issuing requests. Corruption stays unknown; live v2 custody prevents downgrade.

Private skill-payload captures may coexist. The target mutation lock spans the
whole-payload content-hash check, apply and publication; a stale second capture
refuses with evidence retained. Git integration retains its target lock and
per-path baselines: disjoint changes can apply, overlapping drift conflicts.
Each starter still disposes each capture. There is no automatic merge arbiter.
These rules apply to API-only, subscription-only and mixed installations, outside
Cyber Pro and in it; configured route availability and review floors
remain independent.
