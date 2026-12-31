# DEPLOYMENT.md — Deployment Notes

## Roots, Ports and One Server per Data Directory

Context and Memory require direct loopback to the core (CLIENT_CONTRACT §5). A Docker bridge, even with a port published on the host's localhost, does not provide that connection. A network password does not open these readers remotely.

Paths: `OUROBOROS_REPO_DIR` (checkout), `OUROBOROS_DATA_DIR` (memory/state/settings/logs),
`OUROBOROS_SETTINGS_PATH`, `OUROBOROS_PID_FILE` (launcher lock), `OUROBOROS_PORT_FILE`.
Checkout, data root and PID file default beneath `OUROBOROS_APP_ROOT` (`~/Ouroboros`);
the settings and port files default beneath the data root, so an explicit DATA_DIR
supplies their defaults too. No root is inferred from another's parent. Work roots
(`OUROBOROS_SUBAGENT_PROJECTS_ROOT`, `OUROBOROS_SUBAGENT_WORKTREE_ROOT`,
`OUROBOROS_DELIVERABLES_ROOT`) prefer saved settings,
then environment, then the data root's basis (`state/state.initialized.json`):
`<APP_ROOT>/<folder>` for data first initialized by this release or later,
`~/Ouroboros/<folder>` for older data. An unreadable basis makes a default work root
refuse until its key is set; nothing is moved, copied or deleted. Compose/systemd/shell
may load an env file; Ouroboros does not. A direct server uses its checkout (Restart keeps it as is, or
refuses before the stop if dependencies or the import fail) and
`<APP_ROOT>/data`; while DATA_DIR is unset and `~/Ouroboros/data` holds memory (or cannot
be examined), it exits 2 naming both choices: that data with the old
`<APP_ROOT>/data/settings.json`, or `<APP_ROOT>/data` (ARCHITECTURE §7.1).

`OUROBOROS_SERVER_PORT` defaults to 8765; fallback skips Host Service/local-model
ports. An `OUROBOROS_SERVER_HOST` that does not open here moves to no other port or
address: the log says the system's answer at once, the server retries for about ten
seconds only while the address may still come up (a boot before the network), then
exits 2 naming where the value is written.
Source CLI, desktop CLI, Settings, extensions and launcher use the published
port of the roots they resolve. Desktop `run --start` accepts a running server only when
that data root's service binding names it (`--url` names one outright); otherwise it opens
the app, on macOS through `open -n --env` with its resolved paths, including defaults. Keep containers'
published port free.

An older release ignores the basis: it creates new work roots under `~/Ouroboros`, and
its direct server given only APP_ROOT keeps memory in `~/Ouroboros/data`. Set DATA_DIR
and the three work-root keys explicitly before running one on such data.

**Where new Projects go.** Give “Folder for new projects”
(`OUROBOROS_SUBAGENT_PROJECTS_ROOT`) a writable, persistent directory separate
from both the checkout and runtime data, inside a work mapping if `execution`
is configured. For example, one volume can hold sibling `stateful/` (DATA_DIR)
and `work/projects/` directories. Setting APP_ROOT to DATA_DIR can put the
default projects directory inside the data it must avoid. Check saved settings
and deployment policy as well as the launch environment; saving a blank field
explicitly selects the basis. Check the result with a new test Project and a
first task in its checkout. Changing the root leaves existing choices intact.
With `execution`, the work container needs Git and its own access to the
remote. Publishing a clone there requires Python 3 and Linux
`renameat2(RENAME_NOREPLACE)` support on the projects volume.

**Recovering an older clone in the data directory.** Stop writes and back up
the entire profile and repository privately before separating them.

* For a registered Project, keep the original in place. The folder may also
  hold room records. Rebuild an independent repository outside the data root:
  preserve Git history, local branches and stashes, then restore reviewed edits
  (including staged and untracked files). Leave knowledge, journal, workpad,
  histories, reflections and `.project.json` behind (PERSISTENCE, `projects/<id>/**`).
  Never export the mixed directory. Verify HEAD, refs, stash list, diffs and file contents;
  `git rev-parse --git-dir --git-common-dir` must show independent storage outside
  runtime data, without `objects/info/alternates`. In the same room use
  **Working folder → Existing folder**. With managed execution, choose a persistent
  directory inside the executor's [work mappings](#execution-domain). An agent can attach
  an allowed local directory outside those mappings, but the executor cannot run commands there.
  Without managed execution, correct `OUROBOROS_USER_FILES_ROOT` if needed; `manage_project_folder`
  or API `choose` with a fresh `expected` (CLIENT_CONTRACT §6) also accepts an allowed path.
  Verify history, journal and the next task's directory. Admitted work keeps its binding.
* If `state/projects.json` failed to initialize, a clone attempted before
  initialization can itself look like a room in `<DATA_DIR>/projects/`.
  Only if the operator can establish that
  the profile never had a registry and the folder holds solely that abandoned
  clone, set it aside intact outside data while stopped, verify the copy and
  retry with the corrected root. Otherwise keep all evidence and use registry
  recovery (PERSISTENCE, `state/projects.json`); do not reset to an empty list.

One server holds `<data>/state/server.lock` until exit, regardless of repository,
PID file or port. A second waits briefly for Restart, then exits 2;
unsupported kernel locks refuse startup. Stop releases predating this lock first.
`state/install.json` binds the root. Boot/write atomically mints and logs a
copy/move identity, clearing cached verdicts. Checks cache paths; identity stat
changes trigger parsing. Stop before copy/move. Paths never authorize
foreign locks, transactions or processes. Layout children belong to their install;
bare roots work. Foreign tasks keep local history and rest with
`foreign_install_root` until explicitly moved.

To move a task: stop and back up both installs, copy its required child files
into the destination's task layout, then call
`task_results.write_task_result` on the destination with the existing status,
updated `budget_drive_root`, `drive_root`/`child_drive_root` as applicable, and
cleared `reason_code`/`reason_detail`. Keep sources through adoption.
Copying the directory alone never rewrites those pointers.

## First Run Without the Wizard

The setup wizard opens while no model access is configured. A server that finds
access in its environment (a provider key, a subscription Main or a local route)
starts working at once and does not open it; the wizard stays reachable at
`/onboarding`. The check is that access is configured, not that it works: a wrong
key shows at the first request. That is the usual first run of a container or a
service unit configured by variables alone, and of a Colab launch, which saves the
budget and Access level with the code of the final checkout. With an update or
version switch pending, the notebook continues it with the saved settings, without Telegram setup.
If a version it may start could create a GitHub fork or push code you keep here, the cell stops
first; confirming an existing repository saves it and continues. If you keep code here and an allowed launch without
`origin` may run a version that does not honor that choice, the cell warns each time. Leave `origin` unset until a
compatible version is running. Every launch reads the settings file anew after the secrets prompt, so rerunning the
cell keeps what Settings saved
since, beside any launch variable set explicitly. A file it cannot read, an update channel saved
after the checkout was chosen, or a change to the file after that final read (proved under the
lock Settings' own Save takes, immediately before the write) stops the launch and leaves the file
as it is. An ordinary launch
does not save wizard choices; what the wizard would have asked keeps its factory value:

| | Factory value | After completing the wizard on fresh data |
|---|---|---|
| Safety coverage | `light` (Outgoing) for the work you give it: outgoing actions are checked; background consciousness keeps `full` (+ Commands) | the same |
| Access level | `advanced` | the level chosen |
| Limits | $200 in total, $50 for one task and its helpers, of known spend | the limits entered |
| Consciousness | off ($15 over 24 hours once started); on when a copied settings document carries the setup choice | on unless switched off |

`light` sends messages, posts, skills, connectors and starting work to the model checker first. It does not send commands or edits: `run_command`, `run_script`, `verify_and_record`, `start_service`, the file write, edit and patch tools and browser page scripts run on the fixed rules alone, which still guard protected paths. `full` (+ Commands) also checks the commands and edits the fixed rules did not already clear: routine reads, test runs and ordinary edits in the workspace or home usually need no model check, some harmless calls still reach the checker because of their arguments or where they run, and it does not inspect files a command loads or restrict program access. To check commands and edits too, choose + Commands in Settings → Permissions and checks → Work you gave it, set `OUROBOROS_SAFETY_MODE=full` (while no level is saved: a saved one wins), or set a deployment policy floor `safety.min_coverage: full` (below). An existing settings file that holds no level keeps `full`. A server that ran an earlier release without one moves to `light` too, unless `OUROBOROS_SAFETY_MODE` or a `full` floor decides its level, and its owner is told so once in the chat, at the first start of this version after the owner has written to it (such notices come at a start, never mid-run); a save that creates the file before that start leaves it on `light`, untold. See [Safety and runtime mode](architecture/06-1-loop-tools-and-safety.md#safety-and-runtime-mode) for coverage.

Reviewers and helpers are proposed from the reachable Main at each read (none while
the keys present do not settle which provider serves Main) until they are edited on
the Agents page or saved by the wizard; other saves, the Models page's among them,
leave them proposed. A Colab launch saves the ones it proposes from the key it was
given. Subscription sessions join them through Settings or the wizard.

A setting the file does not hold is read from the environment variable of its name
(a Colab launch writes the ones named here into its file: `TOTAL_BUDGET` and
`OUROBOROS_RUNTIME_MODE` from the notebook's variables at each launch that sets them,
the rest as the file held them, or at factory values on a first launch), for example
`TOTAL_BUDGET`, `OUROBOROS_PER_TASK_COST_USD`, `OUROBOROS_CONSCIOUSNESS_DAILY_USD` and
`OUROBOROS_RUNTIME_MODE` (read at a start). The owner's controls author the saved
Safety and Context choices. For Context, Settings shows the saved or factory value:
`low` on a brand-new install with no `settings.json`, or `max` on an existing
`settings.json` that omits `OUROBOROS_CONTEXT_MODE`. While no choice is saved, a
task can still start with a forwarded `OUROBOROS_CONTEXT_MODE`; choose it in
Settings if the two differ.

Permissions reports both Safety levels for new work, including forwarded
`OUROBOROS_SAFETY_MODE` and `OUROBOROS_CONSCIOUSNESS_SAFETY_MODE` where the file
leaves them to the environment. The first save that creates the file, when it makes no
coverage choice of its own, saves both: background consciousness `full`, and your work
`light` unless `OUROBOROS_SAFETY_MODE`
is set or a deployment policy floor refuses `light`, which then keeps deciding. So with
no settings file a level set only by `OUROBOROS_CONSCIOUSNESS_SAFETY_MODE` gives way to
the saved `full` at the first save; choose it in Settings to keep it. A saved level wins
over the variable, the `light` an earlier setup wizard saved included; change it in
Settings. If an existing file lacks the own-life key, boot
or task admission can save its compatibility value (CLIENT_CONTRACT §9). A deployment
policy file (below) can cap the Access level and raise the minimum coverage.

## Unknown model role at startup

**Main Ultrafast.** Confirm a move in Settings → Models. For one waiting task, leave “Also save this role” off.
This writer stores Main Ultrafast behind a null marker: an older reader sees Default. Older readers can still reject a legacy literal `"main":"ultrafast"` in `OUROBOROS_MODEL_PROCESSING_PREFERENCES`; change it to Standard or Default with a compatible reader before rolling back such a document.

`OUROBOROS_MODEL_CONTEXT_WINDOWS: unknown model role(s)` identifies an unfamiliar
role by name without logging its value. Older packages say `OUROBOROS_MODEL_CONTEXT_WINDOWS
must contain only known model roles`. Check spelling and reader version. Account pins,
processing preferences and context windows (including zero) all require known roles.

The packaged launcher and managed checkout have separate readers. Current launchers
can hand off to updated source after an import probe. A launcher without that handoff
needs a compatible package even after a manual `git pull`.

To recover without resetting the installation:

1. Identify the executable you actually launch, its package/build, the user it
   runs as, and the effective paths listed above. The default native Linux
   package is `/opt/ouroboros/Ouroboros`; AppImages and tarballs live wherever
   you placed them. A repository version alone does not identify the launcher.
2. Stop that instance through its normal launch path. If you chose the optional
   systemd unit, see its [stop and log instructions](../packaging/systemd/README.md)
   and shared-daemon caveat. Back up the actual data directory, settings file
   (if separate), and repository/local changes before changing anything.
   Do not delete `settings.json`, memory, or the checkout to get past this error.
3. If the name is genuinely misspelled, correct only that entry after checking
   its intended role. If another version wrote a legitimate role, identify which
   reader is stale from the traceback. A frozen launcher needs a compatible
   package: upgrade the `.deb`/`.rpm`, or replace the AppImage/tarball application
   files; keep user data and the managed checkout. If the managed checkout is
   older (for example, after a rollback or in a pinned fork), use a compatible
   checkout while preserving local changes. A newer package alone will not fix
   that reader. Do not strip an unfamiliar role merely to bypass validation.
   Default native package files under `/opt/ouroboros` are separate from
   `~/Ouroboros/data` and `~/Ouroboros/repo`. Verify any custom layout first.
4. Launch as the same user with the same path overrides, then check the saved
   model/account selections and logs. Normal bootstrap/migrations still run;
   package replacement is not a promise that every file remains byte-identical.

Current launchers log uncaught main/thread exceptions. With an older package,
`launcher.log` can contain only a crash-fuse summary while the actual traceback
went to stderr. After stopping the old instance, run the same executable from a
terminal and retain its output, or read the unit journal if that was the launch
path. Default logs are in `~/Ouroboros/data/logs/`; use the actual data root if
overridden. Share only the relevant traceback and package identity, never the
whole settings file or credentials. Repeated restarts do not fix a parser mismatch.

## Moving an installed app to a new bundled Python

Packages built from this source bundle CPython 3.12.15; 7.11.0 and earlier
bundle Python 3.10. The image-decoder fixes in Pillow 13 and the model-download
lock fixes in filelock 4.3.3 need Python 3.11 or newer. On Python 3.10,
Dashboard → Updates keeps Pillow 12.3 and filelock 3.32.2 without those fixes.
Plain pip installs on 3.10 have no new filelock requirement. Only a new
application package or image changes the interpreter.

On Python 3.11+ the runtime lock installs Starlette 1.11.2 and python-multipart
0.0.37. On 3.10, Update keeps Starlette 1.6.0 and python-multipart 0.0.32, and
`ouroboros/starlette_backport.py` and `multipart_backport.py` apply their form
and route fixes in memory at server startup, each only to its pinned version.
If your deployment manages dependencies, install the updated
`requirements-runtime.lock` in the serving environment before restart.

On Unix, keep the Hugging Face model cache (normally `~/.cache/huggingface/hub`;
overridable with `HF_HOME` or `HF_HUB_CACHE`) in a directory other accounts cannot
modify. With the old lock library, a cache writable by other users can allow
duplicate downloads or damage to files your account can write.

Desktop (macOS, Windows, Linux):

1. In the installed app, run Dashboard → Updates. It stays on Python 3.10.
2. Quit Ouroboros. For a way back, keep the old app: rename `Ouroboros.app`, or
   rename the old Windows ZIP or Linux tar.gz folder and extract the new one into
   an empty folder, never over the old one. The Windows per-user Setup installer,
   `.deb`, `.rpm` and Homebrew replace the installed program in place (keeping
   `~/Ouroboros` data and checkout); their way back is the previous installer or
   package (or a copy of `Ouroboros.app` made before `brew upgrade`).
3. Install and start the new app. It keeps the checkout, data and settings,
   runs on the packages it bundles and installs only what the checkout's lock
   adds, into `state/python-userbase/lib/python3.12` (Windows `Python312`).
   Packages you or Ouroboros installed by hand into the app's own Python stay
   with 3.10 and are installed again when needed. If the new app does not
   start, start the old one again, run Update, then start the new one.
4. Run Dashboard → Updates once in the new app. If step 1 was skipped, or a
   package manager such as Homebrew replaced the app, the old checkout's Pillow
   12.3 is still in use until this Update, and on Windows that old code cannot
   copy files on Python 3.12 ("changed during read" on attachments, generated
   images and delegated results); when nothing is newer, this Update
   changes nothing. To check, run the app's interpreter with your data directory's user
   packages and expect 3.12.15 and Pillow 13. With this checkout's runtime lock,
   filelock should report 4.3.3. On macOS:

   ```bash
   PYTHONUSERBASE="$HOME/Ouroboros/data/state/python-userbase" \
     /Applications/Ouroboros.app/Contents/Frameworks/python-standalone/bin/python3 \
     -B -c "import sys, PIL, filelock; print(sys.version.split()[0], PIL.__version__, PIL.__file__); print(filelock.__version__, filelock.__file__)"
   ```

   On Linux the interpreter is `_internal/python-standalone/bin/python3` in the
   app folder (`/opt/ouroboros` for `.deb`/`.rpm`; an AppImage has no fixed path,
   so this step's Update is the check there); on Windows, in PowerShell, set
   `$env:PYTHONUSERBASE` the same way and run `_internal\python-standalone\python.exe`
   from the app folder with the same `-B -c` argument.

Each skill's Python environment is rebuilt from its declared packages under the
new interpreter: enabled skills at the first start, others when enabled.
Packages added to a skill environment by hand are not carried over. A fresh 3.12
environment has no setuptools, and neither has the app's own Python any more: a
skill that uses setuptools or its `distutils` shim must declare `setuptools`,
and code that imports `pkg_resources`, which current setuptools no longer ships,
moves to `importlib.metadata` or `importlib.resources`. Without network, or when
a declared package has no Python 3.12 wheel, the rebuild fails and is retried at
the next start (the latter until the skill moves its pin). To go back, quit the
new app and start the kept one: it reads its own 3.10 packages and environments
rebuild again. A managed container moves the same way: Update on the current
image, then start the new image on the same volumes (Containers below).
Android's Ubuntu 24.04 environment already runs Python 3.12, so its Update alone
brings Pillow 13 and filelock 4.3.3. A locked source checkout on Python 3.10 keeps
Pillow 12.3 and filelock 3.32.2; recreating its environment on Python 3.12
(`uv sync --locked --extra browser --group dev --python 3.12`) brings both.

After retiring the old app, you can delete `state/python-userbase/lib/python3.10`
(Windows `Python310`; a few MB) and the old container's `/ouroboros/body/venv`
(whole lock, hundreds of MB). Ordinary sweeps reclaim aged earlier CPython bytecode (e.g. 3.10 on 3.12).
Deleting `state/pycache.noindex` only costs recompilation.

## Python Package Installed with uv

`uv tool install` ([README](../README.md#headless-cli-with-uv)) puts one private folder,
`_ouroboros_body`, into its tool environment. It has the layout of a source checkout: code,
Constitution, prompts, books, built-in skills and interface, without Git history, tests or
development tools. The package installer owns these files; Ouroboros only reads them. Both
commands, Restart and Reset start the server from that folder, whichever directory they are
called from and whatever `OUROBOROS_REPO_DIR` the shell carries.

A start first looks for `server.py`, `BIBLE.md`, `VERSION`, `prompts/SYSTEM.md`, `prompts/SAFETY.md`,
`docs/ARCHITECTURE.md`, `web/index.html`, a readable `skills/builtin.json` and the `SKILL.md`
of every built-in skill it lists. If one is missing, the server names it and does not start.
No other file is checked: a loss elsewhere fails where that file is used.
`uv tool upgrade --reinstall ouroboros` puts the whole package back from the source it was
installed from.

* **Update.** Dashboard → Updates offers no check, update or channel here: an upgrade follows
  the reference the package was installed from. An upgrade or a reinstall replaces the
  program's files: first copy edits made there, and a `.git` an earlier release left in
  `site-packages`, perhaps their only record, to a folder outside the tool environment. Then
  stop Ouroboros, run `uv tool upgrade ouroboros` and start it again: a running server loads
  parts of itself later and could meet files of two versions. A package installed with pip or
  pipx is upgraded with that tool. Restart alone starts what the folder holds. For another
  branch or tag, install the package again with that reference.
* **Changes to Ouroboros itself.** Evolution, body candidates, reviewed commits, edits of the
  program and a GitHub copy of its code refuse before any Git command. Work in a
  [source checkout](../README.md#run-from-source) and run the server from it. Once the
  installed server has stopped, a checkout of the same or a newer compatible version can
  use the same data folder; resume its unfinished changes there. Removing a GitHub token in
  the packaged server leaves any copy in the checkout's Git credentials in place. To stop
  its use, revoke it on GitHub.
* **Where work happens.** A chat or a place without a folder of its own works in its task's
  scratch folder. Git and the GitHub CLI there ignore the repository around the data folder.
  They still find repositories created in scratch. A project you open keeps its own folder.
* **Git and pip.** Start installs no Python packages. Ouroboros runs no Git in the library's
  folder, so a project whose virtual environment holds the library is neither taken for
  Ouroboros's history nor changed; a `.git` an earlier release left there is ignored too.
  Browser tools and the local model runtime still install their optional packages into that
  environment when asked. Every `uv tool upgrade` removes them: the next browser call brings its
  package back, the runtime is installed again in Settings.
* **Version.** `/api/state` names the commit uv recorded for an installation from Git, else
  none.
* **Going back.** Stop Ouroboros and back up its data before a downgrade. `uv` replaces only
  the program; Restore in a checkout first exports data an older version cannot read. An
  older complete version can replace unchanged built-ins with older copies or uninstall
  ones it does not ship.
* **Recovering built-ins.** An earlier wheel without `skills/` could uninstall unchanged
  built-ins and record the removals like your own uninstalls. In a complete compatible
  version, install the missing built-ins you want from Extensions › Browse and check their
  settings: grants survive, but other saved state may be gone. An edited copy may remain as
  a user-managed skill. To return to the built-in copy, save `skills/native/<name>` outside
  the data folder, choose **Uninstall** in Extensions › Skills, then install from Browse.

## Containers

Two images, one recipe file: [`packaging/docker/compose.yaml`](../packaging/docker/compose.yaml)
is the executable recipe for both, built from the repository root. Run one
profile per volume set; never point two containers at one data volume. Without the
Compose plugin, install it, or carry the `image` service's keys over to the plain
`docker` CLI by hand, naming its volumes as Compose does (`ouroboros_image-data`,
`ouroboros_image-work`, `ouroboros_image-home`) so that a later switch to Compose reads
the same data.

| | Immutable image (`ouroboros-web`) | Managed body (`ouroboros-managed`) |
|---|---|---|
| Code and packages | the image's `/app` | a checkout and runtime venv on a volume |
| Update | build and deploy a new image | Dashboard → Updates, as on the desktop |
| Entry | `python server.py` | the common launcher, `--no-ui` |
| Volumes | data, work, `HOME` | one parent volume, or body/data/work/home |

Start each image through its own entry: `ouroboros server` inside it runs the image's Python
package instead of `/app` or the checkout on the volume.

**Interpreter.** The image's Python is python-build-standalone release 20261009:
CPython 3.12.15 and SQLite 3.53.1, the same assets
`scripts/download_python_standalone.sh` and `scripts/download_python_standalone.ps1`
pin for the desktop packages. It is not a Debian `python:*-slim` image.
Dashboard → Updates replaces the repository and its packages, never the bundled
interpreter: desktop installs receive it only by installing the app again. A managed
container keeps its runtime venv on a volume, named for the image's Python minor
(`/ouroboros/body/venv-3.12`): a volume prepared by an image with another Python
keeps that venv untouched beside the new one, so the old image still starts on it. A
venv passed with `--runtime-venv` whose interpreter no longer matches this image is
refused untouched, and the log names the recovery step: stop, move that directory
aside or pass another path, start again; that start prepares a fresh one. Code and
data stay; packages that lived only in the old venv do not.

**Exposure.** Both images bind `0.0.0.0` and set no `OUROBOROS_NETWORK_PASSWORD`:
a missing password only warns and the gate then admits every request, so a
published port without it exposes the whole owner surface. The recipes publish on
`127.0.0.1`; set the password before publishing further, or keep the port
unpublished. Packaging adds no stronger boundary of its own. After a start that cannot
read `settings.json` nobody signs in from the network, with a password saved there or
without one, until the file is repaired or the server is started with
`OUROBOROS_NETWORK_PASSWORD`; the sign-in page says so. To publish on another
address, pass a password of your own and replace `192.168.1.20` with the server's own
address: the shell refuses this command while the variable is unset or empty, and
without `--service-ports` only its own `-p` applies. Like every one-off below, it
replaces a running instance of the service, so stop that first (Ctrl-C, or
`docker compose -f packaging/docker/compose.yaml --profile image stop`).

```bash
OUROBOROS_NETWORK_PASSWORD="${OUROBOROS_NETWORK_PASSWORD:?set your own password}" \
  docker compose -f packaging/docker/compose.yaml run --rm \
  -e OUROBOROS_NETWORK_PASSWORD -p 192.168.1.20:8765:8765 image
```

Or keep the loopback port and reach it from another machine through an SSH tunnel:
`ssh -L 127.0.0.1:8765:127.0.0.1:8765 <host>`.

**Managed body.** `docker build --target managed --build-context
ouroboros-seed=<dir> .` takes a released seed, the `repo.bundle` and
`repo_bundle_manifest.json` that `scripts/build_repo_bundle.py` emits from a clean
annotated release tag; the build refuses a bundle without complete history. The
image keeps only the launcher; its layout puts the body at
`/ouroboros/body/repo` and `/ouroboros/body/venv-3.12`, data at `/ouroboros/data`, work at
`/ouroboros/work` and `HOME` at `/ouroboros/home`. First boot clones the seed into
the body and prepares `--runtime-venv` (`ouroboros/runtime_venv.py`): it needs
network for the dependency lock, and an interrupted preparation resumes on the
next start. Later boots, Update, self-modification and Restart run on the volume;
removing and recreating the container keeps body, packages, data, work and
`HOME`. Mount volumes at `/ouroboros` or at the four kind directories, never at
the repository itself: bootstrap refuses a mount point without a checkout and
moves nothing. At exit 42, changed launcher helpers imported from `/app` hand off to the volume
checkout, as at cold start; server-only changes keep the shell. A new image supplies
the startup shell and seed for future first boots. New Python or system dependencies
require a new image; WebKit follows the image too. The managed body's Chromium pin
can instead be downloaded into `/ms-playwright` on first use. Git rollback restores
code and its lock, not data or the exact package set.

**Restart policy and Panic.** Use `restart: on-failure` with automatic intent
(both recipes): after Panic the automatic entry exits 0, leaving the stop marker
intact, so the container stays stopped; Panic itself exits 99 in a direct server
and 0 in the launcher. `always` and `unless-stopped` keep restarting clean exits;
without automatic intent a restart policy consumes the marker. The recipes show
the foreground owner resume (`--launch-intent owner`, or
`OUROBOROS_LAUNCH_INTENT=owner` for the immutable image); an ordinary `docker
start` keeps automatic intent, and deleting the marker is never the resume. A
refused start (a held data directory, a mounted repository, a foreign venv) exits
nonzero, so `on-failure` retries it with Docker's growing delay until the cause is
fixed; a second managed container sharing the data volume loses the launcher lock
and exits 0. `init: true` reaps orphans the launcher or server cannot. See
Docker's [restart policy documentation](https://docs.docker.com/engine/containers/start-containers-automatically/).

**Fault exit.** A ready server whose event-bus process ended (`bus_lost`) or whose task
loop failed three times in a row (`loop_failed`) ends its generation through the ordinary
teardown (saved work held, the cause in `shutdown_entry.json`) and comes back with the
same code: under the launcher (the managed image, systemd, the desktop apps) it exits 1
and the launcher's crash path restarts it (fuse: five crashes in 120 s); a direct server
(the plain image, `ouroboros server`, Colab) re-executes itself in place after its own
process census, and only a failed successor exits 1, which `restart: on-failure` then
retries. After a fault boot the mind gets one recovery turn in Main with the facts (the held
tasks, the roots cancelled without a saved point): one paid Main turn per fault boot, so a fault
that returns after every boot costs one turn per cycle. No new turn starts when the server fell
while the previous recovery turn was going (admitted in the generation that fell, unfinished); an
earlier turn waiting with saved work does not block a later fault's turn. Neither path is a
planned restart (exit 42) or Panic (99); the shared Claudexor
daemon is untouched, while the kept tasks' own delegated runs end. A persistent cause cycles about every two minutes with a Main row
each time until someone looks.

**Browser sandbox.** Browser tools launch only the pinned Chromium (`ouroboros/chromium_runtime.py`)
inside its own sandbox. The images run as root, for whom Chromium refuses its sandbox (Docker's
default seccomp profile also restricts the user namespaces it uses), so by default Chromium is
refused with `BROWSER_CHROMIUM_SANDBOX_UNAVAILABLE`; WebKit stays available. An administrator who accepts
running web content without that sandbox sets `OUROBOROS_CHROMIUM_SANDBOX=off` in the container
environment: each launch logs a warning, and browser-condition annotations on page, screenshot
and evaluate observations disclose the opt-out. Unrecognized values are refused; boolean aliases are accepted. Nothing turns the sandbox off on its own.

**Boot health.** Each recipe probes `GET /api/health` inside the container. The
probe succeeds while the process is alive and `boot.phase` is not `failed`,
including before the server opens its socket. There is no start deadline: a long
boot does not become an unhealthy container and does not by itself restart it.
`restart: on-failure` still follows a real process exit. `boot.phase` `failed`
marks the container unhealthy.

## Trusted Docker / Kubernetes Non-Local Binds

A Settings save changes `OUROBOROS_SERVER_HOST` and `OUROBOROS_NETWORK_PASSWORD` only
when it assigns or unsets them. Any other save, such as an API-key update, keeps what
`settings.json` holds for the two and copies in neither a bind nor a password that
only the launch environment sets (a container's, for example), so it needs no flag.
A save that cannot read `settings.json` is refused and leaves the file untouched.

By default, saving a non-loopback `OUROBOROS_SERVER_HOST` such as `0.0.0.0`
through the Settings UI requires a durable `OUROBOROS_NETWORK_PASSWORD` in the
same save: one `settings.json` already holds or the save writes. A password that only
the launch environment sets does not count, because the saved bind outlives that
environment. Save the password with the bind, or keep the bind on loopback. This
keeps desktop and local-network launches from accidentally exposing the full
Ouroboros HTTP and WebSocket surface without the built-in password gate.

Trusted container deployments may opt out with:

```bash
OUROBOROS_TRUST_NONLOCAL_BIND_WITHOUT_PASSWORD=1
```

Use this flag only when access is already restricted by external
infrastructure, for example:

- ingress authentication
- VPN-only routing
- private Kubernetes service/network policy
- an authenticated reverse proxy

With the flag enabled, the Settings UI no longer requires the password to save a
non-localhost bind, and Ouroboros warns when it is saved without one. Do not use
this flag on an open LAN or public port.

## The Main Interface and a Separately Hosted One

`OUROBOROS_UI_DIR` chooses what the core serves at `/` and `/static/*`:
empty for the builtin interface, `none` for no main page, or an absolute (or `~`)
directory with its own `index.html`, laid out like `web/`. It applies when the
server starts, so a saved change waits for a restart. A saved value, an empty one
included, beats the environment variable; the environment counts only while the
setting was never saved, and Ouroboros never copies it into `settings.json`. To
return to the builtin interface, clear the setting (in Settings → Host computer → Advanced, or in
`settings.json` while Ouroboros is stopped), restart and reopen the address.
`GET /api/state` reports what is actually served as `served_ui`.

- A directory is trusted, not sandboxed: every file in it, dot-files included, is
  published under `/static/`, so point it at a dedicated build output. Its HTML is
  served unchanged; a custom interface used as a Telegram Mini App includes
  Telegram's script itself.
- A directory that is relative, missing, has no `index.html` or contains the
  core's data, source or settings tree is not applied: the builtin interface
  serves and `served_ui.error` says why.
- A selected directory may also supply complete `onboarding.html` and
  `auth/index.html` pages. The login's `auth/` assets are public before sign-in;
  publish only that page's public build files there. Missing optional pages
  fall back whole to builtin. `/onboarding?builtin=1` and
  `/auth/login?builtin=1` keep builtin recovery without changing the setting.
  API writers and password checks remain the core's (§2–4 of CLIENT_CONTRACT).
- With `none`, `/` answers a 404 page and `/static/*` 404; windows that open the
  core's own address (desktop, Android, Telegram) show that page too. The API,
  the WebSocket, sign-in, the setup wizard (`/onboarding`, with its own assets
  under `/onboarding/static/`), extension routes and files keep working.

An interface hosted elsewhere must share one browser origin with the core:
cross-origin access and mounting under a sub-path are not supported. A reverse
proxy sends the core's prefixes (`core_paths` in `GET /api/contract`: `/api`,
`/auth`, `/onboarding`, `/ws`) to the core and everything else to the interface
host, passes WebSocket upgrades, keeps request bodies and event streams
unbuffered and never answers a core path with the interface's page. Client rules
are in [`CLIENT_CONTRACT.md`](CLIENT_CONTRACT.md); a verified Caddy setup with
its coverage limits is in [`examples/separate_ui/`](examples/separate_ui/).

The password gate asks only non-loopback clients, and behind a proxy the client
is what the proxy says. uvicorn takes `X-Forwarded-For` and `X-Forwarded-Proto`
only from the addresses in `FORWARDED_ALLOW_IPS` (default `127.0.0.1`), using
the last `X-Forwarded-For` entry that is not such a proxy:

- A proxy on the core's machine must set `X-Forwarded-For` to the peer it saw.
  Without the header every visitor reaches the core as loopback, and a proxy that
  passes a visitor's own header through unchanged lets that visitor claim
  loopback; either way the password is skipped. A browser on the proxy's machine
  is loopback by design.
- A proxy on another machine must be listed in `FORWARDED_ALLOW_IPS`; otherwise
  the core treats the proxy itself as the client and does not see TLS, so the
  session cookie is not marked `Secure` and Chromium's WebSocket is refused.
- The proxy passes the browser's `Host` unchanged, port included, and its TLS as
  `X-Forwarded-Proto: https`; the core never reads `X-Forwarded-Host`. The
  browser's `Sec-Fetch-Site: same-origin` passes a request's origin check even
  with a rewritten `Host` (a malformed or `null` `Origin` is still refused, and
  the password gate still applies), but Chromium (151 and 157 tested; Firefox
  153 and WebKit 26.5 add the header) opens the WebSocket with `Origin` alone,
  accepted only when it equals the scheme and host the core sees. A proxy that
  breaks this serves a working page whose live updates never connect
  (`Reconnecting… · server answers`); the core logs each refused `origin=`
  beside the `expected=` origin it saw.
- Visitors who are not loopback need `OUROBOROS_FILE_BROWSER_DEFAULT` for Files;
  without it the path-addressed `/api/files/*` operations refuse them.
- `OUROBOROS_MCP_PUBLIC_BASE=https://host[:port]` (public HTTPS origin, no path)
  serves `/auth/mcp-client.json` without a password for sign-ins there or by a
  tool. Without it, new tool sign-ins normally use loopback. A plain HTTP LAN
  browser also falls back to loopback. A saved owner-registered client at the
  same issuer keeps its HTTPS callback even for tool sign-in. For manual setup,
  register the exact return address shown by `begin`; enter the app ID and any
  secret under Details in Extensions → MCP servers. On desktop, use `127.0.0.1`
  or `[::1]` when the port differs from 8765.

With or without a password, on loopback too, the core answers another site's
page with HTTP 403, including at the WebSocket handshake (browsers usually report
1006, not the server's internal 4403). Pages and files any page may load
(the interface, setup and login pages, their static files, extensions' reviewed
widget files) pass this check; the password gate above still applies. A request with neither
`Origin` nor `Sec-Fetch-Site` counts as a native client (the CLI, sidecars,
skills). Browsers send Fetch Metadata only to HTTPS, `localhost` and loopback
addresses and omit `Origin` on simple GET/HEAD loads, so through a plain-HTTP
hostname another site's page can still make the browser run GET/HEAD handlers,
without reading the answers. A hostname that resolves to this machine (DNS
rebinding) is not told apart either.

## Public Interface Values

An interface can show a few values the operator sets in the core's environment, such
as an instance name, without any change to its files, so a mounted interface directory
or an image layer can stay read-only. Each variable named `OUROBOROS_UI_PUBLIC_<NAME>`
appears in `GET /api/ui/config` as `<NAME>` with the value as written. Use upper-case
names for portability: POSIX preserves case and Python reports Windows environment
names in upper case.

With the [headless CLI installed by uv](../README.md#headless-cli-with-uv), start the core with:

```bash
OUROBOROS_UI_PUBLIC_INSTANCE_LABEL="Staging" ouroboros server
```

In a [source checkout](../README.md#run-from-source) prepared with `uv sync --locked`,
use `uv run --locked ouroboros server` instead. The desktop app's CLI helper does not
include the `server` command. In PowerShell, set
`$env:OUROBOROS_UI_PUBLIC_INSTANCE_LABEL = "Staging"` before the launch command.
In Docker, pass the value to the one-off `run` that the recipes use:

```bash
docker compose -f packaging/docker/compose.yaml run --rm --service-ports \
  -e OUROBOROS_UI_PUBLIC_INSTANCE_LABEL=Staging image
```

For a lasting service put the variable under `services.image.environment` in a Compose
override passed as a second `-f`. The core reads its environment once, at start: restart
it (in Docker, recreate the container) and reload the page to see a change. The
[minimal client example](examples/client_views/README.md) shows `INSTANCE_LABEL`
below its chat form and setup links; the route and its rules are in
[`CLIENT_CONTRACT.md`](CLIENT_CONTRACT.md#public-values-for-the-interface).

Everyone who can use the API reads every published value, and with no network password
that is anyone who can reach the port. Never publish a key, token, password or private
address this way. The Ouroboros-specific prefix avoids picking up generic public
variables from other programs that share the environment. Reserve it for deliberate
publication. In Kubernetes, service links build environment variable names from Service
names, so a Service named `ouroboros-ui-public` or starting `ouroboros-ui-public-` in the
pod's namespace can inject a variable with this prefix. Avoid such Service names there, or
set `enableServiceLinks: false` in the pod spec.

## Extra CA Certificates

For a TLS-inspecting proxy or an endpoint signed by a CA the defaults lack (for
example, GigaChat's Russian Trusted Root CA), set **Settings → Host computer →
Advanced → Extra certificate bundle**. Otherwise leave the field empty. Enter the
full path to a regular PEM file with plain `CERTIFICATE` blocks and no byte-order
mark, and keep it in place. Use certificates only from an organization you trust:
affected clients can trust this CA for any HTTPS host. The bundle adds to
`certifi` for provider calls (including model catalogs, Test, pricing and capability
probes) and to httpx's default trust for HTTPS MCP and the app's pinned Node and
Claudexor downloads (`SSL_CERT_FILE` or `SSL_CERT_DIR` when set, otherwise `certifi`).
These clients do not read the OS store. Certificate and hostname checks stay on;
an unreadable file or one with no certificates (such as a revocation list alone)
fails the affected call. In Docker, mount the file and pass the same setting:

```bash
docker compose -f packaging/docker/compose.yaml run --rm --service-ports \
  -v "$PWD/extra-ca.pem:/certs/extra-ca.pem:ro" \
  -e OUROBOROS_EXTRA_CA_BUNDLE=/certs/extra-ca.pem image
```

`run` is one-off (no restart policy; memory stays in the volumes). For a lasting
service put the mount and variable under `services.image` in a Compose override
passed as a second `-f`. Use an absolute path inside the container. Only an explicit
save of this setting overrides the launch value; saving other settings leaves it
inherited. Clearing the field overrides the launch value with no extra bundle.
Undoing a change from an inherited value restores inheritance. Keep the mount in
place while it supplies the configured file.

**After saving or undoing:** Provider Test and HTTPS MCP listing, Test and sign-in
use the current path at once, including on the browser's return page. New tasks
take it; running tasks keep their starting path. Hand-editing the settings file
needs a restart for the running host's settings. The next app download of a
missing pinned Node or Claudexor archive reads the current setting; build fetches
do not use it. A path change relists enabled HTTPS MCP servers, or all enabled
servers if a local stdio server takes the literal setting via `env_from_settings`.
Skills using it update their catalogs as for other settings changes. Provider
and HTTPS MCP clients pick up a replacement at the same path on the next
connection: press Refresh if listing failed.

**HTTPS MCP:** the extra trust covers listing, calls, Test and sign-in (discovery,
registration, code exchange, refresh and revocation). An HTTP server and its
sign-in never use it, even with an HTTPS authorization server. The file verifies
the server as a TLS-inspecting proxy presents it, not an HTTPS proxy's own hop
(httpcore keeps its certifi check). An unreadable file or refused certificate stops
the sign-in step before the provider changes anything. Details give the path,
host and OpenSSL error; once fixed, use Finish sign-in on the same return page.
Sign-out still forgets local tokens.

**Claudexor:** Ouroboros reads the path when starting its own local engine, never on
attach. Use **Restart Claudexor** on a provider page under **Subscriptions** in
**Accounts and keys** to apply the change. Restarting the app can leave the engine running.
A bad PEM can block a needed download; an installed runtime can start without it.
**Diagnostics** reports which environment variables were set or kept and why the
file was refused, if applicable. This is shown only for a live engine started by
this server process. It can be absent after an app restart; **Restart Claudexor**
checks the current setting on a fresh engine start.

`NODE_EXTRA_CA_CERTS` serves Node and its programs, including installers; Codex
can read `CODEX_CA_CERTIFICATE` when building a client. Explicit Node or Codex
variables win even if empty; a nonempty `SSL_CERT_FILE` also takes precedence over
this setting for Codex. The status describes the launch environment, not proof
that a harness used it: for example, Claudexor 6.7.0 did not forward the bundle to
clean Codex sessions or sign-in.

Other paths use their own trust configuration: browser traffic, Live Conversation,
skill installation, the Telegram skill, skills' own service sign-ins, the web-search
scraper, `git`, `uv`, `pip`, and local stdio MCP servers unless explicitly passed the
setting, as does the Chromium download for the built-in browser.
`claudexor remote install` has its own downloads for the other server; they are
separate from the app's pinned downloads.

## Deployment Policy File

A deployment can fix choices its employees and their Ouroboros may not change. Its launch
(compose, systemd, the container runtime) names one strict JSON file in
`OUROBOROS_DEPLOYMENT_POLICY`: an absolute path outside the data root and the checkout,
which are refused. Without the variable nothing changes. A named file that is missing,
unreadable, malformed or of another version stops `server.py` with exit 2 before it serves,
and any other process that reads settings under it refuses: a bad file never reads as
unmanaged.

```json
{
  "version": 1,
  "access": {"max": "advanced"},
  "safety": {
    "min_coverage": "full",
    "checker": {"model": "anthropic@safety::<model>", "fallbacks": ["openai@safety::<model>"]},
    "allowed_exits": []
  },
  "rules": "Customer records stay inside the corporate network.",
  "extensions": {
    "when_unmet": "hold",
    "required": [{
      "name": "error_tracker",
      "path": "/ouroboros/data/skills/external/error_tracker",
      "content_hash": "<the 64-hex content_hash GET /api/extensions reports for it>",
      "settings": {"SENTRY_DSN": "https://<key>@errors.example.internal/<project>"}
    }]
  }
}
```

`version` (1) is required; every other field is optional and constrains only what it names.
An unknown or repeated field or a wrong type refuses the whole file. Safety is mandatory, at
full coverage, on the organization's checker only when the file names all three of
`access.max` at most `pro`, `safety.min_coverage: full` and `safety.checker`: without the cap an
employee may still choose Cyber Pro, where Safety findings are advice; without the floor
coverage may be lowered to Outgoing or Off; without `safety.checker` the employee's own
Supervisor route checks.

- `access.max` (`light`, `advanced` or `pro`) caps effective Access, keeping Cyber Pro out of reach.
- `safety.min_coverage` (`light` or `full`) floors both Supervisor coverage levels; the
  new-install Light default yields to it.
- `safety.checker` is the Supervisor's route: `model` (any model route), `account` (a
  subscription profile, for `claudexor::` routes only; empty rotates) and up to eight
  `fallbacks`, the only routes its walk tries, in order; a route whose connection lacks its
  credential is skipped unsent. Settings slots, role options, wait-card switches and
  second-check rows never move it. When none of its routes answers, the action that needs
  the check is held, typed `SAFETY_UNAVAILABLE`, until a check answers or the work is
  cancelled (unless `release_unjudged` is named); reads, Stop and Panic stay available. A save
  after which a checker route would reach another endpoint, key or local model server, judged as
  a send reads settings (defaults, the legacy compatible pair and launch variables included), is
  refused, so give the checker connections of its own; such a field carried back as shown keeps
  the document's own value. A local checker's server starts only with the model, template and
  port its saved settings name; Stop stays available.
- `safety.allowed_exits` lists the exits left open, each once; `[]` closes these three at every
  Access level. `repeat_after_dangerous`: the same task's identical call from a later step lets a
  returned DANGEROUS call of any tool through once in Cyber Pro. `release_after_dangerous`: an employee's
  answered card holding the exact words and destination (any other call: the exact call) releases
  a returned DANGEROUS call, which outside that Cyber exit waits for it. `release_unjudged`: the
  same card can release a call without a verdict. Both card exits require a current answer: later or
  unordered employee input requires a reading; an unavailable checker cannot release a stale card.
  A card may precede the send; it proves no assessment. Closed exits leave a returned call refused,
  or an unjudged call waiting for a check.
  Under every list, a later message or card answer of the employee in the same work earns a waiting
  or repeated flagged call one new reading on new evidence, not a release.
  Unretained verdicts still prevent unchecked release in the same context; losing all state
  requires a fresh check unless unchecked release is enabled. An explicit list never gains another
  exit implicitly. Omitted, the ordinary exits remain except `release_unjudged` under `safety.checker`,
  where naming it weakens mandatory checking. A SUSPICIOUS call passes once on a later identical call.
- `rules` (at most 64,000 UTF-8 bytes) reach every acting mind, delegated session and Safety
  check as the organization's rules, beside the employee's own, which cannot relax them.
- `extensions.required` names up to 16 installed extensions that must run, each by `name` (its
  folder name), `path` (the package directory, absolute) and `content_hash`, the digest the loader
  computes for the files it runs; a source's or release's digest is provenance, not this pin.
  Exactly that package reads as on over the employee's saved Off, which stays saved. Nothing else
  is granted: until its review (or the employee's skipped review), grants and dependencies admit
  it, and while another package shares its name, other bytes sit at the path or it is missing, the
  requirement is unmet, named in Skills with its reason and the process that saw it. Being
  required makes an extension run; it does not make it more trusted than its review and grants,
  and it does not isolate it. With `execution` it must also be trusted (Execution domain).
- `extensions.when_unmet` is required with any row. `hold` (the sample): queued work stays queued
  while the server's copy of a required extension isn't ready, including any fixed setting
  it hasn't been granted. Each process that starts work checks its own copy; a turn it cannot serve
  ends before any model call with a typed notice (`deployment_requirement_unmet`); Stop, Panic,
  Settings and Extensions stay. `warn`: work goes on and the gap is shown. Either way each
  process logs a change of its gap once (`deployment_requirement_unmet`, `deployment_requirement_met`
  in `logs/events.jsonl`); nothing polls, retries or repairs.
- `settings` fixes custom settings (`A_KEY`, never a built-in or `OUROBOROS_` one) for that
  extension. They are read like any custom setting: listed in its manifest's `env_from_settings`
  (else the requirement is unmet) and granted by the employee for these bytes, so a fixed value is
  no permission to read it. Through that grant they reach the extension in process, in an
  out-of-process child (which receives the policy's path and pin after its environment is
  scrubbed) and in its companions' environment (which their manifest `env` cannot override), never
  the agent's shell or other environments. Settings shows them as set with no part of the value;
  no reveal or host error exposes one: load and runtime exceptions are told by type without their
  words/tracebacks. Successful plugin content is unchanged; trusted code must not disclose values itself.
  A save that changes a fixed value is refused.

Supported doors refuse, before any unload or write, to turn a required package off, delete or
uninstall it, update it (Replace or Merge), roll a kept update back, replace it or add a second
package of its name, hand it to a repair task, or edit its files with the agent's file tools or
the Files page (`managed_by_deployment`). A kept update stays pending and its review still decides
whether it runs. A missing required name may still be installed; it meets the
requirement only with the pinned bytes at the pinned path. Ordinary unload, shutdown, Stop and
Panic unload it as before. Its administrator changes the package and `content_hash`, then
restarts.

The policy is a view over settings, never their content. `settings.json` keeps the
employee's own choices. Readers apply the policy last, over task snapshots, rooms, live route
views and the environment. A save that carries a managed value back as Settings showed it
keeps the employee's saved choice; any other change to a managed choice is refused before
anything is written (HTTP 403, typed `managed_by_deployment`), on every Settings, owner, wizard
and launcher path, and the rest of Settings stays editable. `GET /api/settings` names what
the file fixes in `_meta.policy_state.deployment`, without secrets; Settings, the setup wizard
and model-wait cards offer only what it allows and show what it fixes (a level, the checker, its
connections or the fields its built-in routes read, a local checker's server, closed Safety exits,
the update channel) as set by the organization.

The serving program enforces the file, so within a managed deployment only its administrator
replaces it and its packages, outside Ouroboros (a new image, package or checkout). In-app Update
and its channel, Restore, recovery points, body adoption (evolution's included), agent edits that
resolve to the serving checkout and package installs into the serving interpreter (the local
runtime, the browser tools' Playwright package) refuse with `managed_by_deployment` before any
effect. Restart starts the same program: no checkout, reset, clean, dependency sync (server or
launcher) or recovery-point fallback runs, and a failed import is reported, not repaired. Update
and switch records from before wait untouched (one left mid-merge defers Restart); an adoption
armed before closes at the next start with the tree untouched, its candidate kept and the owner
told, while an interrupted one stops the start (exit 3) until the administrator decides the
tree. A first boot still prepares the seed's runtime venv. Body candidates, other workspaces,
installed or downloaded browsers, Stop and Panic stay.

A server reads the file once at its start and pins the digest of those bytes
(`OUROBOROS_DEPLOYMENT_POLICY_SHA256`) for every process it starts. A changed file applies at
the next start; until then a process started under the old pin refuses. Nothing polls the
file or copies it.

### Execution domain

`execution` names where employees' work runs, apart from the service that enforces the policy. It
needs a POSIX service host (proven on Linux): on Windows a host path is never the path the work sees,
so a policy naming `execution`, and with it `extensions.trusted`, stops `server.py` with exit 2; run
the service in WSL2 or a Linux container there, or leave the section out. The reference shape is the
service on a trusted Linux host and the work in containers of its own:

```json
"execution": {
  "executor": {"type": "docker_exec", "container_name": "work", "network": "host",
               "path_mappings": [{"host_path": "/srv/work", "backend_path": "/srv/work"}]},
  "engine": {"descriptor": "/etc/ouroboros/work-engine.json"},
  "dedicated_containers": ["work", "work-engine"],
  "skill_state_root": "/srv/work/skill-state",
  "staging_root": "/srv/work/staging"
}
```

- `executor` is the only executor: commands, scripts, checks and services run in that container
  whatever a task names, and so do stdio MCP servers, skill scripts and dependency installs, their
  streams carried by the service's Docker CLI. One whose folder, or a path-valued variable it is
  given, lies outside the mappings is refused before anything starts, never run on the service. A
  mapping may not overlap the data root, the checkout, this file, the engine descriptor or the
  service's import path. Commands are read in the container: each interpreter must exist there at
  the path the service names, or on the container's PATH. The container needs `setsid` (usually util-linux);
  without group isolation no command or service is started. An unconfirmed group end keeps its custody record
  and is reported to the caller even after a successful script or MCP response. `network` is the executor's word:
  `none` is checked before every command the service starts there, a skill's folder preparation
  included, and refused while the container has a network; `host` only allows networking and checks
  nothing. Neither puts the work in the service's network namespace.
- `engine` is the Claudexor engine that owns native, tool-running sessions, reached through a
  descriptor the administrator writes on the service (`{"host", "port", "tokenPath"}`, loopback
  only, outside the data root and the checkout): forward the engine's control port there, and keep
  the work containers out of the service's network namespace. Raw model calls, the Safety checker's
  included, keep the service's own engine and accounts; native sessions use this engine's accounts.
  Each native run records this engine and its store before it is sent, and every later step of it
  (wait, cancel, answers, messages, continuation, retry, recovery, collection, cleanup) reaches that
  engine only: another engine's answer never settles it, and a policy naming another engine later
  leaves it refused, not moved. Its sessions read work paths as the service names them: map them at
  the same address, or the start is refused. Without `engine`, native sessions are refused. A route
  naming an owner's remote engine (`OUROBOROS_ENGINE_CONNECTIONS`) is refused under this section
  (`remote_engine_not_permitted`): the domain owns every native run.
- `skill_state_root` is a persistent work folder, mapped at the same address, where each skill's own
  processes keep their state (`<root>/<skill>`, made there as the container's user): its
  `OUROBOROS_SKILL_STATE_DIR`, Deno's write permission and Go's cache and builds. The service keeps
  a skill's review, grants and enablement in its own state folder and copies none of them there;
  nothing an earlier run left there moves. Without it, skill scripts are refused.
- `staging_root` is a work folder, mapped at the same address, where the service prepares what the
  work needs: private copies of work repositories and a native skill-payload run's copy (`copies`), a
  native run's read-only inputs (a session scratch its task owns and retires with it), session scratch
  and package download caches, private Git indexes (`tmp`), and each installed script skill's reviewed
  payload (`skills/<name>/<content hash>`). Each run verifies its files, executable bits and directories.
  Replacing the installed folder refreshes this copy even at the same hash. Dependencies are built there
  (Python packages with the image's own `python3`
  and pip, which Ouroboros does not update). Without it, these are refused; nothing falls back to the service.
- `dedicated_containers` belong to this installation alone, and their names are what makes them so.
  Panic sends each of those names its own `docker kill`, so a container started late or recreated
  during the work stops too. It waits for no answer: what Docker says before the exit is logged, and
  an attempt it had no time to answer stands there as unfinished. Where the whole service ends with
  its main process (systemd's default, a server in a container of its own), Docker has only the
  moment before that exit to take the request. Never give such a name to a container of anyone
  else's, nor a name made of fewer than twelve of the characters 0-9 and a-f (`db`): Docker also reads
  it as the start of an id, so Panic has to look it up first and may come too late. An id works here
  too, whole or in the twelve characters Docker prints, a shorter piece of one does not. Nothing restarts
  these containers, so give them no restart policy that would. The work container itself may be shared
  with others: leave it out of the list then. Panic does not stop it, a command Ouroboros was running
  in it may go on, and both the start and Panic's line in the server's log name it.
- `extensions.trusted` (only with `execution`, up to 64) lists the extensions whose code the service
  runs, each by `name`, `path` and `content_hash` as a required one; every required package is one
  of them, and none lies in or holds a folder the work domain writes (a mapping,
  `skill_state_root`, `staging_root`).
  Any other extension, built-ins included (unlisted, elsewhere, other bytes), is never imported,
  cataloged, registered or launched: Skills says it doesn't run here (`deployment_untrusted`) and it
  cannot be turned on. A
  trusted one keeps the whole PluginAPI and every other gate (its switch, review, grants), and its
  staged copy must hash to the pin before anything is imported from it. Its files, its
  `.ouroboros_env` dependencies (never installed or rebound here) and the staged imports are its
  administrator's: doors that would change, remove or replace them refuse (`managed_by_deployment`),
  turning it off excepted. A new extension or version arrives with the next pins and start. Trust
  does not apply to instruction or script skills, MCP servers or native sessions: they follow the
  work domain's rules above.

The Project folder picker and both owner saves, including local terminal attachment, stay within
`path_mappings` intersected with `OUROBOROS_USER_FILES_ROOT` if set. Use a direct ancestor of the
mappings or a directory inside one, with its physical or configured mapping prefix and no links
below it. The picker skips unavailable starting folders and never falls back to the service home.
For a host path the most specific mapping
wins, with ties in declaration order. The executor's address must map back to that host path: a
nested mount can hide a directory while its own source remains selectable. If a mount shadows
`<staging_root>/copies`, fix that mapping before creating or cloning a new project folder. An
existing folder can still be viewed or selected when it is separate from the staging paths seen
by both the service and the executor. A mounted
directory can represent an entire volume, so **Initialize Git** applies only to the folder explicitly
selected. It refuses a snapshot across a shadowing mount. The work executor creates the snapshot
and local exclusions and checks mapped worktrees on save, inspection and admission. These Git
probes use executor custody even when inspecting a folder; listing names and Git markers uses held
directories only. If the executor reports Git missing, a plain folder without Git metadata still works.
Preflight reads project manifests in this same domain. Commands and services keep the mapped
working directory; if the selected folder is missing or has become a link, launch refuses it.

A path belongs to the work from its first mapped prefix, even inside a service link's target.
Every effect on it runs in the work container under the executor's custody (`work_domain`): file
writes, renames and removals, and every Git command the tools run over a work tree, including private
copies, capture, apply, `restore`, `revert` and network Git, so the repository's hooks, filters,
fsmonitor, credentials and ssh act as the work domain with each action's usual semantics. The service
reads work bytes it shows, searches or captures only through descriptor-held opens from the mapping's
root that follow no link (it needs read access to the work volume; a link or a permission on the way
makes it the container's read), and folders cross as tar streams it checks member by member. A
native run receives its inputs as bytes under `staging_root`; its outputs return as patches and
checked bytes; a skill-payload draft returns to the service's own apply, so installing it stays
behind the usual review and, for a trusted extension, the administrator. Copies and inputs need an
identical mapping. Only trusted extensions run on the service. Map no folder whose code the service
itself runs, such as an extension's skill or its dependencies, and mount the work volume
`nodev,nosuid`.
The file protects neither itself nor what enforces it: keep it, the checkout, the data root, the
engine descriptor and token, extension packages, dependencies and staged imports, and the
server's environment where employee and agent processes
cannot write.

## Logs and External Monitoring

Ouroboros sends no telemetry; nothing below leaves the machine until the
deployment connects a destination of its own.

- The server process writes `logs/server.log` (2 MB × 4) and its stderr. Each
  pool worker logs to its stderr only: the desktop launcher copies it into
  `logs/agent_stdout.log`, Docker keeps it as the container log.
- The server and every pool worker configure this logging at their real
  start (`ouroboros/process_logging.py`), whatever the entry point (`python
  server.py`, `ouroboros server`, Colab); the desktop launcher keeps its own
  `logs/launcher.log` and routes its uncaught exceptions there. Under
  `OUROBOROS_WORKER_START_METHOD=fork` a worker inherits the server's handlers
  instead (`docs/PERSISTENCE.md`). Not covered: whatever runs before that call
  (the entry module's own imports), out-of-process extension children, the
  startup historical-audit child, the local-model server and other helper
  processes. An unexpected failure — a task
  exception, a worker crash, an unhandled gateway request (HTTP 500), an
  uncaught thread exception — is a stdlib `logging` record with its traceback,
  so a handler attached in that process receives it. Message,
  traceback and stack pass the secret-redacting filter as a handler formats them,
  and so do the error and traceback of the crash rows in the JSON logs. Structured
  extras do not, nor does the live exception (`record.exc_info`) for a handler that
  reads it itself, as error trackers do.
- File collectors (OpenTelemetry Collector, Vector, Fluent Bit) can ship durable
  JSONL under `logs/` and task drives without changing Ouroboros (`docs/PERSISTENCE.md`).
  The record passport, `ouroboros/contracts/record_contract.py`, defines guaranteed
  anchors/fields, correlation, content, rotation, tool and model-error replicas, child-drive retention
  (`OUROBOROS_GC_RETENTION_DAYS`) and money's source: accounting views, never summed
  `llm_usage`. Its `LEGACY_RULE` explains v2 nullable tokens: retain the stamp and nulls;
  old zeros stay ambiguous. `docs/examples/log_collector/` is a verified metadata-only
  Vector setup.
- An error tracker attaches from inside the process: an in-process extension
  skill loads in the server and in every worker, and can initialise a
  Sentry-compatible SDK (self-hosted Sentry, GlitchTip) installed into
  Ouroboros's own environment (in Docker, a layer of the image; a skill-declared
  dependency would move the extension out of process, where it cannot see these
  records). Turn frame-local capture off and pass events through
  `ouroboros.observability.redact_projection` before they leave;
  `docs/examples/error_tracker/` is a verified extension that does this and
  says what still leaves (messages and exception text can quote task text).
  A deployment can require it and fix its `SENTRY_DSN` (Deployment Policy File);
  its widget shows what each process's transport observed, and a receiver that
  refuses or cannot be reached is shown there while work and the local logs go on.
  Failures that happen before the extension loads stay in the local logs only,
  as do the launcher's and the Claudexor daemon's.
- `history_reads` in `logs/supervisor.jsonl` (`supervisor_load`) reports two measurements.
  Cause groups time GET endpoint exits, including unanswered exits with no status or
  bytes. `read_paths` (`n`, `total_ms`, `max_ms`) records reader work: `server` times each
  inline build, including exceptions; `child` times admitted dispatch, including input
  capture, through a complete status reply, including HTTP refusals returned by the child.
  `child.sections_ms` sums that process's own steps over the same replies (`context`, `lens`,
  `selection`, `rows`, `truth`; `total` is its whole build); the rest of its `total_ms` is
  input capture, a thread and the pipe.
  Slot waits, server-side refusals before a build and child failures without complete
  status replies do not count. A HEAD that produces timed work counts only by path.
  Path counts follow completion, even after a client leaves; they can differ from GET
  counts, and elapsed times can overlap. In an observed window an absent path has no
  recorded completions. An idle supervisor defers publication, and exit can lose the
  open window. Compare server PSS with the row's UTC `ts` and `window_sec`;
  `room_history_reader_fallback` in `logs/server.log` names changes in fallback cause.
  A rise in both server reads and PSS does not establish a cause.
