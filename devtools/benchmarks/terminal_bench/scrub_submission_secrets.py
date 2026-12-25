"""Scrub secret values from a TB submission pack copy before ``harbor upload``.

Submitted leaderboard jobs become PUBLIC. Runs launched with
``OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1`` persist live provider keys inside
every trial (``agent/ouroboros-data/settings.json``), and values may leak into
logs. This tool must be run on a COPY of the job directory (never the archived
original) before the first upload.

Harbor ALSO persists its own ``JobConfig`` into the job directory, so every
value the launcher passed through harbor's ``--ae`` / ``--ve`` (agent-/verifier-
phase env) is on disk inside the tree that gets uploaded. Those values usually
appear in no ``--secrets-from`` source at all (a judge key handed to ``--ve`` on
the command line is the Harbor-Index case), so they are supplied separately with
``--env-passthrough NAME=VALUE`` — the exact pairs given to ``--ae``/``--ve`` —
and swept by VALUE like any other secret.

Two passes:
1. Structural: every ``settings.json`` under an ``ouroboros-data`` directory
   gets known secret fields blanked, including credentials in named connection rows.
2. Value sweep: every occurrence of every secret VALUE — collected from
   ``--secrets-from``, ``--env-passthrough``, and the same embedded settings fields
   that are blanked — is replaced with ``<REDACTED:NAME>`` in text files;
   a secret found inside a non-text file is a hard error. The sweep walks the
   WHOLE tree, so harbor's written job config is
   covered by construction, with no filename special-case to keep in sync.

"Occurrence" is NOT only the literal one. Harbor persists env values through JSON
serializers, so a value containing a quote, a backslash, a control character or a
non-ASCII character is on disk in its ESCAPED form (``abc"12345678`` is stored as
``abc\"12345678``). Every secret is therefore expanded into the forms a JSON
writer can produce (``json_encoded_forms``), up to the third encoding a settings file
echoed into JSON reaches (``expand_encoded_forms``), and BOTH the replacement pass and
the verify pass use that expanded needle set.

A final independent verify pass re-scans the tree for every needle — literal and
encoded — and exits non-zero on any hit, so "clean" can never be reported while a
secret survives in any persisted form. Secret values are never printed.

Fail-closed: an unsafe ``--env-passthrough`` value (too short or not credential-shaped),
a too-short known credential in any settings source, settings JSON or connection rows that
cannot be parsed, anything under ``--root`` that cannot be listed or inspected, an unreadable
source/file, a dialogue store with unreadable or potentially packed rows, or a secret in a
non-text file aborts before any write to the submission copy.

An interrupted run cannot be resumed: blanking and sweeping remove the copy's own record of
the values that only its embedded settings held, so a later run would not look for their
echoes. Before the first write the tool puts ``.scrub-incomplete`` at the top of ``--root``
and removes it only after the verify pass succeeds. A tree that still holds it is refused:
discard that copy and run on a fresh copy of the original job directory. ``--root`` is the
whole job copy: a run on a subdirectory neither sees a marker above it nor its other files.

Usage:
    python scrub_submission_secrets.py --root <job_dir_copy> \
        --secrets-from ~/ouro/data/settings.json --secrets-from ~/ouro/file1.txt \
        --env-passthrough JUDGE_API_KEY=<the value passed to harbor --ve>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS  # noqa: E402

NON_PROVIDER_SECRET_FIELDS = (
    "GITHUB_TOKEN",
    "OUROBOROS_NETWORK_PASSWORD",
    "TELEGRAM_BOT_TOKEN",
)
MIN_SECRET_LEN = 8  # shorter values cannot be swept without risking unrelated text
PACKED_DIALOGUE_VERSION = 4  # ``ouroboros.dialogue_store.PACKED_VERSION``: a progress row may be zlib-compressed
UNPACKED_DIALOGUE_KEY = "progress_unpacked"  # ``ouroboros.dialogue_unpack.UNPACKED_KEY``: a store it rewrote
DIALOGUE_FILES = ("dialog.sqlite", "dialog.sqlite-wal", "dialog.sqlite-journal", "dialog.sqlite-shm")
INCOMPLETE_MARKER = ".scrub-incomplete"
FRESH_COPY_ADVICE = ("Do not upload this copy. Discard it, copy the original job directory again "
                     "and run on the fresh copy.")
SOURCE_ADVICE = ("Restore readability, or recreate an intact copy from the original job directory. "
                 "Never delete a possible source of values to get a clean result.")


def harbor_redacted_form(value: str) -> str:
    """The partial form harbor 0.18.0 itself persists for a *sensitive-looking* env NAME.

    Verified against the installed package: ``harbor/utils/env.py::redact_sensitive_value`` is
    ``value[:4] + "****" + value[-3:]`` (``"****"`` when ``len(value) <= 8``), applied by the
    ``env`` field serializer on ``AgentConfig`` / ``VerifierConfig`` / ``EnvironmentConfig``
    (``harbor/models/trial/config.py``) whenever the KEY matches
    ``KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH`` and does not equal ``os.environ[KEY]``.
    That is a partial disclosure, not a redaction: it publishes the first four and last three
    characters of a live credential. A literal-value sweep cannot see it (the literal is no
    longer there), so the derived form is swept as its own needle.

    Returns ``""`` when there is nothing specific to sweep (``"****"`` carries no secret and
    matching it would rewrite unrelated text).
    """
    if len(value) <= 8:
        return ""
    return value[:4] + "****" + value[-3:]


def json_encoded_forms(value: str) -> list[str]:
    r"""The forms ``value`` takes on disk once a JSON writer has serialized it.

    Everything harbor persists an env value into is JSON: the job config
    (``self.config.model_dump_json(...)``), ``lock.json``, every trial's
    ``config.json`` / ``result.json``, and the embedded ouroboros ``settings.json``.
    A JSON string is not the literal bytes of the value — ``abc"12345678`` is stored
    as ``abc\"12345678`` — so a literal-only sweep walks straight past a secret that
    contains a quote, a backslash, a control character or a non-ASCII character, and
    a literal-only verify then reports the tree clean. That combination is worse than
    having no scrubber at all, because it replaces "check this by hand" with a false
    all-clear.

    The forms are obtained by running the SERIALIZER over the value and stripping the
    quotes it added — never by a hand-written escape table. An escape table is a list
    of yesterday's cases and goes stale the moment an encoder changes; ``json.dumps``
    IS the encoder, so whatever it escapes is what we search for, by construction.

    Two configurations cover every JSON writer in play, and they are the only two
    that exist: ``ensure_ascii=True`` (Python's ``json`` default, as used by
    ``_blank_settings_fields`` and ouroboros itself — non-ASCII becomes ``\uXXXX``)
    and ``ensure_ascii=False`` (what pydantic/serde emit for harbor's own files —
    non-ASCII stays raw UTF-8). Forms identical to the literal value are dropped: the
    literal is already swept as its own needle.
    """
    forms: list[str] = []
    for ensure_ascii in (True, False):
        # json.dumps always wraps a str in exactly one pair of double quotes.
        encoded = json.dumps(value, ensure_ascii=ensure_ascii)[1:-1]
        if encoded != value and encoded not in forms:
            forms.append(encoded)
    return forms


def expand_encoded_forms(secrets: dict[str, str]) -> dict[str, str]:
    """``secrets`` plus, for each value, its JSON-serialized forms as extra needles.

    Labels are suffixed ``:json`` (``:json2`` for a second distinct form) purely so
    verify output and the ``<REDACTED:...>`` marker say WHICH form was found; the
    sweep and the verify both match by VALUE. Applied to the merged needle set, so
    harbor's partial-disclosure form is expanded too (it can itself contain a quote).

    Forms are expanded through three encodings, the deepest a real writer produces: named
    connection rows saved as a JSON string (the isolated settings builder keeps an operator's
    string as one) hold a value encoded once inside that string and twice in ``settings.json``,
    and an agent reading the file into a JSON trajectory encodes it a third time. A shallower
    needle generally misses the deeper form: a quote takes one backslash before it once encoded,
    three twice and seven three times. Labels then read up to ``:json:json:json``; deeper nesting
    is not covered.
    """
    expanded = dict(secrets)
    level = dict(secrets)
    for _pass in range(3):
        found: dict[str, str] = {}
        for name, value in level.items():
            for index, form in enumerate(json_encoded_forms(value)):
                if form in expanded.values():
                    continue  # already covered by another needle
                label = f"{name}:json" if index == 0 else f"{name}:json{index + 1}"
                key, suffix = label, 2
                while expanded.get(key, form) != form:
                    key, suffix = f"{label}#{suffix}", suffix + 1
                expanded[key] = found[key] = form
        level = found
    return expanded


def unsweepable_reason(value: str) -> str:
    """Why an ``--ae``/``--ve`` value cannot be swept safely — ``""`` when it can.

    Fail-closed by design: a value we cannot sweep is a refusal to produce a submission, never
    a best-effort pass. Sweeping a low-specificity string would corrupt unrelated content in
    the tree; NOT sweeping it would publish a credential. Neither is acceptable, so the
    operator has to resolve it (drop the value from ``--ae``/``--ve``, or handle that file by
    hand and re-run the verify).
    """
    if len(value) < MIN_SECRET_LEN:
        return f"shorter than {MIN_SECRET_LEN} chars"
    if value != value.strip():
        return "has leading/trailing whitespace"
    if not (any(ch.isdigit() for ch in value) and any(ch.isalpha() for ch in value)):
        return ("not credential-shaped (needs both letters and digits); a blind sweep could "
                "rewrite unrelated text")
    return ""


def _keep_needle(secrets: dict[str, str], label: str, needle: str) -> None:
    """Keep a distinct value even if the label already names a different needle."""
    key, suffix = label, 2
    while secrets.get(key, needle) != needle:
        key, suffix = f"{label}#{suffix}", suffix + 1
    secrets[key] = needle


def collect_env_passthrough(items: list[str]) -> tuple[dict[str, str], list[str]]:
    """Parse ``NAME=VALUE`` pairs exactly as passed to harbor's ``--ae`` / ``--ve``.

    Harbor persists its own ``JobConfig`` to the job directory
    (``harbor/job.py``: ``self._job_config_path.write_text(self.config.model_dump_json(...))``,
    plus ``lock.json`` and every trial's ``config.json``/``lock.json``/``result.json``), so
    these values are on disk inside the tree that gets uploaded. Returns
    ``(label -> needle, refusals)``; never echoes a value, including in error text.

    EVERY distinct occurrence is kept. The same env NAME legitimately carries DIFFERENT values
    in the agent and verifier phases (``--ae KEY=a --ve KEY=b``, or a repeated flag), and a dict
    keyed on the NAME alone silently dropped the earlier value — a correct operator invocation
    then published that credential in harbor's job tree. Colliding names are disambiguated with
    a ``#2``/``#3`` label suffix, which is cosmetic: the label only names the needle in the
    ``<REDACTED:...>`` marker and in verify output, while the sweep matches by VALUE.
    """
    secrets: dict[str, str] = {}
    refusals: list[str] = []

    for item in items:
        name, sep, value = str(item).partition("=")
        name = name.strip()
        if not sep or not name:
            # The token itself may BE the value, so it is not repeated in the message.
            refusals.append("<one item>: expected NAME=VALUE (as passed to harbor --ae/--ve)")
            continue
        reason = unsweepable_reason(value)
        if reason:
            refusals.append(f"{name}: {reason}")
            continue
        _keep_needle(secrets, name, value)
        partial = harbor_redacted_form(value)
        if partial:
            _keep_needle(secrets, f"{name}:harbor-partial", partial)
    return secrets, refusals


def _settings_secret_locations(settings: dict, rows):
    """One set of fields for structural blanking and value-based removal."""
    provider_keys = (flat for spec in PROVIDER_KINDS.values() for _, flat, secret in spec.fields if secret)
    for key in dict.fromkeys((*provider_keys, *NON_PROVIDER_SECRET_FIELDS)):
        yield settings, key, key
    for row in rows:
        spec = PROVIDER_KINDS.get(str(row.get("kind") or "").strip())
        for field, flat, secret in spec.fields if spec else ():
            if secret:
                yield row, field, f"{CONNECTIONS_KEY}:{flat}"


def _collect_settings_needles(settings: dict, rows: list[dict], secrets: dict[str, str]) -> list[str]:
    """Collect the values before structural blanking, reporting unsweepable fields by name."""
    too_short: list[str] = []
    for owner, field, label in _settings_secret_locations(settings, rows):
        value = owner.get(field)
        if isinstance(value, str) and value:
            if len(value) < MIN_SECRET_LEN:
                too_short.append(label)
            else:
                _keep_needle(secrets, label, value)
    return too_short


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    # A last-wins decode would lose an earlier value that may already be in the job copy.
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON object field")
    return data


def _parse_settings(text: str) -> tuple[dict, list[dict]]:
    """Decode the settings object and its optional list, without dropping malformed rows."""
    data = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError("expected a settings object")
    rows = data.get(CONNECTIONS_KEY)
    if rows is None:
        rows = []
    elif isinstance(rows, str):
        rows = json.loads(rows, object_pairs_hook=_unique_object) if rows.strip() else []
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("expected a list of connection objects")
    return data, rows


def collect_secrets(sources: list[Path]) -> dict[str, str]:
    """Collect name -> value pairs from settings.json / ``name: value`` files."""
    secrets: dict[str, str] = {}

    def add(name: str, value: object) -> None:
        if isinstance(value, str) and len(value) >= MIN_SECRET_LEN:
            _keep_needle(secrets, name, value)

    for index, src in enumerate(sources, 1):
        source = f"--secrets-from #{index}"
        try:
            text = src.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            raise ValueError(f"{source}: cannot be read as UTF-8") from None
        # A damaged JSON document can still contain colons. Never reinterpret it as a text list.
        if src.suffix.lower() == ".json" or text.lstrip().startswith(("{", "[", '"')):
            try:
                data, rows = _parse_settings(text)
            except (ValueError, RecursionError):
                raise ValueError(f"{source}: cannot parse the settings JSON or its connection rows") from None
            too_short = _collect_settings_needles(data, rows, secrets)
            if too_short:
                raise ValueError(f"{source}: credential fields shorter than {MIN_SECRET_LEN} chars: "
                                 f"{', '.join(sorted(set(too_short)))}")
            # Preserve the legacy lookup of extra flat values; a name match alone does not make a
            # short public setting a credential. The strict length check above uses known fields.
            for key, value in data.items():
                upper = key.upper()
                if any(tag in upper for tag in ("KEY", "TOKEN", "PASSWORD", "SECRET")):
                    add(key, value)
            continue
        for line in text.splitlines():
            if ":" not in line:
                continue
            name, _, value = line.partition(":")
            add(name.strip() or "unnamed", value.strip())
    return secrets


def _inventory(root: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Every entry under ``root`` with its own mode (links not followed), and what stayed hidden."""
    entries: list[tuple[Path, int]] = []
    hidden: list[str] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            names = os.listdir(directory)
        except OSError:
            hidden.append(f"{directory}: cannot be listed")
            continue
        for name in names:
            path = directory / name
            try:
                mode = path.lstat().st_mode
            except OSError:
                hidden.append(f"{path}: cannot be inspected")
                continue
            entries.append((path, mode))
            if stat.S_ISDIR(mode):
                pending.append(path)
    return entries, hidden


def _read_embedded_settings(path: Path) -> tuple[dict, list[dict]] | None:
    """The parsed settings, or None when some value they hold could not be discovered."""
    try:
        return _parse_settings(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None


def _blank_settings_fields(path: Path) -> int:
    parsed = _read_embedded_settings(path)
    if parsed is None:
        return 0
    data, rows = parsed
    blanked = 0
    rows_changed = False
    raw = data.get(CONNECTIONS_KEY)
    for owner, field, _label in _settings_secret_locations(data, rows):
        if isinstance(owner.get(field), str) and owner[field]:
            owner[field] = ""
            blanked += 1
            rows_changed |= owner is not data
    if rows_changed:
        data[CONNECTIONS_KEY] = json.dumps(rows, ensure_ascii=False) if isinstance(raw, str) else rows
    if blanked:
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return blanked


def _sweep_blockers(files: list[Path], secrets: dict[str, str]) -> tuple[list[str], list[str]]:
    """Unreadable files and binary hits, found while every source of a value is still intact."""
    unreadable: list[str] = []
    binary_hits: list[str] = []
    for path in files:
        try:
            raw = path.read_bytes()
        except OSError:
            unreadable.append(f"{path}: unreadable")
            continue
        hits = sorted(name for name, value in secrets.items() if value.encode() in raw)
        if not hits:
            continue
        if path.name not in DIALOGUE_FILES:
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                pass
            else:
                continue
        # A readable UTF-8 byte sequence does not make a SQLite file text.
        binary_hits.append(f"{path}: secret values in a non-text file {hits}")
    return unreadable, binary_hits


def _mark_incomplete(marker: Path) -> None:
    """Record, on disk before the first rewrite, that this copy is partly scrubbed."""
    with marker.open("x", encoding="utf-8") as handle:
        handle.write(f"A secret scrub of this copy did not finish. {FRESH_COPY_ADVICE}\n")
        handle.flush()
        os.fsync(handle.fileno())


def _sweep_file(path: Path, secrets: dict[str, str]) -> int:
    """Replace secret values in one text file; the verify pass reports whatever this leaves."""
    if path.name in DIALOGUE_FILES:
        return 0  # never rewrite a SQLite member, even if it decodes as UTF-8
    try:
        raw = path.read_bytes()
    except OSError:
        return 0
    hits = [name for name, value in secrets.items() if value.encode() in raw]
    if not hits:
        return 0
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return 0
    replaced = 0
    # Longest needle first: a value's encoded form can contain the literal one (``\`` inside
    # ``\\``), and replacing the shorter form first would leave a fragment of the longer.
    for name in sorted(hits, key=lambda n: len(secrets[n]), reverse=True):
        value = secrets[name]
        replaced += text.count(value)
        text = text.replace(value, f"<REDACTED:{name}>")
    path.write_text(text, encoding="utf-8")
    return replaced


def packed_dialogue_stores(root: Path, *, entries: list[tuple[Path, int]] | None = None) -> list[str]:
    """Each ``dialog.sqlite`` under ROOT that may hide a secret from a byte scan, judged on a private copy with its WAL
    and journal (SQLite never opens the pack's files; the scratch is one store's files at a time), or that cannot be
    read. The judgement covers what the copy reports, not raw residue: compressed bytes another writer left in the
    free space or a journal of a store at 2 or 3 that ``dialogue_unpack`` never rewrote are not detected."""
    if entries is None:
        entries, hidden = _inventory(root)
        if hidden:
            return hidden
    # Include non-regular entries: a directory or an orphan companion is grounds for refusal.
    stores: dict[Path, set[Path]] = {}
    for member, _mode in entries:
        if member.name in DIALOGUE_FILES:
            stores.setdefault(member.parent, set()).add(member)
    found: list[str] = []
    for folder, members in sorted(stores.items()):
        path = folder / DIALOGUE_FILES[0]
        member = path
        try:
            with tempfile.TemporaryDirectory() as work:
                private = Path(work, path.name)
                for name in DIALOGUE_FILES:
                    member = folder / name
                    try:
                        info = member.lstat()
                    except FileNotFoundError:
                        if member == path or member in members:  # not an optional absent companion
                            raise
                        continue
                    if (not stat.S_ISREG(info.st_mode)
                            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                        raise OSError("not a regular file of the pack")
                    if name.endswith("-shm"):  # verify it is readable, but let SQLite rebuild its own WAL index
                        with member.open("rb"):
                            pass
                    else:
                        shutil.copyfile(member, Path(work, name))
                member = path
                with contextlib.closing(sqlite3.connect(private.as_uri() + "?mode=rw", uri=True)) as conn:
                    reason = _opaque_rows(conn)
        except (OSError, sqlite3.Error):
            found.append(f"{member} (dialogue store unreadable)")
        else:
            if reason:
                found.append(f"{path} ({reason})")
    return found


def _opaque_rows(conn: sqlite3.Connection) -> str:
    """Why a byte sweep cannot vouch for this store's rows, or ''; a missing table raises (unreadable)."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if not 2 <= version < PACKED_DIALOGUE_VERSION:
        return f"user_version {version}"
    if conn.execute("SELECT 1 FROM dialogue WHERE typeof(body)<>'text' LIMIT 1").fetchone():
        return "a dialogue body that is not text"
    if conn.execute("SELECT 1 FROM meta WHERE key=?", (UNPACKED_DIALOGUE_KEY,)).fetchone():
        return "unpacked: its free space and journals may still hold compressed rows"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--secrets-from", action="append", required=True, type=Path, dest="sources"
    )
    parser.add_argument(
        "--env-passthrough", action="append", default=[], dest="env_passthrough",
        metavar="NAME=VALUE",
        help="a NAME=VALUE pair exactly as it was passed to harbor's --ae/--ve. Harbor writes "
             "its own JobConfig (and job/trial lock + result files) into the job directory, so "
             "these values are inside the uploaded tree and must be swept by VALUE. Repeatable.",
    )
    args = parser.parse_args()

    root: Path = args.root
    if not root.is_dir():
        parser.error(f"not a directory: {root}")
    # Checked before anything else: no set of sources makes a partly scrubbed copy verifiable.
    entries, hidden = _inventory(root)
    unfinished = sorted(path for path, _mode in entries if path.name == INCOMPLETE_MARKER)
    if unfinished:
        print("REFUSING TO SCRUB: an earlier run did not finish and may have removed values that "
              "a new run can no longer look for:", file=sys.stderr)
        for marker in unfinished:
            print(f"  {marker}", file=sys.stderr)
        print(f"  (nothing was modified. {FRESH_COPY_ADVICE})", file=sys.stderr)
        return 2
    if hidden:
        print("REFUSING TO SCRUB: parts of --root cannot be swept or verified:", file=sys.stderr)
        for line in sorted(hidden):
            print(f"  {line}", file=sys.stderr)
        print(f"  (nothing was modified. {SOURCE_ADVICE})", file=sys.stderr)
        return 2
    try:
        secrets = collect_secrets(args.sources)
    except ValueError as exc:
        print(f"REFUSING TO SCRUB: {exc}", file=sys.stderr)
        print("  (nothing was modified. Supply an intact source and include every credential's "
              "value. Do not omit a source to get a clean result.)", file=sys.stderr)
        return 2
    env_secrets, refusals = collect_env_passthrough(args.env_passthrough or [])
    if refusals:
        # Fail closed BEFORE touching a single file: a partially swept tree that then gets
        # uploaded is strictly worse than no submission.
        print("REFUSING TO SCRUB: --env-passthrough values that cannot be swept safely:",
              file=sys.stderr)
        for line in refusals:
            print(f"  {line}", file=sys.stderr)
        print("  (nothing was modified. Remove the value from harbor's --ae/--ve, or scrub "
              "that occurrence by hand and re-run to verify.)", file=sys.stderr)
        return 2
    for name, value in env_secrets.items():
        _keep_needle(secrets, name, value)

    # A symlink anywhere under --root breaks BOTH halves of this tool's promise, so it is
    # refused before a single byte is written — the same fail-closed discipline as the
    # --env-passthrough refusal above.
    #
    #   * a FILE symlink is followed by both `p.is_file()` and `path.write_text()`, so the
    #     sweep edits the TARGET, outside --root. A pack containing a link to the live
    #     settings.json would have its real keys replaced with <REDACTED:...> by the very
    #     tool meant to protect them. `cp -a` preserves symlinks, so the procedural "run
    #     this on a COPY" rule does not save you.
    #   * a DIRECTORY symlink is not traversed by the inventory at all, yet the verify pass then
    #     prints verify_leftovers=0 and exits 0 — an affirmative certification of content
    #     the tool never read, for a tree that is about to be uploaded publicly. Silent
    #     non-coverage reported as cleanliness is the one failure this tool must not have.
    #
    # Refusing is right rather than resolving-and-continuing: under --root a symlink is
    # either an accident or an escape, and the operator must decide which.
    symlinks = sorted(path for path, mode in entries if stat.S_ISLNK(mode))
    if symlinks:
        print("REFUSING TO SCRUB: symlinks under --root cannot be swept or verified "
              "safely:", file=sys.stderr)
        for link in symlinks:
            try:
                target = str(link.readlink())
            except OSError:
                target = "<unreadable>"
            kind = "dir" if link.is_dir() else "file"
            print(f"  {link} -> {target} ({kind})", file=sys.stderr)
        print("  (nothing was modified. Replace each link with a real copy — "
              "`cp -aL`, or `tar --dereference` when building the pack — and re-run.)",
              file=sys.stderr)
        return 2

    # A compressed row is the same silent non-coverage: the sweep cannot rewrite it and the
    # verify pass cannot see into it, so such a store is refused before a byte is written.
    packed = packed_dialogue_stores(root, entries=entries)
    if packed:
        print("REFUSING TO SCRUB: dialogue stores whose rows a byte sweep cannot read:", file=sys.stderr)
        for line in packed:
            print(f"  {line}", file=sys.stderr)
        print("  (nothing was modified. Omit each such store with its -wal, -journal and -shm files.)",
              file=sys.stderr)
        return 2

    files = sorted(path for path, mode in entries if stat.S_ISREG(mode))
    embedded = [p for p in files if p.name == "settings.json" and "ouroboros-data" in p.parts]
    too_short = set()
    undiscovered = []
    for path in embedded:
        if (parsed := _read_embedded_settings(path)) is None:
            undiscovered.append(path)
        else:
            data, rows = parsed
            too_short.update(_collect_settings_needles(data, rows, secrets))
    if undiscovered:
        print("REFUSING TO SCRUB: embedded settings whose values cannot be discovered (unreadable, "
              "not UTF-8 or not a JSON settings object):", file=sys.stderr)
        for path in undiscovered:
            print(f"  {path}", file=sys.stderr)
        print(f"  (nothing was modified. {SOURCE_ADVICE})", file=sys.stderr)
        return 2
    if too_short:
        print(f"REFUSING TO SCRUB: embedded credential fields shorter than {MIN_SECRET_LEN} chars: "
              f"{', '.join(sorted(too_short))}", file=sys.stderr)
        print("  (nothing was modified. A value this short cannot be swept or verified without "
              "rewriting unrelated text, so blanking only the field would leave its echoed copies "
              "unchecked. On the submission copy, remove the field and every copy of its value, or "
              "regenerate the job without that credential, then re-run; the new run cannot look for "
              "the removed value.)", file=sys.stderr)
        return 2
    if not secrets:
        parser.error("no secret values collected from sources or embedded settings")
    # Sweep AND verify against the same literals and JSON-encoded forms.
    needles = expand_encoded_forms(secrets)
    unreadable, binary_hits = _sweep_blockers(files, needles)
    if unreadable or binary_hits:
        print("REFUSING TO SCRUB: files that cannot be swept or verified:", file=sys.stderr)
        for line in unreadable:
            print(f"  {line}", file=sys.stderr)
        if binary_hits:
            print("SECRET VALUES IN NON-TEXT FILES (fix manually):", file=sys.stderr)
            for line in binary_hits:
                print(f"  {line}", file=sys.stderr)
        print(f"  (nothing was modified. {SOURCE_ADVICE} A secret in a non-text file has to be "
              "redacted inside that file.)", file=sys.stderr)
        return 2

    marker = root / INCOMPLETE_MARKER
    _mark_incomplete(marker)
    blanked_fields = sum(_blank_settings_fields(path) for path in embedded)
    replacements = sum(_sweep_file(path, needles) for path in files)

    # Independent verify pass: re-read everything, zero tolerance.
    leftovers = 0
    for path in files:
        try:
            raw = path.read_bytes()
        except OSError:
            leftovers += 1
            print(f"UNVERIFIED {path}: unreadable", file=sys.stderr)
            continue
        for name, value in needles.items():
            if value.encode() in raw:
                leftovers += 1
                print(f"LEFTOVER {name} in {path}", file=sys.stderr)
    if leftovers:
        print(FRESH_COPY_ADVICE, file=sys.stderr)
    else:
        marker.unlink()
    print(
        f"secrets={len(secrets)} env_passthrough_needles={len(env_secrets)} "
        f"needles_with_encoded_forms={len(needles)} files={len(files)} "
        f"settings_fields_blanked={blanked_fields} value_replacements={replacements} "
        f"verify_leftovers={leftovers}"
    )
    return 1 if leftovers else 0


if __name__ == "__main__":
    raise SystemExit(main())
