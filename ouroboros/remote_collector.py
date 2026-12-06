"""The host-side plan for reading a remote session's copy.

Each step enters the copy from the recorded root through real folders (``host_way``) and bounds the stream on the
host (``bounded``). The collector uses its own Git and the staging's baseline store, never the session's index,
configuration or hooks. ``RAW_ATTRIBUTES`` gives a folder without its original Git ancestry the same raw-byte
baseline during staging and collection. ``_collect_entries`` selects the patch's entries and names the others for
``remote_returns`` to record; the same selection supplies the optional name-only pass before a subfolder's return.
The return of the copy's ignored outputs and evidence plans its host steps here too: ``_WALK`` sizes the listed
entries without following a link (each typed by ``_CLASSIFY``), ``_VERIFY`` keeps the names still regular files on
real folders, and ``_FRAMES`` frames them where the reader's ``tarfile`` predates PEP 706. These functions and scripts
produce shell text. The transport, receiving files and recording debts are their callers' work.
"""

from __future__ import annotations

import re
import shlex
from typing import Iterable

COPY_MOVED_EXIT, COLLECTOR_FAILED_EXIT, BASELINE_GONE_EXIT, UNREPORTED_EXIT, NOT_FOLDER_EXIT = 71, 72, 73, 74, 75
RAW_ATTRIBUTES = "* -text -eol -crlf -ident -filter -working-tree-encoding"


def bounded(producer: str, limit: int) -> str:
    """Host side: ``producer``'s output cut one byte past ``limit`` (a stream too large shows as such here and stops
    there), the script ending with the producer's own exit code (a cut stream ends it by SIGPIPE)."""
    return ("exec 4>&1; rc=$( { { " + producer + "; echo $? >&3; } | head -c " + str(int(limit) + 1)
            + f" >&4 || exit {UNREPORTED_EXIT}; }} 3>&1 ) || exit {UNREPORTED_EXIT}; "
              f'exit "${{rc:-{UNREPORTED_EXIT}}}"')


def host_way(root: str, parts: Iterable[str]) -> str:
    """Host side: into the place staging made, from the binding's recorded ``root`` through each of ``parts``, each a
    real folder and never a link, or the script ends ``COPY_MOVED_EXIT``. Nothing is resolved and compared."""
    names = " ".join(shlex.quote(part) for part in parts)
    return (f"cd -- {shlex.quote(root)} 2>/dev/null || exit {COPY_MOVED_EXIT}; for c in {names}; do "
            f"[ -d \"$c\" ] && [ ! -L \"$c\" ] && cd -- \"$c\" || exit {COPY_MOVED_EXIT}; done; ")


def neutral_git(settings: Iterable[str] = ()) -> str:
    """Host side: ``ng``, Git with nothing of this host's or the session's choosing: an empty environment but
    ``PATH``, the step's own empty ``$H`` as home, no system or global configuration, no hook, no file-system monitor;
    ``settings`` are extra ``-c`` values."""
    extra = "".join(f" -c {shlex.quote(item)}" for item in settings if item != "-c")
    return ("ng() { env -i PATH=\"$PATH\" HOME=\"$H\" XDG_CONFIG_HOME=\"$H\" GIT_CONFIG_NOSYSTEM=1 "
            "GIT_CONFIG_SYSTEM=/dev/null GIT_CONFIG_GLOBAL=/dev/null LC_ALL=C LANGUAGE=C git "
            f"-c core.hooksPath=/dev/null -c core.fsmonitor=false{extra} \"$@\"; }}; ")


def collector_git(baseline: str, settings: Iterable[str] = (), *, raw: bool = False) -> str:
    """Host side, in the copy's Git root (``host_way``): ``cg``, the collector's own Git over it, run as
    ``neutral_git``. Its folder ``../.collect.XXXXXX`` is new and goes when the step ends; its index is the staged
    ``baseline``, read from ``../base.git``, the store staging made beside the copy (its own copy of the objects,
    never read through the session's ``.git``). Ends ``BASELINE_GONE_EXIT`` without that store or
    baseline, ``COLLECTOR_FAILED_EXIT`` when Git fails. The folder keeps the session's settings and hooks from running
    or shaping the result; it holds an index of the copy and the new or changed files' blobs for one step (a killed
    step leaves it to the copy's retirement). ``raw`` hashes a copy staged without its parent project by the same
    raw-byte rules as staging (``RAW_ATTRIBUTES``)."""
    if not re.fullmatch(r"[0-9a-f]{40,64}", baseline):
        raise ValueError("a staged baseline is a full object id")
    return (f"[ -d ../base.git ] && [ ! -L ../base.git ] || exit {BASELINE_GONE_EXIT}; "
            f"g=$(mktemp -d ../.collect.XXXXXX) || exit {COLLECTOR_FAILED_EXIT}; trap 'rm -rf \"$g\"' EXIT; "
            f"H=\"$g/home\"; mkdir \"$H\" || exit {COLLECTOR_FAILED_EXIT}; " + neutral_git(settings)
            + f"ng --git-dir=\"$g\" init -q --bare --template= >/dev/null || exit {COLLECTOR_FAILED_EXIT}; "
            f"printf '%s\\n' ../../base.git/objects > \"$g/objects/info/alternates\" || exit {COLLECTOR_FAILED_EXIT}; "
            + (f"mkdir -p \"$g/info\" && printf '%s\\n' {shlex.quote(RAW_ATTRIBUTES)} > \"$g/info/attributes\" "
               f"|| exit {COLLECTOR_FAILED_EXIT}; " if raw else "")
            + "cg() { ng --git-dir=\"$g\" --work-tree=. \"$@\"; }; "
            f"cg cat-file -e {baseline}^{{commit}} 2>/dev/null || exit {BASELINE_GONE_EXIT}; "
            f"cg read-tree {baseline} || exit {COLLECTOR_FAILED_EXIT}; ")


_POSTIMAGE_OIDS = r'''
{
    tab = index($0, "\t")
    if (!tab || split(substr($0, 1, tab - 1), h, / +/) != 5) exit 1
    if (h[5] == "D" && h[2] == "000000") next
    if (h[5] !~ /^[AMT]$/) exit 1
    if (h[2] !~ /^(100644|100755|120000)$/ || h[4] !~ /^[0-9a-f]+$/ ||
        (length(h[4]) != 40 && length(h[4]) != 64)) exit 1
    print h[4]
}
'''
_POSTIMAGE_SUM = r'''
{
    if (NF != 2 || $1 != "blob" || $2 !~ /^[0-9]+$/ || $2 > 9007199254740991 - total) {
        invalid = 1; exit 1
    }
    total += $2
}
END { if (invalid) exit 1; printf "%016.0f\n", total + 0 }
'''


_COLLECT_OK = r'''ok() { r=$1; q=; while :; do case $r in */*) c=${r%%/*}; r=${r#*/}; q=${q:+$q/}$c
if [ -L "$q" ]; then bad=l; badp=$q; return 1; fi
if [ -d "$q" ]; then
  if [ -e "$q/.git" ] || [ -L "$q/.git" ]; then bad=g; badp=$q; return 1; fi
  if [ ! -x "$q" ]; then bad=u; badp=$q; return 1; fi
elif [ ! -e "$q" ] || [ -f "$q" ]; then bad=m; badp=$q; return 1
else bad=o; badp=$q; return 1; fi;; *) return 0;; esac; done; }
'''
_COLLECT_TRACKED = _COLLECT_OK + r'''T=$(printf '\t'); lg=
for rec do
meta=${rec%%"$T"*}; p=${rec#*"$T"}; mode=${meta%% *}; [ "$meta" != "$rec" ] && [ -n "$p" ] || exit 1
case $p in "$EX"|"$EX"/*) continue;; esac
if ! ok "$p"; then
  case $bad in g|o|u) if [ "$badp" != "$lg" ]; then printf '%s\t%s\0' "$bad" "$badp" >> "$G/unret" || exit 1; lg=$badp; fi;;
  *) printf '%s\0' "$p" >> "$G/drop" || exit 1;; esac; continue
fi
if [ "$mode" = 160000 ]; then printf 'g\t%s\0' "$p" >> "$G/unret" || exit 1
elif [ -L "$p" ]; then printf '%s\0' "$p" >> "$G/add" || exit 1
elif [ -f "$p" ]; then
  if [ -r "$p" ]; then printf '%s\0' "$p" >> "$G/add" || exit 1; else printf 'u\t%s\0' "$p" >> "$G/unret" || exit 1; fi
elif [ -d "$p" ] && { [ -e "$p/.git" ] || [ -L "$p/.git" ]; }; then printf 'g\t%s\0' "$p" >> "$G/unret" || exit 1
elif [ ! -e "$p" ] || [ -d "$p" ]; then printf '%s\0' "$p" >> "$G/drop" || exit 1
else printf 'o\t%s\0' "$p" >> "$G/unret" || exit 1; fi
done'''
_COLLECT_OTHERS = _COLLECT_OK + r'''lg=
for raw do
p=${raw%/}; [ -n "$p" ] || continue
case $p in "$EX"|"$EX"/*) continue;; esac
if ! ok "$p"; then
  if [ "$badp" != "$lg" ]; then printf '%s\t%s\0' "$bad" "$badp" >> "$G/unret" || exit 1; lg=$badp; fi
elif [ -L "$p" ]; then printf '%s\0' "$p" >> "$G/add" || exit 1
elif [ -f "$p" ]; then
  if [ -r "$p" ]; then printf '%s\0' "$p" >> "$G/add" || exit 1; else printf 'u\t%s\0' "$p" >> "$G/unret" || exit 1; fi
elif [ -d "$p" ] && { [ -e "$p/.git" ] || [ -L "$p/.git" ]; }; then printf 'g\t%s\0' "$p" >> "$G/unret" || exit 1
else printf 'o\t%s\0' "$p" >> "$G/unret" || exit 1; fi
done'''
_COLLECT_REASONS = {b'g': 'a nested repository: not copied back', b'o': 'not a regular file or link',
                    b'u': 'unreadable on the host', b'l': 'a link is on its way', b'm': 'no longer at its listed path'}


def _collect_entries(exclude: str) -> str:
    failed = COLLECTOR_FAILED_EXIT
    return (f'G="$g"; EX={shlex.quote(exclude.rstrip("/"))}; export G EX; '
            f': > "$g/add" && : > "$g/drop" && : > "$g/unret" || exit {failed}; '
            f'cg ls-files -s -z > "$g/trk" || exit {failed}; '
            f'if [ -s "$g/trk" ]; then xargs -0 sh -c {shlex.quote(_COLLECT_TRACKED)} sh < "$g/trk" || exit {failed}; fi; '
            f'if [ -s "$g/drop" ]; then cg update-index -z --force-remove --stdin < "$g/drop" || exit {failed}; fi; '
            f'cg ls-files -z --others --exclude-standard > "$g/oth" 2> "$g/err" || exit {failed}; '
            f'if grep -q "^warning: could not open directory " "$g/err"; then exit {failed}; fi; '
            f'if [ -s "$g/oth" ]; then xargs -0 sh -c {shlex.quote(_COLLECT_OTHERS)} sh < "$g/oth" || exit {failed}; fi; ')


# The way home of a staged copy's ignored outputs and evidence: ``remote_returns`` reads what these write.
# Host side: ``ok`` is true when every folder on a relative path's way is a real folder, never a link.
_WAY_OK = r"""ok() { r=$1; q=; while :; do case $r in */*) c=${r%%/*}; r=${r#*/}; q=${q:+$q/}$c
[ -d "$q" ] && [ ! -L "$q" ] || return 1;; *) return 0;; esac; done; }
"""
# Host side, in the copy, per listed entry: its header, then every entry below it without following a link (``.git``
# pruned and named), each typed: f(ile, with its size), l(ink), g(it), o(ther), u(nreadable), m(issing); ``X`` when the
# walk was not whole, ``Y`` when a link is on the entry's way.
_CLASSIFY = r"""for p do
case $p in ./*) p=${p#./};; *) printf 'X\t0\t\0'; continue;; esac
if [ -L "$p" ]; then printf 'l\t0\t%s\0' "$p"
elif [ "${p##*/}" = .git ]; then printf 'g\t0\t%s\0' "$p"
elif [ -d "$p" ]; then :
elif [ -f "$p" ]; then
if s=$(wc -c < "$p" 2>/dev/null) && s=$(printf '%s' $s) && [ -n "$s" ]; then printf 'f\t%s\t%s\0' "$s" "$p"
else printf 'u\t0\t%s\0' "$p"; fi
else printf 'o\t0\t%s\0' "$p"; fi
done"""
_WALK = _WAY_OK + r"""for e do
e=${e%/}
printf 'E\t0\t%s\0' "$e"
if ! ok "$e"; then printf 'Y\t0\t\0'; continue; fi
if [ ! -e "$e" ] && [ ! -L "$e" ]; then printf 'm\t0\t%s\0' "$e"; continue; fi
{ find "./$e" -name .git -prune -print0 -o -print0 || printf 'unfinished\0'; } | xargs -0 sh -c "$C" sh ||
printf 'X\t0\t\0'
done"""
# Host side, in the copy: of the names asked for, only a regular file with no link on its way.
_VERIFY = _WAY_OK + r"""for p do
if ok "$p" && [ -f "$p" ] && [ ! -L "$p" ]; then printf './%s\0' "$p"; fi
done"""
# Host side, per ``./``-rooted entry (``_VERIFY``'s names, or a folder's walk), the frame ``stream_producer`` asks for
# below the tar floor: one header ``<type><permissions>\t<bytes>\t<name>\0`` from the entry's own ``ls -cdiln`` line
# (type, permissions, link count and size in bytes; with inode, owner and change time the whole line checks it), never
# from its bytes. A regular file of one name on a way of real folders (``ok``) is opened once: its header, exactly that
# size's bytes from that open file, which must end there, then its way and line as they were, or the step fails and
# its stream is never read (a same-size rewrite within the minute ``ls`` shows is the session at rest its reader,
# ``remote_returns``, assumes).
# A regular file of more names is ``h``, without bytes (which name a tar would carry is unknown: each waits); a folder
# ``d``, a link ``l`` (never followed), another type as ``ls`` shows it; an entry not ``./``-rooted fails the step.
# (``ok`` sets ``c``, ``q`` and ``r``.)
_FRAMES = _WAY_OK + r"""set -f; unset BLOCK_SIZE LS_BLOCK_SIZE
l() { m=$2 n=$3 s=$6; }; d() { case $1 in ''|*[!0-9]*) return 1;; esac; }
for p do
case $p in ./*) ;; *) exit 1;; esac
ok "$p" && a=$(ls -cdiln -- "$p") || exit 1
l $a
case $m in
-*) d "$n" && d "$s" || exit 1
if [ "$n" != 1 ]; then printf 'h%.9s\t0\t%s\0' "${m#?}" "$p"
else { printf '%.10s\t%s\t%s\0' "$m" "$s" "$p" && { [ "$s" = 0 ] || head -c "$s"; } && e=$(head -c 1 | wc -c) &&
[ $e = 0 ] && ok "$p" && [ "$(ls -cdiln -- "$p")" = "$a" ]; } < "$p" || exit 1; fi;;
*) printf '%.10s\t0\t%s\0' "$m" "$p";;
esac
done"""


def result_patch_script(baseline: str, exclude: str, settings: Iterable[str], room: int, *, expected_unrep: str = '',
                        raw: bool = False, kept: str = '') -> str:
    """One staged index for both passes. In raw Git's quoted line format only the header before TAB is used;
    names do not enter the size pipeline. Verify every producer's status out-of-band under POSIX sh. ``kept`` is
    the id of the candidate-name list already judged here; only the names on this step's input enter the index."""
    diff = f"--no-color --no-ext-diff --no-textconv --no-renames {baseline} -- . {shlex.quote(':(exclude)' + exclude)}"
    stages = (f'cg -c core.quotePath=true diff-index --cached --raw -r --no-abbrev {diff}',
              f'awk {shlex.quote(_POSTIMAGE_OIDS)}',
              "cg cat-file --batch-check='%(objecttype) %(objectsize)'",
              f'awk {shlex.quote(_POSTIMAGE_SUM)} >&4')
    pipeline = ' | '.join('{ ' + command + " || printf x >&3; }" for command in stages)
    failed = COLLECTOR_FAILED_EXIT
    if expected_unrep and not re.fullmatch(r'[0-9a-f]{40}', expected_unrep):
        raise ValueError('invalid unreturned-list digest')
    same = (f'[ "$(cg hash-object --stdin < "$g/unret")" = {expected_unrep} ] || exit {failed}; '
            if expected_unrep else '')
    if kept and not re.fullmatch(r'[0-9a-f]{40}', kept):
        raise ValueError('invalid result-name-list digest')
    if kept:
        same += f'[ "$(cg hash-object --stdin < "$g/add")" = {kept} ] && cat > "$g/keep" || exit {failed}; '
    adds = '"$g/keep"' if kept else '"$g/add"'
    return (collector_git(baseline, settings, raw=raw) + _collect_entries(exclude) + same +
            f'if [ -s {adds} ]; then cg update-index -z --add --remove --stdin < {adds} || exit {failed}; fi; ' +
            'size=$(exec 4>&1; errors=$( { ' + pipeline + '; } 3>&1 ); [ -z "$errors" ]) ' +
            f"|| exit {failed}; printf '%s\n' \"$size\" || exit {failed}; " +
            bounded(f'cg diff-index --cached -p --binary --full-index {diff}', room))


__all__ = ["BASELINE_GONE_EXIT", "COLLECTOR_FAILED_EXIT", "COPY_MOVED_EXIT", "NOT_FOLDER_EXIT", "RAW_ATTRIBUTES",
           "UNREPORTED_EXIT", "bounded", "collector_git", "host_way", "neutral_git", "result_patch_script"]
