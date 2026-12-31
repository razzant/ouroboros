"""macOS native facts for unix_computer_use, run as a short-lived helper process.

``python -I -B macos_native.py <op> [args...]`` prints one JSON object. The plugin starts it
through its ordinary process boundary (``_run``) so that a stuck or crashing native call
can be killed and can never take the host server down, and so that every answer is fresh
(AppKit caches such as ``NSWorkspace.frontmostApplication`` refresh only on a main run loop,
which the long-lived server does not turn). Pure ``ctypes`` against ApplicationServices and
CoreGraphics: no pyobjc wrapper is required (the packaged interpreter carries AppKit and
Quartz but not the Accessibility API, and source installs carry none).

Operations (``tree``/``observe`` also request app-local AX exposure; no activation):

- ``apps [limit]``                running regular applications with their windows, ``frontmost`` and ``scriptable``
- ``resolve <query>``             which running application a name, bundle id or ``pid:<n>`` means (0, 1 or many)
- ``activate <query> [wait_ms]``  resolve, bring forward if needed, re-read who is in front (never launches)
- ``tree <pid> [max_nodes] [timeout_ms] [root] [include_web]``  bounded accessibility walk of one window
- ``perms``                       prompt-free permission preflights (Accessibility, Screen Recording, input events)
- ``displays``                    active displays: bounds in global points, pixel sizes, ``screencapture -D`` index
- ``act <pid> <verb> <selector json> [max_nodes] [timeout_ms]``  ONE element named by identity (window,
  role, label, AXIdentifier, nth), one of its own actions, a readback; no pointer, no activation
- ``observe <options json>``      ``resolve`` and ``tree`` in one process (``OBSERVE_OPTIONS``; ``window`` names one exactly)
- ``element <options json>``      ``resolve`` and ``act`` in one process (``ELEMENT_OPTIONS``), optionally followed by a
  read of the same window: the action receipt is printed and flushed first as a ``checkpoint`` line, so a helper
  stopped during that read still leaves the receipt (stopped before that line, it leaves none: an unknown outcome)

Honesty rules: ``ok`` answers the question asked; ``unknown`` is spelled out, never rendered as an empty list or
``false``; a window the walk did not finish says so in ``truncated_by`` (``walk``: its only bounds are ``max_nodes``
and ``timeout_ms``; sizing a cut node costs one ``AXUIElementGetAttributeValueCount`` call per node, and a wide node
near the start can hold up to ``max_nodes`` child references at once, all released on every exit); ``-25204`` (the
app did not answer in time) is busy, not denied. A switch is ``activated`` only when the front was read as another
application before and as the target afterwards. ``act`` finds the element and acts inside one process (an element
reference never outlives the helper, so a mark or node id of an earlier read is not an identity), refuses whenever its
choice is not proved and reports, never changes, who is in front (``act_in_window``, ``op_act``).
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import plistlib
import re
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager
from ctypes import POINTER, Structure, byref, c_char_p, c_double, c_float, c_int32, c_long, c_size_t, c_ubyte, c_uint32, c_ulong, c_void_p, create_string_buffer
from pathlib import Path
from typing import Any, Callable, Iterator

if __package__:
    from . import ax_semantics as _semantic
else:  # -I and file-based helpers intentionally do not put this folder on sys.path
    _spec = importlib.util.spec_from_file_location("_unix_computer_use_ax_semantics", Path(__file__).with_name("ax_semantics.py"))
    _semantic = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_semantic)

ACTIONS = _semantic.AX_ACTION_CODES
parse_selector, window_want, choose = _semantic.parse_selector, _semantic.window_want, _semantic.choose
_role_name = _semantic.role_name
_bounds, node_row, marks_from = _semantic.bounds, _semantic.node_row, _semantic.marks_from

_AS_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
_CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_CG_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_UTF8 = 0x08000100
_LSAPPINFO = "/usr/bin/lsappinfo"
AX_ERR, _ABSENT = _semantic.AX_ERR, _semantic.AX_ABSENT
# One multi-attribute read per node, never per-node action queries.
_WALK_ATTRS = list(_semantic.WALK_ATTRS)
TREE_CEILINGS = {"max_nodes": 2000, "timeout_ms": 15000}
TEXT_LIMIT = {"default": 200, "ceiling": 100_000}  # per text field of a node, in characters (code points)


class CGPoint(Structure):
    _fields_ = [("x", c_double), ("y", c_double)]


class CGSize(Structure):
    _fields_ = [("w", c_double), ("h", c_double)]


class CGRect(Structure):
    _fields_ = [("origin", CGPoint), ("size", CGSize)]


# lsappinfo: fresh application facts without AppKit (format is Apple's CLI output, parsed loosely)

def _sh(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    """(exit code, stdout, stderr); -1 with a diagnostic when no exit was read."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except Exception as exc:  # noqa: BLE001 - the caller renders an unknown
        return -1, "", f"{type(exc).__name__}: {exc}"


def _system_events_problem(rc: int, stderr: str) -> dict[str, str]:
    """Name an osascript failure by process outcome and terminal code, never translated wording."""
    if rc > 0 and re.search(r"\(-1743\)\s*\Z", stderr):
        return {"reason": "automation_denied",
                "error": "macOS refused Automation of System Events (-1743); this does not show whether a prompt appeared"}
    return {"reason": "automation_outcome_unknown" if rc < 0 else "automation_failed",
            "error": f"System Events Apple Event: {stderr.strip()[:200] or f'osascript exit {rc}'}"}


def parse_info(text: str) -> dict[str, Any]:
    """``lsappinfo info -only pid -only bundleid -only name <asn>`` -> {pid, app_id, app} (newlines or spaces between fields)."""
    out: dict[str, Any] = {}
    m = re.search(r'"pid"\s*=\s*(\d+)', text)
    if m:
        out["pid"] = int(m.group(1))
    m = re.search(r'"CFBundleIdentifier"\s*=\s*"([^"]*)"', text)
    if m:
        out["app_id"] = m.group(1)
    m = re.search(r'"LSDisplayName"\s*=\s*"([^"]*)"', text)
    if m:
        out["app"] = m.group(1)
    return out


def front_app() -> dict[str, Any] | None:
    _rc, asn_text, _err = _sh([_LSAPPINFO, "front"])
    asn = asn_text.strip()
    if not asn:
        return None
    _rc, text, _err = _sh([_LSAPPINFO, "info", "-only", "pid", "-only", "bundleid", "-only", "name", asn])
    info = parse_info(text)
    return info if info.get("pid") else None


def parse_list(text: str) -> list[dict[str, Any]]:
    """``lsappinfo list`` -> regular (``type="Foreground"``) applications: {app, pid, app_id, path}."""
    apps: list[dict[str, Any]] = []
    for block in re.split(r"\n(?= *\d+\) )", text):
        head = re.match(r'\s*\d+\) "(.*)" ASN:', block)
        if not head or 'type="Foreground"' not in block:
            continue
        pid = re.search(r"\bpid\s*=\s*(\d+)", block)
        if not pid:
            continue
        bundle = re.search(r'bundleID="([^"]*)"', block)
        path = re.search(r'bundle path="([^"]*)"', block)
        apps.append({"app": head.group(1), "pid": int(pid.group(1)),
                     "app_id": bundle.group(1) if bundle else "", "path": path.group(1) if path else ""})
    return apps


def running_apps() -> tuple[list[dict[str, Any]], str]:
    """(applications, error): an inventory that could not be read is an error, never an empty desktop."""
    rc, text, _err = _sh([_LSAPPINFO, "list"], timeout=8.0)
    apps = parse_list(text)
    if rc != 0 or not text.strip():
        return apps, f"lsappinfo list gave no inventory (exit {rc})"
    return apps, ""


def scriptable(bundle_path: str) -> bool | None:
    """Whether the bundle declares an AppleScript dictionary (Info.plist); None when unreadable."""
    if not bundle_path:
        return None
    try:
        with open(bundle_path.rstrip("/") + "/Contents/Info.plist", "rb") as fh:
            info = plistlib.load(fh)
    except Exception:  # noqa: BLE001
        return None
    enabled = info.get("NSAppleScriptEnabled")
    return bool(info.get("OSAScriptingDefinition")) or enabled is True or str(enabled).upper() == "YES"


def resolve(query: str, apps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Launch-free target resolution: ``pid:<n>``, exact bundle id, or case-insensitive display/executable name.

    No prefix or substring guessing, and no bare numbers: ``pid:`` is the documented form."""
    q = str(query or "").strip()
    if not q:
        return []
    if q.lower().startswith("pid:"):
        digits = q[4:].strip()
        return [a for a in apps if digits.isdigit() and a["pid"] == int(digits)]
    exact_id = [a for a in apps if a["app_id"] and a["app_id"].lower() == q.lower()]
    if exact_id:
        return exact_id
    low = q.lower()
    return [a for a in apps if a["app"].lower() == low or a["path"].rstrip("/").rsplit("/", 1)[-1].lower() in (low, low + ".app")]


# Accessibility API through ctypes (pattern measured on 27.10.2026: 37 nodes in 1.6 s cold / 50 ms warm)

class _AX:
    """Lazily bound ApplicationServices/CoreFoundation symbols; one instance per helper process."""

    def __init__(self) -> None:
        self.AS = ctypes.CDLL(_AS_PATH)
        self.CF = ctypes.CDLL(_CF_PATH)
        sig = self._sig
        self.CFRelease = sig(self.CF, "CFRelease", None, [c_void_p])
        self.CFRetain = sig(self.CF, "CFRetain", c_void_p, [c_void_p])
        self._cf_equal = sig(self.CF, "CFEqual", c_ubyte, [c_void_p, c_void_p])
        self.CFGetTypeID = sig(self.CF, "CFGetTypeID", c_ulong, [c_void_p])
        self.T_STR = sig(self.CF, "CFStringGetTypeID", c_ulong, [])()
        self.T_ARR = sig(self.CF, "CFArrayGetTypeID", c_ulong, [])()
        self.T_NUM = sig(self.CF, "CFNumberGetTypeID", c_ulong, [])()
        self.T_BOOL = sig(self.CF, "CFBooleanGetTypeID", c_ulong, [])()
        self.T_URL = sig(self.CF, "CFURLGetTypeID", c_ulong, [])()
        self.CFURLCopyAbsoluteURL = sig(self.CF, "CFURLCopyAbsoluteURL", c_void_p, [c_void_p])
        self.CFURLGetString = sig(self.CF, "CFURLGetString", c_void_p, [c_void_p])
        self.CFStringCreateWithCString = sig(self.CF, "CFStringCreateWithCString", c_void_p, [c_void_p, c_char_p, c_uint32])
        self.CFStringGetLength = sig(self.CF, "CFStringGetLength", c_long, [c_void_p])
        self.CFStringGetMaximumSizeForEncoding = sig(self.CF, "CFStringGetMaximumSizeForEncoding", c_long, [c_long, c_uint32])
        self.CFStringGetCString = sig(self.CF, "CFStringGetCString", c_ubyte, [c_void_p, c_void_p, c_long, c_uint32])
        self.CFArrayGetCount = sig(self.CF, "CFArrayGetCount", c_long, [c_void_p])
        self.CFArrayGetValueAtIndex = sig(self.CF, "CFArrayGetValueAtIndex", c_void_p, [c_void_p, c_long])
        self.CFArrayCreate = sig(self.CF, "CFArrayCreate", c_void_p, [c_void_p, c_void_p, c_long, c_void_p])
        self.CFBooleanGetValue = sig(self.CF, "CFBooleanGetValue", c_ubyte, [c_void_p])
        self.CFNumberGetValue = sig(self.CF, "CFNumberGetValue", c_ubyte, [c_void_p, c_long, c_void_p])
        self.ARRAY_CB = ctypes.addressof(ctypes.c_byte.in_dll(self.CF, "kCFTypeArrayCallBacks"))
        self.kCFBooleanTrue = c_void_p.in_dll(self.CF, "kCFBooleanTrue").value
        self.AXIsProcessTrusted = sig(self.AS, "AXIsProcessTrusted", c_ubyte, [])
        self.AXUIElementCreateApplication = sig(self.AS, "AXUIElementCreateApplication", c_void_p, [c_int32])
        self.AXUIElementCreateSystemWide = sig(self.AS, "AXUIElementCreateSystemWide", c_void_p, [])
        self.AXUIElementCopyAttributeValue = sig(self.AS, "AXUIElementCopyAttributeValue", c_int32, [c_void_p, c_void_p, POINTER(c_void_p)])
        self.AXUIElementSetAttributeValue = sig(self.AS, "AXUIElementSetAttributeValue", c_int32, [c_void_p, c_void_p, c_void_p])
        self.AXUIElementIsAttributeSettable = sig(self.AS, "AXUIElementIsAttributeSettable", c_int32, [c_void_p, c_void_p, POINTER(c_ubyte)])
        self.AXUIElementCopyActionNames = sig(self.AS, "AXUIElementCopyActionNames", c_int32, [c_void_p, POINTER(c_void_p)])
        self.AXUIElementPerformAction = sig(self.AS, "AXUIElementPerformAction", c_int32, [c_void_p, c_void_p])
        self.AXUIElementCopyMultipleAttributeValues = sig(self.AS, "AXUIElementCopyMultipleAttributeValues", c_int32,
                                                          [c_void_p, c_void_p, c_uint32, POINTER(c_void_p)])
        self.AXUIElementCopyAttributeValues = sig(self.AS, "AXUIElementCopyAttributeValues", c_int32,
                                                  [c_void_p, c_void_p, c_long, c_long, POINTER(c_void_p)])
        self.AXUIElementGetAttributeValueCount = sig(self.AS, "AXUIElementGetAttributeValueCount", c_int32,
                                                     [c_void_p, c_void_p, POINTER(c_long)])
        self.AXUIElementSetMessagingTimeout = sig(self.AS, "AXUIElementSetMessagingTimeout", c_int32, [c_void_p, c_float])
        self.AXValueGetType = sig(self.AS, "AXValueGetType", c_uint32, [c_void_p])
        self.AXValueGetValue = sig(self.AS, "AXValueGetValue", c_ubyte, [c_void_p, c_uint32, c_void_p])
        self.T_AXVALUE = sig(self.AS, "AXValueGetTypeID", c_ulong, [])()
        try:  # private but long-stable: AX window element -> CGWindowID
            self.AXUIElementGetWindow = sig(self.AS, "_AXUIElementGetWindow", c_int32, [c_void_p, POINTER(c_uint32)])
        except AttributeError:
            self.AXUIElementGetWindow = None
        self._strings: dict[str, int] = {}

    def same_element(self, left, right) -> bool:
        """Compare two live AX references by CoreFoundation identity rather than their wrapper addresses."""
        return bool(self._cf_equal(left, right))

    @staticmethod
    def _sig(lib, name, restype, argtypes):
        f = getattr(lib, name)
        f.restype, f.argtypes = restype, argtypes
        return f

    def cfs(self, name: str) -> int:
        ref = self._strings.get(name)
        if ref is None:
            ref = self.CFStringCreateWithCString(None, name.encode(), _UTF8)
            self._strings[name] = ref
        return ref

    def set_timeout(self, elem, seconds: float) -> None:
        """Messaging timeout for ``elem`` and, through the system-wide element, the default for every other
        element this process touches (a timeout set on one element does not reach the elements read from it)."""
        self.AXUIElementSetMessagingTimeout(elem, seconds)
        system_wide = self.AXUIElementCreateSystemWide()
        if system_wide:
            self.AXUIElementSetMessagingTimeout(system_wide, seconds)
            self.CFRelease(system_wide)

    def request_manual_accessibility(self, app) -> dict[str, Any]:
        """Electron's documented client-side opt-in, before the first window/element read.

        https://www.electronjs.org/docs/latest/tutorial/accessibility#macos
        One bounded attempt per call, without app-name heuristics or a preliminary attribute query:
        a cold Electron tree may not expose the attribute through ordinary reads. Other apps may
        reject it. Acceptance is not proof that a renderer is ready; the actual walk still decides.
        This changes app-local accessibility exposure, never AXFrontmost/AXFocused or system settings.
        """
        code = int(self.AXUIElementSetAttributeValue(app, self.cfs("AXManualAccessibility"), self.kCFBooleanTrue))
        return {"attribute": "AXManualAccessibility", "requested": True, "code": code,
                "status": "accepted" if code == 0 else "unsupported" if code in (-25205, -25208) else "unknown" if code == -25204 else "failed",
                "result": AX_ERR.get(code, str(code))}

    def is_array(self, ref) -> bool:
        return bool(ref) and self.CFGetTypeID(ref) == self.T_ARR

    def to_py(self, ref) -> Any:
        if not ref:
            return None
        tid = self.CFGetTypeID(ref)
        if tid == self.T_STR:
            n = self.CFStringGetLength(ref)
            size = self.CFStringGetMaximumSizeForEncoding(n, _UTF8) + 1
            buf = create_string_buffer(size)
            return buf.value.decode("utf-8", "replace") if self.CFStringGetCString(ref, buf, size, _UTF8) else None
        if tid == self.T_BOOL:
            return bool(self.CFBooleanGetValue(ref))
        if tid == self.T_URL:  # AXURL (a link's target): its absolute string; the string belongs to the URL (Get rule)
            absolute = self.CFURLCopyAbsoluteURL(ref)
            try:
                return self.to_py(self.CFURLGetString(absolute or ref))
            finally:
                if absolute:
                    self.CFRelease(absolute)
        if tid == self.T_NUM:
            d = c_double()
            self.CFNumberGetValue(ref, 13, byref(d))  # kCFNumberDoubleType
            return d.value
        if tid == self.T_AXVALUE:
            kind = self.AXValueGetType(ref)
            if kind == 1:
                p = CGPoint(); self.AXValueGetValue(ref, kind, byref(p)); return (p.x, p.y)
            if kind == 2:
                s = CGSize(); self.AXValueGetValue(ref, kind, byref(s)); return (s.w, s.h)
            if kind == 5:  # kAXValueTypeAXError: a multi-attribute read answers a failed attribute with its error
                e = c_int32(); self.AXValueGetValue(ref, kind, byref(e)); return ("axerror", int(e.value))
            return None
        return ("ref", ref)

    def attr(self, elem, name: str) -> tuple[Any, int]:
        """One attribute as a python value; a CF array/element answers ('ref', ptr) RETAINED for the caller."""
        out = c_void_p()
        err = self.AXUIElementCopyAttributeValue(elem, self.cfs(name), byref(out))
        if err != 0 or not out.value:
            if out.value:
                self.CFRelease(out.value)
            return None, err
        try:
            val = self.to_py(out.value)
        except Exception:
            self.CFRelease(out.value)
            raise
        if isinstance(val, tuple) and val and val[0] == "ref":
            return val, 0
        self.CFRelease(out.value)
        if isinstance(val, tuple) and val and val[0] == "axerror":
            return None, val[1]
        return val, 0

    def multi(self, elem, names: list[str]) -> tuple[int, list[Any]]:
        arr = self.CFArrayCreate(None, (c_void_p * len(names))(*[self.cfs(n) for n in names]), len(names), self.ARRAY_CB)
        out = c_void_p()
        try:
            err = self.AXUIElementCopyMultipleAttributeValues(elem, arr, 0, byref(out))
        finally:
            self.CFRelease(arr)
        if not out.value:
            return err or -25200, []
        vals = []
        try:
            if err != 0:
                return err, []
            if not self.is_array(out.value) or self.CFArrayGetCount(out.value) != len(names):
                return -25200, []
            for i in range(len(names)):
                v = self.to_py(self.CFArrayGetValueAtIndex(out.value, i))
                if v is None or (isinstance(v, tuple) and v and v[0] == "ref"):
                    v = ("axerror", -25200) if names[i] == "AXURL" else None  # AXError already represents ordinary absence
                vals.append(v)
        finally:
            self.CFRelease(out.value)
        return 0, vals

    def children(self, elem, limit: int) -> tuple[int, list[int], int | None]:
        """Up to ``limit`` children (ranged read; plain read when an app rejects the range form) as RETAINED
        refs, plus the child count when the app reports it (so a cut can be sized)."""
        total: int | None = None
        count = c_long(0)
        if self.AXUIElementGetAttributeValueCount(elem, self.cfs("AXChildren"), byref(count)) == 0:
            total = int(count.value)
        out = c_void_p()
        err = self.AXUIElementCopyAttributeValues(elem, self.cfs("AXChildren"), 0, limit, byref(out))
        if err == -25201:
            err = self.AXUIElementCopyAttributeValue(elem, self.cfs("AXChildren"), byref(out))
        if err != 0 or not out.value:
            return err, [], total
        if not self.is_array(out.value):
            self.CFRelease(out.value)
            return -25200, [], total
        try:
            available = self.CFArrayGetCount(out.value)
            if total is None:
                total = int(available)
            n = min(available, limit)
            return 0, [self.CFRetain(self.CFArrayGetValueAtIndex(out.value, i)) for i in range(n)], total
        finally:
            self.CFRelease(out.value)

    def windows(self, app_elem) -> tuple[list[dict[str, Any]], str | None]:
        """(window rows, unread reason): a list that could not be read is said so, never an empty list."""
        val, err = self.attr(app_elem, "AXWindows")
        if err != 0:
            return [], AX_ERR.get(err, str(err))
        if not val:
            return [], None
        arr = val[1]
        if not self.is_array(arr):
            self.CFRelease(arr)
            return [], "not_an_array"
        rows = []
        try:
            for i in range(self.CFArrayGetCount(arr)):
                win = self.CFArrayGetValueAtIndex(arr, i)
                e, vals = self.multi(win, ["AXTitle", "AXMinimized", "AXPosition", "AXSize", "AXMain"])
                row: dict[str, Any] = {}
                if e != 0:
                    row["unread"] = {"window": AX_ERR.get(e, str(e))}  # nothing of this window could be read
                else:
                    vals, failed = split_attr_errors(["AXTitle", "AXMinimized", "AXPosition", "AXSize", "AXMain"], vals)
                    title, minimized, pos, size, main = (vals + [None] * 5)[:5]
                    row["title"] = title
                    for key, value in (("minimized", minimized), ("main", main)):
                        if isinstance(value, bool):
                            row[key] = value
                    if failed:
                        row["unread"] = failed  # an attribute the app failed to answer, never rendered as false
                    bounds = _bounds(pos, size)
                    if bounds:
                        row["bounds"] = bounds
                wid = self.window_id(win)
                if wid is not None:
                    row["window_id"] = wid
                rows.append(row)
        finally:
            self.CFRelease(arr)
        return rows, None

    def window_id(self, win) -> int | None:
        """The CGWindowID of an AX window element (what ``apps`` prints as ``window_id``); None when the private
        symbol is absent or the element is not a window."""
        if self.AXUIElementGetWindow is None:
            return None
        wid = c_uint32()
        return int(wid.value) if self.AXUIElementGetWindow(win, byref(wid)) == 0 else None

    def window_refs(self, app_elem) -> tuple[list[Any], int]:
        """The application's ``AXWindows`` as RETAINED refs (the caller releases each); (refs, err)."""
        val, err = self.attr(app_elem, "AXWindows")
        if err != 0:
            return [], err
        if not val:
            return [], 0
        arr = val[1]
        if not self.is_array(arr):
            self.CFRelease(arr)
            return [], -25200
        try:
            return [self.CFRetain(self.CFArrayGetValueAtIndex(arr, i)) for i in range(self.CFArrayGetCount(arr))], 0
        finally:
            self.CFRelease(arr)

    def action_names(self, elem) -> tuple[list[str], int]:
        """The actions an element says it performs (``AXPress``, ``AXShowMenu``...); (names, err)."""
        out = c_void_p()
        err = self.AXUIElementCopyActionNames(elem, byref(out))
        if err != 0 or not out.value:
            if out.value:
                self.CFRelease(out.value)
            return [], err
        try:
            if not self.is_array(out.value):
                return [], -25200
            names = [self.to_py(self.CFArrayGetValueAtIndex(out.value, i)) for i in range(self.CFArrayGetCount(out.value))]
            return [n for n in names if isinstance(n, str)], 0
        finally:
            self.CFRelease(out.value)

    def settable(self, elem, name: str) -> tuple[bool | None, int]:
        """Whether the application lets ``name`` be set on the element; (None, err) when it did not answer."""
        flag = c_ubyte(0)
        err = self.AXUIElementIsAttributeSettable(elem, self.cfs(name), byref(flag))
        return (bool(flag.value) if err == 0 else None), err

    def perform(self, elem, action: str) -> int:
        """Ask the element to perform one of its own actions; the AXError (0 = the application accepted it)."""
        return int(self.AXUIElementPerformAction(elem, self.cfs(action)))

    def select_item(self, elem) -> int:
        return int(self.AXUIElementSetAttributeValue(elem, self.cfs("AXSelected"), self.kCFBooleanTrue))

    def set_string(self, elem, name: str, value: str) -> int | None:
        """Set a string attribute from a fresh, released CFString; the AXError, or None when macOS made no string (no AX call)."""
        ref = self.CFStringCreateWithCString(None, value.encode("utf-8"), _UTF8)
        if not ref:
            return None
        try:
            return int(self.AXUIElementSetAttributeValue(elem, self.cfs(name), ref))
        finally:
            self.CFRelease(ref)


def split_attr_errors(names: list[str], vals: list[Any]) -> tuple[list[Any], dict[str, str]]:
    """Separate the values of a multi-attribute read from the attributes the app FAILED to answer (an AXError
    other than ordinary absence): (values with errors as None, {attribute: error name})."""
    clean: list[Any] = []
    failed: dict[str, str] = {}
    for name, v in zip(names, list(vals) + [None] * (len(names) - len(vals))):
        if isinstance(v, tuple) and v and v[0] == "axerror":
            if v[1] not in _ABSENT:
                failed[name] = AX_ERR.get(v[1], str(v[1]))
            clean.append(None)
        else:
            clean.append(v)
    return clean, failed


def walk(root: Any, read_node: Callable[[Any], tuple[int, list[Any]]], children_of: Callable[[Any, int], tuple],
         *, max_nodes: int, deadline_s: float, skip_children: tuple[str, ...] = ("AXWebArea",),
         release: Callable[[Any], None] | None = None, now: Callable[[], float] = time.perf_counter,
         text_limit: int = TEXT_LIMIT["default"], visit=None, clipped_text=None) -> dict[str, Any]:
    """Bounded breadth-first walk over an element graph (injectable, so the bound is testable without a desktop).

    ``read_node(el)`` -> (err, values in ``_WALK_ATTRS`` order; a shorter list leaves the rest absent); ``children_of(el, n)`` ->
    (err, [children]) or (err, [children], total). Every row names its ``parent_id`` (the root has none). Stops at ``max_nodes`` visited nodes or at the deadline and
    SAYS which (``truncated_by``); a node or a children list the application failed to answer is a cut too
    (``read_errors``: that subtree is never requested, and ``errors`` counts original failures by attribute).
    A readable node keeps its failed fields in ``unread``; ``visit`` receives its live ref, values and errors.
    ``clipped_text`` is an optional private comparison map keyed by the walk's local node id and field.
    A node's
    children are requested up to the remaining node budget plus one, so a
    node wider than the budget is cut by ``max_nodes`` and records ``children_unread``; children of
    ``skip_children`` roles (web content) are not fetched unless the caller clears the tuple. Owns ``root`` and
    every child it fetched: each is released exactly once, on every exit.
    """
    t0 = now()
    deadline = t0 + deadline_s
    queue: deque[tuple[Any, int, int | None]] = deque([(root, 0, None)])
    nodes: list[dict[str, Any]] = []
    visited = 0
    errors: dict[str, int] = {}
    truncated_by: list[str] = []
    skipped_web = 0

    def cut(reason: str) -> None:
        if reason not in truncated_by:
            truncated_by.append(reason)

    def count(key: str) -> None:
        errors[key] = errors.get(key, 0) + 1

    try:
        while queue:
            if visited >= max_nodes:
                cut("max_nodes")
                break
            if now() > deadline:
                cut("timeout")
                break
            el, depth, parent_id = queue.popleft()
            try:
                err, vals = read_node(el)
                if err != 0:
                    count(AX_ERR.get(err, str(err)))
                    cut("read_errors")  # its subtree is never requested: the tree is incomplete, and says so
                    continue
                vals, failed = split_attr_errors(_WALK_ATTRS, list(vals))
                vals[8] = _semantic.destination(vals[8], failed)
                for name, reason in failed.items():
                    count(f"{name}:{reason}")
                if failed and all(v is None for v in vals):
                    cut("read_errors")
                    continue  # not one attribute of this element could be read: a failed read, not an empty node
                visited += 1
                node = node_row(vals, node_id=visited, depth=depth, parent_id=parent_id, text_limit=text_limit,
                                clipped=clipped_text)
                if failed:
                    node["unread"] = failed
                nodes.append(node)
                if visit is not None:
                    visit(el, vals, failed)
                if vals[0] in skip_children:
                    skipped_web += 1
                    continue
                requested = max_nodes - visited + 1
                answer = children_of(el, requested)
                cerr, kids = answer[0], list(answer[1])
                total = answer[2] if len(answer) > 2 else None
                if cerr not in (0, -25212, -25205):
                    count("children:" + AX_ERR.get(cerr, str(cerr)))
                    cut("read_errors")
                if total is not None and total > len(kids):
                    node["children_unread"] = total - len(kids)
                    # The budget capped the request: a budget cut (whether or not the visited count reaches it). Fewer
                    # children than the count for any other reason (a failed read, no value, a count the read disagreed
                    # with) is a read error, never laundered into a budget cut.
                    cut("max_nodes" if cerr == 0 and len(kids) >= requested else "read_errors")
                for kid in kids:
                    queue.append((kid, depth + 1, visited))
            finally:
                if release:
                    release(el)
    finally:
        if release:
            for el, _depth, _parent in queue:
                release(el)
    if skipped_web:
        cut("web_content_skipped")
    return {"nodes": nodes, "visited": visited, "truncated": bool(truncated_by), "truncated_by": truncated_by,
            "errors": errors, "elapsed_ms": int((now() - t0) * 1000)}


def wait_for_text(read: Callable[[], dict[str, Any]], text: str, *, deadline: float,
                  now: Callable[[], float] = time.perf_counter,
                  pause: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Repeat only the read of an already selected AX root. Match literal, case-sensitive text in returned fields;
    clipped suffixes and unread subtrees are never inferred; a match answers the read it was found in, cuts included.
    A read that returned no node, or one the deadline or a failed element cut short, never replaces an earlier read
    that finished its own walk (max_nodes, skipped web content and clipped text are that walk's bounds): the answer
    keeps that tree, ``until_text`` numbers it (``tree_read``, ``tree_age_ms``) and holds what the ``latest`` read
    answered, and the outcome stays unknown. A read that raised (``observe_window`` answers that as
    ``observation_error``) ends the wait as ``read_failed``; a window gone ends it with that read, no tree or marks."""
    count, kept, latest = 0, None, None  # kept: (read number, view, rank, done at); latest: a later read ranked below
    while now() < deadline:
        try:
            view = read()
        except Exception as exc:  # noqa: BLE001 - a failed later AX read does not erase the last view
            view = {"ok": False, "reason": "observation_error", "error": f"{type(exc).__name__}: {exc}"}
        if view.get("reason") == "observation_error":
            latest = view
            break
        count += 1
        view.setdefault("ok", bool(view.get("visited")))
        for node in view.get("nodes", []):
            for field in ("title", "description", "value", "url"):
                if text in str(node.get(field, "")):
                    view["until_text"] = {"status": "matched", "reads": count, "node_id": node["id"], "field": field}
                    return view
        if not view["ok"] and view.get("errors", {}).get("InvalidUIElement"):
            view["until_text"] = {"status": "unknown", "reason": "window_gone", "reads": count}
            return view
        cuts = set(view.get("truncated_by", ()))
        rank = (view["ok"], "timeout" not in cuts, "read_errors" not in cuts)  # losses a later read need not repeat
        kept, latest = ((count, view, rank, now()), None) if kept is None or rank >= kept[2] else (kept, view)
        pause(min(0.15, max(0.0, deadline - now())))
    failed = bool(latest and latest.get("reason") == "observation_error")
    if kept is None:  # no read returned: the first one raised, or no time was left for one
        view = {"ok": False, "reason": "budget_exhausted", "error": "timeout_ms was spent before the window could be read",
                "nodes": [], "visited": 0, "truncated": True, "truncated_by": ["read_errors" if failed else "timeout"],
                "errors": {}, **(latest or {})}
        latest = None
    else:
        view = dict(kept[1])
    until: dict[str, Any] = {"status": "not_observed", "reason": "timeout", "reads": count}
    if latest is not None:
        until.update(tree_read=kept[0], tree_age_ms=round((now() - kept[3]) * 1000), latest={
            k: latest[k] for k in ("reason", "error", "visited", "truncated_by", "errors") if k in latest})
    if latest is not None or failed or not view.get("ok") or view.get("truncated") or view.get("errors") or any(
            key.endswith("_len") for node in view.get("nodes", []) for key in node):
        until.update(status="unknown", reason="read_failed" if failed else "read_incomplete")
    view["until_text"] = until
    return view


# element actions: an element named by identity, one of its own AX actions, a readback (no pointer)

ACT_DEFAULTS = {"max_nodes": 600, "timeout_ms": 3000}
_ELEMENT_ATTRS = _WALK_ATTRS[:7] + ["AXEnabled", "AXFocused", "AXIdentifier", "AXSelected", "AXURL"]
_INCOMPLETE = {"max_nodes", "timeout", "read_errors"}  # cuts after which another match may exist unseen
_SETTLE_S = _semantic.AX_SETTLE_MS / 1000
_SHOWN = 10  # candidates listed in a refusal
_NAMED = {"role": ("AXRole",), "label": ("AXTitle", "AXDescription"), "identifier": ("AXIdentifier",)}
_ENDED = {"reason": "cancelled", "error": "the call ended before the action was made"}


def read_element(ax: Any, elem: Any, spent: Callable[[str], Any]) -> tuple[dict[str, Any], tuple[Any, Any, Any, Any]]:
    """One fresh read of an element: role, subrole, label and value (whole: a receipt records what the action replaced
    and what was kept), bounds, enabled, focused, identifier, a menu item's ``submenu`` (None: unproved, or cut short once
    the call is ``spent``); ``unread`` names what went unanswered (only it, when the read failed whole). Beside it, the
    private (role, title, description, URL) for revalidating an identity."""
    err, vals = ax.multi(elem, _ELEMENT_ATTRS)
    if err != 0:
        return {"unread": {"element": AX_ERR.get(err, str(err))}}, (None, None, None, None)
    clean, failed = split_attr_errors(_ELEMENT_ATTRS, list(vals))
    role, subrole, title, desc, value, pos, size, enabled, focused, ident, selected, url = clean
    url = _semantic.destination(url, failed)
    out: dict[str, Any] = {"role": _role_name(role)}
    if subrole:
        out["subrole"] = subrole
    label = title or desc or ""
    if label:
        out["label"] = str(label)
    if isinstance(value, (str, float, bool)):
        out["value"] = value
    bounds = _bounds(pos, size)
    if bounds:
        out["x"], out["y"], out["w"], out["h"] = bounds
    for key, flag in (("enabled", enabled), ("focused", focused), ("selected", selected)):
        if isinstance(flag, bool):
            out[key] = flag
    if isinstance(ident, str) and ident:
        out["identifier"] = ident
    if _semantic.role_key(role) == "menuitem":
        out["submenu"] = _semantic.submenu(ax, elem, spent)
    if failed:
        out["unread"] = failed
    return out, (role, title, desc, url)


def _identity(sel: dict[str, Any]) -> str:
    return " ".join(f"{key}={sel[key]!r}" for key in ("role", "label", "identifier") if key in sel)


def _window_facts(ax: Any, win: Any, source: str, *, include_window_id=True) -> dict[str, Any]:
    facts: dict[str, Any] = {"from": source}
    title, err = ax.attr(win, "AXTitle")
    if isinstance(title, tuple) and title and title[0] == "ref":
        ax.CFRelease(title[1])
        title, err = None, err or -25200
    if err != 0 and err not in _ABSENT:
        facts["unread"] = {"AXTitle": AX_ERR.get(err, str(err))}
    elif isinstance(title, str):
        facts["title"] = title
    if include_window_id:
        wid = ax.window_id(win)
        if wid is not None:
            facts["window_id"] = wid
        else:
            facts.setdefault("unread", {})["window_id"] = "unavailable"
    return facts


def pick_window(ax: Any, app: Any, want: dict[str, Any] | None, *,
                include_window_id=True) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    """The window an action is scoped to -> (RETAINED window element or None, window facts, refusal).

    ``want`` None: the focused window, else the main one, else the first (as ``tree`` roots); a ``window_id`` or
    ``title`` names one of the application's windows exactly. Unread selector attributes or several matching
    windows forbid a pick. Accessibility-only sessions opt out of CGWindowID lookup and name a window by exact title."""
    if not include_window_id and not (want and "title" in want):
        return None, {}, {"reason": "bad_selector", "error": "Accessibility-only selection needs an exact window title"}
    if not want:
        for name in ("AXFocusedWindow", "AXMainWindow"):
            val, err = ax.attr(app, name)
            if err in _ABSENT:
                continue
            if err != 0:
                return None, {}, {"reason": "windows_unread",
                                  "error": f"{name} could not be read ({AX_ERR.get(err, str(err))})"}
            if not (isinstance(val, tuple) and len(val) == 2 and val[0] == "ref" and val[1]):
                return None, {}, {"reason": "windows_unread", "error": f"{name} returned a malformed window reference"}
            return val[1], _window_facts(ax, val[1], name), None
    refs, err = ax.window_refs(app)
    if err != 0:
        return None, {}, {"reason": "windows_unread",
                          "error": f"the application's windows could not be read ({AX_ERR.get(err, str(err))})"}
    rows = [_window_facts(ax, ref, "AXWindows", include_window_id=include_window_id) for ref in refs]
    key = "window_id" if want and "window_id" in want else "title"
    attr = "window_id" if key == "window_id" else "AXTitle"
    unread = bool(want) and any(attr in row.get("unread", {}) for row in rows)
    if not want:
        picked = [0] if refs else []
    else:
        picked = [i for i, row in enumerate(rows) if row.get(key) == want[key]]
    chosen = picked[0] if len(picked) == 1 and not unread else None
    refusal: dict[str, Any] | None = None
    if chosen is None:
        if not refs:
            refusal = {"reason": "no_window", "error": "the application has no window"}
        elif unread:
            hint = "; retry after the application exposes all window titles"
            if include_window_id:
                hint = "; name the window by its exact title" if key == "window_id" else "; retry the read or use a window_id"
            refusal = {"reason": "windows_unread", "windows": rows,
                       "error": f"not every window's {key} could be read, so the named window cannot be selected{hint}"}
        elif len(picked) > 1:
            hint = "name one by a unique window_id or exact title" if include_window_id else "give the intended window a unique title and retry"
            refusal = {"reason": "window_ambiguous", "windows": rows,
                       "error": f"{len(picked)} windows have {key} {want[key]!r}; {hint}"}
        else:
            refusal = {"reason": "window_not_found", "windows": rows,
                       "error": f"no window of the application has {key} {want[key]!r}"}
    for i, ref in enumerate(refs):
        if i != chosen:
            ax.CFRelease(ref)
    return (refs[chosen] if chosen is not None else None), (rows[chosen] if chosen is not None else {}), refusal


def _precondition(ax: Any, elem: Any, before: dict[str, Any], raw: tuple[Any, ...], sel: dict[str, Any],
                  action: str, *, guarded: bool, was: tuple[dict[str, Any], tuple[Any, ...]] | None = None) -> dict[str, Any] | None:
    """A fact that forbids the action, read fresh from the element (still the identity the walk matched), or None.
    Action-relevant facts must match ``was`` before delay. Session writes also need the old text; a direct
    replacement can use a writable field whose value the app never exposes."""
    unread = before.get("unread") or {}
    if "element" in unread:
        return {"reason": "element_unread", "error": f"the matched element could not be read again before acting ({unread['element']})"}
    match = _semantic.selector_match(sel, *raw[:3], before.get("identifier"), unread)
    enabled = _semantic.enabled_refusal(before.get("enabled"), unread)
    if match is None or enabled == "element_unread":
        named = [attr for key in sel if key in _NAMED for attr in _NAMED[key] if attr in unread] if match is None else []
        if enabled == "element_unread":
            named.append("AXEnabled")
        return {"reason": "element_unread",
                "error": f"re-read before acting, the element did not answer {', '.join(named)} ({', '.join(unread[a] for a in named)}), "
                         "so the action cannot be confirmed on this element"}
    if not match:
        return {"reason": "element_changed",
                "error": f"re-read before acting, the element no longer matches {_identity(sel)} (the view was redrawn); read the window again"}
    if enabled:
        return {"reason": enabled, "error": "the element is disabled; the application would ignore the action"}
    if _semantic.role_key(before.get("role")) == "link" and "AXURL" in unread:
        return {"reason": "element_unread", "error": "the link's destination could not be read"}
    if was is not None and _aim((before, raw), action) != _aim(was, action):
        return {"reason": "element_changed", "error": "before dispatch the element changed (role, label, identifier, "
                "destination, place or value) or stopped answering; nothing was done, so an edit made meanwhile stands: read the window again"}
    if action == "select_item":
        return _semantic.selection_refusal(before, lambda: ax.settable(elem, ACTIONS[action]))
    if action != "set_value":
        verb = ACTIONS[action]
        names, err = ax.action_names(elem)
        if err != 0:
            return {"reason": "actions_unread", "error": f"the element did not answer which actions it performs ({AX_ERR.get(err, str(err))})"}
        if verb not in names:
            return {"reason": "action_unsupported", "actions": names,
                    "error": f"the element performs no {verb} (its actions: {', '.join(names) or 'none'}); "
                             "this tool acts only through the element's own actions, never through the pointer"}
        return None
    can, err = ax.settable(elem, "AXValue")
    if err != 0 or can is None:
        return {"reason": "value_settable_unread", "error": f"the element did not answer whether its value can be set ({AX_ERR.get(err, str(err))})"}
    if not can:
        return {"reason": "value_not_settable",
                "error": "the application does not let this element's value be set; type into it (type_text after it has focus) or use the app's own commands"}
    value = before.get("value")
    if value is not None and not isinstance(value, str):
        return {"reason": "unsupported_value_type",
                "error": f"the element's value is a {type(value).__name__}, not text; press is the action for a checkbox or radio button"}
    if guarded and ("AXValue" in unread or (was is not None and value is None)):
        return {"reason": "value_unread", "error": "the field's text could not be read before the write; nothing was written"}
    return None


def _aim(element, action, *, check_bounds=True):
    before, raw = element
    aimed = ("subrole", "identifier", "enabled") + (("x", "y", "w", "h") if check_bounds else ())
    value = _semantic.value_matters(action, before.get("role"))
    selected = action == "select_item"
    return (raw, [before.get(key) for key in aimed], before.get("value") if value else None,
            before.get("selected") if selected else None,
            {k: v for k, v in before.get("unread", {}).items()
             if k != "AXFocused" and (selected or k != "AXSelected") and (value or k != "AXValue")
             and (check_bounds or k not in ("AXPosition", "AXSize"))})


def _note(action: str, outcome: str, after: dict[str, Any], verified: bool | None) -> str:
    if outcome == "unknown":
        return ("the action call was made, but its answer (ax_error) does not show whether it acted: it may have acted "
                "or may still act; do not retry blindly, read the window (ax_tree) first")
    text = f"the element performed {ACTIONS[action]}" if action != "set_value" else {
        True: "the element took the new value and reads it back", None: "the element took the new value; it could not be read back",
        False: "the element took the new value, but reads back a different one (the application may have normalized or rejected it)"}[verified]
    gone = (after.get("unread") or {}).get("element")
    if gone == "budget_exhausted":
        return text + ("; timeout_ms was spent before the element could be read back: verify with ax_tree, a screenshot "
                       "or the app's own commands")
    if gone:
        return text + f"; afterwards the element could not be read ({gone}: it may be gone, a closed dialog or a rebuilt view)"
    return text + "; this tool observed no other UI change: verify with ax_tree, a screenshot or the app's own commands"


@contextmanager
def _search(ax, win, sel, max_nodes, deadline, now, strict, *, clipped_text=None):
    found, unread, target_state = [], [], None
    ordinal = sel.get('nth') or 1

    def visit(el, vals, failed):
        nonlocal target_state
        matched = _semantic.selector_match(sel, vals[0], vals[2], vals[3], vals[7], failed)
        if matched is not False:
            (found if matched else unread).append(ax.CFRetain(el))
        if matched and len(found) == ordinal:
            target_state = vals[4], (vals[8], failed.get('AXURL'))  # private, from the same walk as the match

    try:
        tree = walk(ax.CFRetain(win), lambda el: ax.multi(el, _WALK_ATTRS), ax.children,
                    max_nodes=max_nodes, deadline_s=deadline - now(), now=now,
                    skip_children=() if sel.get("include_web") else ("AXWebArea",), release=ax.CFRelease,
                    text_limit=_semantic.PROGRAM_TEXT_LIMIT if strict else TEXT_LIMIT["default"], visit=visit,
                    clipped_text=clipped_text)
        cuts = tree["truncated_by"]
        complete = not cuts if strict else not _INCOMPLETE.intersection(cuts)
        which = "unread" if unread else choose(len(found), sel.get("nth"), complete)
        facts = {key: tree[key] for key in ("visited", "truncated_by", "errors", "elapsed_ms")}
        facts.update(matched=len(found), unreadable=len(unread), searched_whole_window=complete,
                     selector_proven=which == "one")
        yield tree, facts, which, found, unread, target_state
    finally:
        for el in found + unread:
            ax.CFRelease(el)


def _guard_reason(guard, *args):
    try:
        said = guard(*args)
    except Exception:  # an unanswered guard never admits dispatch
        said = None
    if not isinstance(said, str):
        return {"reason": "guard_failed", "error": "the caller's last check failed or answered no string"}
    if said:
        return {"reason": said, "error": "the caller's last check withheld the action"}
    return None


def act_in_window(ax: Any, win: Any, sel: dict[str, Any], action: str, *, max_nodes: int, deadline: float,
                  now: Callable[[], float] = time.perf_counter, settle: Callable[[float], None] = time.sleep,
                  before_action: Callable[[dict[str, Any], float], bool | None] | None = None,
                  guard: Callable[[], str] | None = None, dispatch_guard: Callable[[], str] | None = None,
                  strict_walk=False, check_context: Callable[[dict[str, Any]], str] | None = None,
                  admit: Callable[[], str] | None = None, on_dispatch: Callable[[], None] | None = None,
                  context_evidence: dict[str, Any] | None = None, modal_tracking: str | None = None,
                  cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    """Find the ONE element the selector names under ``win`` (owned here: released on every exit) and act through it,
    over any ``_AX``-shaped ``ax``. Any doubt refuses and does nothing (``dispatched: false``); a call made is
    ``dispatched: true``, ``action_outcome`` ``completed`` (the effect mark, kept when the readback fails) or ``unknown``
    (any AX error: ``ax_semantics.call_outcome``). Check ``deadline`` (``now`` clock) and ``cancelled`` between steps
    and menu-item children; an AX call already made can outlast either. Without ``modal_tracking='allow'`` possible
    native menu tracking refuses before pointer motion and on the last element read.

    After the first checks, ``before_action(element, seconds_left)`` can move the pointer (a raise is ignored, False
    cancels). ``guard`` checks the session. ``admit`` asks the host's permission once and may wait. A fresh search
    follows that answer: the retained reference alone cannot prove the selector still picks it (and, for a program,
    that ``check_context`` still admits). A search the call's end cut short is named by that cause. ``context_evidence``
    identifies an explicit predicate on the target's AXValue or AXSelected that both retained reads must preserve.
    The last element read, local ``dispatch_guard`` (empty string admits) and deadline check precede the effect.
    ``on_dispatch`` is visual evidence after a native attempt, before readback; its failure cannot change the action.
    AX provides no atomic compare-and-act.
    """
    def spent(stage: str) -> dict[str, str] | None:
        if cancelled():
            return _ENDED
        return None if now() < deadline else {"reason": "budget_exhausted", "error": f"timeout_ms was spent {stage}, so the "
                                              "action was not made; retry with a larger timeout_ms"}

    try:
        if error := _semantic.unknown_action(action):
            return {"ok": False, "reason": "unknown_action", "error": error, "dispatched": False}
        if error := _semantic.text_error(action, "text" in sel):
            return {"ok": False, "reason": "bad_selector", "error": error, "dispatched": False}
        if early := spent("resolving the application and its window, before any search"):
            return {"ok": False, **early, "dispatched": False, "note": "no action was made"}
        index = (sel.get("nth") or 1) - 1
        with _search(ax, win, sel, max_nodes, deadline, now, strict_walk) as (_, facts, which, found, unread, state):
            if which == "one":
                el = ax.CFRetain(found[index])
                destination = state[1]
            else:
                rows = [{"index": i + 1, **read_element(ax, el, spent)[0]} for i, el in enumerate((unread or found)[:_SHOWN])
                        if not spent("listing the candidates")]
        identity = _identity(sel)
        if which != "one":  # an unread candidate forbids the choice first; the rows listed are those of the refusal
            reason = {"unread": "candidates_unread", "none": "element_not_found", "ambiguous": "element_ambiguous",
                      "incomplete": "window_not_fully_read"}[which]
            if which == "unread":
                error = (f"{facts['unreadable']} element(s) did not answer an attribute the selector names ({identity}), so the choice "
                         "cannot be made (one of them may be the target); retry, or name the element by another attribute")
            elif which == "none":
                error = (f"only {facts['matched']} element(s) match {identity}, nth={sel['nth']} was asked" if sel.get("nth")
                         else f"no element of the window matches {identity}")
            elif which == "ambiguous":
                error = f"{facts['matched']} elements match {identity}; pass nth (1-based, in this order) or add label/identifier"
            else:
                error = (f"{facts['matched']} element(s) match {identity} but the walk did not finish (" + ", ".join(facts["truncated_by"]) +
                         "), so match order and uniqueness are unproved: retry the read or raise max_nodes/timeout_ms")
            return {"ok": False, "reason": reason, "error": error, "dispatched": False, "note": "no action was made",
                    ("unreadable_candidates" if unread else "candidates"): rows, **facts}
        return _apply_action(ax, win, el, sel, action, max_nodes, deadline, now, settle, before_action, guard,
                             dispatch_guard, strict_walk, check_context, facts, spent, admit, on_dispatch, context_evidence,
                             destination, modal_tracking)
    finally:
        ax.CFRelease(win)


def _apply_action(ax, win, el, sel, action, max_nodes, deadline, now, settle, before_action, guard, dispatch_guard,
                  strict_walk, check_context, facts, spent, admit, on_dispatch, context_evidence, destination, modal_tracking):
    """Own the target retain until its one dispatch/readback or a pre-effect refusal."""
    expected_value = None

    def menu_risk(element):
        return _semantic.menu_risk(action, element.get("role"), element.get("submenu"))

    def host_refusal():
        return (_guard_reason(admit) or spent("waiting for the host's Stop check")) if admit is not None else None

    def retained_predicate_refusal(element, raw):
        value = element.get('value')
        if (raw[3], element.get('unread', {}).get('AXURL')) != destination:
            attr = 'AXURL'
        elif expected_value is not None and (type(value), value) != expected_value:
            attr = 'AXValue'
        elif (context_evidence and context_evidence.get('target_predicate') == 'selected'
              and _semantic.selection_state(element) is not False):
            # The accepted final walk proved a boolean False for this target.
            attr = 'AXSelected'
        else:
            return None
        return {'reason': 'element_changed',
                'error': f'The target {attr} changed or became unread after the walk; read the window again.'}

    try:
        delayed = before_action is not None or guard is not None or check_context is not None or admit is not None
        guarded = delayed or dispatch_guard is not None or strict_walk
        before, raw = read_element(ax, el, spent)
        refusal = spent("finding the element") or _precondition(ax, el, before, raw, sel, action, guarded=guarded) or spent("checking the element")
        refusal = (refusal or retained_predicate_refusal(before, raw)
                   or _semantic.menu_refusal(menu_risk(before), modal_tracking))
        already_selected = action == "select_item" and before.get("selected") is True
        if refusal is None and before_action is not None and not already_selected:
            try:
                go = before_action(dict(before), max(0.0, deadline - now()))
            except Exception:  # noqa: BLE001 - the hook is a view of the action, never a condition of it
                go = True
            refusal = _ENDED if go is False else spent("preparing the action")
        if refusal is None and guard is not None:
            refusal = _guard_reason(guard) or spent("checking the session")
        if refusal is None:
            refusal = host_refusal()  # once, before the second walk: order and uniqueness are proved after the wait
        if refusal is None and delayed:
            clipped = context_evidence.get('clipped_text') if context_evidence is not None else None
            with _search(ax, win, sel, max_nodes, deadline, now, strict_walk, clipped_text=clipped) as search:
                tree, effect, which, matches, _unread, state = search
                refusal = spent("rechecking the window")  # a walk cut by the call's end says nothing of the window
                if refusal is None and check_context is not None:
                    refusal = _guard_reason(check_context, {**tree, "ok": bool(tree["visited"])})
                index = (sel.get("nth") or 1) - 1
                picked = matches[index] if which == "one" else None
                same_element = getattr(ax, "same_element", None)
                if refusal is None:
                    if picked is None or not (same_element(el, picked) if same_element else el == picked):
                        refusal = {"reason": "element_changed", "error": "the retained element is no longer the proved match"}
                    elif state[1] != destination:
                        refusal = {'reason': 'element_changed', 'error': 'the matched destination changed; read the window again'}
                    elif check_context is not None and (action == 'set_value' or
                            (context_evidence and context_evidence.get('target_predicate') == 'value')):
                        value = state[0]
                        expected_value = (type(value), value)
                if refusal is not None or effect["errors"] or effect["truncated_by"] != facts["truncated_by"]:
                    facts["effect_search"] = effect
            refusal = refusal or spent("rechecking the window")
        if refusal is None and delayed:
            again = read_element(ax, el, spent)
            refusal = (spent('reading the element again') or retained_predicate_refusal(*again)
                       or _precondition(ax, el, *again, sel, action, guarded=guarded, was=(before, raw)) or spent('checking the element again'))
            if again[0].get("unread"):
                facts["effect_unread"] = dict(again[0]["unread"])
        else:
            again = before, raw
        if refusal is None:
            last = read_element(ax, el, spent)
            if last[0].get("unread"):
                facts.setdefault("effect_unread", {}).update(last[0]["unread"])
            refusal = retained_predicate_refusal(*last)
            if refusal is None and _aim(last, action, check_bounds=guarded) != _aim(again, action, check_bounds=guarded):
                refusal = {'reason': 'element_changed', 'error': 'the element changed before the action was sent; read the window again'}
            risk = menu_risk(last[0])  # of the very element about to be acted on, after the host's answer
            refusal = refusal or (risk and spent("on the last element read")) or _semantic.menu_refusal(risk, modal_tracking)
        if refusal is None and dispatch_guard is not None:
            refusal = _guard_reason(dispatch_guard)
        if refusal := refusal or spent("on the last checks before the action"):
            return {"ok": False, **refusal, "dispatched": False, "element": before, "note": "no action was made", **facts}
        if already_selected:
            return {"ok": True, "reason": "already_selected", "verified": True, "dispatched": False, "element": before, **facts}
        if action == "select_item":
            code = ax.select_item(el)
        else:
            code = ax.set_string(el, "AXValue", sel["text"]) if action == "set_value" else ax.perform(el, ACTIONS[action])
        if action == "set_value" and code is None:  # ``set_string`` had no CFString: the requested write was not made
            return {"ok": False, "reason": "text_not_prepared", "error": "macOS made no string of the text, so nothing was written",
                    "dispatched": False, "element": before, "note": "no action was made", **facts}
        if on_dispatch is not None:
            try:
                on_dispatch()
            except Exception:  # noqa: BLE001 - visual feedback cannot undo an attempt or erase its receipt
                pass
        outcome = _semantic.call_outcome(code)
        payload: dict[str, Any] = {"ok": outcome == "completed", "dispatched": True, "action_outcome": outcome,
                                   "element": before, **facts}
        if outcome == "completed":
            payload["observed_effect"] = True  # the application accepted the action: dispatch strength, not the goal
        else:
            payload.update(ax_error=_semantic.ax_error(code), reason="outcome_unknown")
        try:
            left = deadline - now()
            if left > 0:
                settle(min(_SETTLE_S, left))
            # Checked again after the settle: a settle that used up (or overslept) the rest leaves no time to read.
            after = read_element(ax, el, spent)[0] if now() < deadline else {"unread": {"element": "budget_exhausted"}}
        except Exception as exc:  # noqa: BLE001 - the action stands; only the look afterwards failed
            after = {"unread": {"element": f"{type(exc).__name__}: {exc}"}}
        payload["element_after"] = after
        if action == "set_value":
            payload["verified"] = after["value"] == sel["text"] if "value" in after else None
        payload["note"] = _note(action, outcome, after, payload.get("verified"))
        if risk:
            payload.update(menu_tracking=risk, note=f"{payload['note']}; {_semantic.MENU_OPEN}")
        if action == "select_item":
            payload.update(_semantic.selection_receipt(after, outcome))
        return payload
    finally:
        ax.CFRelease(el)


def observe_window(ax: Any, win: Any, *, max_nodes: int, deadline: float, include_web: bool, text_limit: int,
                   now: Callable[[], float] = time.perf_counter, include_window_id=True, clipped_text=None) -> dict[str, Any]:
    """The read after an action: a walk of the action's window (``win``, owned here) within what is left of ``deadline``
    (its facts' read spends it too). Its failure is its own and never changes the receipt."""
    owned = win
    try:
        facts = _window_facts(ax, win, "action_window", include_window_id=include_window_id) if now() < deadline else {}
        left = deadline - now()
        if left <= 0:
            return {"ok": False, "reason": "budget_exhausted",
                    "error": "the call's time budget (timeout_ms) was spent before the window could be read again; read it with ax_tree"}
        owned = None  # the walk owns it from here
        walked = walk(win, lambda el: ax.multi(el, _WALK_ATTRS), ax.children, max_nodes=max_nodes, deadline_s=left, now=now,
                      skip_children=() if include_web else ("AXWebArea",), release=ax.CFRelease, text_limit=text_limit,
                      clipped_text=clipped_text)
    except Exception as exc:  # noqa: BLE001 - the action stands; only the look afterwards failed
        return {"ok": False, "reason": "observation_error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if owned is not None:
            ax.CFRelease(owned)
    walked.update({"window": facts, "limits": {"max_nodes": max_nodes, "timeout_ms": int(left * 1000), "text_limit": text_limit}})
    if walked["visited"] == 0:
        return {"ok": False, "reason": "accessibility_read_failed", **walked,
                "error": "no element of the window could be read again (it may be gone): " + json.dumps(walked["errors"])}
    return {"ok": True, **walked, "marks": marks_from(walked["nodes"])}


def op_act(pid: int, action: str, selector: Any, max_nodes: int = ACT_DEFAULTS["max_nodes"],
           timeout_ms: int = ACT_DEFAULTS["timeout_ms"], *, ax: Any = None,
           front: Callable[[], dict[str, Any] | None] = front_app, settle: Callable[[float], None] = time.sleep,
           observe: bool = False, text_limit: int = TEXT_LIMIT["default"], until_text: str = "",
           emit: Callable[[dict[str, Any]], None] | None = None, guard: Callable[[], str] | None = None,
           started: float | None = None, now: Callable[[], float] = time.perf_counter,
           before_action: Callable[[dict[str, Any], float], bool | None] | None = None,
           dispatch_guard: Callable[[], str] | None = None, strict_walk: bool = False,
           check_context: Callable[[dict[str, Any]], str] | None = None, cancelled: Callable[[], bool] = lambda: False,
           admit: Callable[[], str] | None = None, on_dispatch: Callable[[], None] | None = None,
           context_evidence: dict[str, Any] | None = None, modal_tracking: str | None = None) -> dict[str, Any]:
    """``act``: one element of application ``pid``, named by identity, one of its own actions, a readback; who is in
    front is read before and after and REPORTED (``front_before``, ``front_after``, ``target_in_front``), never changed.

    ``timeout_ms`` is ONE budget from ``started`` (``op_element``'s start, the resolution included; else this call's):
    everything below spends it. The action checks and view callbacks are ``act_in_window``'s.

    ``observe``: once a window was picked, the receipt goes to ``emit`` (printed and flushed: a helper stopped later
    keeps it), then the SAME window is walked again with what is left (``observation``). One action, never repeated."""
    started = now() if started is None else started
    out: dict[str, Any] = {"pid": int(pid), "do": action}
    if err := _semantic.unknown_action(action):
        return {**out, "ok": False, "reason": "unknown_action", "dispatched": False, "error": err}
    sel, err = parse_selector(selector)
    if err := err or _semantic.text_error(action, "text" in sel):
        return {**out, "ok": False, "reason": "bad_selector", "dispatched": False, "error": err}
    out["select"] = {k: v for k, v in sel.items() if k not in ("text", "include_web")}
    ax = ax or _AX()
    if not ax.AXIsProcessTrusted():
        return {**out, "ok": False, "reason": "accessibility_untrusted", "dispatched": False}
    max_nodes = max(1, min(int(max_nodes), TREE_CEILINGS["max_nodes"]))
    timeout_ms = max(100, min(int(timeout_ms), TREE_CEILINGS["timeout_ms"]))
    deadline = started + timeout_ms / 1000.0
    out["front_before"] = front() or None
    app = ax.AXUIElementCreateApplication(int(pid))
    ax.set_timeout(app, min(1.0, timeout_ms / 1000.0))
    kept = None  # observe: a second retain on the window, for the read after the action
    try:
        out["ax_exposure"] = ax.request_manual_accessibility(app)
        win, window, refusal = pick_window(ax, app, sel.get("window"))
        if refusal:
            out.update({"ok": False, "dispatched": False, "note": "no action was made", **refusal})
        else:
            kept = ax.CFRetain(win) if observe else None
            check = None if check_context is None else lambda frame: check_context({
                **frame, "pid": int(pid), "window_id": window.get("window_id"), "root": window["from"]})
            out.update(act_in_window(ax, win, sel, action, max_nodes=max_nodes, deadline=deadline, now=now, settle=settle,
                                     before_action=before_action, guard=guard, dispatch_guard=dispatch_guard,
                                     strict_walk=strict_walk, check_context=check, admit=admit, on_dispatch=on_dispatch,
                                     context_evidence=context_evidence, modal_tracking=modal_tracking, cancelled=cancelled))
            out["window"] = window
    finally:
        ax.CFRelease(app)
    out["front_after"] = front() or None
    out["target_in_front"] = (out["front_after"].get("pid") == int(pid)) if isinstance(out["front_after"], dict) else None
    out["limits"] = {"max_nodes": max_nodes, "timeout_ms": timeout_ms, "ceilings": TREE_CEILINGS}
    if kept is not None:
        if emit:
            emit(dict(out))  # the receipt leaves the process before the read: a helper stopped during it keeps the receipt
        def look() -> dict[str, Any]:
            return observe_window(ax, ax.CFRetain(kept), max_nodes=max_nodes, deadline=deadline, now=now,
                                  include_web=sel["include_web"], text_limit=text_limit)
        try:
            out["observation"] = wait_for_text(look, until_text, deadline=deadline, now=now, pause=settle) if until_text else look()
        finally:
            ax.CFRelease(kept)
    return out


# one-process calls: resolve and read, or resolve and act (JSON options)

OBSERVE_OPTIONS = {"app": "", "max_nodes": 150, "timeout_ms": 3000, "root": "window", "include_web": False,
                   "text_limit": TEXT_LIMIT["default"], "window": "", "until_text": ""}
ELEMENT_OPTIONS = {"app": "", "do": "", "select": {}, "max_nodes": ACT_DEFAULTS["max_nodes"], "timeout_ms": ACT_DEFAULTS["timeout_ms"],
                   "observe": False, "text_limit": TEXT_LIMIT["default"], "until_text": "", "modal_tracking": ""}


def parse_options(raw: Any, defaults: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """JSON options of a one-process call -> (options with defaults, error). An unknown option or a value of the wrong
    type is an error, never ignored; ``window`` may be a number or a title."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError as exc:
            return {}, f"options are not JSON: {exc}"
    if not isinstance(raw, dict):
        return {}, "options must be a JSON object"
    unknown = sorted(str(k) for k in raw if k not in defaults)
    if unknown:
        return {}, f"unknown option(s) {', '.join(unknown)}; allowed: {', '.join(defaults)}"
    spec = {**defaults, **raw}
    for key, default in defaults.items():
        value = spec[key]
        kinds = (int, str) if key == "window" else (type(default),)
        if isinstance(value, bool) is not isinstance(default, bool) or not isinstance(value, kinds):
            return {}, f"{key} must be {'a window_id or an exact title' if key == 'window' else type(default).__name__}, not {value!r}"
    if spec.get("until_text") and len(spec["until_text"]) > TEXT_LIMIT["ceiling"]:
        return {}, "until_text is longer than the maximum text_limit"
    if spec.get("until_text") and not spec["until_text"].strip():
        return {}, "until_text must contain non-whitespace text"
    return spec, ""


def resolve_target(query: str, front: Callable[[], dict[str, Any] | None] = front_app) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The application a one-process call is about -> (target, refusal): ``query`` resolved launch-free as ``resolve``
    does, or with no query the application in front. A refusal carries ``stage: resolve``: nothing else ran."""
    if not str(query or "").strip():
        found = front()
        if found and found.get("pid"):
            return found, None
        return None, {"ok": False, "stage": "resolve", "reason": "front_unknown", "error": "the frontmost application could not be read"}
    res = op_resolve(query)
    if not res["ok"]:
        return None, {**res, "stage": "resolve"}
    return res["candidates"][0], None


def op_observe(raw: Any, *, ax: Any = None, front: Callable[[], dict[str, Any] | None] = front_app) -> dict[str, Any]:
    """``observe``: ``resolve`` and ``tree`` in one process; the answer is the tree's plus ``target``, also when the
    read raised: an answer without one (or no answer) leaves the resolution unknown to the plugin."""
    spec, err = parse_options(raw, OBSERVE_OPTIONS)
    if err:
        return {"ok": False, "reason": "bad_option", "error": err}
    started = time.perf_counter()
    target, refusal = resolve_target(spec["app"], front)
    if refusal:
        return refusal
    try:
        out = op_tree(int(target["pid"]), spec["max_nodes"], spec["timeout_ms"], spec["root"], spec["include_web"],
                      text_limit=spec["text_limit"], window=spec["window"], ax=ax, until_text=spec["until_text"], started=started)
    except Exception as exc:  # noqa: BLE001 - the application was resolved; only its read failed
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "op": "observe"}
    out["target"] = target
    if spec["until_text"] and "until_text" not in out:
        out["until_text"] = {"status": "unknown", "reason": out.get("reason") or "read_failed", "reads": 0}
    return out


def op_element(raw: Any, *, ax: Any = None, front: Callable[[], dict[str, Any] | None] = front_app,
               settle: Callable[[float], None] = time.sleep, emit: Callable[[dict[str, Any]], None] | None = None,
               now: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """``element``: ``resolve`` and ``act`` in one process, optionally followed by a read of the same window (see
    ``op_act``). The time budget starts with the call, the resolution included. A press naming no ``modal_tracking``
    is this tool's established press, a menu control's included (its receipt says a menu may be open); ``never``
    refuses that one. ``show_menu`` still needs ``allow``, and so does every window session."""
    started = now()
    spec, err = parse_options(raw, ELEMENT_OPTIONS)
    if not err and not spec["app"].strip():
        err = "app is required: an element action is never aimed at whatever is in front"
    if not err and not spec["observe"] and spec["text_limit"] != TEXT_LIMIT["default"]:
        err = "text_limit shapes the read after the action: pass observe=true or leave text_limit out"
    if not err and spec["until_text"] and not spec["observe"]:
        err = "until_text needs observe=true"
    if err := err or _semantic.tracking_error(spec["do"], spec["modal_tracking"]):
        return {"ok": False, "reason": "bad_option", "dispatched": False, "error": err}
    target, refusal = resolve_target(spec["app"], front)
    if refusal:
        return {**refusal, "dispatched": False, "note": "no action was made"}
    tracking = spec["modal_tracking"] or ("allow" if spec["do"] == "press" else "")  # omitted: the established press
    out = op_act(int(target["pid"]), spec["do"], spec["select"], spec["max_nodes"], spec["timeout_ms"], ax=ax, front=front,
                 settle=settle, observe=spec["observe"], text_limit=max(1, min(spec["text_limit"], TEXT_LIMIT["ceiling"])),
                 until_text=spec["until_text"], emit=(lambda receipt: emit({**receipt, "target": target})) if emit else None,
                 started=started, now=now, modal_tracking=tracking)
    out["target"] = target
    if spec["observe"] and "observation" not in out:
        out["observation"] = {"ok": False, "reason": "no_window",
                              "error": "nothing was read: the call stopped before a window was picked (see reason)"}
    if spec["until_text"] and "until_text" not in out["observation"]:
        out["observation"]["until_text"] = {"status": "unknown", "reason": out["observation"].get("reason") or "read_failed",
                                              "reads": 0}
    return out


# operations

def op_apps(limit: int = 50, ax: _AX | None = None) -> dict[str, Any]:
    apps, error = running_apps()
    if error and not apps:
        return {"ok": False, "reason": "apps_unread", "error": error}
    front = front_app() or {}
    ax = ax or _AX()
    trusted = bool(ax.AXIsProcessTrusted())
    rows = []
    for app in apps[: max(1, limit)]:
        row: dict[str, Any] = {"app": app["app"], "pid": app["pid"], "app_id": app["app_id"]}
        if front.get("pid"):
            row["frontmost"] = app["pid"] == front.get("pid")
        s = scriptable(app["path"])
        if s is not None:
            row["scriptable"] = s
        if trusted:
            elem = ax.AXUIElementCreateApplication(int(app["pid"]))
            ax.set_timeout(elem, 0.25)
            try:
                windows, unread = ax.windows(elem)
            finally:
                ax.CFRelease(elem)
            if unread:
                row["windows_unread"] = unread
            else:
                row["windows"] = windows
        rows.append(row)
    out: dict[str, Any] = {"ok": True, "frontmost": front or None, "apps": rows, "titles_available": trusted,
                           "truncated": len(apps) > len(rows), "limit": limit, "total": len(apps)}
    if error:
        out["warning"] = error
    return out


def op_resolve(query: str) -> dict[str, Any]:
    apps, error = running_apps()
    if error and not apps:
        return {"ok": False, "reason": "apps_unread", "error": error, "query": query, "candidates": []}
    matches = resolve(query, apps)
    out = {"ok": True, "query": query, "candidates": [{"app": a["app"], "pid": a["pid"], "app_id": a["app_id"]} for a in matches]}
    if not matches:
        out["ok"] = False
        out["reason"] = "not_running"
        out["running"] = [a["app"] for a in apps][:40]
        if len(apps) > 40:
            out["running_more"] = len(apps) - 40
    elif len(matches) > 1:
        out["ok"] = False
        out["reason"] = "ambiguous"
    return out


def _wait_front(pid: int, wait_ms: int) -> tuple[dict[str, Any] | None, int]:
    """Poll who is in front until it is ``pid`` or ``wait_ms`` passed; (front, waited_ms)."""
    t0 = time.monotonic()
    front = front_app()
    while (not front or front.get("pid") != pid) and (time.monotonic() - t0) * 1000 < max(200, int(wait_ms)):
        time.sleep(0.05)
        front = front_app()
    return front or None, int((time.monotonic() - t0) * 1000)


def _activation_requests(ax: _AX, pid: int) -> Iterator[tuple[str, dict[str, str]]]:
    """Submit one activation at a time; macOS can accept and ignore a background request."""
    if ax.AXIsProcessTrusted():
        app = ax.AXUIElementCreateApplication(pid)
        try:
            ax.set_timeout(app, 0.5)
            accepted = ax.AXUIElementSetAttributeValue(app, ax.cfs("AXFrontmost"), ax.kCFBooleanTrue) == 0
        finally:
            ax.CFRelease(app)
        if accepted:
            yield "ax_frontmost", {}
    try:
        from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication  # type: ignore

        running = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if running is not None and running.activateWithOptions_(NSApplicationActivateIgnoringOtherApps):
            yield "nsrunningapplication", {}
    except Exception:  # noqa: BLE001 - pyobjc absent or refused; the next mechanism follows
        pass
    # This one request may display the native consent prompt.
    rc, _, err = _sh(["/usr/bin/osascript", "-e",
                      f'tell application "System Events" to set frontmost of (first process whose unix id is {pid}) to true'])
    yield "system_events", _system_events_problem(rc, err) if rc else {}


def op_activate(query: str, wait_ms: int = 2000) -> dict[str, Any]:
    resolved = op_resolve(query)
    if not resolved["ok"]:
        return resolved
    target = resolved["candidates"][0]
    pid = int(target["pid"])
    before = front_app()
    out: dict[str, Any] = {"ok": True, "target": target, "front_before": before}
    if before and before.get("pid") == pid:
        out.update({"activated": False, "already_front": True, "verified": True, "front": before, "waited_ms": 0})
        return out
    waited = 0
    for method, problem in _activation_requests(_AX(), pid):
        front, delay = (front_app(), 0) if problem else _wait_front(pid, int(wait_ms))
        waited += delay
        verified = bool(front and front.get("pid") == pid)
        if problem or verified:
            break
    out.update({"verified": verified, "method": method, "front": front, "waited_ms": waited})
    if problem:
        return {**out, "ok": False, **problem, "activated": None}
    if front is None:
        return {**out, "ok": False, "reason": "front_unread", "activated": None,
                "error": "lsappinfo named no frontmost application after the switch"}
    if not verified:
        return {**out, "ok": False, "reason": "not_frontmost_after_activate", "activated": False}
    # A switch requires a known different front before the request.
    out["activated"] = True if before else None
    if method == "system_events":
        out["permissions_available"] = ["automation_system_events"]
    return out


def op_tree(pid: int, max_nodes: int = 150, timeout_ms: int = 3000, root: str = "window", include_web: bool = False, *,
            text_limit: int = TEXT_LIMIT["default"], window: Any = "", ax: Any = None, until_text: str = "",
            started: float | None = None, now: Callable[[], float] = time.perf_counter,
            pause: Callable[[float], None] = time.sleep, clipped_text=None) -> dict[str, Any]:
    """``tree``: a bounded walk of one window of ``pid``: the focused one (else main, else first), the focused element
    with ``root=focused``, or the window ``window`` names exactly (``pick_window``: never a guess among equals)."""
    started = now() if started is None else started
    ax = ax or _AX()
    if not ax.AXIsProcessTrusted():
        return {"ok": False, "reason": "accessibility_untrusted", "pid": pid}
    want, err = window_want(window) if window not in (None, "") else (None, "")
    if want and root == "focused":
        err = "window names the root and root=focused reads the focused element instead: pass one of them"
    if err:
        return {"ok": False, "reason": "bad_option", "pid": pid, "error": err}
    max_nodes = max(1, min(int(max_nodes), TREE_CEILINGS["max_nodes"]))
    timeout_ms = max(100, min(int(timeout_ms), TREE_CEILINGS["timeout_ms"]))
    text_limit = max(1, min(int(text_limit), TEXT_LIMIT["ceiling"]))
    app = ax.AXUIElementCreateApplication(int(pid))
    ax.set_timeout(app, min(1.0, timeout_ms / 1000.0))
    root_ref = None
    root_from = None
    try:
        exposure = ax.request_manual_accessibility(app)
        if want:
            root_ref, _facts, refusal = pick_window(ax, app, want)
            if refusal:
                return {"ok": False, "pid": pid, "ax_exposure": exposure, **refusal}
            root_from = "AXWindows"
        else:
            for name in (("AXFocusedUIElement",) if root == "focused" else ()) + ("AXFocusedWindow", "AXMainWindow"):
                val, err = ax.attr(app, name)
                if err == 0 and val and isinstance(val, tuple):
                    root_ref, root_from = val[1], name
                    break
        if root_ref is None:
            val, err = ax.attr(app, "AXWindows")
            if err == 0 and val and isinstance(val, tuple):
                arr = val[1]
                if ax.is_array(arr) and ax.CFArrayGetCount(arr) > 0:
                    root_ref, root_from = ax.CFRetain(ax.CFArrayGetValueAtIndex(arr, 0)), "AXWindows[0]"
                ax.CFRelease(arr)
            if root_ref is None:
                return {"ok": False, "reason": "no_window" if err in (0, -25212) else AX_ERR.get(err, str(err)), "pid": pid,
                        "ax_exposure": exposure}
        title, _e = ax.attr(root_ref, "AXTitle")
        window_id = ax.window_id(root_ref) if root_from != "AXFocusedUIElement" else None
        # One walk has timeout_ms of its own; until_text rereads the retained root within one budget from ``started``.
        deadline = (started if until_text else now()) + timeout_ms / 1000.0

        def look() -> dict[str, Any]:  # each walk owns its own retain of the root and releases it on every exit
            return walk(ax.CFRetain(root_ref), lambda el: ax.multi(el, _WALK_ATTRS), ax.children, max_nodes=max_nodes,
                        deadline_s=max(0.0, deadline - now()), now=now, skip_children=() if include_web else ("AXWebArea",),
                        release=ax.CFRelease, text_limit=text_limit, clipped_text=clipped_text)
        result = wait_for_text(look, until_text, deadline=deadline, now=now, pause=pause) if until_text else look()
    finally:
        if root_ref is not None:
            ax.CFRelease(root_ref)
        ax.CFRelease(app)
    result.update({"pid": pid, "root": root_from, "window": title if isinstance(title, str) else None, "ax_exposure": exposure,
                   "limits": {"max_nodes": max_nodes, "timeout_ms": timeout_ms, "text_limit": text_limit, "ceilings": TREE_CEILINGS}})
    if window_id is not None:
        result["window_id"] = window_id
    if result["visited"] == 0:
        # Not one node could be read: a failed observation, not an empty window.
        # A wait that read nothing names its own reason and error (budget_exhausted, observation_error).
        result.update({"ok": False, "reason": result.get("reason") or "accessibility_read_failed", "error": result.get("error")
                       or "no element of the window could be read: " + json.dumps(result["errors"])})
        return result
    result.update({"ok": True, "marks": marks_from(result["nodes"])})
    return result


def _preflight(cg: Any, name: str) -> str:
    try:  # prompt-free; a symbol this macOS lacks, or a call that failed, is unknown
        return "granted" if _AX._sig(cg, name, c_ubyte, [])() else "denied"
    except Exception:  # noqa: BLE001
        return "unknown"


def op_perms() -> dict[str, Any]:
    cg = ctypes.CDLL(_CG_PATH)
    out: dict[str, Any] = {"ok": True, "accessibility": "trusted" if _AX().AXIsProcessTrusted() else "untrusted"}
    for key, name in (("screen_recording", "CGPreflightScreenCaptureAccess"), ("post_events", "CGPreflightPostEventAccess"),
                      ("listen_events", "CGPreflightListenEventAccess")):
        out[key] = _preflight(cg, name)
    return out


def op_displays() -> dict[str, Any]:
    cg, sig = ctypes.CDLL(_CG_PATH), _AX._sig
    active_list = sig(cg, "CGGetActiveDisplayList", c_int32, [c_uint32, POINTER(c_uint32), POINTER(c_uint32)])
    display_bounds = sig(cg, "CGDisplayBounds", CGRect, [c_uint32])
    pixels_wide = sig(cg, "CGDisplayPixelsWide", c_size_t, [c_uint32])
    pixels_high = sig(cg, "CGDisplayPixelsHigh", c_size_t, [c_uint32])
    count = c_uint32(0)
    if active_list(0, None, byref(count)) != 0:
        return {"ok": False, "error": "CGGetActiveDisplayList failed"}
    total = max(1, int(count.value))
    ids = (c_uint32 * total)()
    if active_list(total, ids, byref(count)) != 0:
        return {"ok": False, "error": "CGGetActiveDisplayList failed"}
    main = sig(cg, "CGMainDisplayID", c_uint32, [])()
    rows = []
    secondary = 1
    # A capture without this grant shows only the wallpaper, so the display list says whether it holds.
    recording = _preflight(cg, "CGPreflightScreenCaptureAccess")
    for i in range(count.value):
        did = ids[i]
        r = display_bounds(did)
        # screencapture -D numbers the main display 1 and the others from 2 in the system's order.
        if did == main:
            capture_index = 1
        else:
            secondary += 1
            capture_index = secondary
        rows.append({"id": int(did), "main": did == main, "x": int(r.origin.x), "y": int(r.origin.y),
                     "width": int(r.size.w), "height": int(r.size.h),
                     "pixels_wide": int(pixels_wide(did)), "pixels_high": int(pixels_high(did)),
                     "index": capture_index})
    return {"ok": True, "displays": rows, "screen_recording": recording}


def _print(payload: dict[str, Any]) -> None:
    # ASCII-only output: the parent decodes it the same way under any locale; flushed, so a line printed before the
    # helper is stopped still reaches the parent.
    print(json.dumps(payload, ensure_ascii=True), flush=True)


def main(argv: list[str]) -> int:
    if not argv:
        print(json.dumps({"ok": False, "error": "usage: macos_native.py <apps|resolve|activate|tree|act|observe|element|perms|displays> [args]"}))
        return 2
    op, args = argv[0], argv[1:]
    receipt: dict[str, Any] = {}

    def checkpoint(payload: dict[str, Any]) -> None:
        receipt.update(payload)
        _print({**payload, "checkpoint": "action"})

    try:
        if op == "apps":
            out = op_apps(int(args[0]) if args else 50)
        elif op == "resolve":
            out = op_resolve(args[0] if args else "")
        elif op == "activate":
            out = op_activate(args[0] if args else "", int(args[1]) if len(args) > 1 else 2000)
        elif op == "tree":
            out = op_tree(int(args[0]), int(args[1]) if len(args) > 1 else 150, int(args[2]) if len(args) > 2 else 3000,
                          args[3] if len(args) > 3 else "window", (args[4].lower() == "true") if len(args) > 4 else False)
        elif op == "act":
            action = args[1] if len(args) > 1 else ""
            out = op_act(int(args[0]), action, args[2] if len(args) > 2 else "",
                         int(args[3]) if len(args) > 3 else ACT_DEFAULTS["max_nodes"],
                         int(args[4]) if len(args) > 4 else ACT_DEFAULTS["timeout_ms"],
                         modal_tracking="allow" if action == "press" else "")
        elif op == "observe":
            out = op_observe(args[0] if args else "")
        elif op == "element":
            out = op_element(args[0] if args else "", emit=checkpoint)
        elif op == "perms":
            out = op_perms()
        elif op == "displays":
            out = op_displays()
        else:
            out = {"ok": False, "error": f"unknown op {op!r}"}
    except Exception as exc:  # noqa: BLE001 - the plugin renders the failure; nothing here may crash silently
        error = f"{type(exc).__name__}: {exc}"
        # After a checkpoint the action receipt stands; only the read after it failed.
        out = ({**receipt, "observation": {"ok": False, "reason": "observation_error", "error": error}} if receipt
               else {"ok": False, "error": error, "op": op})
    _print(out)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
