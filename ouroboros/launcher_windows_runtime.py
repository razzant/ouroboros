"""Windows runtime preparation, the installed copy's identity, and stdlib-only legacy console repair.

Importing ``webview`` on Windows only works after the bundled CPython DLL and
Python.Runtime.dll have been located, unblocked, and put on the DLL search path,
and after pythonnet has been pointed at the .NET Framework runtime. The launcher
also loads this leaf by path before package adoption to check legacy handoffs:
every entry point returns immediately off Windows. Extracted from launcher.py at
the module-size ceiling; launcher.py re-exports its names (same objects), so its
import surface and the hook names the packaging checks look for are unchanged.

The per-user installer (packaging/windows/ouroboros.iss) shares three facts with
this leaf: its HKCU registration, which alone proves a copy is Setup's, the Start
shortcut's app ID, and the mutex it holds while changing the installation. Run as a
script from a Setup-owned seed, the leaf is that copy's handoff entry
(``host_source_launcher``).
"""

from __future__ import annotations

import contextlib
import fnmatch
import logging
import os
import pathlib
import stat
import sys
from collections.abc import Collection

IS_WINDOWS = sys.platform == "win32"  # this leaf also runs by path before any package import
_INSTALLED_APP_ID = "com.ouroboros.agent"  # The per-user installer's Start-menu shortcut uses this same ID.
_SETUP_REGISTRATION = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{6FB7704B-C2C5-4252-A5D0-BEC473FD007D}_is1"
_log = logging.getLogger("launcher.windows")


def _setup_registration() -> dict[str, str]:
    """Setup's HKCU uninstall values by name; empty when absent or unreadable (then no copy is Setup's)."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _SETUP_REGISTRATION) as key:
            values = {}
            for name in ("Inno Setup: App Path", "InstallLocation", "UninstallString"):
                with contextlib.suppress(OSError):
                    value, _kind = winreg.QueryValueEx(key, name)
                    if isinstance(value, str):
                        values[name] = value
            return values
    except (ImportError, OSError):
        return {}


def setup_install_root(seed) -> pathlib.Path | None:
    """The per-user install root when ``seed`` is its ``_internal`` and Setup's registration owns it.

    The proof is ouroboros.iss IsOwnedInstallDir's: HKCU uninstall metadata naming that folder and an
    unins*.exe there with its .dat. The canonical path alone is not ownership: a portable ZIP unpacked
    there is foreign to Setup, has no shortcut of that app ID to relaunch it, and stays portable.
    """
    local = os.environ.get("LOCALAPPDATA") if IS_WINDOWS and seed is not None else None
    if not local:
        return None
    root = pathlib.Path(local) / "Programs" / "Ouroboros"
    try:
        if not ((root / "Ouroboros.exe").is_file() and pathlib.Path(seed).samefile(root / "_internal")):
            return None  # a portable copy elsewhere, or no per-user install at all
        registration = _setup_registration()
        recorded = (registration.get("Inno Setup: App Path") or registration.get("InstallLocation") or "").strip()
        uninstaller = pathlib.Path(registration.get("UninstallString", "").strip().strip('"'))
        owned = (bool(recorded) and pathlib.Path(recorded).samefile(root)
                 and fnmatch.fnmatch(uninstaller.name.lower(), "unins*.exe") and uninstaller.parent.samefile(root)
                 and uninstaller.is_file() and uninstaller.with_suffix(".dat").is_file())
    except OSError:
        return None  # an unreadable or vanished fact proves nothing
    return root if owned else None


def windows_source_host(seed) -> pathlib.Path | None:
    """This leaf inside a Setup-owned seed: the entry exec_source_launcher runs a checkout's launcher with."""
    if setup_install_root(seed) is None:
        return None
    host = pathlib.Path(seed) / "ouroboros" / "launcher_windows_runtime.py"
    return host if host.is_file() else None


def host_source_launcher(argv) -> None:
    """The installed copy's handoff entry: ``python <seed>/ouroboros/<this leaf> <checkout>/launcher.py ...``.

    The checkout's launcher then runs as ``python <checkout>/launcher.py ...`` would, under the Start
    shortcut's app ID and with the app's window icon, whichever release it comes from: a v7.12 launcher
    sets neither. The checkout is never rewritten.
    """
    seed = pathlib.Path(__file__).resolve().parent.parent
    script = pathlib.Path(argv[0])
    prepare_windows_desktop_identity(seed)
    _offer_app_icon_to_python_windows(seed.parent / "Ouroboros.exe")
    sys.argv[:] = [str(script), *argv[1:]]
    # The checkout's folder replaces this leaf's, whose modules would otherwise shadow top-level names.
    if sys.path and sys.path[0] and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
        sys.path[0] = str(script.parent)
    else:
        sys.path.insert(0, str(script.parent))  # an interpreter with safe_path added no script folder
    import runpy

    runpy.run_path(str(script), run_name="__main__")


def _offer_app_icon_to_python_windows(exe: pathlib.Path) -> None:
    """pywebview 5.4 gives each WinForms window ``ExtractIconW(module, sys.executable, 0)``: Python's icon here.

    A current launcher replaces that icon (``attach_windows_window_icon``); an older one does not, so this one
    request reads the installed Ouroboros.exe instead. Every other icon request passes through unchanged.
    """
    try:
        import ctypes

        shell = ctypes.windll.shell32
        extract = shell.ExtractIconW
    except (AttributeError, OSError):
        return
    python = os.path.normcase(os.path.abspath(sys.executable))

    def app_icon(module, path, index):
        if isinstance(path, str) and os.path.normcase(os.path.abspath(path)) == python and exe.is_file():
            path = str(exe)
        return extract(module, path, index)

    shell.ExtractIconW = app_icon


def prepare_windows_desktop_identity(seed: pathlib.Path) -> pathlib.Path | None:
    """Only packaged GUI callers supply the original distribution's seed, not the current checkout."""
    if not IS_WINDOWS:
        return None

    # The shortcut's target, display name and icon supply relaunch metadata. Portable copies must not
    # join that shortcut's group: the same AUMID would let Windows reopen the installed, not portable, copy.
    if setup_install_root(seed) is not None:
        try:
            _set_process_app_id(_INSTALLED_APP_ID)  # before any WinForms window or message box
        except OSError:
            _log.warning("Windows refused the Start shortcut's app identity; startup continues.", exc_info=True)

    if getattr(sys, "frozen", False):
        return None  # pywebview already extracts the icon from the packaged executable
    icon = seed / "assets" / "icon.ico"
    try:
        return icon if icon.is_file() else None
    except OSError:
        _log.warning("Windows could not locate the package's window icon.", exc_info=True)
        return None


def _set_process_app_id(app_id: str) -> None:
    import ctypes
    from ctypes import wintypes

    setter = ctypes.WinDLL("shell32").SetCurrentProcessExplicitAppUserModelID
    setter.argtypes = (wintypes.LPCWSTR,)
    setter.restype = ctypes.c_long  # HRESULT, signed 32-bit on Windows
    if (result := setter(app_id)) < 0:
        raise OSError(f"SetCurrentProcessExplicitAppUserModelID failed: 0x{result & 0xFFFFFFFF:08X}")


def attach_windows_window_icon(window, icon: pathlib.Path) -> None:
    """pywebview 5.4 exposes the WinForms Form in before_show; start(icon=…) only covers GTK/Qt."""
    if not IS_WINDOWS:
        return

    def apply_icon() -> None:
        try:
            from System import Action
            from System.Drawing import Icon
            from System.Windows.Forms import Form

            form = window.native
            if not isinstance(form, Form):
                return

            def set_icon() -> None:
                if form.IsDisposed:
                    return
                resource = Icon(str(icon))
                try:
                    form.Icon = resource
                    form.Disposed += lambda *_: resource.Dispose()  # retain the icon through the Form's lifetime
                except Exception:
                    resource.Dispose()
                    raise

            if form.InvokeRequired:
                form.Invoke(Action(set_icon))
            else:
                set_icon()
        except Exception:
            _log.warning("The Windows window kept its default icon.", exc_info=True)

    if getattr(window, "native", None) is not None:
        apply_icon()  # creation of a secondary pywebview window is synchronous once the GUI is running
    elif (before_show := getattr(getattr(window, "events", None), "before_show", None)) is not None:
        before_show += apply_icon


def _legacy_gui_console(seed: pathlib.Path) -> bool:
    """Evidence of an old onedir GUI launch, plus a visible console belonging only to us.

    PyInstaller leaves its archive path in the child environment. Match it to the supplied
    onedir seed and inspect the executable's PE subsystem; seed argv or a sole console client
    alone says nothing about intent. Missing facts preserve the console. Inherited/spoofed
    descriptors cannot prove exact ancestry; this is compatibility with the shipped GUI, not
    a general detector of how someone launched Python.
    """
    archive = os.environ.get("_PYI_ARCHIVE_FILE", "")
    if not archive:
        return False
    try:
        seed, image = seed.resolve(), pathlib.Path(archive).resolve()
        if seed.name != "_internal" or image.parent != seed.parent or image.suffix.lower() != ".exe":
            return False
        with image.open("rb") as binary:
            if binary.read(2) != b"MZ":
                return False
            binary.seek(60)
            offset = binary.read(4)
            if len(offset) != 4:
                return False
            binary.seek(int.from_bytes(offset, "little"))
            header = binary.read(94)  # PE signature + COFF header + optional header through Subsystem
        if header[:4] != b"PE\0\0" or header[24:26] not in (b"\x0b\x01", b"\x0b\x02") or header[92:94] != b"\x02\0":
            return False  # IMAGE_SUBSYSTEM_WINDOWS_GUI, both PE32 and PE32+
        import ctypes
        from ctypes import wintypes

        kernel, user = ctypes.WinDLL("kernel32"), ctypes.WinDLL("user32")
        kernel.GetConsoleProcessList.argtypes = (ctypes.POINTER(wintypes.DWORD), wintypes.DWORD)
        kernel.GetConsoleProcessList.restype = wintypes.DWORD
        kernel.GetConsoleWindow.argtypes = ()
        kernel.GetConsoleWindow.restype = wintypes.HWND
        user.IsWindowVisible.argtypes = (wintypes.HWND,)
        user.IsWindowVisible.restype = wintypes.BOOL
        clients = (wintypes.DWORD * 2)()
        window = kernel.GetConsoleWindow()
        return (kernel.GetConsoleProcessList(clients, 2) == 1 and clients[0] == os.getpid()
                and bool(window and user.IsWindowVisible(window)))
    except (OSError, ValueError):
        return False


def rehome_legacy_handoff(args) -> None:
    """Called by launcher.py's guarded, stdlib-only prologue; never FreeConsole-and-continue."""
    if not IS_WINDOWS:
        return
    seed = next((arg.partition("=")[2] if "=" in arg else args[index + 1] if index + 1 < len(args) else ""
                 for index, arg in enumerate(args) if arg.split("=", 1)[0] == "--seed-bundle"), "")
    if not seed or not _legacy_gui_console(pathlib.Path(seed)):
        return
    import subprocess

    try:
        subprocess.Popen([sys.executable, *sys.orig_argv[1:]], close_fds=True,
                         creationflags=subprocess.CREATE_NO_WINDOW, env={**os.environ, "OUROBOROS_LAUNCHER_HANDOFF": "1"})
        os._exit(0)
    except OSError as exc:
        print(f"Ouroboros could not leave this console window: {exc}", file=sys.stderr, flush=True)


_windows_dll_dir_handles: list = []


# ouroboros.iss SetupChangingName: held exclusively by Setup or Uninstall while changing the install.
_SETUP_CHANGING = "Local\\Ouroboros {6FB7704B-C2C5-4252-A5D0-BEC473FD007D} changing"


def _setup_root() -> str:
    """Setup's {app}: Programs\\Ouroboros in the known local app-data folder (FOLDERID_LocalAppData), not the env var."""
    import ctypes
    import uuid

    path = ctypes.c_wchar_p()
    folder = ctypes.create_string_buffer(uuid.UUID("F1B32785-6FBA-4FCF-9D55-7B8E7F157091").bytes_le, 16)
    if ctypes.windll.shell32.SHGetKnownFolderPath(folder, 0, None, ctypes.byref(path)) != 0:
        return ""
    try:
        return os.path.join(path.value, "Programs", "Ouroboros")
    finally:
        ctypes.windll.ole32.CoTaskMemFree(path)


def refuse_while_setup_changes(executable, args=(), *, console=False) -> None:
    """Exit 75 before package work when Setup or Uninstall holds ``_SETUP_CHANGING``.

    Only programs inside the per-user install ask (portable copies are unaffected). GUI starts exit
    immediately with no dialog so Start clicks cannot keep ``Ouroboros.exe`` mapped; CLI prints to stderr.
    """
    del args  # kept in signature for launcher.py
    if not IS_WINDOWS:
        return
    root = _setup_root()
    if not root or not os.path.normcase(os.path.abspath(executable)).startswith(os.path.normcase(root) + os.sep):
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenMutexW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.OpenMutexW.restype = wintypes.HANDLE
    held = kernel.OpenMutexW(0x00100000, False, _SETUP_CHANGING)  # SYNCHRONIZE: existence check only
    if held:
        kernel.CloseHandle(held)
    elif ctypes.get_last_error() == 2:  # ERROR_FILE_NOT_FOUND: no active change; other errors fail closed
        return
    if console:
        print(
            "ouroboros: Ouroboros Setup or Uninstall is changing this installation. "
            "Try again once it has finished.",
            file=sys.stderr,
            flush=True,
        )
    raise SystemExit(75)


def _show_windows_message(title: str, message: str) -> None:
    if not IS_WINDOWS:
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    except Exception:
        pass


def _windows_ui_ready(result: tuple[bool, str], log_hint: str) -> bool:
    ok, reason = result
    if not ok:
        _log.error("Windows UI runtime initialization failed: %s", reason)
        _show_windows_message("Ouroboros — Startup Failed", "Ouroboros couldn't open its window.\n\n"
                              "Try launching from a fresh Windows download.\n\n" + log_hint)
    return ok


# Both copies in the Windows bundle come from this locked wheel. Pin its two managed assemblies, not the native loader.
_WEBVIEW2_PYWEBVIEW_VERSION = "5.4"
_WEBVIEW2_ASSEMBLIES = {
    "Microsoft.Web.WebView2.Core.dll": "cb8c852fcc4ef55d630b64d171dc11538bb25258041ed22cf31735982a2e09e3",
    "Microsoft.Web.WebView2.WinForms.dll": "e62056bee28ab094071144b47371009a6fbc162f9aea184719f2e86ed515f7f8",
}


def _plain_bundle_file(root: pathlib.Path, path: pathlib.Path) -> os.stat_result:
    """Resolve no links below the chosen install root, including Windows junctions."""
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        info = current.lstat()
        expected = stat.S_ISREG if current == path else stat.S_ISDIR
        # A reparse point can be a cloud placeholder or compressed file, not a link.
        redirected = (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                      and getattr(info, "st_reparse_tag", 0) & 0x20000000)  # Windows name-surrogate bit
        if redirected or not expected(info.st_mode):
            raise OSError(f"Not a plain bundle path: {current}")
    return info


def _matches_bundle_path(root: pathlib.Path, expected: pathlib.Path, observed: pathlib.Path) -> bool:
    """Allow an alias of the install root, never a redirected component inside it."""
    if expected == observed:  # the expected path is checked by its caller
        return True
    depth = len(expected.relative_to(root).parts)
    if len(observed.parents) < depth or not observed.is_absolute():
        return False
    named_root = observed.parents[depth - 1]
    try:
        if named_root.resolve(strict=True) != root or observed.resolve(strict=True) != expected:
            return False
        _plain_bundle_file(named_root, observed)
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def _has_download_mark(path: pathlib.Path) -> bool:
    try:
        with open(f"{path}:Zone.Identifier", "rb") as mark:
            return any(line.strip() in (b"ZoneId=3", b"ZoneId=4") for line in mark.read(4096).splitlines())
    except FileNotFoundError:
        return False


def prepare_windows_source_webview(
    manifest: pathlib.Path, python_executables: Collection[pathlib.Path], log_hint: str,
) -> tuple[bool, str]:
    """Arm the packaged SDK repair on handoff; let pywebview choose the backend (#5396)."""
    if not IS_WINDOWS or getattr(sys, "frozen", False):
        return True, ""

    from importlib import import_module, metadata
    from importlib import util as import_util

    named_root = manifest.parent.parent
    if manifest.parent.name.lower() != "_internal":
        return True, ""
    try:
        root = named_root.resolve(strict=True)
        manifest = root / manifest.relative_to(named_root)
        observed = pathlib.Path(sys.executable)
        candidates = (root / path.relative_to(named_root) for path in python_executables)
        executable = next((path for path in candidates if _matches_bundle_path(root, path, observed)), None)
        if executable is None:
            return True, ""
        package = executable.parent / "Lib" / "site-packages" / "webview"
        origin = package / "__init__.py"
        sources = {name: package / "lib" / name for name in _WEBVIEW2_ASSEMBLIES}
        for path in (root / "Ouroboros.exe", manifest, executable, origin, *sources.values()):
            _plain_bundle_file(root, path)
        if not any(_has_download_mark(path) for path in sources.values()):
            return True, ""
        spec = import_util.find_spec("webview")
        if spec is None or not spec.origin or not _matches_bundle_path(root, origin, pathlib.Path(spec.origin)):
            return True, ""  # user site and other shadow packages keep their normal resolver
        dist = next(metadata.distributions(name="pywebview", path=[str(package.parent)]), None)
        if dist is None or dist.version != _WEBVIEW2_PYWEBVIEW_VERSION:
            return True, ""
    except (OSError, RuntimeError, ValueError):
        return True, ""  # absent or unproved packaged identity: no alternate selection

    try:
        webview, util = import_module("webview"), import_module("webview.util")
        expected = package / "util.py"
        if not _matches_bundle_path(root, expected, pathlib.Path(util.__file__)):
            return True, ""
        _plain_bundle_file(root, expected)
        if any(not _matches_bundle_path(root, path, pathlib.Path(util.interop_dll_path(name)))
               for name, path in sources.items()):
            return True, ""

        _bind_webview2_pair(webview, util, manifest.parent, sources, log_hint)
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _bind_webview2_pair(webview, util, seed: pathlib.Path, sources: dict[str, pathlib.Path], log_hint: str) -> None:
    """Only Edge's import asks for these paths, including when Qt falls back to WinForms in pywebview 5.4."""
    initialize, original = webview.initialize, util.interop_dll_path
    paths = None

    def resolve(name):
        nonlocal paths
        if name not in sources:
            return original(name)
        if paths is None:
            try:
                chosen = _verified_webview2_pair(seed, sources)
                import clr

                locations = [str(clr.AddReference(path).Location) for path in chosen.values()]
                if any(not _matches_bundle_path(seed.parent, pathlib.Path(path), pathlib.Path(location))
                       for path, location in zip(chosen.values(), locations)):
                    raise OSError(f"The CLR did not select the packaged WebView2 pair: {', '.join(locations)}")
                paths = chosen
                _log.info("Loaded packaged WebView2 assemblies: %s", ", ".join(locations))
            except Exception as exc:
                _windows_ui_ready((False, f"{type(exc).__name__}: {exc}"), log_hint)
                raise RuntimeError("The packaged WebView2 runtime could not be loaded.") from exc
        return paths[name]

    def initialize_once(forced_gui=None):
        util.interop_dll_path = resolve
        try:
            return initialize(forced_gui)
        finally:
            if paths is not None:
                webview.initialize = initialize  # Edge is loaded; Qt/MSHTML may still switch on a later start
            util.interop_dll_path = original
            for name in ("webview.platforms.edgechromium", "webview.platforms.mshtml"):
                backend = sys.modules.get(name)
                if getattr(backend, "interop_dll_path", None) is resolve:
                    backend.interop_dll_path = original  # backend modules import the resolver by value

    webview.initialize = initialize_once


def _verified_webview2_pair(seed: pathlib.Path, sources: dict[str, pathlib.Path]) -> dict[str, str]:
    """Choose both known assemblies or neither; CLR policy and both copies' bytes/marks stay intact."""
    import hashlib

    alternatives = {name: seed / "webview" / "lib" / name for name in sources}
    for name, digest in _WEBVIEW2_ASSEMBLIES.items():
        for path in (sources[name], alternatives[name]):
            info = _plain_bundle_file(seed.parent, path)
            with path.open("rb") as file:
                # The SDK pair is small. Don't hold startup on oversized replacement files.
                data = file.read((4 << 20) + 1) if info.st_size <= 4 << 20 else b""
            if hashlib.sha256(data).hexdigest() != digest:
                raise OSError(f"Unexpected WebView2 assembly: {path}")
        if _has_download_mark(alternatives[name]):
            raise OSError(f"The packaged WebView2 assembly is marked as downloaded: {alternatives[name]}")
    return {name: str(path) for name, path in alternatives.items()}


def _prepare_windows_webview_runtime() -> tuple[bool, str]:
    """Prepare pythonnet/pywebview runtime before importing webview on Windows."""
    if not IS_WINDOWS:
        return True, ""

    base_dir = pathlib.Path(getattr(sys, "_MEIPASS", pathlib.Path(sys.executable).parent))
    exe_dir = pathlib.Path(sys.executable).parent
    runtime_dir = base_dir / "pythonnet" / "runtime"
    webview_lib_dir = base_dir / "webview" / "lib"
    py_dll_name = f"python{sys.version_info[0]}{sys.version_info[1]}.dll"

    def _unblock_file(path: pathlib.Path) -> None:
        try:
            os.remove(f"{path}:Zone.Identifier")
        except OSError:
            pass

    def _unblock_tree(root: pathlib.Path) -> None:
        if not root.is_dir():
            return
        for child in root.rglob("*"):
            if child.is_file() and child.suffix.lower() in {".dll", ".exe", ".pyd"}:
                _unblock_file(child)

    py_dll_candidates = [
        base_dir / py_dll_name,
        exe_dir / py_dll_name,
    ]
    for root, _dirs, files in os.walk(base_dir):
        if py_dll_name in files:
            py_dll_candidates.append(pathlib.Path(root) / py_dll_name)
            if len(py_dll_candidates) >= 6:
                break

    py_dll_path = next((path for path in py_dll_candidates if path.is_file()), None)
    runtime_dll_path = runtime_dir / "Python.Runtime.dll"
    if not runtime_dll_path.is_file():
        for root, _dirs, files in os.walk(base_dir):
            if "Python.Runtime.dll" in files:
                runtime_dll_path = pathlib.Path(root) / "Python.Runtime.dll"
                break

    if py_dll_path is None:
        return False, f"Bundled {py_dll_name} was not found."
    if not runtime_dll_path.is_file():
        return False, "Bundled Python.Runtime.dll was not found."

    _unblock_file(py_dll_path)
    _unblock_file(runtime_dll_path)
    _unblock_tree(runtime_dll_path.parent)
    _unblock_tree(webview_lib_dir)

    os.environ["PYTHONNET_RUNTIME"] = "netfx"
    os.environ["PYTHONNET_PYDLL"] = str(py_dll_path)

    search_dirs = []
    for candidate in (
        base_dir,
        exe_dir,
        runtime_dir,
        runtime_dll_path.parent,
        py_dll_path.parent,
        webview_lib_dir,
    ):
        candidate_str = str(candidate)
        if candidate.is_dir() and candidate_str not in search_dirs:
            search_dirs.append(candidate_str)

    current_path_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    os.environ["PATH"] = os.pathsep.join(search_dirs + [part for part in current_path_parts if part and part not in search_dirs])

    if hasattr(os, "add_dll_directory"):
        global _windows_dll_dir_handles
        for candidate in search_dirs:
            try:
                _windows_dll_dir_handles.append(os.add_dll_directory(candidate))
            except (FileNotFoundError, OSError):
                pass

    try:
        from clr_loader import get_netfx
        from pythonnet import set_runtime

        set_runtime(get_netfx())
    except Exception as exc:
        return False, f"Windows .NET runtime init failed: {exc}"

    return True, ""


if __name__ == "__main__":  # exec_source_launcher's entry for a Setup-owned copy (windows_source_host)
    host_source_launcher(sys.argv[1:])
