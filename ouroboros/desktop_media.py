"""Grant the desktop's microphone request only on its own loopback page.

WebKitGTK denies UserMediaPermissionRequest by default. The shell installs its
handler before the first load; the request must ask for audio alone and the
view must still be at the exact scheme/host/port the launcher started. Camera,
display capture, unrelated origins and other permission classes stay denied.
The Windows and macOS WebViews keep their native permission prompts.

GTK's UserMediaPermissionRequest exposes media flags but no requesting-frame
origin. WebKit's Permissions Policy controls subframes; the app must not delegate
microphone permission to foreign embedded content. The view's current URI is the
native origin witness, never a prefix match or a client-provided URL.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import sys
from urllib.parse import urlsplit

log = logging.getLogger("launcher.media")

# Includes paths changed by PyInstaller's GI runtime hooks. The packaged shell
# records them before the bootloader; a plain source launch records them here.
LINUX_DESKTOP_KEYS = (
    "LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG", "XDG_DATA_DIRS", "PYWEBVIEW_GUI",
    "GI_TYPELIB_PATH", "GIO_MODULE_DIR", "GIO_EXTRA_MODULES", "GSETTINGS_SCHEMA_DIR",
    "GTK_DATA_PREFIX", "GTK_EXE_PREFIX", "GTK_PATH", "GTK_IM_MODULE_FILE",
    "GDK_PIXBUF_MODULE_FILE", "GDK_PIXBUF_MODULEDIR",
    "GST_PLUGIN_SYSTEM_PATH_1_0", "GST_PLUGIN_SCANNER",
    "PANGO_LIBDIR", "PANGO_SYSCONFDIR", "GST_PLUGIN_PATH", "GST_PLUGIN_SYSTEM_PATH",
    "GST_REGISTRY", "GST_REGISTRY_FORK",
)
_HOST_PREFIX = "OUROBOROS_DESKTOP_HOST_"
_HOST_SAVED = "OUROBOROS_DESKTOP_ENV_SAVED"
HOST_GLES = "libGLESv2.so.2"  # never shipped: scripts/bundle_linux_gtk.py HOST_LIBRARIES


def host_environment(base=None) -> dict[str, str]:
    """Restore caller GUI/loader values in a copy, never in the running shell.

    The saved state survives source exec but is consumed for host children, so
    server tools and Playwright start with the caller's environment. No global
    swap can race a WebKit helper or another browser-opening thread.
    """
    env = dict(os.environ if base is None else base)
    if env.pop(_HOST_SAVED, None) == "1":
        for key in LINUX_DESKTOP_KEYS:
            saved = env.pop(_HOST_PREFIX + key)  # incomplete custody is an error
            if saved.startswith("1"):
                env[key] = saved[1:]
            elif saved == "":
                env.pop(key, None)
            else:
                raise ValueError(f"Invalid saved desktop environment: {key}")
    return env


def route_gtk_browser(backend, opener) -> None:
    """pywebview 5.4's GTK _blank navigation uses this module-local reference.

    Replace that reference before windows exist; never patch stdlib webbrowser
    or swap the GUI process environment around an external-app launch.
    """
    if os.environ.get(_HOST_SAVED) == "1" and str(getattr(backend, "__name__", "")).endswith('.gtk'):
        from types import SimpleNamespace

        backend.webbrowser = SimpleNamespace(open=opener)


def loopback_origin(url: str):
    """Keep scheme, host and port because another local service is another origin."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.scheme not in ("http", "https") or not host or parsed.username or parsed.password:
            return None
        if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
            return None
        return parsed.scheme, host, parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    except (TypeError, ValueError):
        return None


def handle_permission_request(view, request, *, origin, media_type) -> bool:
    """Resolve every permission explicitly so a later handler cannot broaden it."""
    allowed = False
    try:
        expected = loopback_origin(origin)
        allowed = bool(expected and loopback_origin(view.get_uri()) == expected
                       and isinstance(request, media_type)
                       and request.get_property("is-for-audio-device")
                       and not request.get_property("is-for-video-device"))
        # Display capture exists on newer GTK. Older libraries cannot request it.
        if allowed and request.find_property("is-for-display-device"):
            allowed = not request.get_property("is-for-display-device")
    except Exception:
        allowed = False
        log.debug("Cannot establish microphone permission facts", exc_info=True)
    if allowed:
        request.allow()
    else:
        request.deny()
    return True


def gtk_web_views(window):
    """The GTK backend pywebview selected for ``window`` and its WebKit views, from ``before_show`` on (the native
    widget exists, no page has loaded); ``(None, [])`` under any other backend. No second GTK initialization."""
    gui = getattr(window, "gui", None)
    if not str(getattr(gui, "__name__", "")).endswith(".gtk"):
        return None, []
    views, pending = [], [window.native]
    while pending:
        widget = pending.pop()
        if isinstance(widget, gui.webkit.WebView):
            views.append(widget)
        else:
            pending.extend(getattr(widget, "get_children", lambda: [])())
    return gui, views


def attach_media_permissions(window, origin):
    """Attach before show, when GTK's native widget exists but no page has loaded."""
    if sys.platform != "linux" or not loopback_origin(origin):
        return window
    def before_show():
        try:
            gui, views = gtk_web_views(window)
            if gui is None:
                return
            if not views:
                log.warning("No GTK WebView found for microphone permissions")
                return
            native, signals = window.native, []

            def request_permission(view, request):
                if view.get_toplevel() is not native:  # the renderer's fallback detached the old view
                    request.deny()
                    return True
                return handle_permission_request(view, request, origin=origin,
                                                 media_type=gui.webkit.UserMediaPermissionRequest)

            def destroy(_native):
                for view, signal in signals:
                    if view.handler_is_connected(signal):
                        view.disconnect(signal)
                signals.clear()
                window.events.before_show -= before_show

            native.connect("destroy", destroy)  # before pywebview dispatches its asynchronous closed event
            for view in views:
                signals.append((view, view.connect("permission-request", request_permission)))
        except Exception:
            log.warning("GTK microphone permission handler could not be attached", exc_info=True)

    window.events.before_show += before_show
    return window


def _window_past_the_proxy() -> None:
    """WebKitGTK asks the environment's proxy for 127.0.0.1 too, so behind one the window of a healthy server stays
    empty. This computer's names join the environment's own exceptions; the server and its children inherit them, which
    on Linux hides no other proxy settings (``loopback_http`` says where it would)."""
    from urllib.request import getproxies_environment

    if not {"http", "all"} & set(getproxies_environment()):  # the window opens plain http
        return
    for name, other in (("no_proxy", "NO_PROXY"), ("NO_PROXY", "no_proxy")):  # programs differ in which they read first
        own = [part.strip() for part in (os.environ.get(name) or os.environ.get(other) or "").split(",")]
        if "*" not in own:
            os.environ[name] = ",".join(dict.fromkeys([*filter(None, own), "localhost", "127.0.0.1"]))


def prepare_linux_bundle(bundle_dir) -> None:
    """Restore the shipped GTK resource paths after frozen GI runtime hooks.

    The packaged entry saves caller values before the loader and GI hooks.
    The source handoff inherits the GUI environment and this cwd; server and
    external-app launches use host_environment and their own cwd instead.
    Source installs without a native bundle keep their ordinary backend choice.
    """
    import os
    from pathlib import Path

    _window_past_the_proxy()
    root = Path(bundle_dir) / "linux-gtk"
    if not (root / "manifest.json").is_file():
        return
    if os.environ.get(_HOST_SAVED) != "1":
        for key in LINUX_DESKTOP_KEYS:
            os.environ[_HOST_PREFIX + key] = "1" + os.environ[key] if key in os.environ else ""
        os.environ[_HOST_SAVED] = "1"
    lib = root / "lib/x86_64-linux-gnu"
    paths = {
        "GI_TYPELIB_PATH": lib / "girepository-1.0", "GIO_MODULE_DIR": lib / "gio/modules",
        "GIO_EXTRA_MODULES": lib / "gio/modules", "GSETTINGS_SCHEMA_DIR": root / "share/glib-2.0/schemas",
        "GTK_DATA_PREFIX": root, "GTK_EXE_PREFIX": root, "GTK_PATH": lib / "gtk-3.0",
        "GTK_IM_MODULE_FILE": lib / "gtk-3.0/3.0.0/immodules.cache",
        "GDK_PIXBUF_MODULE_FILE": lib / "gdk-pixbuf-2.0/2.10.0/loaders.cache",
        "GST_PLUGIN_SYSTEM_PATH_1_0": lib / "gstreamer-1.0",
        "GST_PLUGIN_SCANNER": lib / "gstreamer1.0/gstreamer-1.0/gst-plugin-scanner",
    }
    os.environ.update({key: str(path) for key, path in paths.items()})
    share = str(root / "share")
    existing = os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share").split(":")
    os.environ["XDG_DATA_DIRS"] = ":".join([share, *(p for p in existing if p != share)])
    os.environ["PYWEBVIEW_GUI"] = "gtk"
    os.chdir(root)


def require_host_gles() -> None:
    """Refuse the packaged window before GTK starts when this computer's GLES library does not load.

    The shipped libepoxy opens it at the first GLES call and abort()s the
    launcher on failure, which no later handler can turn into the browser
    fallback. GTK and Qt outside the package keep their own answer.
    """
    if os.environ.get(_HOST_SAVED) != "1":
        return
    import ctypes

    try:
        ctypes.CDLL(HOST_GLES)
    except OSError as exc:  # the frozen launcher's ctypes keeps the loader's own reason in __cause__
        raise OSError(f"this computer's {HOST_GLES} does not load: {exc.__cause__ or exc}") from exc


def display_ready(backend) -> tuple[bool, str]:
    """Check GTK's display before creating a window: importing bindings is insufficient.

    Qt keeps the launcher's environment check because probing its display creates
    a QGuiApplication, which can abort the process instead of reporting failure.
    """
    if str(getattr(backend, "__name__", "")).endswith(".gtk"):
        try:
            from gi.repository import Gdk
        except Exception as exc:  # gi vanished between import and probe
            return False, f"GTK backend without gi.repository.Gdk: {type(exc).__name__}: {exc}"
        if Gdk.Display.get_default() is None:
            return False, "GTK backend has no default display (DISPLAY/WAYLAND_DISPLAY is unusable)"
    return True, ""
