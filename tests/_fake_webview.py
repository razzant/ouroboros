"""Fake pywebview for launcher tests; the real package is not required."""
import sys
import types


def _install_fake_webview(monkeypatch, *, init_raises,
                          backend_module="webview.platforms.gtk",
                          renderer="webkit2"):
    """Install a fake ``webview`` + ``webview.guilib`` into sys.modules.

    The real ``guilib.initialize()`` RETURNS the chosen backend MODULE — the
    module's ``__name__`` identifies the toolkit (webview.platforms.gtk),
    while ``renderer`` names the web ENGINE and is version-drifting (round
    c11: pinned 5.4 says 'gtkwebkit2', other versions say 'webkit2'), so the
    probe keys on module identity and the fake models the representative
    engine-only renderer value."""
    fake_webview = types.ModuleType("webview")
    fake_guilib = types.ModuleType("webview.guilib")
    fake_backend = types.ModuleType(backend_module)
    fake_backend.renderer = renderer
    calls = []

    def initialize(*args, **kwargs):
        calls.append((args, kwargs))
        if init_raises is not None:
            raise init_raises
        return fake_backend

    fake_guilib.initialize = initialize
    fake_webview.guilib = fake_guilib
    monkeypatch.setitem(sys.modules, "webview", fake_webview)
    monkeypatch.setitem(sys.modules, "webview.guilib", fake_guilib)
    return calls
