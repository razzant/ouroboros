"""Focused tests for macOS remote WKWebView downloads (ouroboros/launcher_remote_download.py)."""

from __future__ import annotations

import ast
import inspect
import os
import pathlib
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

from ouroboros import launcher_remote_download as lrd
from ouroboros.launcher_remote_policy import PROJECT_ENTRY_PATH, RemoteSession

ORIGIN_HTTP = ("http", "127.0.0.1", 18421)
ORIGIN_HTTPS = ("https", "vps.example", 443)


def test_task_result_and_share_blob_url_classification_strictly_scoped():
    # Allowed same-origin task result files, archives, wrap-up, and nested relpaths.
    for url in [
        "http://127.0.0.1:18421/api/tasks/task-1/artifacts/report.md",
        "http://127.0.0.1:18421/api/tasks/task_1.a/artifacts/report.md?relpath=sub%2Freport.md",
        "http://127.0.0.1:18421/api/tasks/task-1/artifacts/out.zip?archive=out",
        "http://127.0.0.1:18421/api/tasks/task-1/artifacts/wrap.md?wrap_up=req-1",
        "http://127.0.0.1:18421/api/tasks/task-1/artifacts/%D0%BE%D1%82%D1%87%D0%B5%D1%82.md",
    ]:
        res = lrd.classify_download_url(ORIGIN_HTTP, url)
        assert res["allow"] is True and res["kind"] == "task_result", (url, res)

    # Allowed same-origin locally generated share blobs.
    blob_http = "blob:http://127.0.0.1:18421/550e8400-e29b-41d4-a716-446655440000"
    assert lrd.parse_blob_origin_key(blob_http) == ORIGIN_HTTP
    assert lrd.classify_download_url(ORIGIN_HTTP, blob_http) == {
        "allow": True,
        "kind": "share_blob",
        "reason": "same_origin_blob",
        "message": "",
    }
    assert lrd.parse_blob_origin_key("blob:https://vps.example/abc-123") == ORIGIN_HTTPS
    assert lrd.parse_blob_origin_key("blob:https://vps.example:443/abc-123") == ORIGIN_HTTPS
    assert lrd.parse_blob_origin_key("blob:http://[::1]:18421/abc-123") == ("http", "::1", 18421)

    # Refused URLs: non-task-result paths, traversal, dotfiles, local Mac port, foreign, blobs, schemes.
    for bad, expected_reason in [
        ("", "empty_url"),
        ("http://127.0.0.1:18421/", "unsupported_download_path"),
        (f"http://127.0.0.1:18421{PROJECT_ENTRY_PATH}?ouro_new_project=1", "unsupported_download_path"),
        ("http://127.0.0.1:18421/api/files/download?path=notes.txt", "unsupported_download_path"),
        ("http://127.0.0.1:18421/api/extensions/weather/export", "unsupported_download_path"),
        ("http://127.0.0.1:18421/api/tasks/task-1/artifacts/.hidden", "unsupported_download_path"),
        ("http://127.0.0.1:18421/api/tasks/task-1/artifacts/..%2Fsecret", "unsupported_download_path"),
        ("http://127.0.0.1:18421/api/tasks/task-1/artifacts/sub/file.txt", "unsupported_download_path"),
        ("http://127.0.0.1:8765/api/tasks/task-1/artifacts/report.md", "foreign_origin"),
        ("https://127.0.0.1:18421/api/tasks/task-1/artifacts/report.md", "foreign_origin"),
        ("https://evil.example/api/tasks/task-1/artifacts/report.md", "foreign_origin"),
        ("http://user:pass@127.0.0.1:18421/api/tasks/task-1/artifacts/report.md", "embedded_credentials"),
        ("blob:http://127.0.0.1:8765/550e8400-e29b-41d4-a716-446655440000", "foreign_blob"),
        ("blob:https://evil.example/550e8400-e29b-41d4-a716-446655440000", "foreign_blob"),
        ("blob:null/550e8400-e29b-41d4-a716-446655440000", "foreign_blob"),
        ("blob://127.0.0.1:18421/abc-123", "foreign_blob"),
        ("blob:http://127.0.0.1:18421/", "foreign_blob"),
        ("blob:http://user:pass@127.0.0.1:18421/abc-123", "foreign_blob"),
        ("file:///etc/passwd", "blocked_file_url"),
        ("data:text/html,<h1>x</h1>", "blocked_scheme"),
        ("javascript:alert(1)", "blocked_scheme"),
    ]:
        out = lrd.classify_download_url(ORIGIN_HTTP, bad)
        assert out["allow"] is False and out["reason"] == expected_reason, (bad, out)


def test_filename_sanitization_and_content_disposition_parsing():
    assert lrd.sanitize_download_filename("report.pdf") == "report.pdf"
    assert lrd.sanitize_download_filename("Кириллица отчет.md") == "Кириллица отчет.md"
    assert lrd.sanitize_download_filename("../../../etc/passwd") == "passwd"
    assert lrd.sanitize_download_filename(r"C:\Temp\nested\archive.zip") == "archive.zip"
    assert lrd.sanitize_download_filename(".env") == "env"
    assert lrd.sanitize_download_filename("...") == "download"
    assert lrd.sanitize_download_filename("a:b/c:d.txt") == "c_d.txt"
    assert lrd.sanitize_download_filename("evil\u202efdp.command") == "evilfdp.command"
    assert lrd.sanitize_download_filename("nul\x00byte\r\n.txt") == "nulbyte.txt"
    assert lrd.sanitize_download_filename("") == "download"
    long_name = lrd.sanitize_download_filename("a" * 300 + ".json")
    assert len(long_name) <= 180 and long_name.endswith(".json")

    assert lrd.is_attachment_disposition({"Content-Disposition": 'attachment; filename="a.zip"'}) is True
    assert lrd.is_attachment_disposition({"content-disposition": "ATTACHMENT; filename*=utf-8''a.zip"}) is True
    assert lrd.is_attachment_disposition({"Content-Disposition": 'inline; filename="attachment.pdf"'}) is False
    assert lrd.is_attachment_disposition(None) is False


def test_validate_destination_path_never_unlinks_or_overwrites_existing_entries():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)

        fresh = root / "fresh.txt"
        res_fresh = lrd.validate_download_destination_path(str(fresh))
        assert res_fresh["ok"] is True and not fresh.exists()

        existing = root / "existing.txt"
        existing.write_text("precious-content", encoding="utf-8")
        res_existing = lrd.validate_download_destination_path(str(existing))
        assert res_existing["ok"] is False and res_existing["reason"] == "already_exists"
        assert "Choose a new filename" in res_existing["error"]
        assert existing.read_text(encoding="utf-8") == "precious-content"

        dangling = root / "dangling.link"
        os.symlink(str(root / "missing-target"), dangling)
        res_link = lrd.validate_download_destination_path(str(dangling))
        assert res_link["ok"] is False and res_link["reason"] == "already_exists"
        assert "Choose a new filename" in res_link["error"]
        assert os.path.lexists(dangling) and os.path.islink(dangling)

        subdir = root / "folder"
        subdir.mkdir()
        res_dir = lrd.validate_download_destination_path(str(subdir))
        assert res_dir["ok"] is False and res_dir["reason"] == "already_exists"
        assert "Choose a new filename" in res_dir["error"]
        assert subdir.is_dir()


class _FakeURL:
    def __init__(self, text: str, *, file_path: str = ""):
        self._text = text
        self._file_path = file_path

    def absoluteString(self):
        return self._text

    def isFileURL(self):
        return bool(self._file_path)

    def path(self):
        return self._file_path


class _FakeNSObject:
    @classmethod
    def alloc(cls):
        return cls()

    def init(self):
        return self

    def __init_subclass__(cls, **_kw):
        super().__init_subclass__()


def _make_sec_origin(proto: str, host: str, port: int):
    return SimpleNamespace(protocol=lambda: proto, host=lambda: host, port=lambda: port)


def _make_frame(*, main: bool = True, webview: Any = None, proto: str = "http", host: str = "127.0.0.1", port: int = 18421, url: str = ""):
    sec = _make_sec_origin(proto, host, port) if proto else None
    req = SimpleNamespace(URL=lambda: _FakeURL(url)) if url else None
    return SimpleNamespace(
        isMainFrame=lambda: main,
        webView=lambda: webview,
        securityOrigin=lambda: sec,
        request=lambda: req,
    )


class _FakeDownload:
    def __init__(
        self,
        url: str,
        *,
        webview: Any = None,
        user_initiated: bool = True,
        originating_frame: Any = None,
        selectors: set[str] | None = None,
    ):
        self._url = _FakeURL(url)
        self._webview = webview
        self._user_initiated = user_initiated
        self._originating_frame = originating_frame
        self._selectors = selectors
        self.delegate = None
        self.cancelled = 0

    def respondsToSelector_(self, sel: str) -> bool:
        if self._selectors is None:
            return True
        return sel in self._selectors

    def webView(self):
        return self._webview

    def isUserInitiated(self) -> bool:
        return self._user_initiated

    def originatingFrame(self):
        return self._originating_frame

    def originalRequest(self):
        return SimpleNamespace(URL=lambda: self._url)

    def setDelegate_(self, delegate):
        self.delegate = delegate

    def cancel_(self, cb):
        self.cancelled += 1
        if callable(cb):
            cb(None)


def test_native_wkdownload_evidence_enforces_user_initiation_and_originating_frame():
    wv = object()
    other_wv = object()
    url = "http://127.0.0.1:18421/api/tasks/t1/artifacts/report.md"
    good_frame = _make_frame(main=True, webview=wv, proto="http", host="127.0.0.1", port=18421, url="http://127.0.0.1:18421/")

    # Valid user-initiated main-frame download from elected webview and matching origin.
    ok_dl = _FakeDownload(url, webview=wv, user_initiated=True, originating_frame=good_frame)
    assert lrd.verify_native_download_evidence(ok_dl, expected_webview=wv, allowed_origin_key=ORIGIN_HTTP)["ok"] is True

    # Non-user-initiated (script/unsolicited) MUST fail closed with visible reason.
    script_dl = _FakeDownload(url, webview=wv, user_initiated=False, originating_frame=good_frame)
    res_script = lrd.verify_native_download_evidence(script_dl, expected_webview=wv, allowed_origin_key=ORIGIN_HTTP)
    assert res_script["ok"] is False and res_script["reason"] == "not_user_initiated" and res_script["message"]

    # Missing macOS 15.2 selectors MUST fail closed with visible reason.
    old_os_dl = _FakeDownload(url, webview=wv, user_initiated=True, originating_frame=good_frame, selectors={"webView", "originalRequest"})
    res_old = lrd.verify_native_download_evidence(old_os_dl, expected_webview=wv, allowed_origin_key=ORIGIN_HTTP)
    assert res_old["ok"] is False and res_old["reason"] == "user_initiation_unverifiable" and res_old["message"]

    no_frame_sel_dl = _FakeDownload(url, webview=wv, user_initiated=True, originating_frame=good_frame, selectors={"webView", "isUserInitiated"})
    res_no_frame_sel = lrd.verify_native_download_evidence(no_frame_sel_dl, expected_webview=wv, allowed_origin_key=ORIGIN_HTTP)
    assert res_no_frame_sel["ok"] is False and res_no_frame_sel["reason"] == "originating_frame_unverifiable"

    # Missing originatingFrame, subframe, foreign origin, and wrong webView MUST fail closed.
    assert lrd.verify_native_download_evidence(
        _FakeDownload(url, webview=wv, user_initiated=True, originating_frame=None),
        expected_webview=wv, allowed_origin_key=ORIGIN_HTTP,
    )["reason"] == "missing_originating_frame"

    subframe = _make_frame(main=False, webview=wv, proto="http", host="127.0.0.1", port=18421)
    assert lrd.verify_native_download_evidence(
        _FakeDownload(url, webview=wv, user_initiated=True, originating_frame=subframe),
        expected_webview=wv, allowed_origin_key=ORIGIN_HTTP,
    )["reason"] == "subframe_download_blocked"

    foreign_frame = _make_frame(main=True, webview=wv, proto="https", host="evil.example", port=443)
    assert lrd.verify_native_download_evidence(
        _FakeDownload(url, webview=wv, user_initiated=True, originating_frame=foreign_frame),
        expected_webview=wv, allowed_origin_key=ORIGIN_HTTP,
    )["reason"] == "originating_frame_origin_mismatch"

    assert lrd.verify_native_download_evidence(
        _FakeDownload(url, webview=other_wv, user_initiated=True, originating_frame=good_frame),
        expected_webview=wv, allowed_origin_key=ORIGIN_HTTP,
    )["reason"] == "webview_mismatch"

    # supports_verified_wk_download checks macOS 15.2 selectors via instancesRespondToSelector_.
    old_wk = SimpleNamespace(WKDownload=SimpleNamespace(instancesRespondToSelector_=lambda s: False))
    new_wk = SimpleNamespace(WKDownload=SimpleNamespace(instancesRespondToSelector_=lambda s: s in ("isUserInitiated", "originatingFrame")))
    assert lrd.supports_verified_wk_download(old_wk) is False
    assert lrd.supports_verified_wk_download(new_wk) is True


def _install_fake_cocoa(panel_factory, *, supports_15_2: bool = True):
    class FakeWKDownload:
        @classmethod
        def instancesRespondToSelector_(cls, sel: str) -> bool:
            return supports_15_2 and sel in ("isUserInitiated", "originatingFrame")

    fake_mods = {
        "AppKit": SimpleNamespace(
            NSSavePanel=SimpleNamespace(savePanel=panel_factory),
            NSModalResponseOK=1,
        ),
        "Foundation": SimpleNamespace(
            NSObject=_FakeNSObject,
            NSURLSessionAuthChallengePerformDefaultHandling=1,
            NSURLSessionAuthChallengeRejectProtectionSpace=3,
        ),
        "WebKit": SimpleNamespace(WKDownload=FakeWKDownload),
        "objc": SimpleNamespace(error=RuntimeError, protocolNamed=lambda n: n, python_method=lambda fn: fn),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_classes = dict(lrd._download_classes)
    sys.modules.update(fake_mods)
    lrd._download_classes.clear()
    return saved, saved_classes


def _restore_fake_cocoa(saved, saved_classes):
    lrd._download_classes.clear()
    lrd._download_classes.update(saved_classes)
    for k, old in saved.items():
        if old is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = old


def _make_action(url: str, *, should_download: bool, main: bool = True, source_frame: Any = None):
    return SimpleNamespace(
        shouldPerformDownload=lambda: should_download,
        targetFrame=lambda: SimpleNamespace(isMainFrame=lambda: main),
        sourceFrame=lambda: source_frame,
        request=lambda: SimpleNamespace(URL=lambda: _FakeURL(url)),
    )


def _make_nav_response(url: str, *, status: int = 200, main: bool = True, can_show: bool = True, headers=None):
    resp = SimpleNamespace(
        URL=lambda: _FakeURL(url),
        statusCode=lambda: status,
        allHeaderFields=lambda: headers or {},
    )
    return SimpleNamespace(
        isForMainFrame=lambda: main,
        canShowMIMEType=lambda: can_show,
        response=lambda: resp,
    )


def test_modeless_save_chooser_no_overwrite_user_vs_non_user_and_session_switch_isolation():
    panels: list[Any] = []

    class FakeModelessSavePanel:
        def __init__(self):
            self.name = ""
            self.message = ""
            self.run_modal_called = 0
            self.sheet_called = 0
            self.modeless_cb = None
            self.chosen_url = None
            self.cancel_calls = 0
            panels.append(self)

        def setNameFieldStringValue_(self, value):
            self.name = str(value)

        def setCanCreateDirectories_(self, _flag):
            pass

        def setAllowsOtherFileTypes_(self, _flag):
            pass

        def setMessage_(self, msg):
            self.message = str(msg)

        def runModal(self):
            self.run_modal_called += 1
            return 0

        def beginSheetModalForWindow_completionHandler_(self, _w, _cb):
            self.sheet_called += 1

        def beginWithCompletionHandler_(self, cb):
            self.modeless_cb = cb

        def URL(self):
            return self.chosen_url

        def cancel_(self, _sender):
            self.cancel_calls += 1

    saved, saved_classes = _install_fake_cocoa(FakeModelessSavePanel)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            wv1 = object()
            wv2 = object()
            s1 = RemoteSession(
                token=1,
                origin="http://127.0.0.1:18421",
                origin_key=ORIGIN_HTTP,
                host="127.0.0.1:18421",
                entry_url="http://127.0.0.1:18421/",
                active=True,
                phase="connected",
                filter_installed=True,
                webview=wv1,
            )
            current_session = [s1]
            statuses: list[tuple[int, str, str]] = []
            now = [100.0]
            mgr = lrd.RemoteDownloadManager(
                get_session=lambda: current_session[0],
                on_status=lambda sess, text, tone: statuses.append((sess.token, text, tone)),
                clock=lambda: now[0],
            )
            frame1 = _make_frame(main=True, webview=wv1, proto="http", host="127.0.0.1", port=18421, url="http://127.0.0.1:18421/")
            artifact_url = "http://127.0.0.1:18421/api/tasks/t1/artifacts/report.md"

            # 1. Non-user-initiated download (even with shouldPerformDownload or attachment response!)
            #    is rejected at attach_download BEFORE any Save chooser is ever shown.
            assert mgr.decide_navigation_action(s1, wv1, _make_action(artifact_url, should_download=True, source_frame=frame1)) == 2
            script_dl = _FakeDownload(artifact_url, webview=wv1, user_initiated=False, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, script_dl) is False
            assert script_dl.cancelled == 1 and panels == []
            assert statuses[-1] == (1, "Blocked download that was not started by a direct user action.", "warn")
            assert mgr.is_busy is False

            # Unsolicited attachment response on non-task-result URL is blocked at response policy.
            assert mgr.decide_navigation_response(
                s1, wv1, _make_nav_response("http://127.0.0.1:18421/api/files/download?path=x", can_show=False)
            ) == lrd.WK_NAV_RESPONSE_CANCEL

            # 2. User-initiated task result file -> modeless chooser opens (never runModal, never sheet!).
            assert mgr.decide_navigation_action(s1, wv1, _make_action(artifact_url, should_download=True, source_frame=frame1)) == 2
            dl1 = _FakeDownload(artifact_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl1) is True
            dest1: list[Any] = []
            http_resp = SimpleNamespace(URL=lambda: _FakeURL(artifact_url), statusCode=lambda: 200)
            dl1.delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl1, http_resp, "../report.md", dest1.append
            )
            assert len(panels) == 1
            p1 = panels[-1]
            assert p1.run_modal_called == 0 and p1.sheet_called == 0 and callable(p1.modeless_cb)
            assert p1.name == "report.md" and "http://127.0.0.1:18421" in p1.message
            assert mgr.has_open_chooser is True

            # Choosing an EXISTING file MUST NOT unlink/overwrite it; visibly says 'Choose a new filename.' & cancels.
            existing = root / "existing-report.md"
            existing.write_text("do-not-destroy", encoding="utf-8")
            p1.chosen_url = _FakeURL(f"file://{existing}", file_path=str(existing))
            p1.modeless_cb(1)
            assert dest1 == [None]
            assert existing.read_text(encoding="utf-8") == "do-not-destroy"
            assert statuses[-1] == (1, "Choose a new filename.", "warn")
            assert mgr.is_busy is False

            # Choosing an EXISTING dangling symlink MUST NOT unlink it either.
            dangling = root / "dangling-report.md"
            os.symlink(str(root / "nowhere"), dangling)
            dl1b = _FakeDownload(artifact_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl1b) is True
            dest1b: list[Any] = []
            dl1b.delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl1b, http_resp, "report.md", dest1b.append
            )
            p1b = panels[-1]
            p1b.chosen_url = _FakeURL(f"file://{dangling}", file_path=str(dangling))
            p1b.modeless_cb(1)
            assert dest1b == [None] and os.path.islink(dangling)
            assert statuses[-1] == (1, "Choose a new filename.", "warn")

            # Choosing a fresh non-existent path succeeds cleanly (no auto-open).
            dl1c = _FakeDownload(artifact_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl1c) is True
            dest1c: list[Any] = []
            dl1c.delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl1c, http_resp, "report.md", dest1c.append
            )
            fresh = root / "fresh-report.md"
            p1c = panels[-1]
            p1c.chosen_url = _FakeURL(f"file://{fresh}", file_path=str(fresh))
            p1c.modeless_cb(1)
            assert len(dest1c) == 1 and dest1c[0] is p1c.chosen_url
            dl1c.delegate.downloadDidFinish_(dl1c)
            assert statuses[-1] == (1, "Saved fresh-report.md.", "meta")
            assert mgr.is_busy is False

            # 3. Pre-made same-origin Share blob (user click) + Cancel leaves everything clean.
            blob_url = "blob:http://127.0.0.1:18421/share-card-uuid"
            assert mgr.decide_navigation_action(s1, wv1, _make_action(blob_url, should_download=True, source_frame=frame1)) == 2
            dl_blob = _FakeDownload(blob_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl_blob) is True
            dest_blob: list[Any] = []
            dl_blob.delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl_blob, SimpleNamespace(URL=lambda: _FakeURL(blob_url)), "share-card.png", dest_blob.append
            )
            panels[-1].modeless_cb(0)  # Cancel
            assert dest_blob == [None]
            assert statuses[-1] == (1, "Save cancelled.", "meta")
            assert mgr.is_busy is False

            # 4. Cross-origin redirect, non-task-result redirect, credential challenge, and HTTP 404 fail closed.
            dl_sec = _FakeDownload(artifact_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl_sec) is True
            auth_out: list[tuple[int, Any]] = []
            dl_sec.delegate.download_didReceiveAuthenticationChallenge_completionHandler_(
                dl_sec,
                SimpleNamespace(protectionSpace=lambda: SimpleNamespace(authenticationMethod=lambda: "NSURLAuthenticationMethodServerTrust")),
                lambda d, c: auth_out.append((d, c)),
            )
            dl_sec.delegate.download_didReceiveAuthenticationChallenge_completionHandler_(
                dl_sec,
                SimpleNamespace(protectionSpace=lambda: SimpleNamespace(authenticationMethod=lambda: "NSURLAuthenticationMethodHTTPBasic")),
                lambda d, c: auth_out.append((d, c)),
            )
            assert auth_out == [(1, None), (3, None)]
            redir_out: list[int] = []
            dl_sec.delegate.download_willPerformHTTPRedirection_newRequest_decisionHandler_(
                dl_sec, http_resp, SimpleNamespace(URL=lambda: _FakeURL("https://evil.example/api/tasks/t1/artifacts/x")), redir_out.append
            )
            assert redir_out == [lrd.WK_DOWNLOAD_REDIRECT_CANCEL] and mgr.is_busy is False

            dl_404 = _FakeDownload(artifact_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl_404) is True
            dest_404: list[Any] = []
            panel_count_before = len(panels)
            dl_404.delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl_404, SimpleNamespace(URL=lambda: _FakeURL(artifact_url), statusCode=lambda: 404), "missing.md", dest_404.append
            )
            assert dest_404 == [None] and len(panels) == panel_count_before
            assert statuses[-1] == (1, "Download failed (HTTP 404).", "error")

            # 5. Modeless chooser under hide (<- This Mac) and session switch (teardown + Session 2):
            #    old panel and old WKDownload callbacks CANNOT interfere with Session 2!
            dl_old = _FakeDownload(artifact_url, webview=wv1, user_initiated=True, originating_frame=frame1)
            assert mgr.attach_download(s1, wv1, dl_old) is True
            old_delegate = dl_old.delegate
            dest_old: list[Any] = []
            old_delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl_old, http_resp, "old.md", dest_old.append
            )
            old_panel = panels[-1]
            old_panel.chosen_url = _FakeURL(f"file://{root / 'stale.md'}", file_path=str(root / "stale.md"))

            # Switching sessions calls teardown(), dismissing old_panel and cancelling dl_old immediately.
            mgr.teardown()
            assert old_panel.cancel_calls == 1 and dl_old.cancelled == 1 and dest_old == [None]

            s2 = RemoteSession(
                token=2,
                origin="https://vps.example",
                origin_key=ORIGIN_HTTPS,
                host="vps.example",
                entry_url="https://vps.example/",
                active=True,
                phase="connected",
                filter_installed=True,
                webview=wv2,
            )
            current_session[0] = s2
            frame2 = _make_frame(main=True, webview=wv2, proto="https", host="vps.example", port=443, url="https://vps.example/")
            url2 = "https://vps.example/api/tasks/t2/artifacts/new.md"
            dl_new = _FakeDownload(url2, webview=wv2, user_initiated=True, originating_frame=frame2)
            assert mgr.attach_download(s2, wv2, dl_new) is True

            # Stale callbacks from Session 1's panel AND Session 1's download must be complete no-ops!
            status_count = len(statuses)
            old_panel.modeless_cb(1)
            old_delegate.downloadDidFinish_(dl_old)
            old_delegate.download_didFailWithError_resumeData_(
                dl_old, SimpleNamespace(code=lambda: -1005, localizedDescription=lambda: "stale error"), None
            )
            assert dest_old == [None]
            assert len(statuses) == status_count
            assert mgr.is_busy is True

            # Hide (<- This Mac) dismisses pending chooser cleanly without leaving Session 2 busy.
            dest_new: list[Any] = []
            dl_new.delegate.download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(
                dl_new, SimpleNamespace(URL=lambda: _FakeURL(url2), statusCode=lambda: 200), "new.md", dest_new.append
            )
            p_new = panels[-1]
            s2.active = False
            mgr.dismiss_pending_chooser()
            assert p_new.cancel_calls == 1 and dl_new.cancelled == 1 and dest_new == [None] and mgr.is_busy is False
            p_new.modeless_cb(1)  # Late OK callback after hide is ignored!
            assert dest_new == [None]
    finally:
        _restore_fake_cocoa(saved, saved_classes)


def test_reuses_wk_completion_binder_without_duplicating_block_copy():
    calls: list[tuple[tuple[bytes, ...], Any]] = []

    def fake_binder(fn, types):
        calls.append((types, fn))
        return fn

    def plain(x):
        return x

    assert lrd._wrap_wk_completion(plain, (b"@",), binder=fake_binder) is plain
    assert calls == []

    signed = SimpleNamespace(__block_signature__=b"v@?@")
    assert lrd._wrap_wk_completion(signed, (b"@",), binder=fake_binder) is signed
    assert calls == []

    unsigned = SimpleNamespace(__block_signature__=None)
    assert lrd._wrap_wk_completion(unsigned, (b"@",), binder=fake_binder) is unsigned
    assert calls == [((b"@",), unsigned)]

    # Default path lazily imports launcher_remote_view._wk_completion.
    from ouroboros import launcher_remote_view as lrv

    orig = lrv._wk_completion
    lazy_calls: list[tuple[tuple[bytes, ...], Any]] = []
    try:
        lrv._wk_completion = lambda fn, types: (lazy_calls.append((types, fn)) or fn)  # type: ignore[assignment]
        assert lrd._wrap_wk_completion(unsigned, (b"q", b"@")) is unsigned
        assert lazy_calls == [((b"q", b"@"), unsigned)]
    finally:
        lrv._wk_completion = orig


def test_static_invariants_modeless_no_unlink_no_block_copy_dup_no_bridge_no_auto_open():
    source = inspect.getsource(lrd)
    tree = ast.parse(source)

    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint({"AppKit", "Foundation", "WebKit", "objc", "Cocoa", "PyObjCTools"})

    # Collect every referenced identifier, attribute, and non-docstring string literal in code.
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                docstrings.add(id(node.body[0].value))

    code_symbols: set[str] = set()
    code_strings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            code_symbols.add(node.id)
        elif isinstance(node, ast.Attribute):
            code_symbols.add(node.attr)
        elif isinstance(node, ast.FunctionDef):
            code_symbols.add(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            code_strings.append(node.value)

    assert "beginWithCompletionHandler_" in code_symbols
    for forbidden in (
        "runModal",
        "beginSheetModalForWindow_completionHandler_",
        "_Block_copy",
        "loadBundleFunctions",
        "unlink",
        "remove",
        "rmtree",
        "replaceItemAtURL_withItemAtURL_backupItemName_options_resultingItemURL_error_",
        "NSWorkspace",
        "open_path_external",
        "webbrowser",
        "WKScriptMessageHandler",
        "addUserScript_",
        "addScriptMessageHandler_name_",
    ):
        assert forbidden not in code_symbols, f"Forbidden symbol {forbidden!r} referenced in launcher_remote_download.py"
        assert all(forbidden not in s for s in code_strings), f"Forbidden literal {forbidden!r} in launcher_remote_download.py"
