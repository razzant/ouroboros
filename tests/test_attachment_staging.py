"""First-class attachment access (v6.52.0, P1).

Covers the shared staging substrate (stage_task_attachments), its secret-skip /
bound behavior, the READY artifact_store manifest lines, native image-block
injection via build_user_content, the collect_task_artifact_records exclusion of
staged inputs, and the desktop chat reroute.

Parallel-safe: every test isolates state under tmp_path; no shared global state.
"""

from __future__ import annotations

import base64
import json
import pathlib
import queue

import pytest
from tests.conversation_carrier_support import _FakeChatAgent, carried_turn


# A 1x1 transparent PNG.
_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _drive(tmp_path):
    drive = tmp_path / "data"
    drive.mkdir(parents=True, exist_ok=True)
    return drive


def _attach_dir(drive, task_id):
    return drive / "task_results" / "artifacts" / task_id / "attachments"


class TestStageTaskAttachments:
    def test_cyber_owner_attachment_can_stage_credential_named_source(self, tmp_path, monkeypatch):
        from ouroboros.artifacts import stage_task_attachments
        from ouroboros.runtime_mode_policy import _RUNTIME_MODE_RANK

        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
        monkeypatch.setitem(_RUNTIME_MODE_RANK, "cyber_pro", 3)
        monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: tmp_path))
        drive = _drive(tmp_path)
        src = tmp_path / ".ssh" / "id_rsa"
        src.parent.mkdir()
        src.write_text("owner key", encoding="utf-8")

        manifest = stage_task_attachments(drive, "cyber-task", [{"path": str(src)}])

        assert manifest[0]["status"] == "staged"
        staged = _attach_dir(drive, "cyber-task") / manifest[0]["relpath"].split("/", 1)[1]
        assert staged.read_text(encoding="utf-8") == "owner key"

    def test_stages_into_artifact_store(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        src = tmp_path / "report.txt"
        src.write_text("hello", encoding="utf-8")

        manifest = stage_task_attachments(drive, "task01", [{"path": str(src), "label": "Report"}])

        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["ordinal"] == 0
        assert entry["status"] == "staged"
        assert entry["reason"] == ""
        assert entry["root"] == "artifact_store"
        assert entry["relpath"].startswith("attachments/")
        assert entry["label"] == "Report"
        assert entry["is_image"] is False
        staged = _attach_dir(drive, "task01") / entry["relpath"].split("/", 1)[1]
        assert staged.is_file()
        assert staged.read_text(encoding="utf-8") == "hello"

    def test_child_drive_and_shared_drive_both_work(self, tmp_path):
        """The relpath is identical regardless of which drive it is staged into;
        the caller resolves it against task['drive_root'] at read time."""
        from ouroboros.artifacts import stage_task_attachments

        src = tmp_path / "data.csv"
        src.write_text("a,b\n1,2\n", encoding="utf-8")

        shared = _drive(tmp_path)
        child = tmp_path / "child_drive"
        child.mkdir()

        m_shared = stage_task_attachments(shared, "tshared", [{"path": str(src)}])
        m_child = stage_task_attachments(child, "tchild", [{"path": str(src)}])

        assert m_shared and m_child
        assert m_shared[0]["relpath"].startswith("attachments/")
        assert m_child[0]["relpath"].startswith("attachments/")
        # Each landed in its OWN drive's artifact store.
        assert (_attach_dir(shared, "tshared") / m_shared[0]["relpath"].split("/", 1)[1]).is_file()
        assert (_attach_dir(child, "tchild") / m_child[0]["relpath"].split("/", 1)[1]).is_file()

    def test_manifest_has_no_bare_absolute_path(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        src = tmp_path / "doc.md"
        src.write_text("x", encoding="utf-8")

        manifest = stage_task_attachments(drive, "task02", [{"path": str(src), "label": "Doc"}])
        entry = manifest[0]
        # No manifest field leaks the absolute source path.
        for value in entry.values():
            assert str(src) != str(value)
        assert "/" not in entry["relpath"].split("/", 1)[1]  # single attachments/ component

    def test_ordinary_credential_named_source_is_staged(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        good = tmp_path / "ok.txt"
        good.write_text("fine", encoding="utf-8")
        secret = tmp_path / "credentials.json"
        secret.write_text("{\"token\": \"x\"}", encoding="utf-8")

        manifest = stage_task_attachments(
            drive, "task03", [{"path": str(secret)}, {"path": str(good)}]
        )
        labels = {m["label"] for m in manifest if m["status"] == "staged"}
        assert "ok.txt" in labels
        assert "credentials.json" in labels
        assert len(manifest) == 2
        assert manifest[0]["status"] == "staged"
        assert pathlib.Path(manifest[0]["abs_path"]).read_bytes() == secret.read_bytes()
        assert manifest[0]["ordinal"] == 0

    def test_secret_source_skipped_ssh_dir(self, tmp_path, monkeypatch):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: tmp_path))
        ssh = tmp_path / ".ssh"
        ssh.mkdir()
        key = ssh / "id_rsa"
        key.write_text("PRIVATE", encoding="utf-8")

        manifest = stage_task_attachments(drive, "task04", [{"path": str(key)}])
        # #447 G10: the rejection row names the exact rule that fired.
        assert manifest == [{
            "ordinal": 0,
            "status": "rejected",
            "reason": "secret_source",
            "label": "id_rsa",
            "rule": "path is hidden or credential-like (owner credential location)",
        }]

    def test_image_source_marked_is_image(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        img = tmp_path / "pic.png"
        img.write_bytes(_PNG_BYTES)

        manifest = stage_task_attachments(drive, "task05", [{"path": str(img)}])
        assert len(manifest) == 1
        assert manifest[0]["is_image"] is True
        assert manifest[0]["mime"] == "image/png"

    def test_the_bytes_not_the_extension_make_an_image(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        page, clip, vector = tmp_path / "page.png", tmp_path / "clip.mp4", tmp_path / "logo.svg"
        page.write_bytes(b"<html><script>x</script></html>")
        clip.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 28)
        vector.write_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'/>")
        manifest = stage_task_attachments(drive, "task05b", [{"path": str(path)} for path in (page, clip, vector)])
        assert [(row["is_image"], row["mime"]) for row in manifest] == [
            (False, "application/octet-stream"), (True, "image/jpeg"), (False, "image/svg+xml")]

    def test_missing_and_nonfile_skipped(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        adir = tmp_path / "adir"
        adir.mkdir()
        manifest = stage_task_attachments(
            drive, "task06", [{"path": str(tmp_path / "nope.txt")}, {"path": str(adir)}]
        )
        assert [row["reason"] for row in manifest] == ["source_missing", "source_not_file"]
        assert [row["ordinal"] for row in manifest] == [0, 1]

    def test_large_file_is_captured_with_digest(self, tmp_path):
        import ouroboros.artifacts as art

        source = tmp_path / "large.bin"
        with source.open("wb") as handle:
            handle.seek(51 * 1024 * 1024)
            handle.write(b"last")
        manifest = art.stage_task_attachments(_drive(tmp_path), "large", [{"path": str(source)}])
        assert manifest[0]["status"] == "staged"
        assert manifest[0]["size"] == source.stat().st_size
        assert manifest[0]["sha256"] == art.stream_artifact_file(source)["sha256"]

    def test_count_bound_applies_only_to_inline_projection(self, tmp_path, monkeypatch):
        import ouroboros.artifacts as art

        drive = _drive(tmp_path)
        monkeypatch.setattr(art, "_MAX_STAGED_ATTACHMENTS", 2)
        items = []
        for i in range(5):
            source = tmp_path / f"f{i}.txt"
            source.write_text(str(i), encoding="utf-8")
            items.append({"path": str(source)})
        manifest = art.stage_task_attachments(drive, "many", items)
        assert len(manifest) == 5
        assert all(row["status"] == "staged" for row in manifest)
        authority = art.attachment_manifest_projection(drive, "many", manifest)
        assert len(authority["attachment_manifest"]) == 2
        assert authority["attachment_manifest_ref"]["count"] == 5
        assert art.resolve_attachment_manifest(drive, "many", authority) == manifest

    def test_copy_failure_is_a_typed_row(self, tmp_path, monkeypatch):
        import ouroboros.artifacts as art

        drive = _drive(tmp_path)
        source = tmp_path / "copy-me.txt"
        source.write_text("payload", encoding="utf-8")
        monkeypatch.setattr(
            art,
            "copy_artifact_file",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
        )

        manifest = art.stage_task_attachments(drive, "copy-fail", [{"path": str(source)}])

        assert manifest == [{
            "ordinal": 0,
            "status": "rejected",
            "reason": "copy_failed",
            "label": "copy-me.txt",
        }]

    def test_retry_reuses_staged_file_without_duplicate(self, tmp_path):
        from ouroboros.artifacts import remove_staged_attachments, stage_task_attachments

        drive = _drive(tmp_path)
        source = tmp_path / "same.txt"
        source.write_text("same bytes", encoding="utf-8")
        first = stage_task_attachments(drive, "retry-stage", [{"path": str(source)}])
        second = stage_task_attachments(drive, "retry-stage", [{"path": str(source)}])

        assert first[0]["relpath"] == second[0]["relpath"]
        assert len(list(_attach_dir(drive, "retry-stage").iterdir())) == 1
        # Rejecting/cancelling the repeated call cannot unlink the already
        # admitted file owned by the first call.
        assert remove_staged_attachments(second) == 0
        assert pathlib.Path(first[0]["abs_path"]).is_file()
        assert not any(key.startswith("_") for row in second for key in row)
        assert remove_staged_attachments(first) == 1

    def test_changed_source_versions_never_overwrite_prior_delivery(self, tmp_path):
        from ouroboros.artifacts import remove_staged_attachments, stage_task_attachments

        drive = _drive(tmp_path)
        source = tmp_path / "mutable.txt"
        source.write_text("version one", encoding="utf-8")
        first = stage_task_attachments(drive, "versioned-stage", [{"path": str(source)}])
        first_path = pathlib.Path(first[0]["abs_path"])
        source.write_text("version two", encoding="utf-8")
        second = stage_task_attachments(drive, "versioned-stage", [{"path": str(source)}])
        second_path = pathlib.Path(second[0]["abs_path"])
        assert second_path != first_path
        assert second_path.read_text(encoding="utf-8") == "version two"

        source.write_text("version three", encoding="utf-8")
        third = stage_task_attachments(drive, "versioned-stage", [{"path": str(source)}])
        third_path = pathlib.Path(third[0]["abs_path"])
        assert third_path != second_path
        assert second_path.read_text(encoding="utf-8") == "version two"
        assert third_path.read_text(encoding="utf-8") == "version three"

        assert remove_staged_attachments(third) == 1
        assert second_path.read_text(encoding="utf-8") == "version two"

    def test_distinct_sources_no_clobber(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments

        drive = _drive(tmp_path)
        d1 = tmp_path / "a"
        d2 = tmp_path / "b"
        d1.mkdir()
        d2.mkdir()
        (d1 / "same.txt").write_text("one", encoding="utf-8")
        (d2 / "same.txt").write_text("two", encoding="utf-8")

        manifest = stage_task_attachments(
            drive, "task09", [{"path": str(d1 / "same.txt")}, {"path": str(d2 / "same.txt")}]
        )
        assert len(manifest) == 2
        rels = {m["relpath"] for m in manifest}
        assert len(rels) == 2  # distinct destinations

    @pytest.mark.parametrize("memory_mode", ["shared", "forked"])
    def test_inherited_inputs_materialize_in_child_artifact_store(
        self, tmp_path, memory_mode,
    ):
        from ouroboros.artifacts import (
            materialize_inherited_attachment_manifest,
            stage_task_attachments,
        )
        from ouroboros.tools.core import _read_file
        from ouroboros.tools.registry import ToolContext

        parent_drive = _drive(tmp_path)
        source = tmp_path / "authority.txt"
        source.write_text("inherited-readable", encoding="utf-8")
        parent_manifest = stage_task_attachments(
            parent_drive, "parent-task", [{"path": str(source), "label": "authority"}],
        )
        child_drive = (
            parent_drive if memory_mode == "shared" else tmp_path / "forked-child"
        )
        child_drive.mkdir(parents=True, exist_ok=True)

        child_manifest, error = materialize_inherited_attachment_manifest(
            parent_manifest, child_drive, "child-task",
        )

        assert error == ""
        assert str(parent_manifest[0]["abs_path"]) not in str(child_manifest)
        ctx = ToolContext(repo_dir=tmp_path, drive_root=child_drive, task_id="child-task")
        assert "inherited-readable" in _read_file(
            ctx, child_manifest[0]["relpath"], root="artifact_store",
        )

    def test_child_contract_and_external_work_order_use_materialized_manifest(self, tmp_path):
        from ouroboros.subagent_work_order import compile_external_work_order
        from ouroboros.tools.control import _build_child_subagent_contract

        parent_path = str(tmp_path / "parent" / "attachments" / "authority.txt")
        child_path = str(tmp_path / "child" / "attachments" / "authority.txt")
        parent_contract = {
            "objective": "parent",
            "attachment_manifest": [{
                "ordinal": 0, "status": "staged", "reason": "", "label": "authority",
                "root": "artifact_store", "relpath": "attachments/authority.txt",
                "abs_path": parent_path, "mime": "text/plain", "is_image": False,
            }],
        }
        child_manifest = [{**parent_contract["attachment_manifest"][0], "abs_path": child_path}]
        contract = _build_child_subagent_contract({
            "tid": "child", "objective": "inspect input", "expected_output": "report",
            "parent_contract": parent_contract, "attachment_manifest": child_manifest,
        })

        assert contract["attachment_manifest"] == child_manifest
        assert parent_path not in str(contract)
        work_order = compile_external_work_order({
            "id": "child", "objective": "inspect input", "task_contract": contract,
        })
        assert "INHERITED TASK INPUTS" in work_order
        # The canonical work-order renderer serializes the manifest with
        # Python's repr; Windows paths therefore carry escaped backslashes.
        assert repr(child_path) in work_order
        assert repr(parent_path) not in work_order


class TestComposeTaskTextManifestLines:
    def test_ready_read_file_lines(self):
        from ouroboros.gateway.tasks import _compose_task_text

        manifest = [
            {"label": "Pic", "root": "artifact_store", "relpath": "attachments/pic.png",
             "mime": "image/png", "is_image": True},
            {"label": "Doc", "root": "artifact_store", "relpath": "attachments/doc.txt",
             "mime": "text/plain", "is_image": False},
        ]
        text = _compose_task_text(
            "Do the thing",
            workspace_root=None,
            workspace_mode="",
            memory_mode="shared",
            workspace_preflight={},
            attachments=manifest,
        )
        assert "[ATTACHMENTS]" in text
        assert "- Pic (image): read_file(root='artifact_store', path='attachments/pic.png')" in text
        assert "read_file(root='artifact_store', path='attachments/doc.txt')" in text
        assert "status=staged, ordinal=0" in text
        # Never a bare absolute path.
        assert "/attachments/pic.png:" not in text


class TestBuildUserContentAttachmentImages:
    def test_emits_native_image_blocks(self, tmp_path):
        from ouroboros.artifacts import stage_task_attachments
        from ouroboros.context import build_user_content

        drive = _drive(tmp_path)
        img = tmp_path / "shot.png"
        img.write_bytes(_PNG_BYTES)
        manifest = stage_task_attachments(drive, "tcontent", [{"path": str(img), "label": "Shot"}])
        images = [m for m in manifest if m["is_image"]]

        task = {
            "id": "tcontent",
            "drive_root": str(drive),
            "text": "look at this",
            "attachment_images": images,
        }
        content = build_user_content(task)
        assert isinstance(content, list)
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 1
        block = image_blocks[0]
        assert block["image_url"]["url"].startswith("data:image/png;base64,")
        assert block["_source_path"].endswith(".png")
        # The lead text block carries the message text.
        assert any(b.get("type") == "text" and "look at this" in b.get("text", "") for b in content)

    def test_image_base64_backward_compat_still_works(self):
        from ouroboros.context import build_user_content

        task = {
            "id": "tlegacy",
            "text": "hi",
            "image_base64": base64.b64encode(_PNG_BYTES).decode("ascii"),
            "image_mime": "image/png",
            "image_caption": "a cat",
        }
        content = build_user_content(task)
        assert isinstance(content, list)
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 1

    def test_a_picture_past_the_limit_is_named_where_it_would_have_stood(self, tmp_path):
        """Seven pictures and a broken one: five are in view, the broken one says so and takes no place, and each of
        the two left out is named with the path that opens it. Nothing is said when everything is in view."""
        from ouroboros.artifacts import stage_task_attachments
        from ouroboros.context import build_incoming_user_content, build_user_content
        from ouroboros.tools.registry import ToolRegistry

        drive = _drive(tmp_path)
        items = []
        for i in range(8):
            p = tmp_path / f"img{i}.png"
            p.write_bytes(_PNG_BYTES if i != 1 else _PNG_BYTES[:24])
            items.append({"path": str(p), "label": f"img{i}"})
        manifest = stage_task_attachments(drive, "tcap", items)
        assert all(row["is_image"] for row in manifest)
        opening = build_user_content({"id": "tcap", "drive_root": str(drive), "text": "many", "attachment_images": manifest})
        arriving = build_incoming_user_content({"text": "many", "attachment_manifest": manifest}, str(drive), "tcap")
        assert opening == arriving, "one builder: the first input and a message that comes while the work runs"
        assert sum(b.get("type") == "image_url" for b in opening) == 5
        lines = [b["text"] for b in opening if b.get("type") == "text" and "[image" in b["text"]]
        assert [f"img{i}" in line for i, line in enumerate(lines)] == [True] * 8 and "Pixels unavailable" in lines[1]
        registry = ToolRegistry(repo_dir=tmp_path, drive_root=drive)
        registry._ctx.task_id, registry._ctx.messages = "tcap", []
        for index in (6, 7):
            head, path = lines[index].removesuffix("]").split("; view: view_image path=")
            assert head == f"[image not in view, a message shows at most 5 attached pictures: img{index}"
            # the tool the line names, given the path as the line has it (a Windows one too), opens that picture
            seen = registry.execute_result("view_image", {"path": path})
            assert seen.text.startswith(f"'img{index}.png' is now attached"), seen.text
            assert seen.meta["image_attachment"]["source_sha256"] == manifest[index]["sha256"]
        assert not any("not in view" in line for line in lines[:6])
        # A focus without the tool is told the path alone, as for a picture that left its view.
        from ouroboros.context_images import render_image_placeholders
        [toolless] = render_image_placeholders([{"role": "user", "content": opening}], reader_available=False)
        assert "view_image" not in str(toolless) and toolless["content"][-1]["text"].endswith(f"img7; path={path}]")
        few = build_user_content({"id": "tcap", "drive_root": str(drive), "text": "few", "attachment_images": manifest[2:7]})
        assert sum(b.get("type") == "image_url" for b in few) == 5 and "not in view" not in str(few)

    def test_a_picture_past_the_limit_outside_the_tasks_own_folder_is_never_named_as_openable(self, tmp_path, monkeypatch):
        import ouroboros.context_budget as cb
        from ouroboros.context import build_user_content

        monkeypatch.setattr(cb, "MAX_LIVE_IMAGE_BLOCKS", 0)
        for relpath in ("../../elsewhere.png", "deleted.png"):  # a path that escapes the folder, a file that is gone
            said = str(build_user_content({"id": "tcap", "drive_root": str(_drive(tmp_path)), "text": "x", "attachment_images": [
                {"is_image": True, "relpath": relpath, "label": "outside"}]}))
            assert "[image: outside] Pixels unavailable" in said and "view_image" not in said

    def test_non_image_attachment_not_injected(self, tmp_path):
        """A staged non-image (binary/text) yields no attachment_images entry, so
        build_user_content injects no image block for it."""
        from ouroboros.artifacts import stage_task_attachments
        from ouroboros.context import build_user_content

        drive = _drive(tmp_path)
        blob = tmp_path / "data.bin"
        blob.write_bytes(b"\x00\x01\x02binary")
        manifest = stage_task_attachments(drive, "tbin", [{"path": str(blob)}])
        assert manifest and manifest[0]["is_image"] is False
        images = [m for m in manifest if m["is_image"]]
        assert images == []

        task = {"id": "tbin", "drive_root": str(drive), "text": "t", "attachment_images": images}
        content = build_user_content(task)
        # No images -> plain text content.
        assert content == "t"


class TestCollectArtifactRecordsExcludesAttachments:
    def test_attachments_not_recorded_as_deliverables(self, tmp_path):
        from ouroboros.artifacts import (
            collect_task_artifact_records,
            copy_file_to_task_artifacts,
            stage_task_attachments,
            task_artifact_dir_path,
        )

        drive = _drive(tmp_path)
        # A staged INPUT attachment.
        src = tmp_path / "input.txt"
        src.write_text("in", encoding="utf-8")
        stage_task_attachments(drive, "tcollect", [{"path": str(src)}])

        # A real produced deliverable.
        deliverable = tmp_path / "output.txt"
        deliverable.write_text("out", encoding="utf-8")

        class _Ctx:
            pass

        ctx = _Ctx()
        ctx.drive_root = str(drive)
        ctx.task_id = "tcollect"
        copy_file_to_task_artifacts(ctx, str(deliverable))

        records = collect_task_artifact_records(drive, "tcollect")
        names = {r["name"] for r in records}
        assert "output.txt" in names
        assert "input.txt" not in names
        # Defensive: no recorded path is under attachments/.
        adir = task_artifact_dir_path(drive, "tcollect")
        for r in records:
            rel = str(r["path"]).replace(str(adir), "").lstrip("/")
            assert not rel.startswith("attachments/")


class TestDesktopChatFullSetStaging:
    """v6.52.0 (P1, full desktop unify): the WHOLE desktop attachment set routes
    through the shared substrate via task['metadata']['chat_attachment_uploads'],
    staged by the carrier's first step (``carried_turn``: a local event bus stands
    in for the process-lifetime one, so a latched shutdown never aborts the turn)."""

    def test_image_plus_pdf_both_staged_and_manifest_rendered(self, tmp_path, monkeypatch):
        drive = _drive(tmp_path)

        # Two uploads on disk: an image and a non-image PDF.
        img_src = tmp_path / "photo.png"
        img_src.write_bytes(_PNG_BYTES)
        pdf_src = tmp_path / "report.pdf"
        pdf_src.write_bytes(b"%PDF-1.4\n%fake\n")

        agent = _FakeChatAgent()
        carried_turn(
            monkeypatch, drive, agent, 1, "look at these", None,
            task_metadata={
                "chat_attachment_uploads": [
                    {"path": str(img_src), "label": "photo.png", "mime": "image/png"},
                    {"path": str(pdf_src), "label": "report.pdf", "mime": "application/pdf"},
                ]
            },
        )

        task = agent.task
        assert task is not None
        # Both files staged under the artifact_store attachments dir.
        adir = _attach_dir(drive, task["id"])
        staged_names = sorted(p.name for p in adir.iterdir() if p.is_file())
        assert any(n.endswith(".png") for n in staged_names)
        assert any(n.endswith(".pdf") for n in staged_names)
        # attachment_images carries ONLY the image.
        imgs = task.get("attachment_images")
        assert isinstance(imgs, list) and len(imgs) == 1
        assert imgs[0]["is_image"] is True
        assert imgs[0]["relpath"].startswith("attachments/")
        # drive_root is set so build_user_content can resolve the relpaths.
        assert task["drive_root"] == str(drive)
        # The READY read_file manifest is appended for EVERY file (image + pdf).
        assert "[ATTACHMENTS]" in task["text"]
        assert "[END_ATTACHMENTS]" in task["text"]
        assert "read_file(root='artifact_store'" in task["text"]
        assert task["text"].count("read_file(root='artifact_store'") == 2

    def test_no_uploads_keeps_legacy_inline_image(self, tmp_path, monkeypatch):
        """Backward-compat: with no chat_attachment_uploads, the single-image seam is untouched: the
        admission keeps the pixels as the turn's actor source (the row stays small) and the carrier
        stages nothing."""
        from ouroboros.artifacts import read_actor_source_bytes

        drive = _drive(tmp_path)
        b64 = base64.b64encode(_PNG_BYTES).decode("ascii")
        agent = _FakeChatAgent()
        carried_turn(monkeypatch, drive, agent, 1, "hi", (b64, "image/png", "a shot"))

        task = agent.task
        assert task is not None
        assert "image_base64" not in task and task["image_source_ref"]
        assert read_actor_source_bytes(drive, task["id"], task["image_source_ref"]) == _PNG_BYTES
        assert task.get("image_mime") == "image/png" and task.get("image_caption") == "a shot"
        assert task["text"] == "hi"
        assert "attachment_images" not in task
        assert "[ATTACHMENTS]" not in task["text"]
        assert not _attach_dir(drive, task["id"]).exists()

    def test_initial_ui_turn_is_atomic_on_staging_rejection(self, tmp_path, monkeypatch):
        """A fully rejected set refuses the turn in the carrier's first step, before any model work or
        Project binding: the refusal's owner words are the turn's own terminal (``refusal_terminal``),
        one short typed mark; the host sends no sentence of its own."""
        import supervisor.workers as workers

        drive = _drive(tmp_path)
        notices = []
        monkeypatch.setattr(
            workers, "send_with_budget", lambda _chat_id, text, **kwargs: notices.append((text, kwargs)),
        )
        import ouroboros.projects_registry as projects_registry

        bindings = []
        monkeypatch.setattr(
            projects_registry,
            "bind_task_to_project",
            lambda *args, **kwargs: bindings.append((args, kwargs)),
        )
        agent = _FakeChatAgent()
        refusals = []

        carried_turn(
            monkeypatch, drive, agent, 1, "must have the file",
            task_metadata={
                "project_id": "project-one",
                "chat_attachment_uploads": [
                    {"path": str(tmp_path / "missing.txt"), "label": "missing.txt"},
                ],
            },
            refusals=refusals,
        )

        assert agent.task is None
        assert bindings == []
        # One short typed mark in owner words (no mind will read this message); the
        # model's block, its paths and reason codes never reach the chat.
        [(refused_task, refusal)] = refusals
        assert refusal.code == "attachment_admission_rejected"
        from ouroboros.project_dialogue import routing_refusal_cause
        cause = routing_refusal_cause("promote_chat_to_task", "rejected", refusal.code)
        assert refusal.owner_text == f"{cause} (1 file)" == "Not started: the attachments could not be staged (1 file)"
        assert refusal.usage["host_notice_row"]["notice"] == {
            "code": refusal.code, "template": f"{cause} ({{n}} file)", "values": {"n": "1"}}
        assert refused_task["project_id"] == "project-one" and "_project_admission" not in refused_task
        assert notices == []
        assert not (drive / "task_results" / "artifacts").exists()
        rows = [json.loads(line) for line in (drive / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
        diagnostic = [row for row in rows if row.get("type") == "attachments_rejected"]
        assert len(diagnostic) == 1 and diagnostic[0]["started"] is False
        assert [(r["label"], r["reason"]) for r in diagnostic[0]["rejected"]] == [("missing.txt", "source_missing")]

    def test_partially_rejected_turn_starts_and_the_mind_tells_the_owner(self, tmp_path, monkeypatch):
        import supervisor.workers as workers

        drive = _drive(tmp_path)
        notices = []
        monkeypatch.setattr(workers, "send_with_budget", lambda _chat_id, text, **_kwargs: notices.append(text))
        good = tmp_path / "good.txt"
        good.write_text("ok", encoding="utf-8")
        agent = _FakeChatAgent()

        carried_turn(monkeypatch, drive, agent, 1, "use both", task_metadata={"chat_attachment_uploads": [
            {"path": str(good), "label": "good.txt"},
            {"path": str(tmp_path / "missing.txt"), "label": "missing.txt"},
        ]})

        assert agent.task is not None  # the turn runs with the rest
        assert "rejected (reason=source_missing" in agent.task["text"]  # and knows what is missing
        assert notices == []  # the host writes no sentence the mind can write
        rows = [json.loads(line) for line in (drive / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [row["started"] for row in rows if row.get("type") == "attachments_rejected"] == [True]


class TestChatAttachmentUploads:
    """ws._chat_attachment_uploads: confine to validated data/uploads/ basenames."""

    def _setup(self, tmp_path, monkeypatch):
        import ouroboros.gateway.ws as ws

        data_dir = tmp_path / "data"
        uploads = data_dir / "uploads"
        uploads.mkdir(parents=True)
        monkeypatch.setattr(ws, "DATA_DIR", str(data_dir))
        return ws, uploads

    def test_resolves_validated_uploads(self, tmp_path, monkeypatch):
        ws, uploads = self._setup(tmp_path, monkeypatch)
        (uploads / "abc_photo.png").write_bytes(_PNG_BYTES)
        (uploads / "def_report.pdf").write_bytes(b"%PDF-1.4\n")

        specs = ws._chat_attachment_uploads([
            {"filename": "abc_photo.png", "display_name": "photo.png", "mime": "image/png"},
            {"filename": "def_report.pdf", "display_name": "report.pdf", "mime": "application/pdf"},
        ])
        assert len(specs) == 2
        assert all(s["path"].startswith(str(uploads)) for s in specs)
        labels = {s["label"] for s in specs}
        assert labels == {"photo.png", "report.pdf"}

    def test_rejects_traversal_and_missing(self, tmp_path, monkeypatch):
        ws, uploads = self._setup(tmp_path, monkeypatch)
        # A secret OUTSIDE uploads that a traversal attachment would try to read.
        secret = tmp_path / "secret.txt"
        secret.write_text("top secret", encoding="utf-8")
        (uploads / "present.txt").write_text("ok", encoding="utf-8")

        specs = ws._chat_attachment_uploads([
            {"filename": "../secret.txt", "display_name": "x"},        # traversal: basename'd -> secret.txt, not in uploads
            {"filename": "/etc/passwd", "display_name": "y"},          # absolute: basename'd -> passwd, missing
            {"filename": "missing.txt", "display_name": "z"},          # not on disk
            {"filename": "present.txt", "display_name": "present"},    # the only valid one
        ])
        assert len(specs) == 4
        assert [row["path"] for row in specs[:3]] == ["", "", ""]
        assert specs[3]["label"] == "present"
        assert specs[3]["path"] == str((uploads / "present.txt").resolve(strict=False))

    def test_non_list_returns_empty(self, tmp_path, monkeypatch):
        ws, _ = self._setup(tmp_path, monkeypatch)
        assert ws._chat_attachment_uploads(None) == []
        assert ws._chat_attachment_uploads("nope") == []
        assert ws._chat_attachment_uploads([]) == []


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_a_turn_saved_across_restart_still_stages_its_attachments_in_the_worker(tmp_path, monkeypatch):
    """Astra C3: a message admitted while a Restart drains is saved on the durable queue before the lane adds
    its first-step facts. The saved seed keeps the preparation obligation in the saved queue's own row shape
    (``_PENDING_FIELDS``), so the worker that runs it after Restart stages its uploads as a carrier would."""
    from types import SimpleNamespace

    from supervisor import message_bus, queue as supervisor_queue, worker_chat_lane, workers
    from supervisor.queue_snapshot import _PENDING_FIELDS
    from supervisor.worker_process import _run_task_body
    from tests.conversation_carrier_support import isolate_lane_pool

    drive = _drive(tmp_path)
    isolate_lane_pool(monkeypatch, drive, event_q=queue.Queue())
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        send_chat_action=lambda *_a, **_k: None, broadcast=lambda *_a, **_k: None, push_log=lambda *_a, **_k: None))
    monkeypatch.setattr(workers, "send_with_budget", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.server_restart.agent_restart_pending", lambda: True)  # intake still open
    monkeypatch.setattr("ouroboros.server_restart.agent_restart_draining", lambda: True)  # the drain saves the turn
    monkeypatch.setattr(supervisor_queue, "RETURNS_NAMED", False)
    saved = []
    monkeypatch.setattr(supervisor_queue, "enqueue_with_admission_receipt",
                        lambda task, **_k: saved.append(dict(task)) or task)
    assert workers.open_repo_writer_admission()
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.4\n%fake\n")
    worker_chat_lane.handle_chat_direct(1, "read the attached report", None, task_metadata={
        "client_message_id": "cm-c3",
        "chat_attachment_uploads": [{"path": str(report), "label": "report.pdf", "mime": "application/pdf"}]})
    [seed] = saved
    restored = {key: seed[key] for key in _PENDING_FIELDS if seed.get(key) is not None}  # what Restart restores
    agent = _FakeChatAgent()
    _run_task_body(agent, restored, str(drive), queue.Queue(), str(drive))
    assert agent.task["attachment_manifest"] and "[ATTACHMENTS]" in agent.task["text"]
    assert any(path.name.endswith(".pdf") for path in _attach_dir(drive, seed["id"]).iterdir())
