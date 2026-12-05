"""Synthetic browser check for the Main work preview."""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def bind_stage(expected):
    assert git("write-tree") == expected, "wrong Git tree"
    subprocess.run(["git", "diff", "--quiet", "--"], check=True)
    assert not git("ls-files", "--others", "--exclude-standard"), "untracked source"


def main():
    out, expected, engine = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    assert engine in {"chromium", "webkit", "source-only"}
    bind_stage(expected)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path.cwd()))
    import pytest
    from starlette.requests import Request
    from ouroboros.gateway.tasks import _task_get_response
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.gateway.ws import _encode
    from ouroboros.projects_registry import get_reserved_project
    from ouroboros.task_results import write_task_result
    from ouroboros.text_sentences import first_sentence
    import supervisor.message_bus as bus
    from tests import test_task_card_b_browser as cards
    from tests.test_project_completion_mirror import _SCHEDULED, _enqueue_row, _result, dialogue_test

    task = "root-project"
    initial = "Таблицы"

    def detail(root):
        reply = _task_get_response(Request({
            'type': 'http', 'method': 'GET', 'path': f'/api/tasks/{task}',
            'path_params': {'task_id': task}, 'query_string': b'', 'headers': [],
            'app': SimpleNamespace(state=SimpleNamespace(drive_root=root)),
        }))
        assert reply.status_code == 200, reply.status_code
        return json.loads(reply.body)

    def carriers(gist, projected_line, shown_cut):
        cut = first_sentence(gist)
        with TemporaryDirectory(prefix="g42-portal-") as path, pytest.MonkeyPatch.context() as mp:
            root = Path(path)
            event = _enqueue_row(root, mp, _result(wake_summary=gist, suggested_name=cut, metadata=_SCHEDULED), title="")
            meta = event["progress_meta"]
            assert (meta['wake_summary'], meta['task_name'], meta.get('named_by_summary')) == (gist, shown_cut, True)
            room = get_reserved_project(root, meta['project_id'])['chat_id']
            frames = []
            bridge = bus.LocalChatBridge({})
            bridge._broadcast_fn = frames.append
            mp.setattr(bus, "DATA_DIR", root)
            mp.setattr(bus, "get_bridge", lambda: bridge)
            mp.setattr(bus, "load_state", lambda: {"session_id": "g42-fixture", "owner_id": 7})
            mp.setattr(bus, "publish_event", lambda *_a, **_kw: None)
            dialogue_test.confirm_first_use(root)
            bus.send_with_budget(1, event["text"], task_id=task, role="system",
                                 system_type="project_completion_summary", progress_meta=meta)
            wire = json.loads(_encode(next(row for row in frames if row.get("type") == "chat")))
            stored = next(row for row in dialogue_test.log_rows(root / "logs" / "chat.jsonl")
                          if row.get("type") == "project_completion_summary")
            assert stored["wake_summary"] == gist and stored["named_by_summary"] is True and "wake_line" not in stored

            def history():
                request = SimpleNamespace(query_params={"chat_id": "1"})
                response = asyncio.run(make_chat_history_endpoint(root)(request))
                return next(row for row in json.loads(response.body)["messages"]
                            if row.get("system_type") == "project_completion_summary")

            before_result = history()
            # Withhold the already prepared mirror from the browser in a later walk. Serve the
            # result via the actual detail reader, once unnamed and once explicitly named.
            write_task_result(root, task, 'completed', suggested_name=cut, wake_summary=gist,
                              project_id=meta['project_id'], chat_id=room, result='Exact full synthetic result.')
            own = detail(root)
            assert not own.get('title') and own['suggested_name'] == cut
            write_task_result(root, task, 'completed', suggested_name=cut, title=cut, wake_summary=gist,
                              project_id=meta['project_id'], chat_id=room, result='Exact full synthetic result.')
            authored = detail(root)
            assert authored['title'] == authored['suggested_name'] == cut
            write_task_result(root, task, 'completed', suggested_name=None, title=cut, model_coined_name=None, wake_summary=gist)
            title_only = detail(root)
            assert title_only.get('title') == cut and not title_only.get('suggested_name'), 'not a title-only reader'
            write_task_result(root, task, 'completed', suggested_name=cut, title='', model_coined_name=cut, wake_summary=gist)
            coined = detail(root)
            assert coined.get('title') in (None, '') and coined['suggested_name'] == cut and coined.get('named_by_summary') is False
            for payload in (own, authored, coined, title_only):
                assert (payload['wake_summary'], payload.get('wake_line')) == (cut, projected_line)
            replay = history()
            for row in (wire, before_result, replay):
                assert (row["wake_summary"], row.get("wake_line") or None, row["task_name"], row.get("named_by_summary")) == (
                    cut, projected_line, shown_cut, True), row
                assert "title" not in row, "the later record must not give its title to the frozen mirror"
            wire['ts'] = replay['ts'] = cards._at('22:45')
            return meta['project_id'], room, wire, replay, cut, own, authored, title_only, coined

    cases = [
        ("full", "Итог\n\n**Проверил оба формата**, в т. ч. таблицы. Ошибок нет.",
         "Итог\n\n**Проверил оба формата**, в т. ч. таблицы.", "Итог Проверил оба формата, в т.",
         "Итог Проверил оба формата, в т. ч. таблицы."),
        ("name-collision", "Ready! also checked the tables. Other facts.", "Ready! also checked the tables.", "Ready!", "Ready! also checked the tables."),
        ("unchanged-length", "Проверка завершена.", None, "Проверка завершена.", "Проверка завершена."),
    ]
    if engine == 'source-only':
        for _, gist, projected, shown_cut, _ in cases:
            carriers(gist, projected, shown_cut)
        bind_stage(expected)
        print('4054_PORTAL_SOURCE_OK')
        return
    from playwright.sync_api import expect, sync_playwright
    walked = []
    # Gateway history runs asyncio. Make the real server frames before Playwright starts its own loop.
    prepared = [(key, shown_cut, visible, carriers(gist, projected, shown_cut))
                for key, gist, projected, shown_cut, visible in cases]
    with sync_playwright() as pw:
        for key, shown_cut, visible, prepared_frames in prepared:
            project, room, wire, replay, raw_cut, own, authored, title_only, coined = prepared_frames
            start = dict(chat_id=1, role='system', task_id=task, project_id=project, project_name='Launch',
                         system_type='project_started', task_name=initial, text='Launch › Started',
                         ts=cards._at('22:40'), history_id=f'4054-start-{key}')
            state = dict(supervisor_ready=True, active_chat_activities_complete=True, active_chat_activities=[],
                         task_bindings={task: {'project_id': project}},
                         projects=[dict(id=project, name='Launch', chat_id=room)])
            live = dict(activity_id=task, project_id=project, project_name='Launch', chat_id=room,
                        kind='managed_task', phase='working', started_at=cards._epoch('22:40'))
            state['active_chat_activities'] = [live]
            with cards.card_room(pw, engine, 'dark', 1050, 679, rows=[start], state=state) as fixture:
                page = fixture['page']
                card = page.locator(f'#chat-messages > .chat-live-card[data-task-id="{task}"][data-portal="1"]')
                heading, line = card.locator('[data-live-title]').first, card.locator('[data-live-activity]').first
                expect(heading).to_have_text(initial, timeout=6000)
                fixture['emit']([('chat', wire)])
                expect(heading).to_have_text(visible, timeout=6000)
                expect(line).to_be_hidden()
                fixture['emit']([('task_named', {'chat_id': 1, 'task_id': task, 'suggested_name': raw_cut})])
                expect(heading).to_have_text(visible, timeout=6000)
                expect(line).to_be_hidden()
                if key == 'full':
                    card.screenshot(path=str(out / '4054-main-live.png'), animations='disabled')
                fixture['rows'][:] = [start, replay]
                fixture['load']()
                expect(heading).to_have_text(visible, timeout=6000)
                expect(line).to_be_hidden()
                if key == 'full':
                    card.screenshot(path=str(out / '4054-main-reopened.png'), animations='disabled')
                walked.append({"case": key, "starting_title": initial, "live": visible, "reopened": visible,
                               "separate_closing_line_visible": False})
                if key == 'unchanged-length':
                    continue
                # No completion row in Main at all. The live work disappears from a complete
                # census; the real browser recovers an HTTP task detail through the same card.
                fixture['rows'][:] = [start]
                for detail_payload, visible_head, case_name in (
                    *([(own, visible, 'own-detail'), (authored, shown_cut, 'authored-detail')] if key == 'full' else [(own, visible, 'old-cut-after-detail'), (title_only, shown_cut, 'title-only'), (coined, shown_cut, 'coined')]),
                ):
                    fixture['details'].clear()
                    state['active_chat_activities'] = [live]
                    fixture['load']()
                    expect(heading).to_have_text(initial, timeout=6000)
                    fixture['details'][task] = detail_payload
                    state['active_chat_activities'] = []
                    with page.expect_response(lambda response: '/api/tasks/' + task in response.url,
                                              timeout=8000):
                        page.evaluate('s => chat.hydrateStateSnapshot(s)', cards.with_work_fields(state))
                    expect(card.locator('[data-live-phase]').first).to_have_text('Done', timeout=8000)
                    expect(heading).to_have_text(visible_head, timeout=8000)
                    if case_name == 'old-cut-after-detail':
                        # Previous-format mirror of the same ending: no known origin or long display line.
                        fixture['emit']([('chat', {k:v for k,v in wire.items() if k not in ('named_by_summary','wake_line')})])
                        expect(heading).to_have_text(visible_head, timeout=6000)
                        expect(line).to_be_hidden()
                    elif case_name == 'own-detail':
                        expect(line).to_be_hidden()
                    else:
                        expect(line).to_contain_text('таблицы.' if key == 'full' else 'also checked the tables.')
                        if case_name == 'authored-detail':
                            fixture['emit']([('chat', wire)])
                            expect(heading).to_have_text(visible_head, timeout=6000)
                    card.screenshot(path=str(out / f'4054-{case_name}.png'), animations='disabled')
                    walked.append({'case': case_name, 'heading': visible_head, 'actual_detail_reader': True,
                                   'older_mirror_after_detail': case_name == 'old-cut-after-detail'})
    bind_stage(expected)
    manifest = {"base_or_commit": git("rev-parse", "HEAD"), "tree": expected, "engine": engine,
                "surface": "synthetic profile, real mounted Main modules, mirror/WS/history projections",
                "walks": walked, "shots": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in sorted(out.glob("*.png"))}}
    (out / "4054-portal-evidence.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("4054_PORTAL_OK", json.dumps(manifest, ensure_ascii=False))


if __name__ == '__main__':
    main()
