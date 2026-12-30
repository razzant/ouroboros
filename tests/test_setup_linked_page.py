"""What setup's own page saves: the page's real sign-in step, helpers' controller, limits, Review and Start under Node, over
the real preview and completion endpoints. A test presses what a person presses and reads the settings document; the engine
(its accounts, what each program lists) is one invented state for both sides, so no request is written by the test."""

from __future__ import annotations

import json
import pathlib
import subprocess
import threading

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.preflight_node import resolve_node
from ouroboros.settings_setup_contract import ONBOARDING_COMPLETED_KEY
from tests._onboarding_shared import LIVE_SNAPSHOT, SUBAGENTS_SETTING, _routed, onboarding as onboarding

REPO = pathlib.Path(__file__).resolve().parents[1]
MAIN, KEY, GLM = "OUROBOROS_MODEL", "sk-or-v1-fixture-key-000001", "z-ai/glm-5.3"
LISTED = {"codex": ["gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"],
          "claude": ["claude-opus-5-5", "claude-sonnet-5", "claude-fable-5"], "cursor": ["grok-4.7-high", "grok-4.7-medium"]}

_PAGE = r"""
import readline from 'node:readline';
import { mock } from 'node:test';
import { createLimitsStep } from './web/modules/onboarding_limits.js';
import { createSummaryStep } from './web/modules/onboarding_summary.js';
import { LIST, host, open } from './web/tests/helpers/setup_host.js';
import { settle } from './web/tests/helpers/setup_page.js';
const lines = readline.createInterface({ input: process.stdin })[Symbol.asyncIterator]();
const waiting = [];
void (async () => { for await (const line of lines) waiting.shift()(JSON.parse(line)); })();
const exchange = (message) => new Promise((done) => { waiting.push(done); process.stdout.write(JSON.stringify(message) + String.fromCharCode(10)); });
/** Everything the endpoints were asked is answered and taken in. */
const quiet = async () => { do { while (waiting.length) await new Promise((go) => setImmediate(go)); await settle(); } while (waiting.length); };
const { bootstrap, models, typed } = await exchange({ hello: true });
const at = host({ held: '' }), serve = at.server, held = [];
/** The engine as both sides read it: `signed`, `trouble` (programs that list nothing), `codex` (what ChatGPT's program
 *  lists), `plan` (what ChatGPT's plan lists to think with), `down`. */
async function engine(more) {
    Object.assign(at, more);
    at.models = at.plan.map((id, index) => ({ ...LIST[0], id, name: id, value: `claudexor::codex=${id}`, is_default: index === 0 }));
    await exchange({ engine: { signed: at.signed, trouble: at.trouble, codex: at.codex, plan: at.plan, down: at.down } });
}
const words = (node) => node.textContent.replace(/\s+/g, ' ').trim();
at.server = (call, body) => {
    const path = call.split(' ')[1].split('?')[0];
    if (at.held && call.includes(at.held)) return new Promise((done) => held.push(() => done(at.server(call, body))));
    if (at.lost && path.endsWith('/preview')) { at.lost -= 1; throw new Error('no network'); }
    if (path.startsWith('/api/onboarding/')) {
        const reply = exchange({ path: call.split(' ')[1], body });  // without a body it is read back
        // `late`: Start's answer is still on its way while other things are read; 'lost': it never comes.
        return at.late && body && path.endsWith('/complete') ? new Promise((done) => held.push(async () => { const said = await reply; done(at.late === 'lost' ? new Error('no network') : said); })) : reply;
    }
    if (path === '/api/claudexor/status' && at.down) { const { body: said } = serve(call, body); return { body: { ...said, reads: { ...said.reads, accounts: 'failed', catalog: 'failed' } } }; }
    return serve(call, body);
};
const release = async () => { at.held = ''; for (const go of held.splice(0)) go(); await quiet(); };
let page = null;
async function start(more = {}) {
    await engine({ signed: ['codex', 'claude', 'cursor'], trouble: [], codex: models, plan: models, down: false, ...more });
    page = await open({ mock, after() {} }, at, { fresh: bootstrap.freshInstall, bootstrap, state: bootstrap.initialState, bodies: { limits: createLimitsStep, summary: createSummaryStep } });
    for (const name of ['click', 'press', 'type', 'later', 'rail']) { const own = page[name]; page[name] = async (...given) => { await own(...given); await quiet(); }; }
    await page.later(500);
    Object.assign(page, {
        over: () => page.root.querySelectorAll('.review-ways').map((row) => [words(row.querySelector('span[data-i18n-fmt="review"]') || row), ...row.querySelectorAll('button').map(words)]),
        row: () => words(page.one('.review-row').querySelector('.review-row-value')),
        seen: () => ({ step: page.step(), said: page.said(), over: page.step() === 'summary' ? page.over() : [], row: page.step() === 'summary' ? page.row() : '', posted: page.posted.length, title: page.title() }),
    });
    return page;
}
const chatgpt = async () => { await page.click('[data-sign-in="codex"]'); await page.press('skip-btn'); };
const key = async () => { await page.click('[data-turn="key"]'); await page.type('[data-first]', typed); await page.click('[data-use="key"]'); await page.press('skip-btn'); };
const done = await (async () => { SCENARIO })();
process.stdout.write(JSON.stringify({ done: { ...page.seen(), ...done } }) + String.fromCharCode(10), () => process.exit(0));
"""


def _snapshot(state):
    if state["down"]:
        return RuntimeError("down")
    listed = {**LISTED, "codex": state["codex"]}
    rows = [{"id": name, "status": "ok", "enabled": True, "models": [] if name in state["trouble"] else [{"id": model} for model in models]}
            for name, models in listed.items()]
    plan = state["plan"] if "codex" in state["signed"] else []
    return {**LIVE_SNAPSHOT, "profiles": _routed(*state["signed"]), "harnesses": rows,
            "model_sources": [{"id": "codex", "credentialHarness": "codex"}],
            "model_catalog": [{"id": model, "value": f"claudexor::codex={model}", "source_id": "codex", "is_default": index == 0} for index, model in enumerate(plan)]}


def _walk(onboarding, scenario, *, document=None):
    """The page's walk ``scenario`` over an install that holds ``document``: what it showed at the end."""
    from ouroboros import config as cfg
    from ouroboros.gateway import onboarding_host

    if document is not None:
        onboarding.settings_path.write_text(json.dumps(document), encoding="utf-8")
        cfg.load_settings(migrate=True)
    app = Starlette(routes=[Route("/api/onboarding/bootstrap", onboarding_host.api_onboarding_bootstrap),
                            Route("/api/onboarding/complete", onboarding_host.api_onboarding_attempt)])
    app.state.drive_root = cfg.DATA_DIR
    with TestClient(app) as client:
        return _answered(onboarding, client, scenario)


def _answered(onboarding, client, scenario):
    bootstrap = client.get("/api/onboarding/bootstrap").json()["bootstrap"]
    node = subprocess.Popen([str(resolve_node()), "--input-type=module", "-e", _PAGE.replace("SCENARIO", scenario)], cwd=REPO,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    timer = threading.Timer(90, node.kill)
    timer.start()
    try:
        for line in node.stdout:
            if not line.startswith("{"):
                continue
            message = json.loads(line)
            if "done" in message:
                return message["done"]
            if "engine" in message:
                onboarding.calls["snapshot_payload"] = _snapshot(message["engine"])
                answer = {}
            elif "hello" in message:
                answer = {"bootstrap": bootstrap, "models": LISTED["codex"], "typed": KEY}
            else:
                reply = onboarding.client.post(message["path"], json=message["body"]) if "body" in message else client.get(message["path"])
                answer = {"status": reply.status_code, "body": reply.json()}
            node.stdin.write(json.dumps(answer) + "\n")
            node.stdin.flush()
        raise AssertionError(f"the page ended without a result: {node.stderr.read()[-3000:]}")
    finally:
        timer.cancel()
        node.kill()
        node.wait(timeout=10)


def _rows(onboarding):
    return json.loads(onboarding.saved()[SUBAGENTS_SETTING])["items"]


def _programs(rows):
    return {row["route"]["target_id"].partition("=")[0] for row in rows if row["route"]["kind"] == "agent_session"}


def _checkers(rows):
    """Who checks the work, as Review names them: the models of the saved rows, each once."""
    return list(dict.fromkeys(row["route"]["target_id"].split("=")[-1].split("/")[-1] for row in rows if row.get("review_eligible")))


def _named(words):
    return words.split("My work is checked by ")[1].rstrip(".").replace(" and ", ", ").split(", ")


def test_a_named_omission_saves_the_list_and_the_reviewers_it_showed(onboarding):
    seen = _walk(onboarding, """await start({ trouble: ['cursor'] }); await chatgpt();
        const asked = page.over(); await page.click('[data-review-without]');
        const [[left]] = page.over(), row = page.row(); await page.press('next-btn'); return { asked, left, row };""")
    assert seen["asked"] == [["Cursor listed no models.", "Try again", "Go on without Cursor"]]
    rows = _rows(onboarding)
    assert _programs(rows) == {"codex", "claude"} and _named(seen["left"]) == _checkers(rows)
    assert seen["row"] == "ChatGPThelpers: Claude Code" and onboarding.saved()[MAIN] == "claudexor::codex=gpt-6.1-sol"


def test_all_programs_left_out_on_a_key_save_no_session_and_keep_what_the_key_runs(onboarding):
    """The sheet names the programs and those who check the work; the helpers the key runs itself stay (nobody says otherwise)."""
    seen = _walk(onboarding, """await start({ signed: ['cursor'], trouble: ['cursor'] }); await key();
        const asked = page.over(); await page.click('[data-review-without]'); const [[left]] = page.over(); await page.press('next-btn'); return { asked, left };""")
    assert seen["asked"] == [["Cursor listed no models.", "Try again", "Go on without Cursor"]]
    rows = _rows(onboarding)
    assert _programs(rows) == set() and _named(seen["left"]) == _checkers(rows) and len(_checkers(rows)) == 3
    assert [row for row in rows if not row.get("review_eligible")], "helpers on the key"
    assert "helpers" not in seen["left"]


@pytest.mark.parametrize("press", ["", "await page.click('[data-review-without]');", "await page.click('[data-review-again]');"], ids=["start", "go-on", "try-again"])
def test_a_plan_signed_out_elsewhere_is_never_saved_whatever_is_pressed(onboarding, press):
    seen = _walk(onboarding, f"""await start({{ signed: ['codex', 'cursor'], trouble: {'["cursor"]' if press else '[]'} }}); await chatgpt();
        await engine({{ signed: ['cursor'] }}); {press} if (page.step() === 'summary') await page.press('next-btn');""")
    assert (seen["step"], seen["said"], seen["title"]) == ("accounts", "ChatGPT is not connected here.", "I can’t think right now.")
    assert onboarding.saved() == {}


def test_an_engine_that_went_down_keeps_the_exit_of_one_who_thinks_with_a_key(onboarding):
    seen = _walk(onboarding, """await start({ signed: ['claude', 'cursor'], trouble: ['cursor'] }); await key();
        await engine({ down: true }); await page.click('[data-review-again]'); const asked = page.over();
        await page.click('[data-review-without]'); const [[left]] = page.over(); await page.press('next-btn'); return { asked, left };""")
    assert seen["asked"] == [["I could not get my helpers ready.", "Try again", "Go on without Claude Code and Cursor"]]
    rows = _rows(onboarding)
    assert _programs(rows) == set() and _named(seen["left"]) == _checkers(rows)
    assert onboarding.saved()["OPENROUTER_API_KEY"] == KEY


@pytest.mark.parametrize("part", ["/api/claudexor/status", "view=sources", "source_id=codex"])
def test_try_again_lets_nothing_go_before_the_last_of_its_reads(onboarding, part):
    """ChatGPT went meanwhile, and the helpers alone would answer well for Claude Code: no way on is offered and Start waits
    until all three reads are in, and then Main is what is missing."""
    seen = _walk(onboarding, f"""await start({{ trouble: ['cursor'] }}); await chatgpt();
        await engine({{ signed: ['claude', 'cursor'] }}); at.held = {json.dumps(part)};
        await page.click('[data-review-again]'); const first = page.seen(); await page.press('next-btn'); const then = page.seen();
        await release(); return {{ first, then }};""")
    assert (seen["first"]["over"], seen["then"]["posted"]) == ([["Cursor listed no models."]], 0)
    assert (seen["step"], seen["said"], seen["posted"], onboarding.saved()) == ("accounts", "ChatGPT is not connected here.", 0, {})


def test_models_that_went_from_the_plan_live_on_in_no_role(onboarding):
    """After a good preview the plan lists other models: Start finds a helper's gone, Try again asks the plan anew, and the
    roles proposed from what went are open again. Main stayed on the list and stays."""
    seen = _walk(onboarding, """await start({ signed: ['codex', 'claude'] }); await chatgpt(); const light = page.env.draft().OUROBOROS_MODEL_LIGHT;
        await engine({ plan: ['gpt-6.1-sol'], trouble: ['claude'] }); await page.press('next-btn'); const refused = page.said();
        await page.click('[data-review-again]'); await page.click('[data-review-without]'); await page.press('next-btn'); return { light, refused };""")
    assert "luna" in seen["light"] and seen["refused"] == "Nothing was saved. Choose above how to go on."
    saved = onboarding.saved()
    assert saved[MAIN] == "claudexor::codex=gpt-6.1-sol"
    gone = [f"codex={model}" for model in LISTED["codex"][1:]]
    assert not [value for value in map(str, saved.values()) for model in gone if model in value]


def test_a_first_setup_over_a_document_with_a_key_sends_no_list_it_did_not_show(onboarding):
    """No way was pressed here, so the page only learns the helpers from the preview; the one after the press is lost."""
    seen = _walk(onboarding, """await start({ signed: ['claude', 'cursor'], trouble: ['cursor'] }); await page.press('skip-btn'); const asked = page.over();
        at.lost = 2; await page.click('[data-review-without]'); await page.press('next-btn'); const lost = [page.posted.length, page.over()[0][0]];
        await page.press('next-btn'); return { asked, lost, left: page.over()[0]?.[0] || '' };""",
                 document={"OPENROUTER_API_KEY": KEY, MAIN: GLM, "OUROBOROS_UI_LANGUAGE": "en"})
    assert seen["asked"] == [["Cursor listed no models.", "Try again", "Go on without Cursor"]]
    assert seen["lost"][0] == 0 and seen["lost"][1].endswith("I could not choose who checks my work yet.")
    assert _programs(_rows(onboarding)) == {"claude"}


@pytest.mark.parametrize("old_fast", [False, True])
def test_saved_helpers_are_no_question_when_main_changes_and_stay_byte_for_byte(onboarding, old_fast):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, resolve_processing_preference

    roster = json.dumps({"enabled": True, "items": [{"subagent_id": "own", "recommended_use": "Reviews.", "enabled": True, "review_eligible": True,
                                                     "route": {"kind": "agent_session", "target_id": "cursor=grok-4.7-high"}}]})
    seen = _walk(onboarding, """await start({ trouble: ['cursor'] }); await page.click('[data-turn="home"]'); await chatgpt();
        const asked = page.over(), row = page.row(); await page.press('next-btn'); return { asked, row };""",
                 document={"OPENROUTER_API_KEY": KEY, MAIN: GLM, SUBAGENTS_SETTING: roster,
                           **({"OUROBOROS_MODEL_LIGHT": GLM, tiers: {"main": "fast", "light": "fast"}} if old_fast else {}),
                           ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00+00:00"})
    assert (seen["asked"], seen["row"]) == ([], "ChatGPTbefore: OpenRouter · helpers: Cursor")
    saved = onboarding.saved()
    assert (saved[MAIN], saved[SUBAGENTS_SETTING]) == ("claudexor::codex=gpt-6.1-sol", roster)
    # Main left the API key. Light stayed on it, but nobody has confirmed the old Fast in Settings.
    if old_fast:
        held = json.loads(saved[tiers])
        assert not held.get("main") and held["light"] == "fast"
        assert not resolve_processing_preference("main", model=saved[MAIN], use_local=False, options={})
        assert not resolve_processing_preference("light", model=GLM, use_local=False, options={})


def test_a_plan_that_was_only_tried_cancels_no_omission(onboarding):
    seen = _walk(onboarding, """await start({ signed: ['codex', 'claude', 'cursor'], trouble: ['cursor'] }); await key(); await page.click('[data-review-without]');
        await engine({ plan: [], trouble: [] }); await page.rail('accounts'); await page.click('[data-turn="home"]'); await page.click('[data-sign-in="codex"]');
        const tried = page.title(); await page.press('back-btn'); await page.press('back-btn'); const back = page.title(); await page.press('skip-btn');
        const [[left]] = page.over(); await page.press('next-btn'); return { tried, back, left };""")
    assert (seen["tried"], seen["back"]) == ("I can’t think with ChatGPT yet", "You’re in.")
    assert seen["left"].startswith("I start without Cursor.")
    assert _programs(_rows(onboarding)) == {"codex", "claude"}


@pytest.mark.parametrize("ends", ["a-later-step-failed", "the-answer-was-lost"])
def test_a_save_that_landed_is_what_the_sheet_speaks_of_whatever_was_read_meanwhile(onboarding, monkeypatch, ends):
    """Cursor lists nothing any more, and one more program is signed in, by the time the save is answered."""
    import ouroboros.gateway.settings as gw_settings

    failed = ends == "a-later-step-failed"
    if failed:
        monkeypatch.setattr(gw_settings, "_start_supervisor_if_needed_for_request", lambda *_: 1 / 0)
    seen = _walk(onboarding, f"""await start(); await chatgpt(); at.late = {json.dumps("answered" if failed else "lost")}; await page.press('next-btn');
        await engine({{ signed: ['codex', 'claude', 'cursor', 'agy'], trouble: ['cursor'] }}); await page.signin.agents.refreshStatus(); await quiet();
        const during = page.over(); await release(); const {{ said, over }} = page.seen(), foot = page.shown();
        if (foot.includes('check-save-btn')) await page.press('check-save-btn'); return {{ during, answer: [said, over], foot, awake: page.one('.wizard-shell').hasAttribute('data-awake') }};""")
    said, over = seen["answer"]
    assert (seen["during"], over, seen["posted"]) == ([], [], 1)
    assert ("Your settings WERE written" if failed else "The save result is unknown") in said
    assert (seen["foot"], seen["awake"]) == (["back-btn", "next-btn", *([] if failed else ["check-save-btn"])], not failed)
    assert _programs(_rows(onboarding)) == {"codex", "claude", "cursor"}
