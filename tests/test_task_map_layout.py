"""The subagent map's geometry and its tokens' facts (docs/DESIGN.md §5 "The subagent map").

task_map_layout.js is pure, so these run it in node on real-shaped trees with a fixed-pitch measure, the way the map
runs it in the browser with canvas text. task_map_facts.js's fact readers run on records shaped like chat.js's.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from tests.group_run import run_in_group

ROOT = Path(__file__).parents[1]
PRELUDE = """
import { mapTree, layoutMap, captionTeam, wirePath, tracePath, threadPath, LOUPE, CELL } from './web/modules/task_map_layout.js';
const measure = (t, w) => String(t).length * (w >= 600 ? 7 : 6.4);
const team = (n, parent = 'r', tag = 'Check part') => Array.from({ length: n }, (_, i) => ({
    id: `${parent}-${i}`, parent, name: `${tag} ${i + 1}`, live: i % 3 === 0, subs: i % 2 ? ['claude-opus-5-5 · $0.42', 'claude-opus-5-5'] : [] }));
const root = { id: 'r', parent: null, name: 'Root', subs: [] };
const at0 = (G) => (k) => { const e = G.box.get(k), t = G.tok.get(k); return { x: e.x + t.ax, y: e.y + t.ay, r: t.r, out: t.out }; };
const outside = (G) => G.els.filter((e) => e.kind !== 'hit'
    && (e.x < -0.5 || e.y < -0.5 || e.x + e.w > G.w + 0.5 || e.y + e.h > G.h + 0.5)).map((e) => e.k);
const overlaps = (G) => {
    const ns = G.els.filter((e) => ['root', 'leaf', 'mark', 'fold'].includes(e.kind)), out = [];
    for (let i = 0; i < ns.length; i += 1) for (let j = i + 1; j < ns.length; j += 1) {
        const a = ns[i], b = ns[j];
        if (a.x < b.x + b.w - 0.5 && b.x < a.x + a.w - 0.5 && a.y < b.y + b.h - 0.5 && b.y < a.y + a.h - 0.5) out.push([a.k, b.k]);
    }
    return out;
};
"""


def _node(body: str):
    node = shutil.which('node')
    assert node, 'the map geometry runs in the provided Node runtime'
    result = run_in_group([node, '--input-type=module', '-e', PRELUDE + body], cwd=ROOT, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_wide_team_keeps_every_member_inside_one_bounded_map():
    """38 and 300 helpers at a wide card and at a phone's: each member is a captioned token, a bead or counted in "+N"
    exactly once, nothing stands outside the map or on another token, and the map keeps its height budget."""
    rows = _node("""
        const out = [];
        for (const n of [38, 300]) for (const width of [1060, 700, 330]) {
            const T = mapTree([root, ...team(n)]);
            const G = layoutMap(T, 'r', { width, measure });
            const drawn = T.kids('r').filter((k) => G.shown.has(k.id)).length;
            const more = G.els.filter((e) => e.kind === 'more').reduce((s, e) => s + e.count, 0);
            const faces = G.els.filter((e) => e.kind === 'leaf').length;
            out.push({ n, width, h: G.h, w: G.w, drawn, more, faces, outside: outside(G), overlaps: overlaps(G), hb: LOUPE.hb });
        }
        console.log(JSON.stringify(out));
    """)
    for row in rows:
        assert row["drawn"] + row["more"] == row["n"], row
        assert row["outside"] == [] and row["overlaps"] == [], row
        assert row["w"] == row["width"] and row["h"] <= row["hb"] * 1.25, row
        assert 3 <= row["faces"] <= 20, row
    # A phone cannot draw what a wide card can: the rest waits behind one "+N", never a taller map.
    small = {(r["n"], r["width"]): r for r in rows}
    assert small[(300, 330)]["more"] > small[(300, 1060)]["more"] > 0
    assert small[(38, 1060)]["more"] == 0


def test_generations_stand_on_one_trunk_and_the_selected_descendant_is_read():
    """Twelve coordinators with 25 workers each and a grandchild: ancestors of the read team stand left on the trunk,
    each earlier generation keeps the path's token, the selected grandchild is a captioned token with the thread down
    its parent's stem to its reading, and a work without helpers draws its root alone, with no number."""
    out = _node("""
        const list = [root];
        for (let c = 0; c < 12; c += 1) {
            list.push({ id: `c${c}`, parent: 'r', name: `Coordinator ${c}`, live: true, subs: [] });
            list.push(...team(25, `c${c}`, 'Worker'));
        }
        list.push({ id: 'g', parent: 'c3-7', name: 'Grandchild probe', live: true, subs: ['requested gpt-6.2-sol', 'req. gpt-6.2-sol'] });
        const T = mapTree(list);
        const res = {};
        for (const width of [1060, 330]) {
            const G = layoutMap(T, 'g', { width, measure });
            res[width] = { F: G.F, sel: G.sel, path: G.pathKeys.map((k) => [G.box.get(k)?.kind, Math.round(at0(G)(k).y)]),
                thread: G.thread, d: threadPath(G, at0(G)), trace: tracePath(G, at0(G)).length > 0, outside: outside(G),
                sub: G.box.get('n:g')?.sub || '' };
        }
        const bare = layoutMap(mapTree([root]), 'r', { width: 330, measure });
        res.bare = { kinds: bare.els.map((e) => e.kind), links: bare.links.length, thread: bare.thread };
        console.log(JSON.stringify(res));
    """)
    for width in ("1060", "330"):
        row = out[width]
        assert row["F"] == "c3-7" and row["sel"] == "g"
        assert [kind for kind, _ in row["path"]] == ["root", "leaf", "leaf", "leaf"]
        assert len({y for _, y in row["path"]}) == 1, row["path"]        # one trunk, generation by generation
        assert row["thread"]["k"] == "n:g" and row["d"] and row["trace"] and row["outside"] == []
        assert row["sub"].startswith("req")                              # a requested model is said as requested
    assert out["bare"] == {"kinds": ["root"], "links": 0, "thread": None}


def test_a_selected_coordinator_keeps_its_name_and_model_on_a_phone():
    """A team lead picked among 38 helpers, its 25 workers read beside it: at a phone's width the read team folds before
    the lead loses its caption, so its name and model stand under its token; a deeper lead keeps them too while its
    earlier generations shrink to tokens."""
    out = _node("""
        const list = [root, ...team(38)];
        list[3].subs = ['kimi-k3 · $8.42', 'kimi-k3'];
        list.push(...team(25, 'r-2', 'Worker'));
        list.push({ id: 'd', parent: 'r-2-4', name: 'Deep lead', live: true, subs: ['gpt-6.2-sol · $12.10', 'gpt-6.2-sol'] });
        list.push(...team(9, 'd', 'Probe'));
        const T = mapTree(list), res = {};
        for (const width of [296, 316, 342]) for (const id of ['r-2', 'd']) {
            const G = layoutMap(T, id, { width, measure }), e = G.box.get(`n:${id}`);
            res[`${id}@${width}`] = { kind: e.kind, name: e.name, sub: e.sub, F: G.F, outside: outside(G), overlaps: overlaps(G) };
        }
        console.log(JSON.stringify(res));
    """)
    for key, row in out.items():
        assert row["kind"] == "leaf" and row["name"] and row["sub"], (key, row)
        assert row["F"] == key.split("@")[0] and row["outside"] == [] and row["overlaps"] == [], (key, row)
    assert out["r-2@342"]["sub"].startswith("kimi-k3")


def test_the_sheet_curve_is_read_from_the_design_token():
    """The map's motion rides --ease-sheet: the same cubic-bezier the CSS draws, solved for x, so a gesture's middle is
    already most of the way (an ease-out), its ends exact, and a malformed token falls back to the same curve."""
    out = _node("""
        import { bezierEase } from './web/modules/task_map.js';
        const sheet = bezierEase('cubic-bezier(0.32, 0.72, 0, 1)'), linear = bezierEase('cubic-bezier(0, 0, 1, 1)');
        const xs = Array.from({ length: 21 }, (_, i) => i / 20);
        console.log(JSON.stringify({ ends: [sheet(0), sheet(1)], mid: sheet(0.5), quarter: sheet(0.25), linear: linear(0.3),
            rising: xs.every((x, i) => !i || sheet(x) >= sheet(xs[i - 1]) - 1e-9), fallback: bezierEase('nonsense')(0.5) }));
    """)
    assert out["ends"] == [0, 1] and out["rising"]
    assert 0.9 < out["mid"] < 0.97 and 0.74 < out["quarter"] < 0.8
    assert abs(out["linear"] - 0.3) < 1e-4 and out["fallback"] == out["mid"]


def test_a_coordinators_stem_follows_its_cluster_in_every_frame():
    """The 6.2 mockup's defect: in flight the stem of a coordinator's bead cluster stood apart from its beads. The stem's
    end is measured from the cluster's first bead, so in every frame of any motion it keeps its place against it."""
    out = _node("""
        const list = [root, { id: 'A', parent: 'r', name: 'Coordinator', live: true, subs: ['claude-opus-5-5'] },
            ...team(7, 'A', 'Inner'), { id: 'B', parent: 'r', name: 'Scout', subs: [] }, { id: 'C', parent: 'r', name: 'Critic', subs: [] }];
        const G = layoutMap(mapTree(list), 'r', { width: 700, measure });
        const stem = G.links.find((l) => l.kind === 'stem');
        const rest = at0(G), first = rest(stem.c), token = rest(stem.a);
        const end = (d) => d.split('L').pop().split(',').map(Number);
        const frames = [];
        for (const t of [0, 0.2, 0.5, 0.8, 1]) {
            // The token and its cluster travel from different places (a pick moves both), each on its own way.
            const at = (k) => {
                const p = rest(k);
                if (k === stem.a) return { ...p, x: p.x - 140 * (1 - t), y: p.y + 60 * (1 - t) };
                if (k.startsWith('b:A-')) return { ...p, x: p.x + 90 * (1 - t), y: p.y - 35 * (1 - t) };
                return p;
            };
            const [x, y] = end(wirePath(stem, at)), b = at(stem.c);
            frames.push({ t, gap: [+(x - b.x).toFixed(1), +(y - b.y).toFixed(1)] });
        }
        const [rx, ry] = end(wirePath(stem, rest));
        console.log(JSON.stringify({ c: stem.c, dx: stem.dx, dy: stem.dy, frames, rest: [rx, ry],
            token: [token.x + token.r + 2 + stem.len, token.y], first: [first.x, first.y] }));
    """)
    assert out["c"] == "b:A-0"
    for frame in out["frames"]:
        assert frame["gap"] == [round(out["dx"], 1), round(out["dy"], 1)], frame
    # At rest the same rule lands where the stem leaves its token: a short line level with the token's centre.
    assert abs(out["rest"][0] - out["token"][0]) < 0.11 and abs(out["rest"][1] - out["token"][1]) < 0.11


def test_a_tokens_facts_come_from_its_own_record_and_say_a_request_as_requested():
    """A session child before its executor reports shows the harness and the model its delegation requested, said as
    requested; an observed executor its own model; a record naming no model says so in words, never a guessed one. The
    model is said in the card line's own words (one source, harness_presentation), its variant kept and a route's
    spelling dropped, so two variants of one family never read alike; its shorter forms for a narrow caption drop a word
    the executor's mark says, then the word after the family (`deepseek…flash`), then the identifier's start, never its
    variant. The team's counts read the
    marks in order of urgency, and a still mark (queued, rejoining, asleep, waiting for access) is counted as waiting."""
    out = _node("""
        import { factsOf, stateOf, teamCounts } from './web/modules/task_map_facts.js';
        import { liveCardModel } from './web/modules/chat_activity.js';
        import { modelShortForms, modelWords } from './web/modules/harness_presentation.js';
        const rec = (extra) => ({ isSubagent: true, groupId: 'x', subagentRole: 'Scout', root: { dataset: {} }, ...extra });
        const asked = factsOf(rec({ requestedExecutor: { kind: 'agent_session', harness: 'claude', model: 'claude-opus-5-5' } }));
        const ranRec = rec({ executorChip: { harness: 'codex', observation: { model: 'gpt-6.2-astra', model_source: 'observed' } },
            requestedExecutor: { kind: 'agent_session', harness: 'codex', model: 'gpt-6.2-sol' } });
        const ran = factsOf(ranRec);
        const route = factsOf(rec({ requestedExecutor: { kind: 'agent_session', harness: 'claudexor', model: 'codex=gpt-6.2-sol' } }));
        // A root's own model fact (card_model.js) stands over the chip a session its run started brings to its line.
        const lead = factsOf(rec({ isSubagent: false, executorChip: { harness: 'codex' },
            cardModel: { view: { said: { said: { short: 'claude-opus-5.5', lane: 'api', harness: '', sourceLabel: 'API' } } } } }));
        const api = (m) => factsOf(rec({}), () => m);
        const flash = api('openrouter::deepseek/deepseek-v4-flash'), pro = api('openrouter::deepseek/deepseek-v4-pro');
        const minimax = api('openrouter::minimax/minimax-m3.1-flash');
        const none = factsOf(rec({}));
        const done = factsOf(rec({ root: { dataset: { finished: '1' } } }));
        const views = [['moving', 'ink'], ['dot', 'ok'], ['dot', 'owner'], ['moving', 'ink'], ['dot', 'failed'], ['ring', 'ink'],
            ['still', 'ink']].map(([shape, hue]) => ({ view: { shape, hue } }));
        console.log(JSON.stringify({
            asked: [asked.basis, asked.modelWords, asked.harnessName, asked.harnessWords],
            ran: [ran.basis, ran.modelWords, ran.harnessName, modelWords(liveCardModel(ranRec).line)],
            route: [route.basis, route.modelWords], lead: [lead.modelWords, lead.harnessName], variants: [flash.modelWords, pro.modelWords, minimax.modelWords],
            sigs: flash.sig !== pro.sig, subs: [asked.subs, flash.subs],
            short: [['claude-opus-5-5', 'Claude Code'], ['claude-opus-5-5[1m]', 'Claude Code'], ['claude-opus-5-5', 'Cursor'],
                ['gpt-6.2-astra', 'Codex'], ['codex-mini-latest', 'Codex'], ['glm-5.3 (local)', 'API'],
                ['gemini-4-carbon-high', 'Antigravity']].map(([m, mark]) => modelShortForms(m, mark)),
            none: [none.basis, none.modelWords, none.subs.length, none.presentation], done: done.modelWords,
            states: [stateOf({ shape: 'pause', hue: 'ink' }), stateOf({ shape: 'none', hue: 'ink' }), stateOf({ shape: 'still', hue: 'ink' })],
            counts: teamCounts(views).map((c) => [c.key, c.n, c.words]),
        }));
    """)
    assert out["asked"] == ["requested", "requested claude-opus-5-5", "Claude Code", "requested Claude Code"]
    assert out["ran"] == ["known", "gpt-6.2-astra", "Codex", "gpt-6.2-astra"]        # the card line's words, to the letter
    assert out["route"] == ["requested", "requested gpt-6.2-sol"]                     # not `codex=…`: Details keep the route
    assert out["lead"][0] == "claude-opus-5.5" and out["lead"][1] != "Codex", out["lead"]
    assert out["variants"] == ["deepseek-v4-flash", "deepseek-v4-pro", "minimax-m3.1-flash"] and out["sigs"]
    assert out["subs"] == [["requested claude-opus-5-5", "requested opus-5-5", "req. claude-opus-5-5", "req. opus-5-5"],
                           ["deepseek-v4-flash", "deepseek…flash", "…v4-flash", "…flash"]]
    assert out["short"] == [["opus-5-5"], ["opus-5-5[1m]"], ["…opus-5-5"], ["gpt…astra", "…6.2-astra", "…astra"],
                            ["mini-latest", "…latest"], [], ["gemini…carbon-high", "…4-carbon-high", "…carbon-high", "…high"]]
    assert out["none"] == ["unknown", "model not confirmed yet", 0, None] and out["done"] == "model not recorded"
    assert out["states"] == ["paused", "", "waiting"]
    assert out["counts"] == [["owner", 1, "1 waiting for you"], ["working", 2, "2 working"], ["waiting", 1, "1 waiting"],
                             ["unconfirmed", 1, "1 unconfirmed"], ["failed", 1, "1 failed"], ["done", 1, "1 done"]]


def test_ten_generations_keep_the_read_team_inside_a_phones_map():
    """Ten generations down one line of work, read at a phone's width and narrower, and on a wide card: whatever is
    selected, nothing passes the map's edge and no token covers another; the selected member and the read team's parent
    keep their tokens, with the selected one's model whole in its own words where it has a caption. Where a token each
    does not fit, the earliest generations wait behind one "…" on the trunk that holds them in order, and the path's
    trace still reaches the selection through it. A wide card draws every generation."""
    rows = _node("""
        const list = [root];
        let parent = 'r';
        for (let g = 1; g <= 10; g += 1) {
            for (let i = 0; i < 4; i += 1) list.push({ id: `g${g}-${i}`, parent, name: `Generation ${g} part ${i + 1}`, live: true,
                subs: ['deepseek-v4-flash · $1.20', 'deepseek-v4-flash'] });
            parent = `g${g}-0`;
        }
        const T = mapTree(list), out = [];
        for (const sel of ['g10-1', 'g9-0', 'g5-0']) for (const width of [200, 260, 289, 320, 342, 1060]) {
            const G = layoutMap(T, sel, { width, measure }), s = G.box.get(`n:${sel}`);
            out.push({ sel, width, F: G.F, fold: G.fold, path: G.pathKeys, ids: T.path(T.by.get(sel)).slice(1).map((n) => n.id),
                kinds: G.els.filter((e) => e.kind === 'fold').map((e) => [e.k, e.count, e.ids]),
                selK: s ? [s.kind, s.sub] : null, FK: G.box.get(`n:${G.F}`)?.kind || '', outside: outside(G), overlaps: overlaps(G),
                trace: tracePath(G, at0(G)).length > 0 });
        }
        console.log(JSON.stringify(out));
    """)
    for row in rows:
        assert row["outside"] == [] and row["overlaps"] == [] and row["trace"], row
        assert row["selK"] and row["FK"] in ("leaf", "mark"), row
        if row["selK"][0] == "leaf":
            assert row["selK"][1].startswith("deepseek-v4-flash"), row
        fold = row["fold"]
        folded = fold["ids"] if fold else []
        assert folded == row["ids"][:len(folded)], row                    # the earliest, in order
        if fold:
            assert row["kinds"] == [[fold["k"], len(folded), folded]] and row["path"][:2] == ["n:r", fold["k"]], row
        # Every generation on the selection's path stands once: in the fold or as its own token on the trunk.
        assert row["path"][-1] == f"n:{row['sel']}", row
        assert [k for k in row["path"] if k.startswith("n:")][1:] == [f"n:{i}" for i in row["ids"][len(folded):]], row
    by = {(r["sel"], r["width"]): r for r in rows}
    assert by[("g9-0", 289)]["fold"] and by[("g9-0", 289)]["selK"][0] == "leaf"   # a 320px phone's card, its coordinator read
    assert not any(by[(sel, 1060)]["fold"] for sel in ("g10-1", "g9-0", "g5-0"))


def test_namesakes_part_again_when_their_facts_change():
    """Two scouts of one team with one name and one requested model, under different executors: each line says which
    executor it is. When one executor reports another model, the team's captions are made again from the current facts,
    together: each line says its own model, and neither keeps the executor it needed only to tell the two apart."""
    out = _node("""
        const scout = (id, harnessName, subs) => ({ id, parent: 'r', name: 'Scout', live: true, harnessName, subs });
        const asked = ['requested gpt-6.2-sol', 'req. gpt-6.2-sol'];
        const T0 = mapTree([root, scout('a', 'Cursor', asked), scout('b', 'Claude Code', asked), scout('c', 'Codex', ['kimi-k3'])]);
        const G = layoutMap(T0, 'r', { width: 1060, measure });
        const read = G.els.filter((e) => e.team), say = () => read.map((e) => [e.id, e.sub, Boolean(e.twin)]);
        const before = say();
        const T1 = mapTree([root, scout('a', 'Cursor', ['gpt-6.2-astra']), scout('b', 'Claude Code', asked), scout('c', 'Codex', ['kimi-k3'])]);
        for (const e of read) e.n = T1.by.get(e.id);
        captionTeam(T1, read, measure);
        console.log(JSON.stringify({ before, after: say() }));
    """)
    before = {i: (sub, twin) for i, sub, twin in out["before"]}
    assert before["a"][1] and before["b"][1] and not before["c"][1], out
    assert before["a"][0].startswith("Cursor") and before["b"][0].startswith("Claude Code"), out
    assert out["after"] == [["a", "gpt-6.2-astra", False], ["b", "requested gpt-6.2-sol", False], ["c", "kimi-k3", False]], out


def test_variants_of_one_family_read_apart_on_a_phone():
    """Six namesakes, each on its own model, read on a phone's map and on a wide card: every model line keeps its variant
    and its family or version, fits its room and differs from its neighbours'; a narrow line first drops the word after
    the family (`deepseek…flash`), the word its executor's mark says or the identifier's start, and the token's name
    keeps the whole identifier. One value here is longer than any form of it: a request for a tagged model on a 320px phone's
    map (`req. opus-5-5[1m]`, 109px at this pitch, in a 92px room), which the browser ends in an ellipsis."""
    out = _node("""
        import { factsOf } from './web/modules/task_map_facts.js';
        const rec = (extra) => ({ isSubagent: true, groupId: 'x', subagentRole: 'Scout', root: { dataset: {} }, ...extra });
        const api = (m) => factsOf(rec({}), () => m);
        const facts = {
            a: api('openrouter::deepseek/deepseek-v4-flash'), b: api('openrouter::deepseek/deepseek-v4-pro'),
            c: api('openrouter::minimax/minimax-m3.1-flash'), d: api('google/gemini-4-carbon-high'),
            e: factsOf(rec({ requestedExecutor: { kind: 'agent_session', harness: 'claude', model: 'claude-opus-5-5[1m]' } })),
            f: factsOf(rec({ executorChip: { harness: 'codex', observation: { model: 'gpt-6.2-astra', model_source: 'observed' } } })),
        };
        const list = [root, ...Object.entries(facts).map(([id, f]) => ({ id, parent: 'r', name: 'Scout', live: true,
            harnessName: f.harnessName, subs: f.subs }))];
        const T = mapTree(list), out = [];
        for (const width of [270, 340, 1060]) {
            const G = layoutMap(T, 'r', { width, measure });
            out.push({ width, outside: outside(G), said: Object.fromEntries(Object.entries(facts).map(([id, f]) => [id, f.modelWords])),
                read: G.els.filter((e) => e.team).map((e) => [e.id, e.sub, e.w - 4, measure(e.sub, 400)]) });
        }
        console.log(JSON.stringify(out));
    """)
    keep = {"a": "flash", "b": "pro", "c": "flash", "d": "carbon-high", "e": "opus-5-5[1m]", "f": "astra"}
    kin = {"a": ("deepseek", "v4"), "b": ("deepseek", "v4"), "c": ("minimax", "m3.1"), "d": ("gemini", "4-"),
           "e": ("opus",), "f": ("gpt", "6.2")}
    for row in out:
        assert row["outside"] == [] and len(row["read"]) == 6, row
        subs = [sub for _, sub, _, _ in row["read"]]
        assert len(set(subs)) == 6, row                                           # no two lines read alike
        for member, sub, room, width in row["read"]:
            assert keep[member] in sub and any(k in sub for k in kin[member]), (member, sub)
            assert width <= room or (member, row["width"]) == ("e", 270), (member, sub, room, width)
        assert row["said"] == {"a": "deepseek-v4-flash", "b": "deepseek-v4-pro", "c": "minimax-m3.1-flash",
                               "d": "gemini-4-carbon-high", "e": "requested claude-opus-5-5[1m]", "f": "gpt-6.2-astra"}, row
    wide = {member: sub for member, sub, _, _ in out[-1]["read"]}
    assert wide["a"] == "deepseek-v4-flash" and wide["f"] == "gpt-6.2-astra", wide   # a wide card says them whole
    phone = {member: sub for member, sub, _, _ in out[0]["read"]}
    assert (phone["a"], phone["b"], phone["c"]) == ("deepseek…flash", "deepseek…pro", "minimax…flash"), phone


def test_a_long_stamped_model_keeps_its_family_before_its_build_stamp():
    """A long identifier with a build stamp (synthetic `deepseek-v4.1-flash-1017`) in a narrow node: the stamp goes
    first, then the word after the family, and where only one more word fits, the family stays behind an ellipsis,
    never the stamp's tail alone (`…flash-1017`). Rooms are a phone's and a 550px card's read column. The token's name,
    the list and the line pairing spend or `requested` keep the whole identifier; a cut form never pairs with them. In one
    team, members whose cut lines would read alike (`deepseek…`) take forms that part them, and a sibling variant whose
    `deepseek…pro` fits keeps it."""
    out = _node("""
        import { factsOf } from './web/modules/task_map_facts.js';
        const rec = (extra) => ({ isSubagent: true, groupId: 'x', subagentRole: 'Survey team', root: { dataset: {} }, ...extra });
        const api = (m, extra = {}) => factsOf(rec(extra), () => m);
        const flash = api('openrouter::deepseek/deepseek-v4.1-flash-1017');
        const paid = api('openrouter::deepseek/deepseek-v4.1-flash-1017', { costMeta: { final: true, meta: ['$0.42'] } });
        const pro = api('openrouter::deepseek/deepseek-v4.1-pro-1017');
        const reasoner = api('openrouter::deepseek/deepseek-r2-reasoner-0528');
        const node = (id, f) => ({ id, parent: 'r', name: 'Survey team', live: true, harnessName: f.harnessName, subs: f.subs });
        const lines = (members, w) => {
            const T = mapTree([root, ...members.map(([id, f]) => node(id, f))]);
            const team = members.map(([id]) => ({ n: T.by.get(id), w }));
            captionTeam(T, team, measure);
            return team.map((e) => e.sub);
        };
        console.log(JSON.stringify({
            alone: [89, 105, 135, 160].map((w) => lines([['a', flash]], w)[0]),
            pair: lines([['a', flash], ['b', pro]], 89), clash: lines([['a', flash], ['c', reasoner]], 89),
            said: [flash.modelWords, paid.modelWords, flash.subs, paid.subs],
        }));
    """)
    # Rooms of 85, 101, 131 and 156px at this pitch; at 85 `deepseek…flash` (90px) is 5px too wide.
    assert out["alone"] == ["deepseek…", "deepseek…flash", "deepseek-v4.1-flash…", "deepseek-v4.1-flash-1017"]
    assert out["pair"] == ["deepseek…", "deepseek…pro"]
    assert len(set(out["clash"])) == 2 and out["clash"][0] == "…flash-1017", out["clash"]
    whole, paid_whole, subs, paid_subs = out["said"]
    assert whole == "deepseek-v4.1-flash-1017" and paid_whole == "deepseek-v4.1-flash-1017 · $0.42"
    assert subs == ["deepseek-v4.1-flash-1017", "deepseek-v4.1-flash…", "deepseek…flash", "deepseek…",
                    "…v4.1-flash-1017", "…flash-1017"]
    assert paid_subs == ["deepseek-v4.1-flash-1017 · $0.42", *subs]
