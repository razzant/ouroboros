"""The subagent map's pure parts and its tokens' facts (docs/DESIGN.md §5 "The subagent map", the owner's A2 "Развилка").

task_map_layout.js is pure, so these run it in node on real-shaped trees: which members of a team stand as the fork's
rows, the curve from the centre token to a row, whose fork a member is read in, and what the Team list names, which is
what its door counts. task_map_facts.js's fact readers and task_map_rows.js's line run on records shaped like chat.js's.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from tests.group_run import run_in_group

ROOT = Path(__file__).parents[1]
PRELUDE = """
import { mapTree, front, forkPath, rosterOf, teamOwner, ROWS } from './web/modules/task_map_layout.js';
// Members as task_map.js lists them (their own facts merged in): every third working, the rest done.
const team = (n, parent = 'r', tag = 'Check part') => Array.from({ length: n }, (_, i) => ({
    id: `${parent}-${i}`, parent, name: `${tag} ${i + 1}`, live: i % 3 === 0,
    view: i % 3 === 0 ? { shape: 'moving', hue: 'ink' } : { shape: 'dot', hue: 'ok' } }));
const root = { id: 'r', parent: null, name: 'Root', live: true, view: { shape: 'moving', hue: 'ink' } };
const ids = (list) => list.map((n) => n.id);
"""


def _node(body: str):
    node = shutil.which('node')
    assert node, 'the map geometry runs in the provided Node runtime'
    result = run_in_group([node, '--input-type=module', '-e', PRELUDE + body], cwd=ROOT, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_team_of_four_stands_whole_and_a_larger_one_names_three_and_leaves_the_last_row_to_the_rest():
    """1, 4, 5, 38 and 300 helpers under the root: the fork names every member while four fit, and three of a larger team,
    the working ones first, each row in the team's own order, so its fourth row can stand for everyone else; a lead's buds
    are four either way. The root's list names every member exactly once, in the tree's order and with no way down (each
    is the root's own), and the door's count is the number it names."""
    out = _node("""
        import { rowsFor } from './web/modules/task_map_layout.js';
        const out = [];
        for (const n of [1, 4, 5, 38, 300]) {
            const T = mapTree([root, ...team(n)]), group = T.kids('r'), shown = front(T, group, '', null, rowsFor(T.count('r')));
            const all = rosterOf(T, 'r', { whole: true });
            out.push({ n, rows: ids(shown), order: shown.every((m, i) => !i || group.indexOf(m) > group.indexOf(shown[i - 1])),
                buds: front(T, group).length,
                listed: ids(all.rows.map((r) => r.n)), ways: all.rows.filter((r) => r.path.length).length,
                door: T.count('r', true), members: all.members.length, own: rosterOf(T, 'r').members.length });
        }
        console.log(JSON.stringify({ rows: ROWS, out }));
    """)
    assert out["rows"] == 4
    for row in out["out"]:
        n = row["n"]
        assert row["listed"] == [f"r-{i}" for i in range(n)] and row["ways"] == 0, row
        assert row["door"] == row["members"] == row["own"] == n, row
        assert row["order"] and len(row["rows"]) == (n if n <= 4 else 3) and row["buds"] == min(n, 4), row
    rows = {row["n"]: row["rows"] for row in out["out"]}
    assert rows[4] == ["r-0", "r-1", "r-2", "r-3"] and rows[5] == ["r-0", "r-1", "r-3"]
    assert rows[38] == rows[300] == ["r-0", "r-3", "r-6"]                 # every third works: they stand first


def test_a_team_counts_and_orders_everyone_named_for_it_a_card_here_or_not():
    """The server names a team's members in their order (`teamOf`): a card stands in that order however the page got it,
    one the server did not name after them as it came, so a reload that brings the cards in another order changes no
    namesake's number and no row. The count takes in the members with no card on the page, once each and with their own
    teams, and a card counts where it stands; with no list from the server it is the cards alone."""
    out = _node("""
        import { inTeamOrder } from './web/modules/task_map_layout.js';
        const at = (id, parent, name) => ({ id, parent, name, live: true, view: { shape: 'moving', hue: 'ink' } });
        const cards = { a: at('a', 'r', 'Scout'), b: at('b', 'r', 'Scout'), c: at('c', 'r', 'Clerk'), late: at('late', 'r', 'Scout'), g: at('g', 'c', 'Probe') };
        const named = { r: ['a', 'b', 'c', 'quiet'], c: ['g'], quiet: ['q1', 'q2'] }, teamOf = (id) => named[id] || [];
        const seen = (order, of = teamOf) => {
            const line = inTeamOrder(order, of('r'), (id) => id);
            const T = mapTree([root, ...line.flatMap((id) => (id === 'c' ? [cards.c, cards.g] : [cards[id]]))], 'Root', of);
            return { line, twins: Object.fromEntries(['a', 'b', 'late'].map((id) => [id, T.twin(id)])),
                own: T.count('r'), whole: T.count('r', true), lead: T.count('c'), leaf: T.count('a'), away: T.count('quiet') };
        };
        // A card that stands under another parent than the list names for it.
        const moved = mapTree([root, cards.a, at('b', 'a', 'Scout'), cards.c], 'Root', teamOf);
        console.log(JSON.stringify({ first: seen(['a', 'b', 'c', 'late']), again: seen(['late', 'c', 'b', 'a']), alone: seen(['c', 'a'], () => []),
            moved: [moved.count('r'), moved.count('a'), moved.count('r', true)] }));
    """)
    assert out["first"] == out["again"], out
    assert out["first"] == {"line": ["a", "b", "c", "late"], "twins": {"a": 0, "b": 2, "late": 3},
                            "own": 5, "whole": 8, "lead": 1, "leaf": 0, "away": 2}, out
    assert out["alone"]["line"] == ["c", "a"] and (out["alone"]["own"], out["alone"]["whole"], out["alone"]["away"]) == (2, 3, 0), out
    assert out["moved"] == [3, 1, 7], out          # a, c and the cardless one; b under a; g, q1 and q2 with them


def test_the_chosen_member_and_the_owners_move_stand_and_rows_keep_their_places():
    """Twelve helpers: the one waiting for the owner stands first, then working ones and leads; the member the reader
    chose always stands, in the team's order. Rows the fork drew keep their places while they still stand, whatever
    grows busier; the chosen one takes the quietest one's slot, and a slot left free takes the next by that order. A
    branch whose lead finished keeps its row while work runs below it."""
    out = _node("""
        const list = [root, ...team(12)];
        list[11] = { ...list[11], live: true, view: { shape: 'dot', hue: 'owner' } };          // r-10 waits for the owner
        const T = mapTree(list), group = T.kids('r'), held = ['r-1', 'r-2', 'r-4', 'r-5'];
        const gone = mapTree(list.filter((n) => n.id !== 'r-2'));
        const quiet = (extra) => mapTree([root, ...team(6).map((m) => ({ ...m, live: false, view: { shape: 'dot', hue: 'ok' } })),
            { id: 'k', parent: 'r-4', name: 'Probe', live: false, view: { shape: 'dot', hue: 'ok' } }, ...extra]);
        const Q = quiet([]), W = quiet([{ id: 'w', parent: 'r-5', name: 'Worker', live: true, view: { shape: 'moving', hue: 'ink' } }]);
        console.log(JSON.stringify({
            fresh: ids(front(T, group)), chosen: ids(front(T, group, 'r-11')), held: ids(front(T, group, '', held)),
            full: ids(front(T, group, 'r-9', held)), freed: ids(front(gone, gone.kids('r'), '', held)),
            leads: ids(front(Q, Q.kids('r'))), below: ids(front(W, W.kids('r'))),
        }));
    """)
    assert out["fresh"] == ["r-0", "r-3", "r-6", "r-10"]
    assert out["chosen"] == ["r-0", "r-3", "r-10", "r-11"]
    assert out["held"] == ["r-1", "r-2", "r-4", "r-5"]
    assert out["full"] == ["r-1", "r-2", "r-4", "r-9"]
    assert out["freed"] == ["r-1", "r-4", "r-5", "r-10"]
    assert out["leads"] == ["r-0", "r-1", "r-2", "r-4"]                   # a lead before a done helper
    assert out["below"] == ["r-0", "r-1", "r-4", "r-5"]                   # r-5 finished, its worker works


def test_a_member_is_read_in_its_own_teams_fork_and_the_list_says_its_way_down():
    """Twelve coordinators with 25 workers each and a grandchild: a leaf is read in its parent's fork and a lead in its
    own; the root's list names all 313 once in the tree's order, the grandchild after its lead and saying its way down
    from the root's own team; a lead's list names its own team with no way down, a lead of one included; a lead whose
    own work is done stays busy while its grandchild works. A tree with no helper and members the root cannot reach
    stand as nothing; one whose parent is unknown hangs under the root."""
    out = _node("""
        const list = [root];
        for (let c = 0; c < 12; c += 1) {
            list.push({ id: `c${c}`, parent: 'r', name: `Coordinator ${c}`, live: true, view: { shape: 'moving', hue: 'ink' } });
            list.push(...team(25, `c${c}`, 'Worker'));
        }
        list.push({ id: 'g', parent: 'c3-7', name: 'Grandchild probe', live: true, view: { shape: 'moving', hue: 'ink' } });
        const T = mapTree(list), all = rosterOf(T, 'r', { whole: true });
        const at = (id) => all.rows.findIndex((r) => r.n.id === id), lead = rosterOf(T, 'c3'), one = rosterOf(T, 'c3-7');
        const B = mapTree([root]);
        const S = mapTree([root, { id: 'x', parent: 'gone', name: 'Stray' }, { id: 'y', parent: 'y', name: 'Self' },
            { id: 'a', parent: 'b', name: 'A' }, { id: 'b', parent: 'a', name: 'B' }]);
        console.log(JSON.stringify({
            owners: ['g', 'c3-7', 'c3', 'c3-8', 'r'].map((id) => teamOwner(T, T.by.get(id)).id),
            path: ids(T.path(T.by.get('g'))), way: ids(all.rows[at('g')].path), after: at('g') - at('c3-7'),
            listed: all.rows.length, unique: new Set(all.rows.map((r) => r.n.id)).size, door: T.nodes.length - 1,
            lead: [lead.members.length, lead.rows.every((r) => !r.path.length), T.kids('c3').length],
            one: [ids(one.members), one.rows[0].kids, T.kids('c3-7').length], leaf: rosterOf(T, 'g').members.length,
            kids: ['g', 'c3', 'c3-7'].map((id) => all.rows[at(id)].kids), busy: ['c3-7', 'c3-8', 'c3'].map((id) => T.busy(id)),
            bare: [B.nodes.length, B.kids('r').length, rosterOf(B, 'r', { whole: true }).rows.length, front(B, B.kids('r')).length],
            stray: [ids(S.kids('r')), ids(S.nodes), rosterOf(S, 'r', { whole: true }).rows.length],
        }));
    """)
    assert out["owners"] == ["c3-7", "c3-7", "c3", "c3", "r"]
    assert out["path"] == ["r", "c3", "c3-7", "g"] and out["way"] == ["c3", "c3-7"] and out["after"] == 1
    assert out["listed"] == out["unique"] == out["door"] == 12 + 12 * 25 + 1
    assert out["lead"] == [25, True, 25] and out["one"] == [["g"], 0, 1] and out["leaf"] == 0
    assert out["kids"] == [0, 25, 1]
    assert out["busy"] == [3, 0, 3]
    assert out["bare"] == [1, 0, 0, 0]
    assert out["stray"] == [["x", "y"], ["r", "x", "y"], 2]


def test_ten_generations_say_their_whole_way_down_and_read_their_own_team():
    """Ten generations down one line of work, six members each, the line through each team's last: the root's list
    names all sixty once, the deepest saying its nine leads in order and a search finding a generation with its way;
    a member is read in its parent's fork; the root's fork keeps the branch where work still runs nine generations down,
    and a lead's fork stands the member chosen there."""
    out = _node("""
        const list = [root];
        let parent = 'r';
        for (let g = 1; g <= 10; g += 1) {
            for (let i = 0; i < 6; i += 1) {
                const works = g === 10 && i === 1;
                list.push({ id: `g${g}-${i}`, parent, name: `Generation ${g} part ${i + 1}`, live: works,
                    view: works ? { shape: 'moving', hue: 'ink' } : { shape: 'dot', hue: 'ok' } });
            }
            parent = `g${g}-5`;
        }
        const T = mapTree(list), all = rosterOf(T, 'r', { whole: true }), row = (id) => all.rows.find((r) => r.n.id === id);
        console.log(JSON.stringify({
            n: all.rows.length, door: T.nodes.length - 1, unique: new Set(all.rows.map((r) => r.n.id)).size,
            deep: ids(row('g10-1').path), first: row('g1-3').path.length,
            owners: ['g10-1', 'g9-5', 'g5-5', 'g5-2'].map((id) => teamOwner(T, T.by.get(id)).id),
            team: [ids(rosterOf(T, 'g9-5').members), rosterOf(T, 'g9-5').rows.some((r) => r.path.length)],
            found: rosterOf(T, 'r', { whole: true, query: 'GENERATION 10' }).rows.map((r) => [r.n.id, r.path.length]),
            busy: ['g1-5', 'g9-5', 'g1-1'].map((id) => T.busy(id)),
            fork: ids(front(T, T.kids('r'))), chosen: ids(front(T, T.kids('g9-5'), 'g10-4')),
        }));
    """)
    assert out["n"] == out["door"] == out["unique"] == 60
    assert out["deep"] == [f"g{g}-5" for g in range(1, 10)] and out["first"] == 0
    assert out["owners"] == ["g9-5", "g9-5", "g5-5", "g4-5"]
    assert out["team"] == [[f"g10-{i}" for i in range(6)], False]
    assert out["found"] == [[f"g10-{i}", 9] for i in range(6)]
    assert out["busy"] == [3, 3, 0]
    assert out["fork"] == ["g1-0", "g1-1", "g1-2", "g1-5"]                # the working branch stands
    assert out["chosen"] == ["g10-0", "g10-1", "g10-2", "g10-4"]


def test_namesakes_read_apart_by_their_number_and_their_way_down():
    """Three scouts of one team and a fourth under another lead: in one team the first keeps its name as the others
    arrive and each later one takes its number in order of appearance; the other lead's scout is its own team's first,
    and the root's list tells it apart by its way down. A search finds members by model, executor, state word, title
    and id, whatever their case, and a model not confirmed is no model to find."""
    out = _node("""
        const scout = (id, parent = 'r', extra = {}) => ({ id, parent, name: 'Scout', live: true, view: { shape: 'moving', hue: 'ink' }, ...extra });
        const lead = { id: '9d21ff08', parent: 'r', name: 'Survey lead', live: true, view: { shape: 'moving', hue: 'ink' } };
        const a = scout('7f3a91c2', 'r', { word: 'Working', harnessName: 'Codex', basis: 'known', modelWords: 'gpt-6.2-astra' });
        const b = scout('7f3a91c3', 'r', { word: 'Waiting for you', harnessName: 'Claude Code', basis: 'requested',
            modelWords: 'requested claude-opus-5-5' });
        const d = scout('b44e0d19', lead.id, { word: 'Queued', basis: 'unknown', modelWords: 'model not confirmed yet' });
        const c = scout('5c0e2a77', 'r', { title: 'Check the release notes' });
        const twins = [[a], [a, b], [a, b, lead, d, c]].map((s) => { const T = mapTree([root, ...s]); return s.map((n) => T.twin(n.id)); });
        const T = mapTree([root, a, b, lead, d, c]);
        const find = (q, owner = 'r', whole = true) => rosterOf(T, owner, { whole, query: q }).rows.map((r) => [r.n.id, r.path.map((p) => p.name)]);
        console.log(JSON.stringify({ twins, all: find(''), astra: find('ASTRA'), claude: find('claude code'), opus: find('opus'),
            owner: find('waiting for'), id: find('b44e'), title: find('release notes'), unconfirmed: find('confirmed'),
            lead: find('', lead.id, false) }));
    """)
    assert out["twins"] == [[0], [0, 2], [0, 2, 0, 0, 3]]
    assert out["all"] == [["7f3a91c2", []], ["7f3a91c3", []], ["9d21ff08", []], ["b44e0d19", ["Survey lead"]], ["5c0e2a77", []]]
    assert out["astra"] == [["7f3a91c2", []]]
    assert out["claude"] == out["opus"] == out["owner"] == [["7f3a91c3", []]]
    assert out["id"] == [["b44e0d19", ["Survey lead"]]] and out["title"] == [["5c0e2a77", []]]
    assert out["unconfirmed"] == []
    assert out["lead"] == [["b44e0d19", []]]                             # a lead's list: its own, no way down


def test_a_rows_curve_leaves_the_centre_level_and_arrives_level():
    """The fork's thin S-curve from the team's centre token to a row's token, above, level with and below it and on a
    narrow card: it starts at the centre and ends at the row, leaves the centre level and arrives level, its handles at
    68% and 32% of the way across, and never passes beyond either end."""
    out = _node("""
        const a = { x: 22, y: 90 }, ends = [{ x: 180, y: 20.04 }, { x: 180, y: 90 }, { x: 180, y: 166.66 }, { x: 44.5, y: 140 }];
        console.log(JSON.stringify(ends.map((z) => {
            const d = forkPath(a, z), numbers = d.match(/-?\\d+(?:\\.\\d+)?/g).map(Number);
            const [mx, my, c1x, c1y, c2x, c2y, ex, ey] = numbers;
            const at = (t) => { const u = 1 - t; return [u * u * u * mx + 3 * u * u * t * c1x + 3 * u * t * t * c2x + t * t * t * ex,
                u * u * u * my + 3 * u * u * t * c1y + 3 * u * t * t * c2y + t * t * t * ey]; };
            const inside = Array.from({ length: 21 }, (_, i) => at(i / 20)).every(([x, y]) => x >= Math.min(mx, ex) - 1e-9
                && x <= Math.max(mx, ex) + 1e-9 && y >= Math.min(my, ey) - 1e-9 && y <= Math.max(my, ey) + 1e-9);
            return { z, d, commands: d.replace(/[^A-Za-z]/g, ''), count: numbers.length, ends: [mx, my, ex, ey],
                handles: [c1x, c1y, c2x, c2y], inside };
        })));
    """)
    for row in out:
        x, y = row["z"]["x"], row["z"]["y"]
        dx = x - 22
        assert row["commands"] == "MC" and row["count"] == 8 and row["inside"], row   # one cubic, however it is spelled
        assert [abs(v - w) <= 0.051 for v, w in zip(row["ends"], [22, 90, x, y])] == [True] * 4, row
        assert [abs(v - w) <= 0.051 for v, w in zip(row["handles"], [22 + dx * 0.68, 90, 22 + dx * 0.32, y])] == [True] * 4, row


def test_a_tokens_facts_come_from_its_own_record_and_say_a_request_as_requested():
    """A session child before its executor reports shows the harness and the model its delegation requested, said as
    requested; an observed executor its own model; a record naming no model says so in words, never a guessed one. The
    model is said in the card line's own words (one source, harness_presentation), its variant kept and a route's
    spelling dropped, so two variants of one family never read alike; a fork row says it beside its executor's mark less
    the word the mark says (`opus-5-5` by Claude Code's, whole by Cursor's), its name alone: that it was only asked for,
    and its spend, are in the words of the list and the accessible name (`requested …`). The team's counts read the marks
    in order of urgency, and a still mark (queued, rejoining, asleep, waiting for access) is counted as waiting."""
    out = _node("""
        import { factsOf, stateOf, teamCounts } from './web/modules/task_map_facts.js';
        import { liveCardModel } from './web/modules/chat_activity.js';
        import { markedModel, modelWords } from './web/modules/harness_presentation.js';
        const rec = (extra) => ({ isSubagent: true, groupId: 'x', subagentRole: 'Scout', root: { dataset: {} }, ...extra });
        const asked = factsOf(rec({ requestedExecutor: { kind: 'agent_session', harness: 'claude', model: 'claude-opus-5-5' } }));
        const ranRec = rec({ executorChip: { harness: 'codex', observation: { model: 'gpt-6.2-astra', model_source: 'observed' } },
            requestedExecutor: { kind: 'agent_session', harness: 'codex', model: 'gpt-6.2-sol' } });
        const ran = factsOf(ranRec);
        const route = factsOf(rec({ requestedExecutor: { kind: 'agent_session', harness: 'claudexor', model: 'codex=gpt-6.2-sol' } }));
        const cursor = factsOf(rec({ executorChip: { harness: 'cursor', observation: { model: 'claude-opus-5-5', model_source: 'observed' } } }));
        // A root's own model fact (card_model.js) stands over the chip a session its run started brings to its line.
        const lead = factsOf(rec({ isSubagent: false, executorChip: { harness: 'codex' },
            cardModel: { view: { said: { said: { short: 'claude-opus-5.5', lane: 'api', harness: '', sourceLabel: 'API' } } } } }));
        const api = (m, extra = {}) => factsOf(rec(extra), () => m);
        const flash = api('openrouter::deepseek/deepseek-v4-flash'), pro = api('openrouter::deepseek/deepseek-v4-pro');
        const minimax = api('openrouter::minimax/minimax-m3.1-flash');
        const paid = api('openrouter::deepseek/deepseek-v4.1-flash-1017', { costMeta: { final: true, meta: ['$0.42'] } });
        const askedPaid = factsOf(rec({ costMeta: { final: true, meta: ['$0.42'] },
            requestedExecutor: { kind: 'agent_session', harness: 'claude', model: 'claude-opus-5-5' } }));
        const none = factsOf(rec({}));
        const done = factsOf(rec({ root: { dataset: { finished: '1' } } }));
        const views = [['moving', 'ink'], ['dot', 'ok'], ['dot', 'owner'], ['moving', 'ink'], ['dot', 'failed'], ['ring', 'ink'],
            ['still', 'ink']].map(([shape, hue]) => ({ view: { shape, hue } }));
        console.log(JSON.stringify({
            asked: [asked.basis, asked.modelWords, asked.harnessName, asked.harnessWords, asked.model],
            ran: [ran.basis, ran.modelWords, ran.harnessName, modelWords(liveCardModel(ranRec).line), ran.model],
            route: [route.basis, route.modelWords, route.model], cursor: [cursor.harnessName, cursor.model],
            lead: [lead.modelWords, lead.harnessName], variants: [flash, pro, minimax].map((f) => [f.modelWords, f.model]),
            sigs: flash.sig !== pro.sig, paid: [paid.modelWords, paid.model, askedPaid.modelWords, askedPaid.model],
            marked: [['claude-opus-5-5', 'Claude Code'], ['claude-opus-5-5[1m]', 'Claude Code'], ['claude-opus-5-5', 'Cursor'],
                ['gpt-6.2-astra', 'Codex'], ['codex-mini-latest', 'Codex'], ['glm-5.3 (local)', 'API'],
                ['gemini-4-carbon-high', 'Antigravity']].map(([m, mark]) => markedModel(m, mark)),
            none: [none.basis, none.modelWords, none.model, none.presentation], done: [done.modelWords, done.model],
            states: [stateOf({ shape: 'pause', hue: 'ink' }), stateOf({ shape: 'none', hue: 'ink' }), stateOf({ shape: 'still', hue: 'ink' })],
            counts: teamCounts(views).map((c) => [c.key, c.n, c.words]),
        }));
    """)
    assert out["asked"] == ["requested", "requested claude-opus-5-5", "Claude Code", "requested Claude Code", "opus-5-5"]
    assert out["ran"] == ["known", "gpt-6.2-astra", "Codex", "gpt-6.2-astra", "gpt-6.2-astra"]   # the card line's words
    assert out["route"] == ["requested", "requested gpt-6.2-sol", "gpt-6.2-sol"]                  # Details keep the route
    assert out["cursor"] == ["Cursor", "claude-opus-5-5"]                     # its mark says another word: whole
    assert out["lead"][0] == "claude-opus-5.5" and out["lead"][1] != "Codex", out["lead"]
    assert out["variants"] == [["deepseek-v4-flash"] * 2, ["deepseek-v4-pro"] * 2, ["minimax-m3.1-flash"] * 2] and out["sigs"]
    assert out["paid"] == ["deepseek-v4.1-flash-1017 · $0.42", "deepseek-v4.1-flash-1017",
                           "requested claude-opus-5-5", "opus-5-5"]            # spend never pairs with a request
    assert out["marked"] == ["opus-5-5", "opus-5-5[1m]", "claude-opus-5-5", "gpt-6.2-astra", "mini-latest",
                             "glm-5.3 (local)", "gemini-4-carbon-high"]
    assert out["none"] == ["unknown", "model not confirmed yet", "", None] and out["done"] == ["model not recorded", ""]
    assert out["states"] == ["paused", "", "waiting"]
    assert out["counts"] == [["owner", 1, "1 waiting for you"], ["working", 2, "2 working"], ["waiting", 1, "1 waiting"],
                             ["unconfirmed", 1, "1 unconfirmed"], ["failed", 1, "1 failed"], ["done", 1, "1 done"]]


def test_a_rows_line_says_the_words_and_a_member_that_stands_or_ended_badly_its_state_first():
    """What stands under a member's name. While its mark alone says it works, or that it is plainly Done, its last words,
    whole from its card (the line drawn there is cut); any other state says itself first, then why the member stands
    (its work's reason, else the second fact its card's chip says), then the words, no part twice. With no words the
    state's word stands alone. A card whose chip is put away says the words that stand in its place. The words are no
    part of what a token, the list or the choice of rows is drawn from."""
    out = _node("""
        import { factsOf } from './web/modules/task_map_facts.js';
        import { rowLine } from './web/modules/task_map_rows.js';
        const chip = (text, shape, hue, phase, extra = {}) => ({ hidden: false, textContent: text, dataset: { phase, ...extra },
            getAttribute: () => `Subagent status: ${text}`, querySelector: () => ({ hidden: false, dataset: { shape, hue } }) });
        const rec = (phaseEl, said, extra = {}) => ({ isSubagent: true, groupId: 'x', subagentRole: 'Scout', root: { dataset: {} }, phaseEl,
            activityEl: { textContent: said }, ...extra });
        const ended = { root: { dataset: { finished: '1' } } }, put = { hidden: true, textContent: 'Working', dataset: {} };
        const working = chip('Working', 'moving', 'ink', 'working'), done = chip('Done', 'dot', 'ok', 'done');
        const beside = (text, hidden = false) => ({ phaseSecondaryEl: { hidden, textContent: text } });
        const line = (record) => rowLine(factsOf(record));
        const a = rec(working, 'Reading the ledger.'), b = rec(working, 'Reading the second ledger.', { standingCause: 'x' });
        console.log(JSON.stringify({
            works: line(a), silent: line(rec(working, '')), asks: line(rec(chip('Working', 'moving', 'owner', 'working'), 'Reading.')),
            paused: line(rec(chip('Paused', 'pause', 'ink', 'paused'), 'Reading.', { standingCause: 'Spending limit reached', ...beside('Not this one') })),
            chipped: line(rec(chip('Waiting', 'still', 'ink', 'waiting'), 'Reading.', beside('Sleeping until it is woken'))),
            hushed: line(rec(chip('Waiting', 'still', 'ink', 'waiting'), 'Reading.', beside('Sleeping until it is woken', true))),
            bare: line(rec(chip('Queued', 'still', 'ink', 'queued'), '')),
            twice: line(rec(chip('Waiting for your answer', 'dot', 'owner', 'waiting'), 'Reading.', { standingCause: 'Waiting for your answer' })),
            pausing: line(rec(chip('Pausing…', 'moving', 'ink', 'working', { transition: 'pausing' }), 'Reading.')),
            stopping: line(rec(chip('Cancelling…', 'moving', 'ink', 'working'), 'Reading.', { cancelPendingPolicy: 'immediate' })),
            wrapping: line(rec(chip('Finalizing…', 'moving', 'ink', 'working'), 'Reading.', { finalizingHold: true })),
            wrapped: line(rec(chip('Finalizing…', 'moving', 'ink', 'working'), 'Reading.', { workView: { finalizing: true } })),
            closing: line(rec(done, 'Six labels to mend.', beside('Finalizing…'))),
            done: line(rec(done, 'Six labels to mend.', ended)), wordless: line(rec(done, '', ended)),
            warned: line(rec(chip('Done with warnings', 'dot', 'ok', 'warn'), 'A run is still open.', ended)),
            failed: line(rec(chip('Failed', 'dot', 'failed', 'error'), 'The check did not pass.', ended)),
            gone: line(rec(chip('Stopped', 'dot', 'neutral', 'cancelled'), '', { ...ended, ...beside('Not said of an ended one') })),
            unsure: line(rec(put, 'Reading.', { historicalUnconfirmed: true })),
            unknown: line(rec(put, '', { historicalUnavailable: true })),
            sigs: factsOf(a).sig === factsOf(b).sig,
        }));
    """)
    assert out == {
        "works": "Reading the ledger.", "silent": "Working", "asks": "Reading.",
        "paused": "Paused · Spending limit reached · Reading.", "chipped": "Waiting · Sleeping until it is woken · Reading.",
        "hushed": "Waiting · Reading.", "bare": "Queued", "twice": "Waiting for your answer · Reading.",
        "pausing": "Pausing… · Reading.", "stopping": "Cancelling… · Reading.", "wrapping": "Finalizing… · Reading.",
        "wrapped": "Finalizing… · Reading.", "closing": "Done · Finalizing… · Six labels to mend.",
        "done": "Six labels to mend.", "wordless": "Done", "warned": "Done with warnings · A run is still open.",
        "failed": "Failed · The check did not pass.", "gone": "Stopped", "unsure": "Activity unconfirmed · Reading.",
        "unknown": "Outcome unavailable", "sigs": True}, out
