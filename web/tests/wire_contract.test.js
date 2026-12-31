// The ONE test that crosses the endpoint -> module WIRE.
//
// Every other web test in this range exercises a PURE PROJECTOR: it hands a
// hand-written object to a render function and checks the string. That is why
// three separate defects shipped at once and none of them was caught —
// `non_final_rows` was read by the client and never emitted by the server,
// `executor_route` was emitted by the server and never forwarded by the live
// chat path, and the reviewer-slot profile index read a shape the wire does not
// send. A projector test cannot see any of those, because it never asks whether
// the object it was handed is the object the server actually produces.
//
// So this file asserts the SEAM instead of either side of it: the field names
// the client reads off a server payload must be field names the server emits,
// derived from the real Python projection tuples and the real client source
// rather than restated by hand in the test.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

import { accountRows } from '../modules/harness_accounts.js';
import { accountName, nextUpAccount } from '../modules/claudexor_status_store.js';
import { indexProfilesByHarness } from '../modules/route_editor_primitives.js';
import { childCauseFacts } from '../modules/log_events.js';
import { terminalChildFrame } from '../modules/settled_card.js';
import { createSubagentCardSummarizer, rootProgressSummary } from '../modules/chat_activity.js';

// Source pins below delimit across line breaks; normalize CRLF so a Windows
// checkout (core.autocrlf) reads the same bytes the delimiters were written for.
const repoFile = (rel) => readFileSync(
    fileURLToPath(new URL(`../../${rel}`, import.meta.url)), 'utf-8',
).replace(/\r\n?/g, '\n');
const moduleFile = (rel) => readFileSync(
    fileURLToPath(new URL(`../modules/${rel}`, import.meta.url)), 'utf-8',
).replace(/\r\n?/g, '\n');

/** Names inside a Python tuple literal assigned to `name = (...)`. */
function pythonTupleNames(source, name) {
    const start = source.indexOf(`${name} = (`);
    assert.notEqual(start, -1, `${name} not found — the wire contract moved, update this test`);
    const end = source.indexOf('\n)\n', start);
    // A missing closer must fail loudly: a slice to EOF over-fills the name set
    // and lets the subset assertions below pass vacuously.
    assert.notEqual(end, -1, `${name} tuple closer not found — update this test`);
    const body = source.slice(start, end);
    return new Set([...body.matchAll(/"([a-z_]+)"/g)].map((m) => m[1]));
}

/** Fields a Python TypedDict `class name(Base...):` declares, its in-file bases' included; `known` maps an
 *  imported base to its fields. A frame's contract is what it declares, whichever class statement declares it. */
function pythonClassFields(source, name, known = {}) {
    const header = source.match(new RegExp(`^class ${name}\\(([A-Za-z_]\\w*)[^)]*\\):.*\\n`, 'm'));
    assert.ok(header, `class ${name} not found — the wire contract moved, update this test`);
    const start = header.index + header[0].length;
    const end = source.slice(start).search(/^\S/m);  // the class body ends at the next top-level line
    const body = end === -1 ? source.slice(start) : source.slice(start, start + end);
    const base = header[1];
    const inherited = known[base] ?? (base === 'TypedDict' ? new Set() : pythonClassFields(source, base, known));
    return new Set([...inherited, ...[...body.matchAll(/^ {4}([a-z_]+): /gm)].map((m) => m[1])]);
}

test('every accounting field the costs page reads is a field the history endpoint emits', () => {
    // v7 moved the cost-breakdown endpoint (and its field tuple) out of
    // gateway/history.py into gateway/cost_breakdown.py; history.py re-exports it.
    const costBreakdown = repoFile('ouroboros/gateway/cost_breakdown.py');
    const taskResults = repoFile('ouroboros/task_results.py');
    // What the server puts on the wire: the projected ledger fields plus the four
    // keys the endpoint attaches itself right after the projection.
    const emitted = pythonTupleNames(costBreakdown, '_ACCOUNTING_SUMMARY_FIELDS');
    for (const literal of ['available', 'authority', 'limit_usd', 'remaining_known_usd']) {
        emitted.add(literal);
    }
    // What the client reads off it, taken from the client source.
    const read = new Set(
        [...moduleFile('costs.js').matchAll(/\baccounting\.([a-z_]+)/g)].map((m) => m[1]),
    );
    assert.ok(read.size >= 8, 'no accounting reads found — the regex or the module moved');
    assert.ok(read.delete('month'), 'the state body\'s, not the breakdown\'s: the next test holds it to its own producer');
    const missing = [...read].filter((field) => !emitted.has(field));
    assert.deepEqual(missing, [], `costs.js reads server fields that are never emitted: ${missing}`);
    // `cost_final`'s disclosed cause must travel WITH the flag, in both directions.
    assert.ok(emitted.has('non_final_rows') && read.has('non_final_rows'));
    // The durable/replay carry list is no longer a hand-typed copy: it is DERIVED
    // from the cost SSOT (C12), so assert the SSOT owns the name and that
    // task_results really derives from it — a re-typed literal there is the drift
    // this test exists to catch.
    const openness = pythonTupleNames(repoFile('ouroboros/cost_projection.py'), 'COST_OPENNESS_FIELDS');
    assert.ok(openness.has('non_final_rows') && openness.has('ledger_integrity_degraded'));
    assert.match(taskResults, /TASK_COST_META_FIELDS = tuple\(/);
    assert.match(taskResults, /COST_OPENNESS_FIELDS/);
});

test('every fact of the month the costs page reads is a key the server\'s month_of answers', () => {
    const producer = /^def month_money\([\s\S]*?^def /m.exec(repoFile('ouroboros/usage_days.py'))[0];
    const answered = new Set([...producer.matchAll(/"([a-z_]+)":/g)].map((m) => m[1]));
    answered.add('waiting');  // how many works go on by themselves is the queue's fact, which the state adds (gateway/state.py)
    const reader = /^export function monthPresentation\(facts, unresolved = 0\) \{[\s\S]*?^\}/m.exec(moduleFile('limit_words.js'))[0];
    const unpacked = /const \{([^}]+)\} = facts;/.exec(reader)[1].split(',').map((name) => name.split(':')[0].trim());
    const read = new Set([...unpacked, ...[...reader.matchAll(/\bfacts\.([a-z_]+)/g)].map((m) => m[1])]);
    assert.ok(read.size >= 8, 'no reads of the month found — the regex or the module moved');
    assert.deepEqual([...read].filter((name) => !answered.has(name)), [], 'the page reads facts of the month that are never answered');
});

test('the Updates panel reads only fields the published update letter shape declares', () => {
    // The producer half — project_letter's returned keys against the published UpdateLetter — is
    // checked by executing it in tests/test_gateway_client_contract.py
    // (test_published_update_status_letter_matches_the_real_projection); this side keeps the
    // distinct reader check: every field the panel reads must be declared on the public shape.
    const promised = pythonClassFields(repoFile('ouroboros/gateway/management_contracts.py'), 'UpdateLetter');
    assert.ok(promised.size >= 8, 'too few fields found — the regex or the source moved');
    // Ordinary and optional-chained reads on the panel must both be in that shape.
    // Whole names: a wire field is snake_case; `observedOffer` is the panel's own note on its kept view (#4723), set and
    // read in the panel's own projection alone (update_letter_view.js), never a field of the letter the server sends.
    const read = new Set(['updates.js', 'update_letter_view.js'].flatMap((name) =>
        [...moduleFile(name).matchAll(/\bletter\??\.([A-Za-z_]+)/g)].map((m) => m[1])));
    assert.ok(read.delete('observedOffer'), 'the panel no longer keeps its observed offer on the letter view');
    assert.ok(read.size >= 6, 'no letter reads found — the regex or the module moved');
    const unknown = [...read].filter((field) => !promised.has(field));
    assert.deepEqual(unknown, [], `the panel reads letter fields the public shape does not declare: ${unknown}`);
});

test('the live progress path forwards every progress field the endpoint emits and the chat UI consumes', () => {
    const emitted = pythonTupleNames(repoFile('ouroboros/gateway/history.py'), '_PROGRESS_META_FIELDS');
    for (const field of ['executor_route', 'model_lane', 'status', 'subagent_event',
        'execution_evidence', 'actual_substrate', 'executor_observation', 'requested_executor_route',
        'parent_cognitive_route', 'coordinator_route', 'coordinator_billing', 'coordinator_provenance', 'use_local_model']) {
        assert.ok(emitted.has(field), `${field} is no longer emitted by the history endpoint`);
    }
    // executor_route drives the executor chip (executor_card_facts.js, which the live summarizer in log_events.js
    // calls); it must reach the live summarizer, not only the replayed history row. The evidence/substrate
    // pair upgrades the same chip at terminal, so the whole trio travels together.
    assert.match(moduleFile('log_events.js'), /executorChip\(evt, known\)/);
    assert.match(moduleFile('executor_card_facts.js'), /evt\?\.executor_route/);
    assert.match(moduleFile('executor_card_facts.js'), /evt\.execution_evidence/);
    assert.match(moduleFile('executor_card_facts.js'), /evt\?\.actual_substrate/);
    // Every LIVE call site that ENUMERATES fields instead of spreading the frame is
    // a whitelist, and a whitelist silently drops whatever it forgot — which is how
    // a chip came back on reload and was missing while the task ran.
    const chat = moduleFile('chat.js');
    const activity = moduleFile('chat_activity.js');
    // The selection and the recorded coordinator facts travel with them: a card first met on one of these frames
    // (a replay, a missed terminal) names what was requested and who coordinated it, never less than live.
    const DELEGATION_KEYS = ['executor_route', 'execution_evidence', 'actual_substrate', 'executor_observation', 'requested_executor_route',
        'parent_cognitive_route', 'coordinator_route', 'coordinator_billing', 'coordinator_provenance', 'use_local_model'];
    const carry = activity.match(/const CARD_META_KEYS = \[([^\]]+)\]/)?.[1];
    assert.ok(carry, 'shared card carry list must exist');
    const carried = new Set([...carry.matchAll(/'([a-z_]+)'/g)].map(m => m[1]));
    assert.match(activity, /return Object.fromEntries\(CARD_META_KEYS.map\(\(key\) => \[key, src\?\.\[key\]\]\)\)/);
    const forwardedFields = (chunk) => {
        assert.match(chunk, /\.\.\.cardMetaKeys\((msg|evt)\)/, 'both wire seams use the same carry owner');
        return carried;
    };
    // Root progress now crosses an adapter in chat_activity.js. Pin the caller
    // as well as its adapter so the live path cannot silently stop using the carry list.
    const rootHandler = chat.match(/^    function updateLiveCardFromProgressMessage\([\s\S]*?\n    \}/m)?.[0];
    assert.ok(rootHandler, 'the live root progress handler must exist');
    assert.match(rootHandler, /\brootProgressSummary\(msg\)/);
    assert.match(chat, /const summarizeSubagentCardFrame = createSubagentCardSummarizer\(/);
    assert.match(activity, /function createSubagentCardSummarizer\([\s\S]*?summarizeChatLiveEvent\(\{\s*\.\.\.evt,/);
    const whitelists = [chat, activity].flatMap((source) => source.split('summarizeChatLiveEvent({').slice(1))
        .map((chunk) => chunk.slice(0, chunk.indexOf('});')))
        .filter((chunk) => !chunk.includes('...evt'));
    assert.ok(whitelists.length > 0, 'no enumerated live call site found — update this test');
    for (const chunk of whitelists) {
        const forwarded = forwardedFields(chunk);
        for (const key of DELEGATION_KEYS) {
            assert.ok(forwarded.has(key),
                `a live progress whitelist drops ${key}: the chip only tells the truth after a reload`);
        }
    }
    const makeChildSummary = createSubagentCardSummarizer(() => ({ parentId: 'r', role: 'scout' }), () => null);
    const live = { task_id: 't', content: 'Preparing result', executor_route: 'codex' };
    assert.equal(rootProgressSummary(live).executorChip?.harness, 'codex');
    assert.equal(makeChildSummary(live, 't', { subagent_event: 'running' }).executorChip?.harness, 'codex');
    // The SECOND whitelist of the same class: routeSubagentTerminalToCard synthesizes a
    // terminal from the log-channel task_done as a frame built by terminalChildFrame
    // (settled_card.js) and hands it WHOLE to updateSubagentCardFromEvent. Forgetting the
    // delegation keys in that frame keeps a log-channel-only card at "no run yet"
    // forever — the exact defect family this file was written for.
    assert.match(chat, /updateSubagentCardFromEvent\(terminalChildFrame\(childId, info, evt, phase\)/,
        'routeSubagentTerminalToCard must pass the whole synthesized frame to updateSubagentCardFromEvent');
    const settled = moduleFile('settled_card.js');
    const frameBuilders = settled.split('export function terminalChildFrame').slice(1)
        .map((chunk) => {
            // The frame literal closes with `};` — cut at the function's closing brace
            // line so the scanned chunk is exactly the enumerated field list.
            const end = chunk.search(/^\}/m);
            return end === -1 ? chunk : chunk.slice(0, end);
        });
    assert.ok(frameBuilders.length > 0,
        'no terminalChildFrame frame builder found — update this test');
    for (const chunk of frameBuilders) {
        const forwarded = forwardedFields(chunk);
        // The reason code travels through the shared cause-fact reader (a literal `reason_code:` line here would
        // only restate it); the behavioural pin below proves both that it arrives and that an unstated one stays absent.
        assert.match(chunk, /\.\.\.childCauseFacts\(evt\)/, 'the frame carries the cause facts the source stated, reason_code included');
        for (const key of DELEGATION_KEYS) {
            assert.ok(forwarded.has(key),
                `the synthesized subagent terminal drops ${key}: a log-channel-only terminal cannot upgrade the chip`);
        }
    }
    // Behaviour, not just source: a real terminalChildFrame call forwards every
    // delegation key and the reason code into the frame updateSubagentCardFromEvent receives.
    const delegationSample = {
        executor_route: 'route-wire', execution_evidence: 'ev-wire',
        actual_substrate: 'sub-wire', executor_observation: 'obs-wire',
        requested_executor_route: { kind: 'agent_session', target_id: 'codex=wire' },
        parent_cognitive_route: { model: 'cog-wire', chosen_by: 'inherited' }, coordinator_route: 'coord-wire',
        coordinator_billing: 'measured', coordinator_provenance: 'inherited', use_local_model: false,
    };
    const frame = terminalChildFrame('child-wire', { parentId: 'root-wire', role: 'scout' }, {
        status: 'failed', reason_code: 'delegated_custody_unreconciled', ...delegationSample,
    });
    assert.equal(frame.reason_code, 'delegated_custody_unreconciled');
    assert.equal(childCauseFacts({ reason_code: 'x' }).reason_code, 'x', 'the cause-fact reader is what carries reason_code');
    assert.equal(frame.subagent_event, 'failed');
    for (const key of DELEGATION_KEYS) assert.deepEqual(frame[key], delegationSample[key], key);
    // A frame that never recorded one carries none: absence stays absence (unavailable, never `unknown`).
    const sparse = terminalChildFrame('child-wire', { parentId: 'root-wire', role: 'scout' }, { status: 'completed' });
    for (const key of DELEGATION_KEYS) assert.equal(sparse[key], undefined, key);
    assert.equal(Object.hasOwn(sparse, 'reason_code'), false, 'a source that stated no reason code gives the frame none');
});

test('both consumers of the credential-profiles wire read the SAME shape', () => {
    // One golden body, two independent readers. The route editors' index used to
    // read flat camelCase off the `{profile,status,identity}` wrapper and matched
    // nothing, so every session row had an empty profile picker while the harness
    // account list beside it rendered the same accounts correctly.
    const payload = { profiles: JSON.parse(readFileSync(
        fileURLToPath(new URL('./fixtures/credential_profiles_response.json', import.meta.url)),
        'utf-8',
    )) };
    const fromAccounts = accountRows(payload)
        .filter((row) => row.kind === 'profile')
        .map((row) => `${row.harness}/${row.profile_id}/${accountName(row)}`)
        .sort();
    const index = indexProfilesByHarness(payload);
    const fromSlots = Object.entries(index)
        .flatMap(([harness, entries]) => entries
            .map((entry) => `${harness}/${entry.id}/${entry.name}`))
        .sort();
    assert.ok(fromAccounts.length > 0, 'fixture carries no profile rows');
    // Name included: the pin select offers the account under the name the
    // Accounts tab gives it, which is true by construction only while both
    // sides read these rows through the one reader.
    assert.deepEqual(fromSlots, fromAccounts);
});

test('the UNIFIED wire shape feeds the same readers: all rows named, pools carry routing', () => {
    // The second golden body — a unified engine's ControlCredentialProfilesResponse
    // (frozen contract §L.1): the migrated default login is an ordinary
    // registry row (reserved `<harness>-default` id), `harnessAccounts` is the
    // empty compatibility key, and the routing verdict lives in the additive
    // `accountPools`. Same two readers, no unified-specific branch in either.
    const payload = {
        unified_accounts: true,
        profiles: JSON.parse(readFileSync(
            fileURLToPath(new URL('./fixtures/credential_profiles_response_unified.json', import.meta.url)),
            'utf-8',
        )),
    };
    const rows = accountRows(payload);
    assert.ok(rows.length > 0, 'fixture carries no rows');
    assert.ok(rows.every((row) => row.kind === 'profile'),
        'a unified payload synthesizes no native pseudo-rows');
    // The migrated default is pinnable through the same index the reviewer
    // rows read — the reviewer-side half of the unification.
    const index = indexProfilesByHarness(payload);
    assert.ok((index.codex || []).some((entry) => entry.id === 'codex-default'));
    // …under its own name, not its machine id: the migrated default login is
    // called by its login email on both surfaces.
    assert.equal((index.codex || []).find((entry) => entry.id === 'codex-default').name,
        'native@example.com');
    const namesById = Object.fromEntries(Object.values(index).flat()
        .map((entry) => [entry.id, entry.name]));
    for (const row of rows.filter((entry) => entry.kind === 'profile')) {
        assert.equal(namesById[row.profile_id], accountName(row));
    }
    // The enabled projection reaches both consumers from one reader.
    const byId = Object.fromEntries(rows.map((row) => [row.profile_id, row.enabled]));
    assert.deepEqual(byId, { 'codex-default': true, lagoon: false });
    // …and the index carries the same fact, so the pin selects can label a
    // disabled account instead of offering it bare.
    const indexEnabled = Object.fromEntries(Object.values(index).flat()
        .map((entry) => [entry.id, entry.enabled]));
    assert.deepEqual(indexEnabled, byId);
    // Routing rides the pool, read through the store's one dual-wire reader.
    assert.deepEqual(nextUpAccount(payload, 'codex'),
        { kind: 'profile', profileId: 'codex-default' });
});

test('delivered photo, video, and document rows keep their replay wire fields', () => {
    const history = repoFile('ouroboros/gateway/history.py');
    const deliveries = repoFile('ouroboros/gateway/history_deliveries.py');
    const chat = moduleFile('chat.js');

    // history.py hands every stored delivery row to the one projection in history_deliveries.py.
    assert.match(history, /if delivery := delivery_fields\(entry\):\n\s+rec\.update\(delivery\)/);
    const branch = (start, end) => deliveries.slice(deliveries.indexOf(start), deliveries.indexOf(end));
    const documentBranch = branch('if kind == "document":', 'if kind in {"photo", "video"}');
    for (const field of ['msg_type', 'filename', 'mime', 'download_url', 'caption', 'size_bytes']) {
        assert.ok(documentBranch.includes(`"${field}"`), `document replay no longer emits ${field}`);
    }
    const mediaBranch = branch('if kind in {"photo", "video"}', 'if kind == "links"');
    for (const field of ['msg_type', 'mime', 'download_url', 'download_url_compat', 'caption']) {
        assert.ok(mediaBranch.includes(`"${field}"`), `photo/video replay no longer emits ${field}`);
    }
    const linksBranch = branch('if kind == "links"', 'if kind == "card"');
    for (const field of ['"msg_type": "links"', '"actions"', '"title"']) {
        assert.ok(linksBranch.includes(field), `links replay no longer emits ${field}`);
    }
    assert.ok(branch('if kind == "card"', 'return {}').includes('"msg_type": "card"'), 'card replay lost its msg_type');

    // Replay draws every delivery row through the one table in chat_media.js, before final handling.
    const media = moduleFile('chat_media.js');
    assert.match(media, /const replayed = \{ document: appendDocumentBubble, links: appendLinksMessage, quiz: appendQuizMessage,\s+card: appendCardMessage, photo: appendMediaBubble, video: appendMediaBubble \};/);
    const replay = chat.indexOf('if (appendDelivery(msg, requestedAt)) continue;');
    assert.ok(replay > 0 && replay < chat.indexOf('if (taskId && replayConcludesTask(msg))'), 'deliveries replay before final handling');
});

test('live structured delivery frames keep additive grouping and size fields', () => {
    const bus = repoFile('supervisor/message_bus.py');
    const contracts = repoFile('ouroboros/gateway/contracts.py');

    // Every structured delivery frame declares the shared stored-row identity, directly or through its family's base.
    const reference = pythonClassFields(repoFile('ouroboros/gateway/reference_contracts.py'), 'ChatReferenceFields');
    assert.ok(reference.has('row_address'), 'ChatReferenceFields not parsed — the contract moved, update this test');
    for (const className of ['PhotoOutbound', 'VideoOutbound', 'DocumentOutbound', 'LinksOutbound', 'QuizOutbound']) {
        const fields = pythonClassFields(contracts, className, { ChatReferenceFields: reference });
        const missing = [...reference].filter((field) => !fields.has(field));
        assert.deepEqual(missing, [], `${className} no longer declares the shared row identity: ${missing}`);
    }
    assert.match(bus, /"type": "photo",[\s\S]*?"task_id": str\(task_id or ""\)/);
    assert.match(bus, /"type": "video",[\s\S]*?"task_id": str\(task_id or ""\)/);
    assert.match(bus, /"type": "document",[\s\S]*?"size_bytes": size_bytes,[\s\S]*?"task_id": str\(task_id or ""\)/);
    assert.match(bus, /"type": "links",[\s\S]*?"actions": validated,[\s\S]*?"task_id": str\(task_id or ""\)/);
    assert.match(bus, /"type": "quiz",[\s\S]*?"quiz_id": qid,[\s\S]*?"task_id": str\(task_id or ""\)/);
    // Replay: the quiz row joins the non-terminal delivery family (chat_media.js's table; the test above pins that
    // chat.js draws it before final handling).
    const chat = moduleFile('chat.js');
    assert.match(moduleFile('chat_media.js'), /quiz: appendQuizMessage,/);
    // The card gets the SAME sanitizing markdown pipeline as assistant bubbles, a saved row's links its jumps as theirs.
    assert.match(chat, /mountMarkdown: \(host, text\) => mountChatMarkdown\(host, text, \{ rowLinks: true \}\)/);
    assert.match(moduleFile('chat_text_bubble.js'), /renderChatMarkdown\(painted, \{ rowLinks: true,/);
    assert.match(chat, /enhanceMarkdown: enhanceMountedMarkdown/);
    assert.match(contracts, /WS_MESSAGE_TYPES[\s\S]*?"links"/);
});
