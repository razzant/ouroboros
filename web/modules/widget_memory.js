// What a skill's widget in a message keeps until the page is reloaded (widgets.js `mountDeclarativeWidget` with `card`):
// one record for all open copies of the card, in Main and in its Project room. It holds what one copy would show had
// everything been typed and started there: each field as it was left last, each part with the answer, the status and the
// job of its latest start that came to something. A copy tells only what is typed in it and what its own requests bring,
// as it comes, so none brings back an answer it still shows. A wait is not kept: its answer comes to the copy that asked,
// while a job goes on for any.
//
// The record is of one object, the skill's tab with the card's whole input, and of one declaration of it. Another object
// starts clean, and so does the first one when it returns: a copy opened before is not heard any more. An updated
// declaration takes over the fields it still has, never an answer or a job of a route that may be gone, also when it is
// an earlier one again, and an older revision of the card shown late does not take the record from a newer one.
import { safeFieldType } from './ui_primitives.js';
import { stableStringify, widgetKey } from './widget_list.js';
import { indexComponentTree } from './widget_render.js';

const records = new Map();
let clock = 0;  // orders the declarations shown, the fields typed and the requests sent, over all copies

const hasOwnId = ({ key }) => key.startsWith('id:');
const routeOf = ({ component }) => component.route || component.api_route || '';
const fieldsOf = ({ component }) => (component.fields || []).map((field) => [field?.name, safeFieldType(field?.type)]);
// The same with all a field declares, its default too, but for its words.
const contentsOf = ({ component }) => (component.fields || []).map((field) => stableStringify({
    ...field, type: safeFieldType(field?.type), label: null, placeholder: null, help: null,
}));

// The forms of a declaration, with what an update can know each by. `own`: its `id`, else all it declares; `words`: that
// and the same of the groups and the tab it stands in, up to the nearest part with an `id` (`scope`); `place`: where it
// stands from there. `stands` has for every part, by its `own`, behind how many forms without an `id` it stands in its
// scope, and `alike` the places of the forms of equal `words`. Each part is written out once.
function layout(components) {
    const holders = [{ path: 'components', words: '', place: '', scope: { key: '', forms: 0 } }];
    const forms = [], stands = new Map(), alike = new Map();
    for (const { component, key, path } of indexComponentTree(components).entries) {
        while (!path.startsWith(`${holders.at(-1).path}.`)) holders.pop();
        const holder = holders.at(-1), { scope } = holder, step = path.slice(holder.path.length);
        const [, tab] = step.match(/^\.tabs\.(\d+)\./) || [];
        const named = hasOwnId({ key });
        const own = named ? key : stableStringify({ ...component, components: null, tabs: null, render: null });
        const part = { component, key, path, own, words: key, place: key, scope: { key, forms: 0 } };
        if (!named) {
            const label = JSON.stringify(tab ? holder.component.tabs[tab].label : 0);
            Object.assign(part, { words: `${holder.words}\n${label}${own}`, place: holder.place + step, scope });
        }
        holders.push(part);
        stands.set(own, (stands.get(own) || new Set()).add(`${scope.forms} ${scope.key}`));
        if (component.type !== 'form') continue;
        forms.push(part);
        if (named) continue;
        scope.forms += 1;
        alike.set(part.words, `${alike.get(part.words) || ''} ${part.place}`);
    }
    return { forms, stands, alike };
}

// Which form of the declaration `before` an update made each form of `after` of. One with an `id` of its own is the form
// of that `id`. One without is known by its place alone, which moves with any part put before it, so it goes by the first
// of these marks that a single form on each side bears, of those not found yet: the only such form there was and is,
// whatever its route; its whole declaration; that with what it stands in; that at its place, for forms alike in all this,
// while as many of them stand where they stood and no other part has passed one of them in their scope; and where it
// still stands, its route with all of its fields but their words, then with their names, then its route. Typed text is
// let go rather than laid on another form.
function earlierForms(before, after) {
    const was = layout(before), is = layout(after), found = new Map();
    // The scopes a part moved in, into or out of. One that also stands where it stood is no move into another scope.
    const passed = new Set(), scopeOf = (at) => at.slice(at.indexOf(' ') + 1);
    for (const [own, stands] of is.stands) {
        const stood = was.stands.get(own) || new Set();
        const [came, went] = [[...stands].filter((at) => !stood.has(at)), [...stood].filter((at) => !stands.has(at))];
        const known = new Set([...stood].map(scopeOf));
        for (const at of came) if (went.length || known.has(scopeOf(at))) passed.add(scopeOf(at));
        if (came.length) for (const at of went) passed.add(scopeOf(at));
    }
    const still = new Set([...is.alike.keys()].filter((words) => is.alike.get(words) === was.alike.get(words)));
    const pair = (markOf, inPlace = false) => {
        const [old, now] = [was.forms, is.forms].map((forms) => {
            const bearers = new Map();
            for (const form of forms) {
                const mark = form.found ? null : markOf(form);
                if (mark !== null) bearers.set(mark, bearers.has(mark) ? null : form);
            }
            return bearers;
        });
        for (const [mark, form] of now) {
            const earlier = form && old.get(mark);
            if (!earlier || (inPlace && earlier.place !== form.place)) continue;
            earlier.found = form.found = true;
            found.set(form.key, earlier.key);
        }
    };
    pair((form) => (hasOwnId(form) ? form.key : ''));
    const unnamed = (markOf) => (form) => (hasOwnId(form) ? null : markOf(form));
    pair(unnamed(({ own }) => own));
    pair(unnamed(({ words }) => words));
    pair(unnamed(({ words, place, scope }) => (still.has(words) && !passed.has(scope.key) ? `${place}\n${words}` : null)));
    for (const fields of [contentsOf, fieldsOf]) pair(unnamed((form) => JSON.stringify([form.scope.key, routeOf(form), fields(form)])), true);
    pair(unnamed((form) => JSON.stringify([form.scope.key, routeOf(form)])), true);
    return found;
}

const cardObject = (widget) => (widget
    ? stableStringify({ skill: widget.skill, tab_id: widget.tab_id, input: widget.input ?? null }) : '');
// `session` is one for all the records of an object while the card goes on showing it, in whatever declaration.
const newRecord = (of) => ({ look: '', components: [], turn: 0, fields: new Map(), runs: {}, refused: {}, state: {},
    status: {}, componentState: {}, tabs: {}, turner: null, session: {}, ...of });

/** The error the part `key` left in an answer (`left` with its `target`) goes, unless something newer stands there. */
export function clearLeft({ state, status, componentState }, key) {
    const { target, error } = componentState[`left:${key}`] || {};
    delete componentState[`left:${key}`];
    if (!target || state[target] !== error) return;
    delete state[target];
    delete status[target];
}

/** One more copy opens: `widget` ({ skill, tab_id, input }) in the card `tab` names, declared as `render`, in the body of
 *  `revision`. What it opens with, and its voice in the card's record while it is open. */
export function openCardMemory(tab, widget, render, revision) {
    const id = widgetKey(tab), object = cardObject(widget), look = stableStringify(render);
    const shown = Number.isFinite(revision) ? revision : 0;
    const same = (record) => record?.object === object && record.look === look;
    const kept = records.get(id), newest = !(shown < kept?.revision);
    let mine = kept;
    if (!same(kept)) {
        const components = Array.isArray(render.components) ? render.components : [];
        const updated = kept?.object === object;
        const earlier = updated ? earlierForms(kept.components, components) : new Map();
        // A field an update leaves is one box for the copies of both declarations: what is typed in either is in it.
        const fields = new Map(indexComponentTree(components).entries.filter(({ component }) => component.type === 'form')
            .map((form) => [form.key, new Map(fieldsOf(form).map(([name, type]) => {
                const box = kept?.fields.get(earlier.get(form.key))?.get(name);
                return [name, box?.type === type ? box : { type }];
            }))]));
        mine = newRecord({ object, look, components, fields, turn: newest ? (clock += 1) : 0 });
        // At an equal revision, as with none, nothing tells which of two objects is the newer: neither ends the other.
        if (updated || shown === kept?.revision) mine.session = kept.session;
        if (newest) records.set(id, mine);
    }
    if (newest) mine.revision = shown;
    // What is typed goes to the record there is now, unless that is of another object or declaration than the copy's or of
    // a session begun since. All else goes to the record the copy opened with: an update may have ended it.
    const now = () => (same(records.get(id)) && records.get(id).session === mine.session ? records.get(id) : mine);
    const opened = clock, runs = { ...mine.runs };
    const copy = {
        state: mine.state, status: mine.status, componentState: { ...mine.componentState, ...mine.tabs },
        formValues: Object.fromEntries([...mine.fields].map(([key, boxes]) => [key,
            Object.fromEntries([...boxes].filter(([, box]) => 'value' in box).map(([name, box]) => [name, box.value]))])),
        /** `values`: fields of the form `key` as they have just been left. What was typed in a newer declaration while this
         *  copy was open stays. */
        typed(key, values) {
            const record = now();
            for (const [name, value] of Object.entries(values)) {
                const box = record.fields.get(key)?.get(name);
                if (!box || (box.turn > record.turn && box.at > opened)) continue;
                Object.assign(box, { value, turn: record.turn, at: clock += 1 });
            }
        },
        /** The part `key` sends its request now. */
        asked(key) { runs[key] = clock += 1; },
        /** The inner tabs kept are those of the copy a person `started` something in last, else of the first to turn one. */
        turned(componentState, started = false) {
            const record = mine;
            if (started || !record.turner) record.turner = copy;
            if (record.turner !== copy) return;
            record.tabs = Object.fromEntries(Object.entries(componentState).filter(([entry]) => entry.startsWith('tab:')));
        },
        /** How far the job in the answer `target` has come in any copy. */
        progress: (target) => mine.componentState[`progress-clamp:${target}`],
        /** The part `key` has what it asked for last, or a failure: its job and its line in `componentState`, and the answer
         *  with its status in `target`, unless that is ''. With `fields` only these of the answer are new, as in a job's
         *  progress; with none of them reading it again failed; null: the copy closes before anything came. `works`: the
         *  part starts jobs, so an answer of it is a job's. */
        said(key, { state, status, componentState }, target, fields, works = false) {
            const record = mine, run = runs[key] || 0;
            if (run < (record.runs[key] || 0)) return;  // a later start has its answer
            const [job, feedback, left] = ['job', 'feedback', 'left'].map((entry) => `${entry}:${key}`);
            const running = record.componentState[job];
            const failed = (componentState[feedback]?.status ?? status[target]) === 'error';
            // A start that came to nothing does not end the job of another one.
            if (failed && running && !running.outcome && running !== componentState[left]?.job) return;
            // Nor does an earlier start, answered late, hide that a later one failed. Its job alone still goes on.
            if (run < record.refused[key] && !running && (failed || !works)) return;
            if (!failed) record.runs[key] = run;
            else if (componentState[feedback]?.status === 'error') record.refused[key] = run;
            clearLeft(record, key);
            for (const entry of [job, feedback, left]) {
                if (componentState[entry]) record.componentState[entry] = componentState[entry];
                else delete record.componentState[entry];
            }
            const before = record.state[target];
            if (!target || (fields === null && before !== state[target])) return;
            // The most any copy has seen of a job stands until a newer answer is of another job: what this copy saw of one
            // before says nothing by itself.
            const clamp = `progress-clamp:${target}`, came = componentState[clamp], stood = record.componentState[clamp];
            const further = came && (came.jobId === stood?.jobId ? came.pct > stood.pct
                : fields?.length !== 0 && came.jobId === (state[target]?.job_id || ''));
            if (further) record.componentState[clamp] = came;
            record.status[target] = status[target];
            if (!fields || before === undefined || running !== componentState[job]) record.state[target] = state[target];
            else if (fields.length) {
                const fresh = fields.map((name) => [name, state[target][name]]);
                record.state[target] = { ...before, ...Object.fromEntries(fresh) };
            }
        },
        closed() { if (mine.turner === copy) mine.turner = null; },
    };
    return copy;
}

/** The card of `tab` was read at `revision` and shows `widget` (null: no widget). The record of another object ends here,
 *  though what the card shows now may keep none, and no copy still open brings it back. `framed`: the widget stands there
 *  in a frame, which keeps no record: it counts as another object, whatever its input. */
export function endReplacedCardSession(tab, widget, revision, framed = false) {
    const id = widgetKey(tab), kept = records.get(id), object = framed ? '' : cardObject(widget);
    if (!kept || (!framed && kept.object === object) || revision < kept.revision) return;
    records.set(id, newRecord({ object, revision }));
}
