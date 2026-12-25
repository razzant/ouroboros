import { apiClient } from './api_client.js';
import { captureQuestionTurn } from './confirm_dialog.js';
import { fmt } from './i18n.js';
import { rosterHandles } from './route_editor_primitives.js';

/** `/review` runs on one enabled catalog row (absent `enabled` = on), named as its Settings card; none = the Main model. */
export async function chooseAndSendReview({ openConfirmDialog, ws, readSettings = apiClient.settings }) {
    const newest = captureQuestionTurn();  // the settings may answer late: what is opened or typed meanwhile is kept
    let settings, rows;
    try {
        settings = await readSettings();
        const roster = settings?.OUROBOROS_SUBAGENTS;
        rows = roster ? (typeof roster === 'string' ? JSON.parse(roster) : roster).items : [];
    } catch {}
    if (!Array.isArray(rows)) rows = null;
    const handles = rosterHandles(rows, '');
    const asks = newest(), answer = asks && await openConfirmDialog({ ...asks,
        title: 'Deep self-review', input: true, confirmLabel: 'Queue review',
        body: `Who reviews the whole system?${rows ? '' : '\nThe subagent catalog could not be read, so only Main is available.'}`,
        choices: [{ value: '', label: 'Main model (default)' }, ...(rows || []).flatMap((row, index) =>
            row?.enabled !== false && row?.subagent_id
                ? [{ value: row.subagent_id, label: fmt('Subagent {number} — {name}', { number: index + 1, name: handles.get(row.subagent_id) || row.subagent_id }) }] : [])],
    });
    if (!answer?.confirmed) return false;
    ws.send({ type: 'command', cmd: `/review ${answer.value || ''}`.trim(), ui_control: { name: 'deep_review' } });
    return true;
}
