/** Dashboard › Updates › Agent programs card: read-only local CLI update summary over the
 *  canonical `/api/update/status.program_updates` snapshot (`state/harness_programs.json`).
 *
 *  Passive renders make zero engine or network calls and never compare versions in the browser.
 *  Checking latest versions (`Check programs`) is an explicit read-only refresh that re-reads
 *  canonical status on success and reports errors honestly; installing or updating any CLI stays
 *  in the single Settings › Accounts maintenance surface via `Manage programs` / per-program `Manage`. */

import { apiClient } from './api_client.js';
import { maintenanceProblemText } from './harness_maintenance.js';
import { fmtInto } from './i18n.js';
import { harnessIdentityMarkup, harnessPresentation } from './harness_presentation.js';
import { attemptTime, validProgramUpdates } from './update_status.js';
import { absoluteTime, escapeHtmlAttr as escapeHtml } from './utils.js';

/** Installed local programs projected from the single canonical `program_updates.programs` list,
 *  with confirmed updates first and alphabetical order within each group. */
export function programRowsFromSnapshot(snapshot) {
    const source = Array.isArray(snapshot?.programs) ? snapshot.programs : [];
    const rows = [];
    for (const row of source) {
        if (!row || typeof row !== 'object') continue;
        const harness = typeof row.harness === 'string' ? row.harness.trim() : '';
        if (!harness || row.installed !== true) continue;
        const newestStatus = String(row.newest_status || 'not_read');
        rows.push({
            harness,
            label: harnessPresentation(harness).label,
            installed: true,
            version: String(row.version || '').trim(),
            update_available: String(row.update_available || 'cannot_tell'),
            newest_status: newestStatus,
            newest_version: newestStatus === 'available' ? String(row.newest_version || '').trim() : '',
            observed_at: String(row.observed_at || '').trim(),
            newest_observed_at: String(row.newest_observed_at || '').trim(),
        });
    }
    rows.sort((a, b) => {
        const rank = (r) => (r.update_available === 'yes' ? 0 : 1);
        return rank(a) - rank(b) || a.label.localeCompare(b.label);
    });
    return rows;
}

/** Format confirmed engine version and update status without browser semver inference. */
export function programVersionView(row) {
    const installed = row.version || 'version unknown';
    if (!row.installed) return { versions: 'Not installed', stateText: '', stateTone: 'muted' };
    if (row.update_available === 'yes') {
        const versions = row.newest_version ? `${installed} → ${row.newest_version}` : installed;
        return { versions, stateText: 'Update available', stateTone: 'ok' };
    }
    if (row.update_available === 'no') {
        return { versions: installed, stateText: 'Up to date', stateTone: 'muted' };
    }
    if (row.newest_status === 'unavailable') {
        return { versions: installed, stateText: 'Latest unavailable', stateTone: 'muted' };
    }
    if (row.newest_status === 'available' && row.newest_version) {
        return { versions: installed, stateText: `Latest ${row.newest_version} (order unknown)`, stateTone: 'muted' };
    }
    return { versions: installed, stateText: 'Latest not checked', stateTone: 'muted' };
}

function rowInnerHtml(row, canManage) {
    const view = programVersionView(row);
    const stateHtml = view.stateText
        ? (view.stateTone === 'muted'
            ? `<span class="updates-program-state-muted">${escapeHtml(view.stateText)}</span>`
            : `<span class="ui-status" data-tone="${escapeHtml(view.stateTone)}">${escapeHtml(view.stateText)}</span>`)
        : '';
    const observedIso = row.newest_observed_at || row.observed_at || '';
    const observedText = observedIso ? attemptTime(observedIso) : '';
    const observedHtml = observedText
        ? `<span class="updates-program-observed" title="${escapeHtml(absoluteTime(observedIso))}">Checked ${escapeHtml(observedText)}</span>`
        : '';
    const manageBtn = canManage
        ? `<button type="button" class="btn btn-ghost btn-sm" data-program-manage="${escapeHtml(row.harness)}" aria-label="Manage ${escapeHtml(row.label)}">Manage</button>`
        : '';
    return `<div class="updates-program-top">
        <div class="updates-program-main">
            <div class="updates-program-head">
                <span class="updates-program-name">${harnessIdentityMarkup(row.harness)}</span>
            </div>
            <div class="updates-program-version">
                <span class="updates-program-ver">${escapeHtml(view.versions)}</span>
                ${stateHtml}
                ${observedHtml}
            </div>
        </div>
        ${manageBtn ? `<div class="updates-program-actions">${manageBtn}</div>` : ''}
    </div>`;
}

// A successful engine read may not have reached the replaceable snapshot (e.g. lock contention).
function snapshotIncludesCheck(snapshot, answer) {
    const time = (stamp) => Date.parse(stamp) || 0;
    const answerAt = time(answer?.observedAt);
    if (!answerAt || time(snapshot?.complete_observed_at) < answerAt) return false;
    const saved = new Map((snapshot?.programs || []).map((row) => [row.harness, row]));
    return answer.harnesses.every((row) => {
        const held = saved.get(row.harness);
        const at = time(row.observedAt || answer.observedAt);
        if (!held) return time(snapshot.complete_observed_at) > at;
        const heldAt = time(held.observed_at);
        if (heldAt < at) return false;
        const rowInstalled = Boolean(row.selection?.path);
        const rowVersion = String(row.selection?.version || '');
        if (Boolean(held.installed) !== rowInstalled || String(held.version || '') !== rowVersion) {
            return heldAt > at;
        }
        if (!rowInstalled) return true;
        const rowNewestStatus = String(row.newest?.status || 'not_read');
        const rowNewestVersion = rowNewestStatus === 'available' ? String(row.newest?.version || '') : '';
        const rowVerdict = String(row.updateAvailable || 'cannot_tell');
        const rowNewestAt = time(row.newest?.observedAt);
        const rowReleaseAt = rowNewestStatus !== 'not_read' ? (rowNewestAt || at) : at;
        // Effective release clock distinguishes explicit not_read (release_observed_at set) from never-read passive (0).
        const heldReleaseAt = time(held.release_observed_at)
            || time(held.newest_observed_at)
            || (held.newest_status && held.newest_status !== 'not_read' ? heldAt : 0);
        if (heldReleaseAt > rowReleaseAt) return true;
        if (heldReleaseAt < rowReleaseAt) return false;
        return held.update_available === rowVerdict
            && held.newest_status === rowNewestStatus
            && String(held.newest_version || '') === rowNewestVersion
            && time(held.newest_observed_at) === rowNewestAt;
    });
}

export function mountUpdatePrograms({ host, api = apiClient, openSettings = null, onCheckComplete = null } = {}) {
    if (!host) return { update() {}, dispose() {} };
    const canManage = typeof openSettings === 'function';
    const card = document.createElement('section');
    card.className = 'ui-card updates-programs-card';
    card.id = 'updates-programs-card';
    card.dataset.settingRow = 'agent-programs';  // the Dashboard's existing reveal-and-focus destination
    card.setAttribute('aria-labelledby', 'updates-programs-title');
    card.innerHTML = `
        <div class="updates-programs-head">
            <div class="updates-programs-heading">
                <h3 class="dashboard-settings-heading" id="updates-programs-title">Agent programs</h3>
                <p class="updates-programs-lead" data-programs-lead></p>
            </div>
            <div class="updates-programs-actions">
                <button type="button" class="btn btn-default btn-sm" data-programs-check>Check programs</button>
                <button type="button" class="btn btn-ghost btn-sm" data-programs-manage${canManage ? '' : ' hidden'}>Manage programs</button>
            </div>
        </div>
        <p class="updates-programs-remote" data-programs-remote hidden></p>
        <p class="updates-programs-remote" data-programs-coverage hidden>Only some programs have been checked.</p>
        <p class="ui-status updates-programs-note" data-programs-note role="status" aria-live="polite" hidden></p>
        <div class="updates-programs-list" data-programs-list></div>
    `;
    host.append(card);

    const leadEl = card.querySelector('[data-programs-lead]');
    const remoteEl = card.querySelector('[data-programs-remote]');
    const noteEl = card.querySelector('[data-programs-note]');
    const listEl = card.querySelector('[data-programs-list]');
    const checkBtn = card.querySelector('[data-programs-check]');
    const manageBtn = card.querySelector('[data-programs-manage]');

    let snapshot = null;
    let readFailed = false;
    let checking = false;
    let pendingCheck = null;
    let note = { text: '', tone: 'muted' };
    let disposed = false;
    let emptyText = '';
    const renderedRows = new Map();

    function paintNote() {
        const catchup = Boolean(pendingCheck && !checking);
        const message = readFailed
            ? (snapshot ? 'Could not refresh program versions. Showing the last available information.'
                : 'Could not read program versions.')
            : catchup ? 'Program check returned, but the saved versions have not caught up.'
            : note.text;
        noteEl.hidden = !message;
        if (!message) {
            noteEl.textContent = '';
            delete noteEl.dataset.tone;
            return;
        }
        noteEl.dataset.tone = readFailed ? 'error' : catchup ? 'warn' : note.tone;
        noteEl.textContent = message;
    }

    function paintEmpty(text) {
        for (const entry of renderedRows.values()) entry.el.remove();
        renderedRows.clear();
        if (emptyText === text && listEl.firstElementChild?.classList?.contains('updates-programs-empty')) return;
        emptyText = text;
        const p = document.createElement('p');
        p.className = 'updates-programs-empty';
        p.textContent = text;
        listEl.replaceChildren(p);
    }

    function render() {
        if (disposed) return;
        const machine = String(snapshot?.machine || '').trim();
        fmtInto(leadEl, machine ? 'Saved observations for {machine}' : 'Saved observations for the computer running Ouroboros', { machine });

        const remotes = Array.isArray(snapshot?.remote_machines)
            ? snapshot.remote_machines.map((item) => String(item?.label || item?.name || '').trim()).filter(Boolean)
            : [];
        remoteEl.hidden = !remotes.length;
        if (remotes.length) fmtInto(remoteEl, 'Remote versions not checked here: {names}.', { names: remotes.join(', ') });

        checkBtn.disabled = checking;
        checkBtn.textContent = checking ? 'Checking…' : 'Check programs';
        paintNote();

        const rows = programRowsFromSnapshot(snapshot);
        card.querySelector('[data-programs-coverage]').hidden = !rows.length || snapshot?.complete === true;
        if (!rows.length) {
            paintEmpty(snapshot?.complete ? 'No installed agent programs reported.'
                : 'No complete list yet. Check programs to read installed and latest versions.');
            return;
        }
        if (emptyText) {
            emptyText = '';
            listEl.replaceChildren();
        }

        const active = document.activeElement;
        const focusedHarness = active && listEl.contains(active)
            ? active.closest?.('[data-program-manage]')?.dataset?.programManage
                || active.closest?.('[data-update-program]')?.dataset?.updateProgram
                || ''
            : '';

        const keep = new Set(rows.map((row) => row.harness));
        for (const [harness, entry] of [...renderedRows.entries()]) {
            if (!keep.has(harness)) {
                entry.el.remove();
                renderedRows.delete(harness);
            }
        }

        const ordered = [];
        for (const row of rows) {
            const key = JSON.stringify(row);
            let entry = renderedRows.get(row.harness);
            if (!entry) {
                const el = document.createElement('div');
                el.className = 'updates-program-row';
                el.dataset.updateProgram = row.harness;
                el.innerHTML = rowInnerHtml(row, canManage);
                entry = { el, key };
                renderedRows.set(row.harness, entry);
            } else if (entry.key !== key) {
                entry.el.innerHTML = rowInnerHtml(row, canManage);
                entry.key = key;
            }
            ordered.push(entry.el);
        }
        for (let i = 0; i < ordered.length; i += 1) {
            const node = ordered[i];
            if (listEl.children[i] !== node) listEl.insertBefore(node, listEl.children[i] || null);
        }
        if (focusedHarness) {
            const target = renderedRows.get(focusedHarness)?.el.querySelector('[data-program-manage]');
            if (target && document.activeElement !== target) target.focus({ preventScroll: true });
        }
    }

    async function checkPrograms() {
        if (checking || disposed) return;
        checking = true;
        pendingCheck = null;
        note = { text: '', tone: 'muted' };
        render();
        try {
            const answer = await api.harnessMaintenanceInventory({ fresh: true, checkLatest: true });
            if (disposed) return;
            if (!answer || typeof answer !== 'object' || !Array.isArray(answer.harnesses)) {
                note = {
                    text: maintenanceProblemText(answer) || 'Could not read agent program versions from the local engine.',
                    tone: 'error',
                };
                return;
            }
            if (typeof onCheckComplete === 'function') {
                pendingCheck = answer;
                await onCheckComplete();
                if (!disposed && !readFailed && snapshotIncludesCheck(snapshot, answer)) {
                    pendingCheck = null;
                }
            }
        } catch (err) {
            if (disposed) return;
            pendingCheck = null;
            note = { text: maintenanceProblemText(err) || 'Could not check agent programs.', tone: 'error' };
        } finally {
            checking = false;
            if (!disposed) render();
        }
    }

    const onClick = (event) => {
        const manageRow = event.target?.closest?.('[data-program-manage]');
        if (manageRow && card.contains(manageRow)) {
            const harness = manageRow.dataset.programManage || '';
            if (harness) void openSettings?.(`accounts/${encodeURIComponent(harness)}`);
        }
    };
    const onManageAll = () => { void openSettings?.('accounts'); };

    window.addEventListener('ouro:language-changed', render);
    checkBtn.addEventListener('click', checkPrograms);
    manageBtn.addEventListener('click', onManageAll);
    card.addEventListener('click', onClick);
    render();

    return {
        update(status, { failed = false } = {}) {
            if (disposed) return;
            const valid = validProgramUpdates(status?.program_updates);
            const missing = Boolean(status && typeof status === 'object') && !valid;
            readFailed = (Boolean(failed) || missing) && !valid;
            if (valid) {
                snapshot = status.program_updates;
                if (pendingCheck && snapshotIncludesCheck(snapshot, pendingCheck)) {
                    pendingCheck = null;
                }
            }
            render();
        },
        dispose() {
            disposed = true;
            pendingCheck = null;
            window.removeEventListener('ouro:language-changed', render);
            checkBtn.removeEventListener('click', checkPrograms);
            manageBtn.removeEventListener('click', onManageAll);
            card.removeEventListener('click', onClick);
            renderedRows.clear();
            card.remove();
        },
    };
}
