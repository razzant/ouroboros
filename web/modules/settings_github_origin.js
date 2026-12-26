/** An optional copy of the application's code, separate from the GitHub token and contributions. */
import { apiClient } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { fmt, fmtInto } from './i18n.js';
import { SOURCE_GUIDE_HTML } from './settings_policy.js';
import { setResult } from './ui_primitives.js';

export const GITHUB_CODE_PATH = 'accounts/github-code';

const CHECKOUT_LEAD = 'Keep your changes to Ouroboros on this computer or in a GitHub repository you choose.';
// An installed package has no Git to connect: its page says where a code copy works, and which one is saved.
const PACKAGE_LEAD = 'This installation runs from a Python package. To keep changes to Ouroboros’s code in GitHub, '
    + `run Ouroboros from a separate source checkout. ${SOURCE_GUIDE_HTML}`;

// What went wrong: the server's sentence or the browser's words (marked), the page's own as its words.
const failureOf = (error, otherwise) => ({ text: error?.body?.error || error?.message || otherwise,
    authored: error?.status !== undefined ? 'server' : error instanceof TypeError });

// Only a whole GitHubOriginStatus can distinguish an unreadable status from no code copy.
function isWholeStatus(state) {
    return state !== null && typeof state === 'object'
        && typeof state.token_saved === 'boolean' && typeof state.local_only === 'boolean'
        && typeof state.saved_repo === 'string' && typeof state.current === 'string';
}

export function mountGitHubOrigin(root, { ask = openConfirmDialog, onScreen } = {}) {
    root.innerHTML = `<p class="settings-page-lead">${CHECKOUT_LEAD}</p>
        <section class="ui-card settings-card">
            <p class="settings-card-lead" data-github-copy-current role="status"></p>
            <div class="settings-toolbar"><button type="button" class="btn btn-default" data-github-copy-local disabled>Keep only on this computer</button>
                <span class="ui-result" data-github-local-result role="status" aria-live="polite"></span></div>
            <form data-github-copy-form class="settings-rows">
                <label class="ui-row-title" for="github-code-target">Repository</label>
                <input class="ui-control" id="github-code-target" name="target" type="text" required maxlength="200"
                    autocomplete="off" autocapitalize="off" spellcheck="false" aria-describedby="github-code-help">
                <p class="settings-card-note" id="github-code-help">Enter owner/name to connect an existing repository, or just a name for a new private repository in your account.</p>
                <div class="settings-toolbar">
                    <button type="submit" class="btn btn-default" value="connect" disabled>Preview connection</button>
                    <button type="submit" class="btn btn-default" value="create_private" disabled>Preview new private repository</button>
                </div>
                <p class="settings-card-note" data-github-token-hint hidden>Save a GitHub token under Accounts and keys to use a code copy.</p>
                <span class="ui-result" data-github-copy-result role="status" aria-live="polite"></span>
            </form>
        </section>
        <section class="ui-card settings-card">
            <h3 class="settings-card-title">Contribute to Ouroboros</h3>
            <p class="settings-card-note">Ask Ouroboros to prepare a specific change as a contribution. A public branch or pull request is a separate action and does not need to be your code copy.</p>
            <a class="consciousness-inline-link ui-hit-area" href="https://github.com/razzant/ouroboros/blob/ouroboros/CONTRIBUTING.md" target="_blank" rel="noopener noreferrer">Contribution guide</a>
        </section>`;
    const lead = root.querySelector('.settings-page-lead');
    const current = root.querySelector('[data-github-copy-current]');
    const result = root.querySelector('[data-github-copy-result]');
    const form = root.querySelector('[data-github-copy-form]');
    const target = form.querySelector('[name="target"]');
    const buttons = [...form.querySelectorAll('button')];
    const local = root.querySelector('[data-github-copy-local]');
    const localResult = root.querySelector('[data-github-local-result]');
    const tokenHint = root.querySelector('[data-github-token-hint]');
    let gone = false, busy = false, tokenSaved = false, savedRepo = '', activeRepo = '';
    let readNumber = 0;
    let approval = null;
    const readingWords = ['Reading the current code copy…'];
    let currentWords = readingWords;
    let composedResult = null;
    const paintCurrent = () => fmtInto(current, ...currentWords);
    function showResult({ text, tone, params, authored } = {}) {
        composedResult = params ? [text, params] : null;
        if (params) result.dataset.i18nFmt = text;
        else delete result.dataset.i18nFmt;
        setResult(result, { tone, text: params ? fmt(text, params) : text, ends: tone === 'ok', authored });
    }
    const repaintLanguage = () => {
        paintCurrent();
        // Repaint only the words of a standing result; setResult owns (and ends) its lifetime.
        if (composedResult && result.dataset.tone) fmtInto(result, ...composedResult);
    };
    function reconcileAcknowledgements(state) {
        if (result.dataset.tone === 'ok') {
            const repo = composedResult?.[1]?.repo?.toLowerCase();
            if (!state || state.local_only || state.current.toLowerCase() !== repo
                    || state.saved_repo.toLowerCase() !== repo) showResult();
        }
        if (localResult.dataset.tone === 'ok' && (!state?.local_only || state.saved_repo)) setResult(localResult);
    }
    const controls = () => {
        buttons.forEach((button) => { button.disabled = busy || !tokenSaved; });
        local.disabled = busy || !(savedRepo || activeRepo);  // nothing is kept elsewhere: there is nothing to stop
    };
    const shown = () => !gone && !globalThis.document?.hidden && (onScreen?.(GITHUB_CODE_PATH) ?? true);
    // Only the preview/question is revocable. A write already sent still owes its real outcome.
    function revokeApproval() {
        if (!approval) return;
        const { controller, preview } = approval;
        approval = null;
        controller.abort();
        if (gone) return;
        busy = false;
        target.readOnly = false;
        if (preview) showResult();
        controls();
    }
    function canConfirm(signal) {
        if (signal.aborted || gone) return false;
        if (shown()) return true;
        revokeApproval();
        return false;
    }
    /** A restart can put a package behind this page or a checkout back. A read that finds the same kind leaves the
     *  words and a focused link as they are; a typed draft waits in the hidden form. */
    function paintKind(packaged) {
        if (form.hidden === packaged) return;
        lead.innerHTML = packaged ? PACKAGE_LEAD : CHECKOUT_LEAD;
        form.hidden = local.parentElement.hidden = packaged;
        showResult();
        setResult(localResult);
    }
    async function read(afterSave = false) {
        const number = ++readNumber;
        if (afterSave) {
            currentWords = readingWords;
            paintCurrent();
        }
        try {
            const state = await apiClient.githubOrigin();
            if (gone || number !== readNumber) return;
            if (!isWholeStatus(state)) throw new Error('Incomplete GitHubOriginStatus');
            const packaged = Boolean(state.packaged_installation);
            paintKind(packaged);
            reconcileAcknowledgements(state);
            savedRepo = packaged ? '' : state.saved_repo;
            activeRepo = packaged || state.local_only ? '' : state.current;
            current.parentElement.hidden = packaged && !state.saved_repo;
            currentWords = packaged ? ['Saved code copy: {repo}. It is kept for a source checkout that uses this data.', { repo: state.saved_repo }]
                : state.local_only ? (state.current
                ? ['Only on this computer. Ouroboros does not push to {repo}; the repository and your Git setup stay.', { repo: state.current }]
                : ['Code changes stay on this computer.'])
                : state.current ? ['Current code copy: {repo}', { repo: state.current }]
                : state.saved_repo ? ['Saved code copy: {repo} (Git is not connected)', { repo: state.saved_repo }]
                    : ['No code copy connected.'];
            paintCurrent();
            tokenSaved = !packaged && state.token_saved;
            tokenHint.hidden = state.token_saved;
        } catch {
            if (!gone && number === readNumber) {
                reconcileAcknowledgements();
                tokenSaved = false;
                activeRepo = savedRepo = '';
                tokenHint.hidden = true;
                current.parentElement.hidden = false;
                currentWords = ['Could not read the current Git remote.'];
                paintCurrent();
            }
        } finally { if (!gone && number === readNumber) controls(); }
    }
    async function submit(event) {
        event.preventDefault();
        if (busy || !tokenSaved || !shown()) return;
        const body = { action: event.submitter?.value || 'connect', target: target.value.trim() };
        if (!body.target) return;
        const controller = new AbortController();
        const { signal } = controller;
        approval = { controller, preview: true };
        busy = true;
        ++readNumber;
        target.readOnly = true;
        let creationTarget;
        // Keep the opener focusable during preview so Cancel can return the keyboard to it.
        try {
            showResult({ text: 'Checking GitHub…' });
            const preview = await apiClient.githubOriginChange(body);
            if (!canConfirm(signal)) return;
            if (preview.status !== 'preview' || !preview.confirmation || !preview.repo || !preview.account
                    || !['private', 'public', 'internal'].includes(preview.visibility)) throw new Error('GitHub did not confirm the destination.');
            const create = body.action === 'create_private';
            const visibility = { public: 'Public', private: 'Private', internal: 'Internal' }[preview.visibility];
            const fields = [
                { label: 'GitHub account', value: preview.account, authored: true },
                { label: 'Repository', value: preview.repo, authored: true },
                { label: create ? 'Expected visibility' : 'Visibility', value: visibility },
            ];
            if (preview.current && preview.current !== preview.repo) fields.unshift({ label: 'Replacing origin', value: preview.current, authored: true });
            const proceed = await ask({
                title: create ? 'Create and connect a private code copy?' : 'Connect this code copy?',
                body: 'No code or data is uploaded now. Future eligible code changes can be pushed to this repository. Your chats, files and other data are not backed up here.',
                details: { open: true, summary: 'GitHub destination', rows: fields },
                confirmLabel: create ? 'Create and connect' : 'Connect', danger: preview.visibility !== 'private', signal,
            });
            if (!canConfirm(signal)) return;
            if (proceed !== true) { showResult({ text: 'Code copy unchanged.' }); return; }
            controls();
            if (create) creationTarget = preview.repo;
            showResult({ text: 'Connecting the code copy…' });
            approval = null;
            const saved = await apiClient.githubOriginChange({ ...body, confirmation: preview.confirmation });
            if (gone) return;
            if (saved.status !== 'saved' || saved.repo !== preview.repo) throw new Error('Could not confirm the code copy. Check the current destination before trying again.');
            if (localResult.dataset.tone !== 'danger') setResult(localResult);
            showResult({ tone: 'ok', text: 'Connected {repo}.', params: { repo: saved.repo } });
            target.value = '';
        } catch (error) {
            if (gone || signal.aborted) return;
            if (creationTarget && (!error?.body || error.body.saved == null || error.body.code === 'creation_unverified')) {
                showResult({ tone: 'error', text: 'Check {repo} on GitHub and the current code copy here before trying again.',
                    params: { repo: creationTarget } });
            } else {
                showResult({ tone: 'error', ...failureOf(error, 'Could not check the code copy.') });
            }
        } finally {
            if (!gone && !signal.aborted) {
                approval = null;
                busy = false;
                target.readOnly = false;
                await read(result.dataset.tone === 'ok');
            }
        }
    }
    async function keepLocal() {
        if (busy || !(savedRepo || activeRepo) || !shown()) return;
        const controller = new AbortController();
        const { signal } = controller;
        approval = { controller, preview: false };
        ++readNumber;
        busy = true;  // the buttons stay as they are, so the dialog gives the caret back to this one
        try {
            const proceed = await ask({
                title: 'Keep the code only on this computer?',
                body: activeRepo
                    ? 'Ouroboros stops pushing code changes to {repo}. Your history, repositories, Git setup and token stay.'
                    : 'Ouroboros will not reconnect {repo}. Your history, repositories, Git setup and token stay.',
                bodyParams: { repo: activeRepo || savedRepo },
                details: savedRepo && activeRepo && activeRepo !== savedRepo
                    ? { open: true, summary: 'Saved choice', rows: [{ label: 'Will not reconnect', value: savedRepo, authored: true }] }
                    : undefined,
                confirmLabel: 'Keep only here', signal,
            });
            if (!canConfirm(signal)) return;
            if (proceed !== true) { setResult(localResult, { text: 'Code copy unchanged.' }); return; }
            controls();
            approval = null;
            const saved = await apiClient.githubOriginChange({ action: 'local_only' });
            if (gone) return;
            if (saved.status !== 'local_only') throw new Error('Could not confirm the choice. Check the current code copy.');
            if (result.dataset.tone !== 'danger') showResult();
            setResult(localResult, { tone: 'ok', text: 'Code changes stay on this computer.', ends: true });
        } catch (error) {
            if (!gone && !signal.aborted) setResult(localResult, { tone: 'error', ...failureOf(error, 'Could not change the code copy.') });
        } finally {
            if (!gone && !signal.aborted) {
                approval = null;
                busy = false;
                await read(localResult.dataset.tone === 'ok');
            }
        }
    }
    form.addEventListener('submit', submit);
    local.addEventListener('click', keepLocal);
    globalThis.window?.addEventListener?.('ouro:language-changed', repaintLanguage);
    const onShown = (event) => {
        if (event.detail?.place && event.detail.place !== 'settings') return;
        if (event.detail?.path !== GITHUB_CODE_PATH || !shown()) revokeApproval();
        else if (!busy) void read();
    };
    const onPage = (event) => { if (event.detail?.page !== 'settings') revokeApproval(); };
    const onVisibility = () => { if (globalThis.document?.hidden) revokeApproval(); };
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onShown);
    globalThis.window?.addEventListener?.('ouro:page-shown', onPage);
    globalThis.document?.addEventListener?.('visibilitychange', onVisibility);
    paintCurrent();
    return { unsaved: () => Boolean(target.value || busy), unmount() {
        gone = true;
        revokeApproval();
        reconcileAcknowledgements();
        globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onShown);
        globalThis.window?.removeEventListener?.('ouro:page-shown', onPage);
        globalThis.document?.removeEventListener?.('visibilitychange', onVisibility);
        form.removeEventListener('submit', submit);
        local.removeEventListener('click', keepLocal);
        globalThis.window?.removeEventListener?.('ouro:language-changed', repaintLanguage);
    } };
}
