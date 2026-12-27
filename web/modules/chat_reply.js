// Replies of one chat instance (docs/DESIGN.md "Replies"): the Reply control beside Copy in a bubble's
// control row (the registered message actions stand between them, message_actions.js), the quote above the
// replying bubble's text, the strip in the composer's field while the owner is replying, the jump from a quote to the
// message it quotes, and the owner's words a relay carries into a work's room (one Ouroboros bubble: his words in
// a quote panel above the note). A reply is a reference the host resolves: this module sends only the quoted
// row's address and never decides who reads the words.
import { lookupString, tr, tx } from './i18n.js';
import { showToast } from './toast.js';
import { isStoreMigrating } from './api_client.js';
import { ownerRowRoom } from './chat_history_replay.js';
import { DEFAULT_AUTHOR, createRelayQuote, createReplyQuote, derivedQuoteRaw, normalizeReplyRef, quoteSignatureOf, releaseQuoteFades, replyQuoteSignature,
    replyLine, replySnippet, resayReplyLabel } from './chat_reply_quote.js';
import { createRelayDecks } from './chat_relay_deck.js';
import { createEarlierWords } from './earlier_words.js';
import { fullText } from './text_fit.js';
import { askedWords, bindBubbleActions } from './message_actions.js';
import { revealTimelineNode } from './chat_render_batch.js';
import { afterMotion } from './motion.js';
import { revealCaret } from './chat_input_sizing.js';
import { readBand } from './project_read_state.js';
import { bindExcerptAction, clearExcerptHighlight, excerptRange, highlightExcerpt } from './chat_reply_excerpt.js';
import { createChatSearch } from './chat_search.js';
import { foldHides } from './project_answer.js';
import { focusWaits, takesTyping } from './selection_lifecycle.js';
import { SHELL_ICONS } from './page_icons.js';
import { letterLocator, letterRef } from './peer_letter_card.js';

const TARGET_MS = 1600;
const HEADER_CLEARANCE = 72;
const ROLE_NAMES = ['user', 'assistant', 'system'];
const ROWS = '.chat-bubble, .chat-live-card';

/** A tile's words for Reply and other message actions: its caption, or its file's displayed name alone. */
export function replyTileText(tile) {
    const caption = tile.querySelector(':scope > figcaption, :scope > .chat-file-caption');
    return { caption, text: askedWords(caption).trim() || askedWords(tile.querySelector('.chat-file-name, .chat-media-title')).trim() };
}

/** The row a host-derived quote would repeat: the visible row right above `node` (its own work card is part of it). */
function rowAbove(node) {
    let row = node?.previousElementSibling;
    while (row && (row.hidden || !row.matches(ROWS) || (row.matches('.chat-live-card') && row.dataset.taskId
        && row.dataset.taskId === node.dataset.taskId))) row = row.previousElementSibling;
    return row;
}

/** Why a quote did not land, as `[code, words]` from the answer or the host's typed reason. Answers and a moved
 * work card (its task names no room) stay so; an unreadable source may stay so too. Only a read that may answer
 * differently asks to try again. */
// `what`: the message a quote (or a link to a saved row) names.
function failureText({ state, task_id: taskId, error }, what = 'quoted message') {
    if (state === 'absent') return ['absent', `The ${what} was not found in saved history.`];
    if (state === 'ambiguous') return ['ambiguous', 'This reference matches more than one saved message.'];
    if (state === 'unavailable') return ['unavailable', `The ${what} cannot be shown in an available room.`];
    if (state === 'moved' && taskId) return ['moved', 'This work is in another room.'];
    if (isStoreMigrating(error)) return ['migrating', 'Saved history is being upgraded. Try again shortly.'];
    // The last two: a letter's words that are no longer kept whole (place_projection.letter_words).
    if (['history_source_unavailable', 'answer_not_retained', 'letter_not_found'].includes(error?.body?.reason_code)) {
        return ['source_unavailable', `Saved history that may hold the ${what} could not be read.`];
    }
    return ['unknown', `Could not load the ${what}. Try again.`];
}

/** The row stamp keeps the source label and the host's default-author fact together. Sparse updates keep both. */
function stampAuthor(bubble, row) {
    if (!bubble || !row?.reply_author_label) return;
    bubble.dataset.replyAuthor = row.reply_author_label;
    if (row.reply_author_default === true) bubble.dataset.replyAuthorDefault = '1';
    else delete bubble.dataset.replyAuthorDefault;
}

function sayReplyControl(button) {
    const label = tr('chat.reply.reply', 'Reply');
    const changed = button.title !== label || button.getAttribute('aria-label') !== label;
    if (changed) {
        button.title = label;
        button.setAttribute('aria-label', label);
    }
    return changed;
}

/**
 * `feed` holds the bubbles (each stamped `data-row-address`), `input` is the composer field (the strip goes before its
 * row), `key` names the sessionStorage slot of a staged reply. `reading()` is the room's reading-position owner,
 * resolved when a quote is pressed; `onDomWrite` is the instance's stable-viewport seam for a clamp's toggle and the
 * control rows' redraws; `actions` is the message-action registry (the page's own when omitted).
 * `onAdopt(bubble)` tells the row menu that this mounted owner echo took its saved address.
 * `history()` supplies exact-node revelation through this room's pager; `navigate(address, chatId, current, locate,
 * continues)` lets app switch to the host's destination only while this claim remains current (`continues`: the claim
 * of the navigation the reveal belongs to, from `navigate.claim(press)`, app.js, or a door's that opened this room;
 * `navigate.current(claim)` says whether a later one superseded it). It returns a state or null for cancellation.
 * Neither the quote's stored chat label nor its task chooses the destination.
 * `kin(id)` names the other attempts the page knows to be the work `id` belongs to, `retained()` the selection kept while
 * another room is in front (earlier_words.js, in Main).
 */
export function createChatReplies({ chatId, feed, input, composerArea = null, key = '', reading, history = () => null,
    navigate = null, present = () => true, onDomWrite = (write) => write(), actions = undefined, onDraftChange = () => {},
    onAdopt = () => {}, kin, retained }) {
    // The strip is the field's first line: inside the field, right before its text row (composer.js); a bare field (a
    // test fixture) takes it itself.
    const textRow = input.closest('.chat-text-row') || input;
    let storage = null;
    try { storage = sessionStorage; } catch { /* storage blocked: a staged reply lives for this page only */ }
    const storageKey = key;
    let staged = null;
    let strip = null;
    let targetTimer = 0;
    let search = null;  // the room's search (below), whose open surface the clearance counts
    const selection = bindExcerptAction({ feed, present, choose: (row, excerpt) => start({ ...bubbleRef(row), excerpt }) });
    const bubbleActions = bindBubbleActions({ feed, registry: actions, onDomWrite });
    // The room's bar: a Project panel's, else its page's.
    const roomBar = () => feed.closest('.project-panel')?.querySelector('.project-panel-bar')
        || feed.closest('.page, .chat-instance-panel')?.querySelector('.chat-page-header, .chat-panel-statusbar');
    // How much of the feed's top the room's header (and an open search, chat_search.js) covers: a placed row lands
    // under them, not behind them.
    const headerClearance = () => {
        const header = roomBar();
        // What the reader sees begins below the bar and its frosted edge (readBand): a placed row lands below that too.
        const bottom = Math.max(readBand(feed, header, null).top, search?.cover()?.getBoundingClientRect().bottom || 0);
        return Math.max(HEADER_CLEARANCE, bottom - feed.getBoundingClientRect().top + 12);
    };
    /** While the room's search is open the feed's top clears its sheet as it clears the room's bar (style.css
     * --chat-find-reserve), so a landing places even the room's first message below the sheet; closed, nothing is
     * reserved. Measured on open, close and each change of the sheet's height (chat_search.js), and before a landing.
     * True when the reserve changed. */
    function fitSearch() {
        const sheet = search?.cover();
        const prior = parseFloat(feed.style.getPropertyValue('--chat-find-reserve')) || 0;
        let room = 0;
        if (sheet && typeof getComputedStyle === 'function') {
            const scale = feed.getBoundingClientRect().height / feed.offsetHeight || 1;  // a phone drawer scales it
            const own = parseFloat(getComputedStyle(feed).paddingTop) - prior;  // the feed's top without the reserve
            room = Math.max(0, Math.ceil(headerClearance() / scale - own));
        }
        if (room === prior) return false;
        if (room) feed.style.setProperty('--chat-find-reserve', `${room}px`);
        else feed.style.removeProperty('--chat-find-reserve');
        return true;
    }
    /** One explicit placement of a row under the header, as a quote's landing is: it claims the reading intent, so the
     * reader's own later gesture supersedes it. `follow` instead returns a reader who was following the newest message
     * to that message. */
    function place(target, { follow = false } = {}) {
        const position = reading();
        if (position.claim) position.claim(); else position.cancel();
        if (follow) {
            position.stick = true;
            position.followAfterLayout?.();
            return;
        }
        position.stick = false;
        revealTimelineNode(target, feed, headerClearance());
        position.scroll();
        position.remember(true);
    }
    // Notes between works: a relay row's bubble is dressed as a note card and grouped into stacks (chat_relay_deck.js);
    // the room decides how the address reads (Main is chat 1) and lends a fanned column its reading owner and placement.
    // What of the feed a reader sees below: the composer is drawn over the feed's foot.
    const band = () => readBand(feed, null, composerArea);
    // What the reader sees: from under the bar to above the composer.
    const view = () => ({ top: feed.getBoundingClientRect().top + headerClearance(), bottom: band().bottom });
    // In Main a work's earlier message stands as one line (earlier_words.js); the press outside and the Escape that fold
    // a group of notes fold it too, and every landing opens it as it opens a tucked note.
    const earlier = chatId === 1 ? createEarlierWords({ feed, reading, kin, retained,
        answering: (row) => Boolean(staged?.address) && staged.address === row.dataset.rowAddress, view }) : null;
    const decks = createRelayDecks({ feed, chatId, present, onDomWrite, reading, clearance: headerClearance, band, place,
        beside: () => earlier?.standing() });
    const surface = (target) => { earlier?.surface(target); return decks.surface(target); };
    // The room's search lands through the same reveal, leaving the keyboard in its field (chat_search.js). Open, it
    // covers the room as its work list does, which its bar says: the room's own news waits (room_notice.js).
    search = createChatSearch({ chatId, feed, present,
        onLayout: () => { onDomWrite(fitSearch); roomBar()?.toggleAttribute('data-find-open', search.isOpen); },
        reveal: (address, isCurrent, locate) => reveal(address, isCurrent, null, { focus: false, locate }) });
    let destroyed = false;
    // `held`: the reader's own live-edge intent while a reveal is pending (a reveal sets stick false itself).
    let revealGeneration = 0, revealing = 0, held = null;
    // A link to a saved row in Ouroboros's words (chat_markdown.js `rowLinks`) is a quote's jump without its passage.
    const followRowLink = (event) => {
        const link = event.type === 'click' || event.key === 'Enter' ? event.target?.closest?.('[data-row-link]') : null;
        if (!link || !feed.contains(link) || event.defaultPrevented) return;
        event.preventDefault();
        void jump({ address: link.dataset.rowLink, link: true });
    };
    feed.addEventListener('click', followRowLink);
    feed.addEventListener('keydown', followRowLink);

    const remember = () => {
        onDraftChange();
        if (!storage || !storageKey) return;
        try {
            if (staged) storage.setItem(storageKey, JSON.stringify(staged));
            else storage.removeItem(storageKey);
        } catch {
            // A failed replacement must not restore the previous quote beside this draft.
            if (staged) {
                try { storage.removeItem(storageKey); } catch { /* storage can be disabled */ }
                showToast(tr('chat.reply.draft_storage', 'This quote will only be kept until this tab reloads.'), 'info');
            }
        }
    };

    const rowOf = (address) => {
        const matches = address ? [...feed.querySelectorAll('[data-row-address]')].filter(node => node.dataset.rowAddress === address) : [];
        return matches.find(node => node.matches('[data-reply-tile]')) || matches[0] || null;
    };

    // `free` says whether the focus may go to the row. A room that a closing window still covers can take none yet: the
    // row has it once the room is uncovered (room_retire.js `cover`).
    function markTarget(target, free) {
        void target.offsetWidth;
        target.classList.add('is-quote-target');
        if (target.tabIndex < 0) target.tabIndex = -1;
        const land = () => { if (free()) target.focus({ preventScroll: true }); };
        const cover = target.closest?.('[data-covered]');
        if (cover) cover.addEventListener('ouro:room-covered', land, { once: true }); else land();
        targetTimer = setTimeout(() => target.classList.remove('is-quote-target'), TARGET_MS);
    }

    /** One claim covers the loaded fastpath, bounded read and app-owned room switch. Never sends a message.
     * A reveal that moved nothing (an answer, a failed read, a room it could not open) gives a reader who followed
     * the live edge that edge back, with what arrived meanwhile, while the claim is still theirs: a gesture, a
     * newer reveal or leaving the room decided instead. A landing or a page drawn around it (`left`) keeps its view.
     * A landing answers `{state: 'found', target}`; `focus: false` (a search stepping through matches) leaves the
     * keyboard where it is, and a search's `locate(target)` names its first matching words (a Range, or null), placed
     * in view with the row. A letter's quote names no row of its own (peer_letter_card.js `letterLocator`): its
     * `locate.find(feed)` finds the part wherever a room draws it, before the read of `address` and in the page that read
     * draws. Words too long for its card are read before anything moves: `locate.ready(page, feed, signal)` reads those of
     * a page still to be shown, before it or its room replaces the view, and `locate.open(target, wanted)` puts them in
     * before the landing (a part mounted closed reads its own there). `elsewhere`: the host named another
     * room as this address's home (a derived question quote's `room_label`), so a row drawn here under it is only its
     * copy (Main's pointer to a Project's question) and the read of the address decides. `isCurrent`: a claim of the
     * caller's own inside this room (a search's step), never a navigation's. `continues`: the claim of the navigation it
     * belongs to, a press's, begun at the press (`jump`), or a door's landing's (app.js), whose follow of a moved row is
     * that jump. Otherwise it claims the one it begins in (a search's step, a jump landing in its new room). A later
     * navigation drops its landing, its follow and what it would say; the live edge is the reader's own, given back as
     * above. The landing takes the focus along from where the press found it (`continues.free`, `jump`); a field the
     * person has gone to since, here or in the room the jump came through, keeps it. */
    async function reveal(address, isCurrent = () => true, prepared = null, { focus = true, locate = null, elsewhere = false, continues = null } = {}) {
        const claim = continues || navigate?.claim?.() || null;
        clearExcerptHighlight(feed.ownerDocument);
        clearTimeout(targetTimer);
        feed.querySelectorAll('.is-quote-target').forEach((old) => old.classList.remove('is-quote-target'));
        const position = reading();
        const following = held?.claimed() ? held.following : position.stick;
        const claimed = position.claim ? position.claim() : (position.cancel(), () => true);
        // Find may retire a match while this is still the reader's claim to the viewport.
        const theirs = () => !destroyed && present() && claimed();
        const standing = () => !claim || navigate?.current?.(claim) !== false;
        const wanted = () => theirs() && isCurrent() && standing();
        const doc = feed.ownerDocument;
        const free = continues?.free || (continues || prepared ? () => !takesTyping(doc.activeElement) : focusWaits(doc));
        const generation = revealing = ++revealGeneration;
        const own = held = { following, claimed };
        position.stick = false;
        const result = await seek(address, position, wanted, prepared, () => focus && standing() && free(), locate, elsewhere, claim)
            .catch(error => (wanted() ? { state: 'unknown', error } : null));
        if (generation === revealing) revealing = 0;
        if (held === own) held = null;
        if (following && generation === revealGeneration && theirs() && result?.state !== 'found' && !result?.left) {
            position.stick = true;
            position.followAfterLayout?.();
        }
        return result;
    }

    const drawn = (address, find = null) => history()?.exact(address, '', find) || (!history() && (find ? find() : rowOf(address)));
    /** Whether a reveal of `address` lands here without a read, on the exact row or its named task card: a look only
     * (chat_history_reveal.js `draws`), as app.js asks before it shows this room. */
    const draws = (address) => Boolean(history() ? history().draws(address) : rowOf(address));

    /** A search's first matching words, when what the reader sees left them out: first each scrolling box between them
     * and the feed (a wide code line, table or formula) brings them inside its own clip on the axis it scrolls, then
     * the feed centres them in the band between the room's header and search and the composer. */
    function placeWords(words) {
        const first = () => words?.getClientRects?.()[0];
        if (!first()) return;
        // Into [from, to] (screen px) by `scale` screen px per scrolled px: centred, when outside.
        const shift = (from, to, start, end, scale = 1) => (start < from || end > to ? (start + end - from - to) / 2 / scale : 0);
        for (let box = words.startContainer.parentElement; box && box !== feed && feed.contains(box); box = box.parentElement) {
            const style = getComputedStyle(box), edge = box.getBoundingClientRect();
            const scale = edge.width / box.offsetWidth || 1;  // a phone drawer scales the room
            const left = edge.left + box.clientLeft * scale, top = edge.top + box.clientTop * scale, word = first();
            if (/auto|scroll/.test(style.overflowX) && box.scrollWidth > box.clientWidth) {
                box.scrollLeft += shift(left, left + box.clientWidth * scale, word.left, word.right, scale);
            }
            if (/auto|scroll/.test(style.overflowY) && box.scrollHeight > box.clientHeight) {
                box.scrollTop += shift(top, top + box.clientHeight * scale, word.top, word.bottom, scale);
            }
        }
        const word = first(), { top, bottom } = view();
        feed.scrollTop += shift(top, bottom, word.top, word.bottom);
    }

    async function seek(address, position, wanted, prepared, free, locate = null, elsewhere = false, continues = null) {
        const find = locate?.find ? () => locate.find(feed) : null;
        const ready = locate?.ready ? (page, signal) => locate.ready(page, feed, signal) : null;
        let target = !prepared && !elsewhere && drawn(address, find);
        const mounted = Boolean(target);
        if (!target) {
            const result = await history()?.reference(address, wanted, prepared, find, ready);
            if (!wanted() || !result) return null;
            if (result.state === 'moved' && Number.isInteger(result.chat_id) && navigate) {
                return navigate(address, result.chat_id, wanted, locate, continues);
            }
            if (!result.target) return result;
            target = result.target;
        }
        if (!wanted()) return null;
        // The words come first: a letter's part that cannot be opened, or that left with its page meanwhile, is no
        // landing, and the view stays where it is.
        if (locate?.open) {
            const error = await locate.open(target, wanted).then(() => null, (refusal) => refusal);
            if (!wanted()) return null;
            if (error || !target.isConnected) return { state: 'unknown', error, left: !mounted };
        }
        if (mounted) history()?.pin?.(address, target);
        target = surface(target) || target;  // a tucked note's deck or a folded message opens, so the row it lands on shows
        const words = locate?.(target);  // first: what the search then says of the row may change its sheet's height
        fitSearch();
        revealTimelineNode(target, feed, headerClearance());
        placeWords(words);
        position.scroll();
        // This explicit placement measured the current column. An ordinary scroll
        // keeps the old-width anchor until reflow; a newly opened room must replace it.
        position.remember(true);
        markTarget(target, free);
        return { state: 'found', target };
    }

    async function jump(ref) {
        const locate = ref.letter_part ? letterLocator(ref) : ref.excerpt ? target => {
            const range = target.dataset.rowAddress === ref.address && excerptRange(target, ref.excerpt);
            if (!range) {
                showToast(tr('chat.reply.passage_changed', 'The message is here. The quoted passage could not be located.'), 'info', { translate: false });
                return null;
            }
            if (foldHides(range, target)) {
                showToast(tr('chat.find.folded', 'The words are in the folded part of this answer: its Project shows it in full.'), 'info', { translate: false });
                return null;
            }
            highlightExcerpt(range, TARGET_MS);
            return range;
        } : null;
        // A link whose row Main draws only as a Project question's pointer copy (chat_decision.js `mountMirror`) is the
        // question's, as a derived quote naming its room is: the read of the address decides. A real row here lands.
        const copy = ref.link === true && Boolean(drawn(ref.address)?.classList?.contains('project-question'));
        // A press is a navigation of its own from the click: one still on its way (a door awaiting its room) is dropped.
        const claim = navigate?.claim?.(true) || null;
        if (claim) claim.free = focusWaits(feed.ownerDocument);
        const result = await reveal(ref.row_address || ref.address, () => true, null, { locate, elsewhere: copy || (ref.derived_question === true && Boolean(ref.room)),
            continues: claim });
        if (!result || result.state === 'found') return;
        const [code, english] = failureText(result, ref.link ? 'linked message' : undefined);
        const key = `chat.reply.${ref.link ? 'link_' : ''}${code}`;
        // The old exact-English memory competes by provenance. An unfilled slot offers only its stable code.
        const words = lookupString(english).found ? tx(english, key, { passive: true }) : tr(key, english);
        showToast(words, 'info', { translate: false });
    }

    // The strip opens and closes like the capsule row's fold (style.css): its height runs from 0 while its words fade,
    // so the row above it rises with it instead of jumping; a reply staged over another one swaps in place. The room it
    // takes at rest (its box and margins, --reply-room) is where the composer's reserve goes at once (chat.js). Staging
    // focuses the field and lays the composer out, a long first frame the first time: the strip is held shut through it
    // (`data-hold`) and opens from the frame after, so no long frame shows it half open.
    function run(node, to) {
        const style = typeof getComputedStyle === 'function' ? getComputedStyle(node) : null;
        const margins = style ? (parseFloat(style.marginTop) || 0) + (parseFloat(style.marginBottom) || 0) : 0;
        node.style.setProperty('--reply-h', `${node.offsetHeight}px`);
        node.style.setProperty('--reply-room', `${(node.getBoundingClientRect?.().height || node.offsetHeight) + margins}px`);
        if (to === 'open' && typeof requestAnimationFrame === 'function') {
            node.dataset.hold = '';
            node.dataset.motion = 'open';
            return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))).then(() => {
                if (!('hold' in node.dataset)) return 'cancel';
                delete node.dataset.hold;
                return afterMotion(node, { property: 'max-height' }).done;
            });
        }
        delete node.dataset.hold;
        node.dataset.motion = to === 'open' ? 'shut' : 'open';
        void node.offsetHeight;  // the motion starts from this height
        node.dataset.motion = to;
        return afterMotion(node, { property: 'max-height' }).done;
    }
    function paint(animate = true) {
        const before = strip;
        strip = staged ? createReplyQuote(staged, { composer: true, onJump: jump, onDomWrite, onCancel: () => cancel() }) : null;
        if (strip) {
            const main = strip.querySelector('.chat-quote-main');
            main.id = `${input.id}-reply`;
            // The field announces what it answers whenever it takes focus.
            input.setAttribute('aria-describedby', main.id);
            if (before?.isConnected && before.dataset.motion !== 'shut') {
                releaseQuoteFades(before);
                before.replaceWith(strip);
                if (animate) composerArea?.dispatchEvent?.(new Event('ouro:composer-reserve'));
                return;
            }
            textRow.before(strip);
            const opened = strip;
            // A reply the room kept comes with the room; one staged now opens.
            if (animate) void run(opened, 'open').then(() => { if (opened.dataset.motion === 'open') delete opened.dataset.motion; });
        } else input.removeAttribute('aria-describedby');
        if (before?.isConnected && before.dataset.motion !== 'shut') {
            before.inert = true;  // leaving, its controls take no press
            void run(before, 'shut').then(() => { releaseQuoteFades(before); before.remove(); });
        }
        if (animate) composerArea?.dispatchEvent?.(new Event('ouro:composer-reserve'));
    }

    /**
     * Reply to one row: stages the strip, the composer field's first line. A question card is a row like any other:
     * its Reply asks something about the question from the composer, while the card's own field and buttons stay its
     * answer, untouched.
     */
    function start(raw) {
        const ref = normalizeReplyRef(raw);
        if (!ref?.address) return;
        // Keep the current Send's identity for the same normalized ref, including its metadata.
        if (JSON.stringify(staged) !== JSON.stringify(ref)) {
            staged = ref;
            paint();
            remember();
        }
        giveFocus();
    }

    /** Drops the strip and keeps whatever the owner already typed. */
    function cancel() {
        if (!staged) return;
        staged = null;
        paint();
        remember();
        giveFocus();
    }

    // The field takes the focus back; only a focus that comes back shows where typing goes on (WebKit's restored caret,
    // never read at focusin). A field that kept it (Esc in the draft, a press that leaves the focus there) keeps the place
    // its reader scrolled the draft to.
    function giveFocus() {
        const back = input.ownerDocument?.activeElement !== input;
        input.focus({ preventScroll: true });
        if (back) revealCaret(input);
    }

    /** After a send: the next message answers nothing. */
    function clear(expected = staged) {
        if (!staged || staged !== expected) return;
        staged = null;
        paint();
        remember();
    }

    function onKeydown(event) {
        if (event.key !== 'Escape' || !staged || event.isComposing) return;
        event.preventDefault();
        cancel();
    }
    // One listener on the field (the text row's parent): Esc from the words and from the strip's own buttons lands here.
    const keyHost = textRow.parentElement || input;
    keyHost?.addEventListener('keydown', onKeydown);

    /** What a Reply on this bubble quotes (its own address, author, words and time), or null without an address, or
     * while its question card still shows the stand-in line in place of the question (`data-text-unread`). */
    function bubbleRef(bubble) {
        if (bubble?.dataset?.letterPart) return letterRef(bubble, chatId);
        const address = bubble?.dataset?.rowAddress || '';
        if (!address || bubble.querySelector?.('.chat-quiz-card[data-text-unread]')) return null;
        if (bubble.hasAttribute('data-work-reply-row')) {
            const role = bubble.dataset.workReplyRow === 'assistant' ? 'assistant' : 'system';
            const body = bubble.querySelector('.chat-live-line-body')?.textContent || '';
            const title = bubble.querySelector('.chat-live-line-title')?.textContent || '';
            const words = bubble.dataset.rowWords || (role === 'assistant' ? (body || title) : (title || body));
            const rawTs = /^row:-?\d+@([^#]+)#/.exec(address)?.[1] || '';
            const label = bubble.dataset.replyAuthor;
            return { address, chat_id: chatId, role, kind: role === 'system' ? 'system' : 'message',
                author_label: label || DEFAULT_AUTHOR[role], snippet: replySnippet(words),
                ...(!label || bubble.dataset.replyAuthorDefault === '1' ? { author_default: true } : {}),
                ts: Number.isFinite(Date.parse(rawTs)) ? rawTs : '',
                task_id: bubble.closest?.('.chat-live-card')?.dataset?.taskId || '' };
        }
        // A caption, or a photo or file of a delivered group, is a row of its own: its words are its caption alone.
        const part = bubble.matches('[data-reply-caption], [data-reply-tile]') ? bubble : null;
        if (part) bubble = bubble.closest('.chat-bubble');
        // A group's own frame quotes none of its photos or files (each is its row), nor their menus or players.
        if (!bubble || (!part && bubble.matches('.chat-bubble.is-multiple[data-media-group]'))) return null;
        const tiles = part ? [] : bubble.querySelectorAll(':scope > .message [data-reply-tile]');
        const tile = part?.dataset.replyTile !== undefined ? part
            : tiles.length === 1 && tiles[0].dataset.rowAddress === address ? tiles[0] : null;
        const body = bubble.querySelector(':scope > .message');
        const tileWords = tile && replyTileText(tile);
        const caption = part?.dataset.replyCaption !== undefined ? part
            : tileWords ? tileWords.caption
            : body?.dataset.replyCaption !== undefined && body.dataset.rowAddress === address ? body : null;
        // A card display is still its sender's bubble: only its passages are off (`data-reply-excerpt-disabled`).
        const role = ROLE_NAMES.find((name) => bubble.classList.contains(name)) || '';
        const words = tileWords ? tileWords.text : part || caption ? askedWords(caption)
            : bubble.dataset.publicationWords ?? ((body?.querySelector('.chat-gallery-grid, .chat-file-grid, .chat-media-player')
                ? '' : askedWords(body)) || askedWords(bubble.querySelector('.chat-quiz-question')) || bubble.dataset.rowWords || '');
        const sender = bubble.querySelector(':scope > .sender, :scope > .chat-bubble-voice > .sender');
        // A signed notice's literal display is a host receipt line followed by its program's words.
        const notice = role === 'system' && bubble.dataset.systemType === 'project_notice'
            && bubble.dataset.replyAuthor && bubble.dataset.replyAuthorDefault !== '1';
        const snippet = replyLine(notice ? words.split('\n').slice(1).join('\n') : words);
        // The quoted row's own author and time, as its caption or tile states them.
        const source = (caption?.dataset.sourceTs !== undefined ? caption : tile)?.dataset || null;
        const label = source?.sourceAuthor || bubble.dataset.replyAuthor;
        const defaultAuthor = source?.sourceAuthor ? source.sourceAuthorDefault === '1'
            : bubble.dataset.replyAuthorDefault === '1' || (!label && role === 'system');
        return { address, chat_id: chatId, role,
            author_label: label || (defaultAuthor ? DEFAULT_AUTHOR[role] : sender?.textContent) || '',
            ...(defaultAuthor ? { author_default: true } : {}),
            kind: bubble.querySelector('.chat-quiz-card') ? 'question' : 'message', snippet,
            ...(notice && !snippet ? { unresolved: true } : {}),
            ts: source ? source.sourceTs || '' : bubble.dataset.ts ? new Date(Number(bubble.dataset.ts)).toISOString() : '',
            task_id: bubble.dataset.taskId || '' };
    }

    /** The Reply button, placed with the bubble's Copy in one control row. Needs a row address: an unsaved echo has none. */
    function mountControl(bubble) {
        if (!bubbleRef(bubble)) return null;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'chat-message-reply ui-hit-area';
        button.innerHTML = SHELL_ICONS.reply;
        sayReplyControl(button);
        button.dataset.rowReply = '1';
        button.addEventListener('click', () => start(bubbleRef(bubble)));
        const copy = bubble.querySelector(':scope > .chat-message-copy');
        const row = document.createElement('div');
        row.className = 'chat-message-actions';
        if (copy) copy.replaceWith(row); else bubble.append(row);
        row.append(button);
        if (copy) row.append(copy);
        bubble.classList.add('has-reply');
        bubbleActions.sync(bubble);
        return button;
    }

    try {
        const saved = storage && storageKey ? storage.getItem(storageKey) : '';
        if (saved) { staged = normalizeReplyRef(JSON.parse(saved)); paint(false); }
    } catch { staged = null; }

    /**
     * What a reply to a work card quotes, or null while the card offers none: the work itself (its task id is its
     * durable address; for a Continue card, the current episode's), named by its title, with its latest line or,
     * settled, its chip's words.
     */
    function cardRef(record) {
        if (!record?.replyable) return null;
        const line = fullText(record.activityEl).trim();
        const chip = record.phaseEl?.textContent?.trim() || '';
        return {
            address: `task:${record.groupId}`, chat_id: chatId, role: 'assistant', kind: 'work_card',
            author_label: record.titleEl?.textContent?.trim() || DEFAULT_AUTHOR.assistant,
            ...(record.titleEl?.textContent?.trim() ? {} : { author_default: true }),
            snippet: replySnippet(line || chip), ts: record.latestActivityRaw || '', task_id: record.groupId,
        };
    }

    /**
     * A work card (root or nested child) is answered from its row menu (docs/DESIGN.md "Replies"; owner 17.10, Q9 B):
     * its action row holds only commands over the work, so it draws no Reply of its own. `wanted` is false when the
     * card is not a replyable work card (for example a root block with no work yet). The card becomes a quote's jump
     * target by its `task:<id>` address.
     */
    function syncCard(record, wanted) {
        if (!record?.root) return;
        record.replyable = Boolean(wanted);
        const address = `task:${record.groupId}`;
        if (wanted && record.root.dataset.rowAddress !== address) record.root.dataset.rowAddress = address;
    }

    /**
     * A quote the host derived for an Ouroboros row (the owner message its turn answers) repeats nothing when that
     * message is the row right above it; it shows once another message or card came between (a late answer, a
     * return from a Project). History fills in above, so a landing row re-reads itself and the row below it.
     */
    function syncDerivedQuote(bubble) {
        const quote = bubble?.querySelector?.(':scope > .chat-quote[data-derived="1"]');
        if (!quote) return false;
        const hidden = rowAbove(bubble)?.dataset.rowAddress === quote.dataset.address;
        if (quote.hidden === hidden) return false;
        quote.hidden = hidden;
        return true;
    }

    function syncDerivedQuotes(around = null, fresh = false) {
        decks.schedule();  // a landed row may join, split or end a run of notes
        earlier?.landed(around, fresh);
        if (!around) {
            return [...feed.querySelectorAll('.chat-bubble > .chat-quote[data-derived="1"]')]
                .reduce((changed, quote) => syncDerivedQuote(quote.parentElement) || changed, false);
        }
        // The first bubble below (past cards, which may be that bubble's own work) may now repeat or stop repeating.
        let below = around.nextElementSibling;
        while (below && (below.hidden || !below.matches('.chat-bubble'))) below = below.nextElementSibling;
        return Boolean(syncDerivedQuote(around) | syncDerivedQuote(below));
    }

    const directQuote = (bubble) => [...(bubble?.children || [])].find((child) => child.classList?.contains('chat-quote')) || null;

    /**
     * Reconcile the host-derived question quote on an already-mounted owner bubble. An explicit Reply already
     * shown is left intact; the first exact history row of a confirmed append (`savedPending`) can fill an absent
     * explicit quote as well. An incomplete live frame never removes a derived quote. A quote that leaves releases
     * its fades and returns focus if it held it.
     */
    function syncDerivedQuestion(bubble, row, { authoritative = false, savedPending = false } = {}) {
        if (!bubble?.classList?.contains('user')) return false;
        const existing = directQuote(bubble);
        const derived = row?.reply_to?.derived_question === true;
        const sharedLive = Array.isArray(row?.also_rooms) && row.also_rooms.length > 0;
        const incoming = derived || (savedPending && !existing) ? normalizeReplyRef(row?.reply_to) : null;
        if (existing ? existing.dataset.derivedQuestion !== '1' : !incoming) return false;
        const doc = bubble.ownerDocument || feed.ownerDocument || globalThis.document;
        const hadFocus = Boolean(existing && doc?.activeElement && existing.contains?.(doc.activeElement));
        if (incoming) {
            const nextSig = replyQuoteSignature(incoming);
            if (existing && quoteSignatureOf(existing) === nextSig) return false;
            const next = createReplyQuote(row.reply_to, { onJump: jump, onDomWrite });
            if (!next) return false;
            if (existing) {
                releaseQuoteFades(existing);
                existing.replaceWith(next);
            } else {
                const sender = bubble.querySelector('.sender');
                if (sender) sender.after(next);
                else bubble.prepend(next);
            }
            if (hadFocus) next.querySelector('.chat-quote-main')?.focus?.({ preventScroll: true });
            return true;
        }
        if (!authoritative || sharedLive || !existing) return false;
        releaseQuoteFades(existing);
        existing.remove();
        if (hadFocus) {
            if (typeof bubble.tabIndex !== 'number' || bubble.tabIndex < 0) bubble.tabIndex = -1;
            bubble.focus?.({ preventScroll: true });
        }
        return true;
    }

    /**
     * The dictionary changed (ouro:language-changed, chat.js handleHistoryLanguage): a derived question quote already on
     * screen re-renders in place, so its lead words, room-kind label and accessible name follow the new language at once.
     * The quote's data — the author's label, the room's own name, the snippet — never translate (the overlay skips
     * authored text, so this re-render is the only carrier), Main stays Main by tx, and a revision that changes
     * nothing writes nothing. Focus inside a replaced quote stays on the quote's jump control; the caller's
     * withStableViewport holds the reading position. Other replies refresh their labels and accessible names,
     * keeping the mounted jump, words, selection and staged reply.
     */
    function retranslate() {
        let changed = false;
        for (const quote of feed.querySelectorAll('.chat-quote[data-derived-question="1"]')) {
            const raw = derivedQuoteRaw(quote);
            if (!raw || quoteSignatureOf(quote) === replyQuoteSignature(raw)) continue;
            const next = createReplyQuote(raw, { onJump: jump, onDomWrite });
            if (!next) continue;
            const doc = quote.ownerDocument || feed.ownerDocument || globalThis.document;
            const hadFocus = Boolean(doc?.activeElement && quote.contains?.(doc.activeElement));
            releaseQuoteFades(quote);
            quote.replaceWith(next);
            if (hadFocus) next.querySelector('.chat-quote-main')?.focus?.({ preventScroll: true });
            changed = true;
        }
        for (const quote of feed.querySelectorAll('.chat-quote[data-mode="reply"]')) {
            changed = resayReplyLabel(quote) || changed;
        }
        if (strip?.isConnected) changed = resayReplyLabel(strip) || changed;
        earlier?.retranslate();
        for (const button of feed.querySelectorAll('.chat-message-reply')) changed = sayReplyControl(button) || changed;
        return changed;
    }

    return {
        /**
         * One call per text bubble, after Copy is mounted. `row` is the history row or live frame the bubble was built
         * from: its `reply_to` becomes the quote above the text (the owner's own reference, or on an Ouroboros row the
         * host-derived one), an Ouroboros row's `relay` the owner's words in a relay panel, and its `row_address` makes
         * the bubble a jump target with a Reply control (author, role and task come from the bubble itself).
         */
        decorate(bubble, row) {
            const address = String(row?.row_address || '');
            if (address) bubble.dataset.rowAddress = address;
            stampAuthor(bubble, row);
            if (row?.declared_author) bubble.dataset.declaredAuthor = '1';  // a program's letter, not the owner's words
            if (row?.reply_excerpt_disabled) bubble.dataset.replyExcerptDisabled = '1';
            // Work speech another room also shows: its read is shared (read_ahead.js).
            if (row?.room_revisions && typeof row.room_revisions === 'object') bubble.dataset.roomRevisions = JSON.stringify(row.room_revisions);
            const sender = bubble.querySelector('.sender');
            const role = ROLE_NAMES.find((name) => bubble.classList.contains(name));
            const relay = role === 'assistant' ? createRelayQuote(row?.relay, { onDomWrite, card: bubble.dataset.systemType === 'relay_entry' }) : null;
            const quote = relay || createReplyQuote(row?.reply_to, { onJump: jump, onDomWrite });
            if (quote && !relay && role !== 'user') {
                quote.dataset.derived = '1';
                quote.dataset.address = normalizeReplyRef(row.reply_to)?.address || '';
            }
            if (quote) sender?.after(quote);
            mountControl(bubble);
            if (row?.relay && bubble.dataset.systemType === 'relay_entry') {
                const quoted = relay?.dataset.mode === 'relay' ? relay.dataset.relayAct !== '1'
                    : Boolean(relay?.querySelector('.chat-quote[data-mode="relay"]:not([data-relay-act])'));
                decks.adopt(bubble, row, quoted, Boolean(relay));
            }
        },
        /** A row built outside addMessage (media, files, links, a question card), or revised in place: its address makes it a reply/action target. */
        stamp(bubble, row) {
            const address = String(row?.row_address || '');
            if (bubble && address && bubble.dataset.rowAddress !== address) bubble.dataset.rowAddress = address;
            stampAuthor(bubble, row);
            if (bubble && address) {
                if (!bubble.classList?.contains('has-reply')) mountControl(bubble);
                else bubbleActions.sync(bubble);
                selection.refreshFor(bubble);
            }
        },
        /** One part of a letter (peer_letter_card.js): its Reply, once `bubbleRef` has its words and its saved row. */
        offer(bubble) {
            if (!bubble.classList.contains('has-reply') && mountControl(bubble)) onAdopt(bubble);
        },
        /**
         * The host's saved row for the owner's own echo: the bubble takes its address and, with it, its Reply. A
         * canonical row the caller matched to the retained copy it already shows by that copy's exact origin
         * (`verified`) adopts that copy, an id-less one included. A host-pending append learns its address only from
         * its row-save receipt, never the owner echo's client id.
         */
        adopt(row, verified = null) {
            const cmid = String(row?.client_message_id || '');
            const address = String(row?.row_address || '');
            if (row?.role !== 'user' || !(cmid || verified) || !address || row.origin_projected || verified?.dataset.pendingRow) return false;
            const bubble = verified || [...feed.querySelectorAll('.chat-bubble.user[data-client-message-id]')]
                .find((node) => node.dataset.clientMessageId === cmid && !node.dataset.rowAddress && !node.dataset.pendingRow
                    && !node.dataset.originProjected && Number(node.dataset.ownerChatId ?? chatId) === ownerRowRoom(row, chatId));
            if (bubble && row.reply_excerpt_disabled) bubble.dataset.replyExcerptDisabled = '1';
            stampAuthor(bubble, row);
            if (!bubble || bubble.dataset.rowAddress === address) return false;
            bubble.dataset.rowAddress = address;
            if (row.reply_to?.excerpt || row.reply_to?.letter_part || row.reply_to?.role === 'system') {
                const saved = createReplyQuote(row.reply_to, { onJump: jump, onDomWrite });
                if (saved) {
                    const local = directQuote(bubble);
                    if (local) { releaseQuoteFades(local); local.replaceWith(saved); }
                    else bubble.querySelector('.sender')?.after(saved);
                }
            } else if (row.reply_to?.derived_question === true) {
                syncDerivedQuestion(bubble, row, { authoritative: false });
            }
            if (!bubble.querySelector(':scope > .chat-message-actions > .chat-message-reply')) mountControl(bubble);
            syncDerivedQuotes(bubble);
            selection.refreshFor(bubble);
            onAdopt(bubble);
            return true;
        },
        syncDerivedQuestion,
        retranslate,
        /** What the row menu's Reply on this bubble quotes, or null. */
        bubbleRef,
        /** What the row menu's Reply on this work card quotes, or null. */
        cardRef,
        start,
        syncCard,
        syncDerivedQuotes,
        reveal,
        draws,
        surface,
        earlier,
        /** The room's search of its saved messages (chat_search.js): Cmd+F on a Mac, Ctrl+F elsewhere, and "+". */
        search,
        get revealing() { return revealing !== 0; },
        /** The host resolves the address, or a letter's saved row and part; the optional citation belongs to the sender. */
        frameField: (ref = staged) => (ref ? {
            reply_to: ref.letter_part ? { row_address: ref.row_address, letter_part: ref.letter_part } : ref.address,
            ...(ref.excerpt ? { reply_excerpt: ref.excerpt } : {}) } : {}),
        canSelect: selection.canSelect,
        selectText(row, ...at) { earlier?.unfold(row); selection.select(row, ...at); },
        refreshSelection: selection.refreshFor,
        /** The local echo of a reply, shaped like a row so it draws the same quote (it has no row address yet). */
        echoRow: () => (staged ? { reply_to: staged } : null),
        clear,
        release(node) { earlier?.release(node); releaseQuoteFades(node); },
        destroy() {
            destroyed = true;
            clearTimeout(targetTimer);
            search.destroy();
            selection.destroy();
            bubbleActions.destroy();
            decks.destroy();
            keyHost?.removeEventListener('keydown', onKeydown);
            feed.removeEventListener('click', followRowLink);
            feed.removeEventListener('keydown', followRowLink);
            releaseQuoteFades(feed);
            releaseQuoteFades(composerArea);  // includes an outgoing strip still finishing its motion
            strip?.remove();
            strip = null;
            staged = null;
        },
    };
}
