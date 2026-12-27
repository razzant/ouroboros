// Owner attachment notes: admission failures under the input, access receipts under the answer.
import { fmt, tr } from './i18n.js';

export const DELIVERY_FAILURES = new Set(['too_large', 'download_failed']);

const bubbleChild = (bubble, name) => [...(bubble.children || [])].find((node) => node.classList?.contains(name));

function insertAttachmentNote(bubble, name, ...children) {
    const note = Object.assign(document.createElement('div'), { className: name });
    note.append(...children);
    const next = bubbleChild(bubble, 'message')?.nextElementSibling;
    if (next) next.before(note);
    else bubble.append(note);
    return note;
}

/**
 * A file the host could not attach to the task, named directly under the owner's own words from the
 * routing receipt's manifest (DESIGN "Chat attachments"). Its own node, not the receipt line, so the
 * Main fold of a landed receipt never hides it; a clean delivery paints nothing. Upload availability
 * is a separate fact: the file's own tile keeps Open/Download. Returns whether it changed.
 */
export function paintAttachmentOutcome(bubble, annotation) {
    if (!bubble) return false;
    const rows = Array.isArray(annotation?.attachment_manifest) ? annotation.attachment_manifest : [];
    const names = rows.filter((row) => row && typeof row === 'object' && row.status === 'rejected'
        && !DELIVERY_FAILURES.has(row.reason)) // these files already explain their absence in their own inert cards
        .map((row) => String(row.label || `#${Number(row.ordinal || 0) + 1}`));
    const text = names.length ? `${tr('chat.attachment_not_attached', 'Not attached to the task')}: ${names.join(', ')}` : '';
    const note = bubbleChild(bubble, 'msg-attachment-outcome');
    if (!text) {
        note?.remove();
        return Boolean(note);
    }
    if (note?.textContent === text) return false;
    // One place whatever lands later (saved mark, receipt line, time): right under the words.
    (note || insertAttachmentNote(bubble, 'msg-attachment-outcome')).textContent = text;
    return true;
}

// What the model of an answer received of each owner file (ouroboros/attachment_access_rows.py PHRASES; keep the literal
// JSON for parity): gaps sit under the reply; the complete deliveries have one quiet disclosure.
const ACCESS_PHRASES = {
    "line": "{name}: {state}",
    "same_name": "{name} (#{number})",
    "message_name": "{name} (message {message}, #{number})",
    "path": "not opened; only its path reached the model",
    "path_because": "not opened ({reason}); only its path reached the model",
    "omitted": "not shown to the model",
    "omitted_because": "not shown to the model ({reason})",
    "read": "partly read",
    "read_part": "partly read ({part})",
    "sample": "partly seen",
    "sample_part": "partly seen ({part})",
    "sample_because": "partly seen ({reason})",
    "separate_model": "a separate model",
    "other": "seen by {by}, not by the model that answered",
    "other_part": "partly seen by {by} ({part}), not by the model that answered",
    "other_because": "seen by {by}, not by the model that answered ({reason})",
    "earlier": "seen in an earlier request, not in the one that answered",
    "earlier_because": "seen in an earlier request, not in the one that answered ({reason})",
    "unknown": "delivery not confirmed",
    "unknown_because": "delivery not confirmed ({reason})",
    "unknown_earlier": "received earlier by {by}; delivery for this reply is unconfirmed",
    "unknown_earlier_part": "seen earlier by {by} ({part}); delivery for this reply is unconfirmed",
    "original": "original received",
    "original_by": "original received by {by}",
    "whole_read": "read in full",
    "whole_read_by": "read in full by {by}",
    "delivered_details": "Files received in full ({count})",
    "next": "{state}. {step}",
    "next_check": "Ask what the model could access before relying on this answer.",
    "next_video": "Ask about a shorter clip or a specific moment.",
    "next_audio": "Try a shorter recording or attach a transcript.",
    "next_pdf": "Try attaching only the pages you need.",
    "next_image": "Try one smaller image in a new message.",
    "next_file": "Ask the model to open the file or paste the relevant part.",
    "next_model": "Choose a model that accepts this file, then attach it again.",
    "next_audio_format": "Save it as a 16-bit WAV or an MP3, then attach it again.",
    "next_media_sharing": "Turn on Media sharing for this connection, then attach it again.",
    "next_new_message": "Attach it again in a new message, with a model chosen in the chat.",
    "next_images_off": "Turn on images in Settings before sending it again.",
    "pages": "pages {pages} of {of}",
    "pages_only": "pages {pages}",
    "page": "page {pages} of {of}",
    "page_only": "page {pages}",
    "frames": "{frames} frames",
    "frame": "1 frame",
    "frame_times": "frames at {times}",
    "frame_time": "frame at {times}",
    "time_unknown": "some frame times unconfirmed",
    "frames_untimed": "{frames} frames at unknown times",
    "frame_untimed": "1 frame at an unknown time",
    "more": "and {count} more",
    "frames_sound": "{frames} frames with sound",
    "sound_only": "sound only",
    "picture_sound": "picture and sound",
    "picture_only": "picture without sound",
    "span": "{start}–{end}",
    "percent": "about {percent}%",
    "why_images_off": "images are turned off in Settings",
    "why_transport_marker": "this connection carries no pictures",
    "why_refusal_marker": "the provider refused this picture",
    "why_caption": "a description in words replaced it",
    "why_caption_failed": "no description could be made",
    "why_caption_unavailable": "no description could be made",
    "why_earlier_delivery": "the file reached an earlier request",
    "why_media_refused": "the provider did not accept the original",
    "why_no_media_form": "the connection does not carry this file type",
    "why_recipient_changed": "the answering connection differs from the one chosen for this file",
    "why_recipient_missing": "no connection was confirmed for this file when it was sent",
    "why_encoding_unsupported": "the model does not take this file's encoding",
    "why_preparation_failed": "it could not be prepared for this model",
    "why_image_count_limit": "only the first {limit} pictures of a message are shown",
    "why_image_byte_limit": "over the {limit} MB a picture may have",
    "why_image_prepared": "a converted or resized image reached the model",
    "why_image_recovered": "a partially recovered image reached the model",
    "why_over_request_limit": "over the {limit} MB one request carries",
    "why_unreadable": "its saved copy could not be read",
    "why_request_too_large": "the request was too large with it",
    "why_remote_media_unconfirmed": "the remote connection did not confirm it may receive files"
};
const ACCESS = new Set(['original', 'read', 'sample', 'path', 'omitted', 'unknown']);
const DELIVERED = new Set(['original', 'read', 'sample']);
const accessRows = new WeakMap();
// Its English template is its catalog key, as for every fmt word.
const say = (key, params = {}, passive = false) => fmt(ACCESS_PHRASES[key], params, ACCESS_PHRASES[key], { passive });

function clock(value) {
    const hundredths = Math.floor(Number(value) * 100 + 0.5);
    const whole = Math.floor(hundredths / 100), fraction = hundredths % 100;
    const hours = Math.floor(whole / 3600), minutes = Math.floor((whole % 3600) / 60), secs = whole % 60;
    const two = (n) => String(n).padStart(2, '0');
    const text = hours ? `${hours}:${two(minutes)}:${two(secs)}` : `${minutes}:${two(secs)}`;
    return fraction ? `${text}.${String(fraction).padStart(2, '0').replace(/0+$/, '')}` : text;
}

function partText(part, words, combined = true) {
    if (!part || typeof part !== 'object') return '';
    const more = part.more || 0;
    if (combined && Array.isArray(part.pieces)) {
        const texts = part.pieces.map((item) => partText(item, words, false));
        return [...texts, more ? words('more', { count: more }) : ''].filter(Boolean).join('; ');
    }
    const bits = [];
    if (part.pages) {
        const pages = String(part.pages).replaceAll(',', ', ').replaceAll('-', '–');
        const word = /^\d+$/.test(pages) ? 'page' : 'pages';
        bits.push(part.of ? words(word, { pages, of: part.of }) : words(`${word}_only`, { pages }));
    }
    const times = Array.isArray(part.times_sec) ? part.times_sec.filter(Number.isFinite) : [];
    if (times.length) {
        bits.push(words(times.length === 1 ? 'frame_time' : 'frame_times', { times: times.map(clock).join(', ') }));
        if (part.frames > times.length) bits.push(words('time_unknown'));
    } else if (part.frames && !part.sound && !Number.isFinite(part.from_sec)) {
        bits.push(words(part.frames === 1 ? 'frame_untimed' : 'frames_untimed', { frames: part.frames }));
    } else if (part.frames) bits.push(words(part.sound ? 'frames_sound' : part.frames === 1 ? 'frame' : 'frames', { frames: part.frames }));
    else if (part.sound && !part.picture) bits.push(words('sound_only'));
    else if (part.picture) bits.push(words(part.sound ? 'picture_sound' : 'picture_only'));
    if (Number.isFinite(part.from_sec) && Number.isFinite(part.to_sec)) {
        bits.push(words('span', { start: clock(part.from_sec), end: clock(part.to_sec) }));
    }
    if (Number.isInteger(part.percent)) bits.push(words('percent', { percent: part.percent }));
    if (more) bits.push(words('more', { count: more }));
    return bits.join(', ');
}

const quietAccess = (row) => (row.access === 'original' || (row.access === 'read' && row.whole === true))
    && !row.other && !row.later;

/** One owner line for a stored access row (the same words the CLI and Telegram say); `said` keeps the advice given. */
function accessLine(row, { passive = false, nextStep = true, said = new Set() } = {}) {
    const words = (key, params) => say(key, params, passive);
    const part = partText(row.part, words);
    const reason = row.why && `why_${row.why}` in ACCESS_PHRASES ? words(`why_${row.why}`, { limit: row.limit ?? '' }) : '';
    let state;
    if (quietAccess(row)) {
        const key = row.access === 'original' ? 'original' : 'whole_read';
        state = row.by ? words(`${key}_by`, { by: row.by }) : words(key);
    } else if (row.other && DELIVERED.has(row.access)) {
        const by = row.by || words('separate_model');
        state = part ? words('other_part', { by, part }) : reason ? words('other_because', { by, reason }) : words('other', { by });
    } else if (row.later && row.access === 'original') {
        state = reason ? words('earlier_because', { reason }) : words('earlier');
    } else if (row.access === 'read' || row.access === 'sample') {
        state = part ? words(`${row.access}_part`, { part })
            : row.access === 'sample' && reason ? words('sample_because', { reason }) : words(row.access);
    } else if (row.access === 'path' || row.access === 'omitted') {
        state = reason ? words(`${row.access}_because`, { reason }) : words(row.access);
    } else {
        state = row.why === 'earlier_delivery' && row.by ? words(part ? 'unknown_earlier_part' : 'unknown_earlier', { by: row.by, part })
            : reason ? words('unknown_because', { reason }) : words('unknown');
    }
    if (nextStep && !quietAccess(row)) {
        const kindStep = `next_${row.kind}`;
        const seenWhole = row.other && (row.access === 'original' || row.whole);
        const key = row.why === 'images_off' ? 'next_images_off' : row.why === 'recipient_missing' ? 'next_new_message'
            : row.why === 'remote_media_unconfirmed' ? 'next_media_sharing'
                : row.why === 'encoding_unsupported' && row.kind === 'audio' ? 'next_audio_format'
                    : ['transport_marker', 'no_media_form', 'recipient_changed', 'encoding_unsupported'].includes(row.why)
                        ? 'next_model' : ['earlier_delivery', 'image_prepared', 'image_recovered'].includes(row.why)
                            || (row.access === 'unknown' && !reason) ? 'next_check'
                            : seenWhole || ['caption', 'caption_failed', 'caption_unavailable'].includes(row.why) ? ''
                                : kindStep in ACCESS_PHRASES ? kindStep : 'next_file';
        if (key && !said.has(key)) {
            said.add(key);
            state = words('next', { state, step: words(key) });
        }
    }
    let name = String(row.name || '');
    if (row.same_name) {
        name = row.m ? words('message_name', { name, message: row.m, number: row.n }) : words('same_name', { name, number: row.n });
    }
    return words('line', { name, state });
}

const validAccessRows = (rows) => Array.isArray(rows) ? rows.filter((row) => row && ACCESS.has(row.access) && row.name) : [];

/** The gaps of one answer; advice several files share is said once, with the first. */
export function accessLines(rows, options = {}) {
    const said = new Set();
    return validAccessRows(rows).filter((row) => !quietAccess(row)).map((row) => accessLine(row, { ...options, said }));
}

function writeAccess(note, lines) {
    const text = lines.join('\n');
    if (note.dataset.access === text) return false;
    note.replaceChildren(...lines.map((text) => Object.assign(document.createElement('div'), { textContent: text })));
    note.dataset.access = text;
    return true;
}

function writeAttachmentAccess(note, rows, { passive = false } = {}) {
    const whole = rows.filter((row) => quietAccess(row));
    const gaps = note.firstElementChild;
    const changed = writeAccess(gaps, accessLines(rows, { passive }));
    let details = gaps.nextElementSibling;
    if (!whole.length) {
        details?.remove();
        return changed || Boolean(details);
    }
    if (!details) {
        details = document.createElement('details');
        details.append(document.createElement('summary'), document.createElement('div'));
        note.append(details);
    }
    const summary = details.firstElementChild;
    const label = say('delivered_details', { count: whole.length }, passive);
    const renamed = summary.textContent !== label;
    if (renamed) summary.textContent = label;
    return writeAccess(details.lastElementChild, whole.map((row) => accessLine(row, { passive }))) || renamed || changed;
}

/** Under an answer's words: what its model received of each owner file, from the frame or its history row. */
export function paintAttachmentAccess(bubble, rows) {
    const receipts = bubble && validAccessRows(rows);
    if (!receipts || (!receipts.length && !accessRows.delete(bubble))) return false; // normal reply: no DOM work
    const note = bubbleChild(bubble, 'msg-attachment-access');
    if (!receipts.length) {
        note?.remove();
        return Boolean(note);
    }
    accessRows.set(bubble, receipts);
    return writeAttachmentAccess(note || insertAttachmentNote(bubble, 'msg-attachment-access',
        Object.assign(document.createElement('div'), { className: 'msg-attachment-gaps' })), receipts);
}

/** The same lines said again in the chosen language, in place. */
export function resayAttachmentAccess(feed) {
    for (const note of feed.querySelectorAll('.msg-attachment-access')) {
        const rows = accessRows.get(note.parentElement);
        if (rows) writeAttachmentAccess(note, rows, { passive: true });
    }
}
