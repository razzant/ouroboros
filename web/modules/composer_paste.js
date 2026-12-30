// Stages pasted images in gesture order. Listed files are ready at once unless an earlier paste is still being read.
// Linux WebKitGTK can list no files when a screenshot is pasted into a textarea, but the same gesture puts it
// into a rich editing target as an image of a local blob. Only that gesture is led there, for one task.
// The system clipboard is never asked for, and nothing is sent.
import { apiFetch } from './api_client.js';
import { tr } from './i18n.js';

// pywebview's own name of the window's engine: a browser and every other engine keep their own paste.
const isGtkWebKit = (win) => /^(gtk)?webkit2$/i.test(win?.pywebview?.platform || '');

// A middle click anywhere can paste into the focused field. All rooms in a document share the last press.
const presses = new WeakMap();
function watchPress(doc, signal) {
    let press = presses.get(doc);
    if (!press) {
        press = { users: 0, lifetime: new AbortController() };
        presses.set(doc, press);
        const notePress = ({ button, isComposing }) => {
            press.middle = button === 1;
            press.isComposing = Boolean(isComposing);
        };
        const options = { capture: true, signal: press.lifetime.signal };
        for (const type of ['mousedown', 'keydown']) doc.addEventListener(type, notePress, options);
    }
    press.users++;
    signal.addEventListener('abort', () => {
        if (--press.users) return;
        presses.delete(doc);
        press.lifetime.abort();
    }, { once: true });
    return press;
}

let lastStamp = 0;  // two images of one millisecond keep two names
function clipboardFile(blob, type = blob.type) {
    lastStamp = Math.max(lastStamp + 1, Date.now());
    const ext = (type.split('/')[1] || 'png').split(';')[0].trim() || 'png';
    return new File([blob], `clipboard-${lastStamp}.${ext}`, { type: blob.type });
}

function listedImages(items) {
    const images = [];
    for (const item of Array.from(items)) {
        if (item?.kind !== 'file' || typeof item.type !== 'string' || !item.type.startsWith('image/')) continue;
        const blob = item.getAsFile();
        if (blob) images.push(clipboardFile(blob, item.type));  // getAsFile gives a File
    }
    return images;
}

async function readScreenshot(src, origin, signal) {
    if (!src.startsWith('blob:') || new URL(src).origin !== origin) throw new Error('Not a blob of this page');
    try {
        signal.throwIfAborted();
        const response = await apiFetch(src, { signal });
        const blob = await response.blob();
        if (!response.ok || blob.type !== 'image/png' ||
            String.fromCharCode(...new Uint8Array(await blob.slice(0, 8).arrayBuffer())) !== '\x89PNG\r\n\x1a\n') {
            throw new Error('Expected a PNG screenshot');
        }
        return clipboardFile(blob);
    } finally { URL.revokeObjectURL(src); }
}

/**
 * Binds the field's paste and returns its disposer. `stagePendingFiles(files)` takes the images of one gesture, in the
 * order of the gestures. For a redirected paste, `onPasting(true)` holds Send until `onPasting(false)`, once the last
 * one is staged, `onFailure(words)` says that an image could not be read, and `insertText(text, { focus })` takes the
 * keys that reached the target in the field's stead.
 */
export function bindImagePaste(input, stagePendingFiles, { onPasting, onFailure, insertText } = {}) {
    const doc = input.ownerDocument;
    const lifetime = new AbortController();
    const { signal } = lifetime;
    const press = watchPress(doc, signal);
    let reading = 0, failed = false, turn = Promise.resolve();

    function queue(read) {
        if (!reading++) onPasting(true);
        turn = turn.then(read)
            .then((files) => { if (files.length && !signal.aborted) stagePendingFiles(files); })
            .catch(() => { failed = true; })
            .then(() => {
                if (--reading || signal.aborted) return;
                // Said after the last staging, which clears the field's line.
                if (failed) onFailure(tr('chat.paste_failed', 'Could not paste the image. Attach it as a file.'));
                failed = false;
                onPasting(false);
            });
    }

    function redirect() {
        const target = doc.createElement('div');
        target.className = 'composer-native-paste';
        target.contentEditable = 'true';
        target.tabIndex = -1;
        input.closest('.chat-field').append(target);  // the field keeps its focus ring
        target.focus({ preventScroll: true });
        // The engine edits the focused target once this event is dispatched, before the next task.
        const landed = new Promise((resolve) => {
            // A <br> alone can be a placeholder. Only an actual line-break edit should replace a selection.
            let breaks = 0;
            const onEdit = ({ inputType }) => { breaks = inputType === 'insertLineBreak' ? breaks + 1 : 0; };
            target.addEventListener('input', onEdit);
            const finish = () => {
                clearTimeout(timer);
                signal.removeEventListener('abort', finish);
                target.removeEventListener('input', onEdit);
                const sources = Array.from(target.querySelectorAll('img'), (image) => image.src);
                const typed = target.textContent ? target.innerText : '\n'.repeat(breaks);
                const focus = doc.activeElement === target;
                if (focus && !signal.aborted) input.focus({ preventScroll: true });
                target.remove();
                resolve(sources);
                if (typed && !signal.aborted) insertText(typed, { focus });
            };
            const timer = setTimeout(finish, 0);
            signal.addEventListener('abort', finish, { once: true });
        });
        queue(async () => {
            const results = await Promise.allSettled((await landed).map((src) => readScreenshot(src, doc.location.origin, signal)));
            if (results.some((result) => result.status === 'rejected')) failed = true;
            return results.filter((result) => result.status === 'fulfilled').map((result) => result.value);
        });
    }

    input.addEventListener('paste', (event) => {
        const clipboard = event.clipboardData;
        if (!clipboard?.items) return;
        const gtk = isGtkWebKit(doc.defaultView);
        if (gtk && press.middle) return;  // a middle click pastes the selection, while the event shows the clipboard
        const images = listedImages(clipboard.items);
        if (images.length) {
            event.preventDefault();
            if (reading) queue(() => images);
            else stagePendingFiles(images);
            return;
        }
        // Text of an X11 program may be listed nowhere either: `getData` still gives it, and the field takes it itself.
        if (gtk && event.isTrusted && !event.defaultPrevented && !press.isComposing && !event.isComposing
            && doc.activeElement === input && !input.readOnly && !input.disabled
            && !clipboard.items.length && Array.from(clipboard.types).every((type) => type === 'Files')
            && !clipboard.getData('text/plain')) redirect();
    }, { signal });
    return () => lifetime.abort();
}
