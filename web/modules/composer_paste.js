import { tr } from './i18n.js';
import { showToast } from './toast.js';

// WebKitGTK exposes no items for a screenshot in a textarea, but its native
// paste can still insert a local blob image into a rich editing target.
// Redirect only that empty gesture. Never ask for system clipboard access.
export function bindImagePaste(input, stagePendingFiles, onPasting = () => {}) {
    const lifetime = new AbortController();
    let pending = 0;
    function nativePaste() {
        const target = document.createElement('div');
        target.contentEditable = 'true';
        target.className = 'composer-native-paste';
        document.body.append(target);
        onPasting(++pending > 0);
        target.focus({ preventScroll: true });
        // The default edit follows paste dispatch. Restore focus even if no edit occurred.
        const timer = setTimeout(async () => {
            lifetime.signal.removeEventListener('abort', cancel);
            const src = target.querySelector('img')?.src;
            if (document.activeElement === target) input.focus({ preventScroll: true });
            target.remove();
            const local = src?.startsWith('blob:') && new URL(src).origin === location.origin;
            try {
                if (!local) return;
                const response = await fetch(src, { signal: lifetime.signal });
                const blob = await response.blob();
                if (!response.ok || !blob.size || blob.type !== 'image/png') throw new Error('Expected clipboard PNG');
                if (!lifetime.signal.aborted) stagePendingFiles([new File([blob], `clipboard-${Date.now()}.png`, { type: blob.type })]);
            } catch (error) {
                if (!lifetime.signal.aborted) showToast(tr('chat.paste_failed', 'Could not paste the image. Attach it as a file.'), 'error');
            } finally {
                if (local) URL.revokeObjectURL(src);
                if (!lifetime.signal.aborted) onPasting(--pending > 0);
            }
        }, 0);
        function cancel() { clearTimeout(timer); target.remove(); }
        lifetime.signal.addEventListener('abort', cancel, { once: true });
    }
    function paste(e) {
        const items = e.clipboardData && e.clipboardData.items;
        if (!items) return;
        if (!items.length && !e.clipboardData.types?.length && e.isTrusted && !e.defaultPrevented &&
            window.pywebview && navigator.platform.startsWith('Linux') && document.activeElement === input && !input.readOnly) {
            nativePaste();
            return;
        }
        const pastedImages = [];
        for (let i = 0; i < items.length; i += 1) {
            const item = items[i];
            if (item && item.kind === 'file' && typeof item.type === 'string' && item.type.startsWith('image/')) {
                const blob = item.getAsFile();
                if (!blob) continue;
                const ext = (item.type.split('/')[1] || 'png').split(';')[0].trim() || 'png';
                const ts = Date.now() + i;
                pastedImages.push(new File([blob], `clipboard-${ts}.${ext}`, { type: blob.type }));  // getAsFile gives a File
            }
        }
        if (!pastedImages.length) return;
        e.preventDefault();
        stagePendingFiles(pastedImages);
    }
    input.addEventListener('paste', paste, { signal: lifetime.signal });
    return () => lifetime.abort();
}
