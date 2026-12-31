// Load the shipped call modules against the host web assets of an earlier core, which can still be mounted while this
// skill's revision is the newer one (a restart takes the skill's revision; the app's own assets follow its Update).
// The two host modules the call page reads optionally stand in below with the exports that core had: `noticeWords`
// without `callModelRefusal`, the capture lease without `captureReasonWords` (and `captureReason` as a string).
import { registerHooks } from 'node:module';
const EARLIER = new Map([
    ['/static/modules/host_notice_text.js', './earlier_core/host_notice_text.js'],
    ['/static/modules/media_capture.js', './earlier_core/media_capture.js'],
]);
registerHooks({
    resolve(specifier, context, nextResolve) {
        const resolved = EARLIER.has(specifier) ? new URL(EARLIER.get(specifier), import.meta.url).href
            : specifier.startsWith('/static/modules/')
                ? new URL(`../../modules/${specifier.slice('/static/modules/'.length)}`, import.meta.url).href : specifier;
        const result = nextResolve(resolved, context);
        return result.url.includes('/skills/live_conversation/ui/') ? { ...result, format: 'module' } : result;
    },
});
