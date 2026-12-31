// The shell's one layer stack (app.js makes it), for a test that opens a window by its own door: the window finds the stack
// itself (web/modules/layers.js bindDialogLayer), and `back('host-back')` is Telegram's press. No page and no history here.
import { createLayerStack } from '../../modules/layers.js';

export function shellStack(t) {
    const layers = createLayerStack({ win: null, doc: null, shell: true });
    t.after(() => layers.destroy());
    return layers;
}
