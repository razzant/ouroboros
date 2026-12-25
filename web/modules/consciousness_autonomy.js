// The consciousness autonomy words (the owner's names, 21.10; the third, 27.11): stored observe / act / full. A leaf
// without imports, so the first-run wizard shows the level without loading the main app's presentation
// modules; consciousness_words.js re-exports both names, so a relabel is still one line, here.

/** Consciousness autonomy: stored observe / act / full. */
export const AUTONOMY_LEVELS = Object.freeze([
    { value: 'observe', label: 'Advises', note: 'On its own it studies, keeps its memory and tells you; it changes nothing outside.' },
    { value: 'act', label: 'Acts', note: 'Also acts on its own: starts work, runs commands, speaks and acts in places. Its tools do not change its own code or settings; a command it runs still can.' },
    { value: 'full', label: 'Changes itself', note: 'Also its own code, its settings and connecting new places, as far as the Access setting allows.' },
]);

export const autonomyOf = (value) => AUTONOMY_LEVELS.find((level) => level.value === value) || null;
