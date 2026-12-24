/**
 * Which host command a typed message is, or '' for dialogue: the page's half of ouroboros/owner_commands.py.
 * A command is the whole message; any other text that begins with a slash, a path or a sentence, is words.
 * tests/fixtures/owner_commands.json holds both halves to one table.
 */
const FORMS = [
    // Emergency Stop alone takes its word with anything after it, unless what follows goes on with a name.
    ['/panic', /^\/panic(?![\p{L}\p{N}_]|[/\\.-][\p{L}\p{N}_])/iu],
    ['/restart', /^\/restart$/i],
    ['/status', /^\/status$/i],
    ['/review', /^\/review(?:\s+\S+)?$/i],
    ['/bg', /^\/bg(?:\s+(?:on|start|1|off|stop|0|status))?$/i],
    ['/evolve', /^\/evolve(?:\s+(?:off|stop|pause|0|(?:on|start|1)(?:\s[^]*)?))?$/i],
];

export function ownerCommand(text) {
    const said = String(text ?? '').trim();
    return FORMS.find(([, form]) => form.test(said))?.[0] || '';
}
