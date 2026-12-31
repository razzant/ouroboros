/** Web search's two fields (Settings › Models › Web search) read together: what a source does with the saved Model, how the
 *  Model spells the DeepSeek key that serves a search, and the preview of where a search goes, in owner words. */
import { API_CHOICE_PREFIX, connectionParts, optionsOf, parseModelSource, routeChoiceGroups, selectHtml } from './route_editor_primitives.js';
import { apiRouteParts } from './harness_presentation.js';

const SEARCH_GAPS = { no_credentials: 'no API key', package_missing: 'package not installed', legacy_openai_base_url: 'OPENAI_BASE_URL is set' };

/** The web search preview in owner words: the sources in the order they are tried (each named by `name`, the
 *  Source select's own word for its id) and a saved model a source ignores stay in the main line; the models, the
 *  sources not available now and the credential note are Details. */
export function webSearchPreviewWords(data, name = (id) => id) {
    if (data?.error) return { main: String(data.error), details: '' };
    const legs = data?.legs || [];
    const deepseekKey = (leg) => (leg.connection ? `connection ${leg.connection}` : 'built-in key');
    const unapplied = data?.source === 'deepseek'
        ? ` ${name('deepseek')} takes no model, so the saved model ${data.unapplied_model} is not applied.`
        : ` No built-in search serves the saved model ${data?.unapplied_model}; Auto uses the recommended models.`;
    const ignored = data?.ignored_legacy_model ? ` Anthropic does not apply the saved model ${data.ignored_legacy_model}; edit Source or Model to change it.`
        : data?.unapplied_model ? unapplied : '';
    // provider_default names the source's recommended model (search_routes.SEARCH_MODELS), not the owner's.
    // DeepSeek takes no model, so its leg names the key it uses instead: a named connection, or the built-in key.
    const models = legs.filter((leg) => leg.model || leg.source === 'deepseek')
        .map((leg) => (leg.source === 'deepseek' ? `${name(leg.source)} · ${deepseekKey(leg)}`
            : `${name(leg.source)} · ${leg.model}${leg.model_source === 'provider_default' ? ' (recommended)' : ''}`));
    const unavailable = (data?.unavailable || [])
        .map((leg) => (leg.source === 'deepseek' && leg.unavailable_reason === 'no_credentials'
            ? `${name(leg.source)} ${deepseekKey(leg)} (not configured)`
            : `${name(leg.source)} (${SEARCH_GAPS[leg.unavailable_reason] || 'not ready'})`));
    return {
        main: `${legs.length ? `Uses ${legs.map((leg) => name(leg.source)).join(', then ')}.` : 'No search source is ready.'}${ignored}`,
        details: [models.length ? `${models.join('; ')}.` : '', unavailable.length ? `Not available now: ${unavailable.join(', ')}.` : '',
            'Uses saved account credentials.'].filter(Boolean).join(' '),
    };
}

// A named key's stored name, the twin of provider_models._CONNECTION_NAME: the resolver refuses any other.
const CONNECTION_NAME = /^[a-z0-9][a-z0-9_-]{0,31}$/;

/** The DeepSeek key a saved web search Model chooses: `deepseek` (the built-in key) for a blank value or another
 *  source's model (not applied), `deepseek@name` for `deepseek@name::`; null for a misspelt head or a name outside
 *  the key grammar as written, before `@default` reads as the built-in key (`deepseek@::`, `deepseek@Work::`,
 *  `deepseek@work@default::`), which the resolver refuses too (search_routes) instead of sending it on another key:
 *  the Key select shows it as not readable, never as an off or removed key. */
export function deepseekSearchKey(saved) {
    const text = String(saved || '').trim();
    const { source, model } = parseModelSource(text);
    const head = text.includes('::') ? text.slice(0, text.indexOf('::')) : '';
    const { kind, name } = connectionParts(head);
    if (kind === 'deepseek' && !model) return head === kind || CONNECTION_NAME.test(name) ? source : null;
    return /^deepseek\s*[@:]/i.test(text) ? null : 'deepseek';
}

/** The saved Model a chosen DeepSeek key writes (blank for the built-in key, `deepseek@name::` for a named one), or
 *  the saved value itself for its not-readable entry: the owner chooses a key, this editor spells it (DESIGN.md). */
export function searchModelForKey(choice, saved) {
    if (!String(choice || '').startsWith(API_CHOICE_PREFIX)) return saved;
    const id = choice.slice(API_CHOICE_PREFIX.length);
    return id === 'deepseek' ? '' : `${id}::`;
}

/** After a Source switch away from DeepSeek, the key spelling written for it is dropped; any other model stays. */
export function searchModelAfterSourceSwitch(source, saved) {
    const { source: head, model } = parseModelSource(saved);
    return source !== 'deepseek' && String(saved || '').trim() && connectionParts(head).kind === 'deepseek' && !model ? '' : saved;
}

/** Can these fields merge without losing a bound choice? Route grammar only; never tests credential/model availability. */
export function searchChoiceFits(source, saved) {
    const text = String(saved || '').trim();
    source = String(source || 'auto').trim().toLowerCase();
    if (searchModelAfterSourceSwitch(source, text) !== text) return false;  // a named DeepSeek key cannot follow a different Source
    if (!text || source === 'auto' || source === 'ddgs') return true;
    if (source === 'deepseek') return deepseekSearchKey(text) !== null
        && !(/^deepseek\s*[@:]/i.test(text) && text.endsWith(' (local)'));
    if (!['openai', 'openrouter', 'anthropic'].includes(source)) return false;
    if (!text.includes('::')) return source === 'openai' ? !text.includes('/')
        : source === 'openrouter' || /^anthropic\/[^/]+$/.test(text);  // saved bare IDs do not apply to Anthropic
    const { kind, model, valid, opaque } = apiRouteParts(text);
    return !opaque && valid && kind === source && Boolean(model) && !text.endsWith(' (local)')
        && (source === 'openrouter' || !model.includes('/'));
}

const searchKeyOptionsShown = new WeakMap();  // key select -> the English options it was last given here

/** Under DeepSeek, which takes no model, the Model field gives way to the key it uses: one entry per DeepSeek key of
 *  Accounts, labelled as every source select labels keys (`keys`: apiConnections()/configuredApiProviders() output),
 *  and a saved key that cannot send stays chosen and says why, so a save never moves the search to another key. */
export function syncSearchKey(source, field, select, keys = {}) {
    if (!source || !field || !select) return;
    const deepseek = source.value === 'deepseek';
    [[field, deepseek], [select, !deepseek]].forEach(([el, hidden]) => [el, ...(el.labels || [])].forEach((target) => { target.hidden = hidden; }));
    const key = deepseekSearchKey(field.value);
    const choice = key ? `${API_CHOICE_PREFIX}${key}` : 'saved';
    const [group] = routeChoiceGroups({ ...keys, currentChoice: key ? choice : '', includeSessions: false,
        includeSubscriptions: false, providers: (keys.providers || []).filter(({ id }) => connectionParts(id).kind === 'deepseek') });
    if (!key) group.options.unshift({ value: 'saved', label: 'Saved choice (not readable)' });
    const options = optionsOf(selectHtml('', [group], choice));
    if (searchKeyOptionsShown.get(select) !== options) {
        searchKeyOptionsShown.set(select, options);
        select.innerHTML = options;
    }
    select.value = choice;
}
