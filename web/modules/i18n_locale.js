/** What this engine's Intl knows of a language: its direction and its plural rules (i18n.js). Pure. */

/** `ltr` | `rtl` when the engine knows the tag's script direction, else `` (unknown). */
export function localeDirection(tag) {
    try {
        const locale = new Intl.Locale(String(tag || ''));
        // No likely script: an invented or unknown language, for which Intl would only guess `ltr`.
        if (!locale.maximize().script) return '';
        const info = typeof locale.getTextInfo === 'function' ? locale.getTextInfo() : locale.textInfo;
        return info && (info.direction === 'rtl' || info.direction === 'ltr') ? info.direction : '';
    } catch { return ''; }
}

/** Whether this engine has CLDR data for `tag`. An invented or unknown language has none, and
 *  Intl would otherwise answer silently with the default locale's rules. */
export function engineKnowsLocale(tag) {
    try { return Intl.PluralRules.supportedLocalesOf([String(tag || '')]).length > 0; } catch { return false; }
}

/** This engine's plural rules for a tag it knows, else null. */
export function makePluralRules(tag) {
    if (!tag || typeof Intl === 'undefined' || typeof Intl.PluralRules !== 'function' || !engineKnowsLocale(tag)) return null;
    try { return new Intl.PluralRules(tag); } catch { return null; }
}

/** `{map: {"0": "other", …}, period, categories}` for a tag, as the memory stores it so Python
 *  (which has no Intl) can select the same plural form. Null when the engine does not know the tag. */
export function pluralSelectMap(tag) {
    const rules = makePluralRules(tag);
    if (!rules) return null;
    const map = {};
    for (let n = 0; n <= 100; n += 1) map[String(n)] = rules.select(n);
    let periodic = true;
    for (let n = 101; n <= 200 && periodic; n += 1) if (rules.select(n) !== map[String(n % 100)]) periodic = false;
    let categories = ['other'];
    try { categories = rules.resolvedOptions().pluralCategories || categories; } catch { /* keep */ }
    return { map, period: periodic ? 100 : null, categories };
}
