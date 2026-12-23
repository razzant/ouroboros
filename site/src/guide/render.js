// The markup of the guide. Pure functions: the build runs them to write the page's HTML, the browser to open a lesson.
import { ICONS } from "./icons.js";
import { escapeHtml, minutes, pick, plain, rich, strings } from "./text.js";

const TONES = { red: ["#e0263c", "dark redbg"], black: ["#0b0b0c", "dark"], grey: ["#f2f2f4", ""] };
const NAV = [["Install", "/install/"], ["Guide", ""], ["Benchmarks", "/benchmarks/"], ["Paper", "/paper/"], ["LLM rating", "/llm-rating/"], ["About", "/about/"]];

export const homeOf = (lang) => (lang === "en" ? "/guide/" : `/guide/${lang}/`);

/** The guide in one language with the helpers every part of the markup needs. */
export function prepare(guide) {
  const byId = new Map(guide.topics.map((topic) => [topic.id, topic]));
  const known = (id) => byId.has(id);
  return { ...guide, ui: strings(guide.lang), known, topic: (id) => byId.get(id), rich: (text) => rich(text, known), order: guide.sections.flatMap((s) => s.ids).filter(known) };
}

/** The words a step sends, ready to copy. */
const phrase = (view) => (view.do || []).find(([action]) => action === "type")?.[1];
const copyButton = (words, ui) =>
  `<button class="say" type="button" data-copy="${escapeHtml(words)}" title="${ui.copy}"><span>${escapeHtml(words)}</span>${ICONS.copy}</button>`;

function nav(g) {
  const links = NAV.map(([name, url]) => (url ? `<a href="${url}">${name}</a>` : `<a class="on" href="${homeOf(g.lang)}" aria-current="page">${name}</a>`));
  // "?en" keeps a Russian browser from being sent back
  const languages = ["ru", "en"].map((lang) =>
    `<a href="${homeOf(lang)}${lang === "en" && g.lang !== "en" ? "?en" : ""}" lang="${lang}" hreflang="${lang}" data-lang="${lang}"${lang === g.lang ? ' aria-current="true"' : ""}>${lang.toUpperCase()}</a>`);
  return `<nav class="nav" aria-label="Site">
  <a class="brand" href="/">${ICONS.logo}<span>Ouroboros</span></a>
  <div class="links">${links.join("")}</div>
  <div class="acts"><div class="seg" role="group" aria-label="${g.ui.language}">${languages.join("")}</div><a class="pill" href="/install/">${g.ui.download}</a></div>
</nav>`;
}

function card(g, topic, { card: view }) {
  const [background, tone] = TONES[view.tone || "grey"];
  const style = `--c:${view.w || 4};${view.cap ? `--cap:${view.cap}%;` : ""}--bg:${background}`;
  return `<article class="card c-${topic.id} ${tone}" data-id="${topic.id}" style="${style}">
  <div class="cap"><h3>${g.rich(topic.name)}</h3><p>${g.rich(topic.sub)}</p></div>
  <div class="art"></div><span class="go">${ICONS.plus}</span>
  <a class="hit" href="#/${topic.id}" data-open="${topic.id}" aria-label="${escapeHtml(plain(topic.name))}"></a>
</article>`;
}

const section = (g, visuals, s) => `<section class="sec" id="s-${s.id}">
<header><h2 class="big">${s.name}</h2><p>${g.rich(s.sub)}</p></header>
<div class="wall">${s.ids.filter(g.known).map((id) => card(g, g.topic(id), visuals[id])).join("\n")}</div>
</section>`;

const term = (g, t) =>
  `<div><dt>${g.rich(t.t)}</dt><dd>${g.rich(t.d)}${g.known(t.to) ? ` <a class="to" href="#/${t.to}" data-open="${t.to}">${g.ui.lesson}</a>` : ""}</dd></div>`;

/** The wall: everything the reader sees before opening a lesson. */
export function renderPage(g, visuals) {
  const chips = [...g.sections.map((s) => [s.id, s.short]), ["terms", g.ui.terms]];
  return `${nav(g)}
<header class="top"><h1 class="big">${g.ui.title}</h1>
<div class="row"><p>${g.rich(g.lead)}</p><label class="find">${ICONS.search}<input type="search" placeholder="${g.ui.search}" aria-label="${g.ui.search}"></label></div></header>
<div class="bar"><div role="navigation" aria-label="${g.ui.sections}">${chips.map(([id, name]) => `<a href="#s-${id}" data-section="${id}">${name}</a>`).join("")}</div></div>
<main id="lessons">
${g.sections.map((s) => section(g, visuals, s)).join("\n")}
<p class="none" hidden>${g.ui.nothing}</p>
<section class="sec terms" id="s-terms"><header><h2 class="big">${g.ui.terms}</h2><p>${g.ui.termsLead}</p></header>
<dl>${g.terms.map((t) => term(g, t)).join("\n")}</dl></section>
</main>
<footer class="foot"><span><b>Ouroboros</b> · ${g.ui.version} ${g.version}</span><span><a href="/install/">Install</a><a href="https://github.com/razzant/ouroboros">GitHub</a><a href="https://github.com/razzant/ouroboros/discussions">${g.ui.discussions}</a></span></footer>`;
}

const items = (g, list) => `<ul>${list.map((text) => `<li>${g.rich(text)}</li>`).join("")}</ul>`;
const block = (name, title, body) => `<section class="${name}"><h2>${title}</h2>${body}</section>`;

function table(g, { title, head, rows }) {
  const row = (cells) => `<div class="tr">${cells.map((cell, i) => `<span data-h="${i ? escapeHtml(plain(head[i])) : ""}">${g.rich(cell)}</span>`).join("")}</div>`;
  const top = `<div class="tr th">${head.map((cell) => `<span>${g.rich(cell)}</span>`).join("")}</div>`;
  return block("cmp", g.rich(title), `<div class="tb" style="--n:${head.length}">${top}${rows.map(row).join("")}</div>`);
}

function step(g, s, i, view) {
  const key = phrase(view);
  const numbered = s.list ? `<ol class="pinl">${s.list.map(([name, words], k) => `<li data-k="${k}"><i>${k + 1}</i><div><b>${g.rich(name)}</b> ${g.rich(words)}</div></li>`).join("")}</ol>` : "";
  return `<li data-i="${i}" class="${view.pins ? "" : "nopins"}"><span class="n">${s.extra ? g.ui.optional : i + 1}</span><h3>${g.rich(s.t)}</h3><p>${g.rich(s.p)}</p>${numbered}${key ? copyButton(g.say[key], g.ui) : ""}<div class="ls-m"></div></li>`;
}

/** A whole lesson: the bar, the definition, the steps with their stage, notes and links. */
export function renderLesson(g, id, visuals) {
  const t = g.topic(id), views = visuals[id].v, at = g.order.indexOf(id);
  const next = g.topic(g.order[(at + 1) % g.order.length]), previous = g.topic(g.order[(at + g.order.length - 1) % g.order.length]);
  const [background, tone] = TONES[visuals[id].card.tone || "grey"];
  const need = t.need.length ? `<div><dt>${g.ui.need}</dt><dd>${t.need.map((n) => `<span>${g.rich(n)}</span>`).join("")}</dd></div>` : "";
  const jump = (to, label, name) => `<button class="ic ${name}" type="button" data-open="${to.id}" aria-label="${label}: ${escapeHtml(plain(to.name))}">${ICONS.arrow}</button>`;
  const fixes = t.fix.map((f, i) => `<details ${i ? "" : "open"}><summary>${g.rich(f.q)}</summary><p>${g.rich(f.a)}</p></details>`).join("");
  const related = t.rel.filter(g.known).map((r) => `<a href="#/${r}" data-open="${r}"><b>${g.rich(g.topic(r).name)}</b><span>${g.rich(g.topic(r).sub)}</span></a>`).join("");
  return `<article class="lesson pre" tabindex="-1" style="--bg:${background}" role="dialog" aria-modal="true" aria-label="${escapeHtml(plain(t.name))}">
<div class="lbar"><button class="all" type="button" aria-expanded="false">${ICONS.list}<span>${g.ui.allLessons}</span></button><span class="t">${g.rich(t.name)}</span>${jump(previous, g.ui.previous, "prev")}${jump(next, g.ui.next, "next")}<button class="ic x" type="button" aria-label="${g.ui.close}">${ICONS.close}</button></div>
<header class="ls-top ${tone}"><div class="in"><span class="crumb">${g.sections.find((s) => s.ids.includes(id)).name}</span><h1 class="big">${g.rich(t.name)}</h1><p class="what">${g.rich(t.what)}</p><dl class="meta">${need}<div><dt>${g.ui.takes}</dt><dd>${minutes(t.min, g.lang)}</dd></div></dl></div></header>
<div class="ls-body">
${block("when", t.whenTitle ? g.rich(t.whenTitle) : t.example ? g.ui.whenExample : g.ui.when, items(g, t.when))}
${t.table ? table(g, t.table) : ""}
<section class="how"><h2>${t.how ? g.rich(t.how) : t.example ? g.ui.howExample : g.ui.how}</h2><div class="ls-grid"><ol class="ls-steps">${t.steps.map((s, i) => step(g, s, i, views[i])).join("")}</ol>
<div class="ls-stage"><div class="plate2">${["desk", "dialog", "phone", "talk", "piece", "terminal", "tree"].map((kind) => `<div class="hold" data-k="${kind}"></div>`).join("")}<button class="ls-big" type="button" aria-label="${g.ui.enlarge}">${ICONS.enlarge}${ICONS.shrink}</button><button class="ls-re" type="button" aria-label="${g.ui.again}">${ICONS.again}</button></div></div></div></section>
<div class="two">${t.know.length ? block("know", g.ui.know, items(g, t.know)) : ""}${fixes ? block("fix", g.ui.fix, fixes) : ""}</div>
${related ? block("rel", g.ui.related, `<div>${related}</div>`) : ""}
<button class="ls-next" type="button" data-open="${next.id}"><span><small>${g.ui.next}</small><b>${g.rich(next.name)}</b></span>${ICONS.arrow}</button>
</div></article>`;
}

/** The list of all lessons over an open one. */
export const renderContents = (g, current) => `<div class="toc" role="dialog" aria-label="${g.ui.allLessons}"><div>${g.sections
  .map((s) => `<section><h3>${s.name}</h3>${s.ids.filter(g.known).map((id) => `<a href="#/${id}" data-open="${id}"${id === current ? ' class="on"' : ""}>${g.rich(g.topic(id).name)}</a>`).join("")}</section>`)
  .join("")}</div></div>`;

/** Every lesson as plain articles: what a search engine and a browser without JavaScript read. Links "#/id" lead to them. */
export function renderPlainText(g, visuals) {
  const list = (texts) => (texts.length ? items(g, texts) : "");
  const drawn = ({ terminal, tree }) => (terminal ? `<pre>${terminal.map((line) => escapeHtml(pick(line, g.lang))).join("\n")}</pre>` : tree ? `<ul>${tree.rows.map(([name, words]) => `<li><b>${escapeHtml(name)}</b> — ${escapeHtml(pick(words, g.lang))}</li>`).join("")}</ul>` : "");
  const lesson = (t) => `<article id="/${t.id}"><h2>${g.rich(t.name)}</h2><p>${g.rich(t.what)}</p>${t.need.length ? `<h3>${g.ui.need}</h3>${list(t.need)}` : ""}${list(t.when)}
${t.table ? `<table><caption>${g.rich(t.table.title)}</caption><tr>${t.table.head.map((cell) => `<th>${g.rich(cell)}</th>`).join("")}</tr>${t.table.rows.map((row) => `<tr>${row.map((cell) => `<td>${g.rich(cell)}</td>`).join("")}</tr>`).join("")}</table>` : ""}
<ol>${t.steps.map((s, i) => `<li><h3>${g.rich(s.t)}${s.extra ? ` (${g.ui.optional.toLowerCase()})` : ""}</h3><p>${g.rich(s.p)}</p>${s.list ? `<ul>${s.list.map(([name, words]) => `<li><b>${g.rich(name)}</b> — ${g.rich(words)}</li>`).join("")}</ul>` : ""}${phrase(visuals[t.id].v[i]) ? `<blockquote>${escapeHtml(g.say[phrase(visuals[t.id].v[i])])}</blockquote>` : ""}${drawn(visuals[t.id].v[i])}</li>`).join("")}</ol>
${t.know.length ? `<h3>${g.ui.know}</h3>${list(t.know)}` : ""}${t.fix.length ? `<h3>${g.ui.fix}</h3><dl>${t.fix.map((f) => `<dt>${g.rich(f.q)}</dt><dd>${g.rich(f.a)}</dd>`).join("")}</dl>` : ""}</article>`;
  return g.order.map((id) => lesson(g.topic(id))).join("\n");
}

/** A lesson file and the page file, both languages, reduced to one. Lists of lesson ids are not pairs. */
const IDS = new Set(["rel", "ids"]);
function reduce(value, lang, key = "") {
  if (IDS.has(key)) return value;
  if (Array.isArray(value)) {
    const pair = value.length === 2 && value.every((x) => typeof x === "string");
    return pair ? pick(value, lang) : value.map((x) => reduce(x, lang));
  }
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, x]) => [k, reduce(x, lang, k)]));
  return value;
}

/** Texts of one language from the source files: {page, terms, say, lessons: {id: file}}. */
export function guideIn(lang, { page, terms, say, lessons }) {
  const other = lang === "en" ? "ru" : "en";
  const topics = page.sections.flatMap((s) => s.ids).map((id) => {
    const lesson = lessons[id];
    // words of the other language stay searchable: many readers know the interface by its English names
    return { ...reduce(lesson, lang), keys: [...lesson.keys, pick(lesson.name, other), pick(lesson.sub, other)].join(" ") };
  });
  return { lang, version: page.version, ...reduce({ lead: page.lead, sections: page.sections, terms, say }, lang), topics };
}
