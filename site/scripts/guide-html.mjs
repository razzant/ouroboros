// Writes the user guide into its pages while Vite builds them. The two pages of the guide (/guide/, /guide/ru/) get the
// wall of cards, every lesson as plain text (for search engines and browsers without JavaScript) and the words the
// page's script opens lessons with. Every lesson also gets a page of its own, /guide/<id>/ and /guide/ru/<id>/.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { guideIn, homeOf, lessonHead, lessonTitle, prepare, renderLessonPage, renderPage, renderPlainText } from "../src/guide/render.js";
import { escapeHtml } from "../src/guide/text.js";
import { VISUALS } from "../src/guide/visuals.js";

const SITE = resolve(import.meta.dirname, "..");
const TEXTS = resolve(SITE, "guide/text");
const PUBLIC = resolve(SITE, "public/guide");
const LANGS = ["en", "ru"];

function readTexts() {
  const names = readdirSync(TEXTS).filter((name) => name.endsWith(".json"));
  const { page, terms, say, ...lessons } = Object.fromEntries(names.map((name) => [basename(name, ".json"), JSON.parse(readFileSync(join(TEXTS, name), "utf8"))]));
  return { page, terms, say, lessons };
}

/** A new link picture gets a new address: chats keep an old one for weeks. */
const stamped = (html) => html.replace(/\/guide\/(og-\w+\.png)/g, (address, name) => `${address}?v=${createHash("sha256").update(readFileSync(join(PUBLIC, name))).digest("hex").slice(0, 10)}`);

/** A lesson's own page: the guide's page with a head about this lesson, and this lesson in place of the wall and of all
 *  the lessons. What it loads (styles, script, fonts) stays as the guide's page has it. */
export function lessonPage(page, guide, id) {
  const swap = (pattern, value) => {
    if (!pattern.test(page)) throw new Error(`guide-html: the guide's page has no ${pattern}`);
    page = page.replace(pattern, () => value);
  };
  swap(/<title>[^<]*<\/title>/, `<title>${escapeHtml(lessonTitle(guide, id))}</title>`);
  for (const [tag, found, attribute, value] of lessonHead(guide, id)) {
    swap(new RegExp(`<${tag} ${found} ${attribute}="[^"]*">`), `<${tag} ${found} ${attribute}="${escapeHtml(value)}">`);
  }
  // a lesson's address opens the language it names: only the guide's main page sends a reader of Russian on
  if (guide.lang === "en") swap(/\s*<script data-hub-only>[\s\S]*?<\/script>/, "");
  swap(/<div id="guide">[\s\S]*?<script type="application\/json" id="guide-data">[\s\S]*?<\/script>/, renderLessonPage(guide, id, VISUALS));
  return page;
}

export function guideHtml() {
  return [{
    name: "guide-html",
    transformIndexHtml: {
      order: "pre",
      handler(html, { path }) {
        if (!path.startsWith("/guide/")) return html;
        const words = guideIn(path.startsWith("/guide/ru/") ? "ru" : "en", readTexts()), guide = prepare(words);
        return stamped(html)
          .replace("<!-- wall -->", () => renderPage(guide, VISUALS))
          .replace("<!-- lessons -->", () => renderPlainText(guide, VISUALS))
          .replace("<!-- words -->", () => JSON.stringify(words).replace(/</g, "\\u003c"));
      },
    },
  }, {
    name: "guide-lesson-pages",
    enforce: "post", // after Vite has put the built scripts and styles into the guide's pages
    generateBundle(options, bundle) {
      const texts = readTexts();
      for (const lang of LANGS) {
        const home = homeOf(lang).slice(1), page = String(bundle[`${home}index.html`].source), guide = prepare(guideIn(lang, texts));
        for (const id of guide.order) this.emitFile({ type: "asset", fileName: `${home}${id}/index.html`, source: lessonPage(page, guide, id) });
      }
    },
    configureServer(server) {
      const answer = async (request, response, next) => {
        const [, russian, id] = request.url.split("?")[0].match(/^\/guide\/(ru\/)?([\w-]+)\/$/) || [];
        const lang = russian ? "ru" : "en", guide = id && prepare(guideIn(lang, readTexts()));
        if (!guide?.known(id)) return next();
        const template = readFileSync(join(SITE, homeOf(lang), "index.html"), "utf8");
        response.setHeader("content-type", "text/html; charset=utf-8");
        response.end(lessonPage(await server.transformIndexHtml(homeOf(lang), template), guide, id));
      };
      // a text saved half-written fails this request and leaves the server running
      server.middlewares.use((request, response, next) => answer(request, response, next).catch(next));
    },
  }];
}
