// Writes the user guide into its two pages while Vite builds them: the wall of cards, every lesson as plain text
// (for search engines and browsers without JavaScript) and the words the page's script opens lessons with.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { guideIn, prepare, renderPage, renderPlainText } from "../src/guide/render.js";
import { VISUALS } from "../src/guide/visuals.js";

const TEXTS = resolve(import.meta.dirname, "../guide/text");
const PUBLIC = resolve(import.meta.dirname, "../public/guide");

function readTexts() {
  const names = readdirSync(TEXTS).filter((name) => name.endsWith(".json"));
  const { page, terms, say, ...lessons } = Object.fromEntries(names.map((name) => [basename(name, ".json"), JSON.parse(readFileSync(join(TEXTS, name), "utf8"))]));
  return { page, terms, say, lessons };
}

/** A new link picture gets a new address: chats keep an old one for weeks. */
const stamped = (html) => html.replace(/\/guide\/(og-\w+\.png)/g, (address, name) => `${address}?v=${createHash("sha256").update(readFileSync(join(PUBLIC, name))).digest("hex").slice(0, 10)}`);

export function guideHtml() {
  return {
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
  };
}
