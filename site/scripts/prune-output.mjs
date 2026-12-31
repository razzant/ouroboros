// Runs after `vite build`. The build keeps ../docs (it also holds the handbook), so the files of earlier builds
// would stay beside the new ones. This removes, from docs/assets, a hashed bundle that nothing built still loads,
// and from docs/ui, docs/fonts, docs/media and the guide's folders, a file that has left site/public. A lesson that
// has left the guide takes its page along: that one file, and only if it is what the build wrote for this very lesson.
// Anything else in such a folder stays, and no folder is removed with what it holds.
// A bundle is kept when a built page, a published file with a stable name or another kept bundle names it (an
// imported chunk). A file that site/public/assets also holds is one of those stable files and is never removed.
import { readdir, readFile, rm, rmdir } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { ORIGIN, lessonPath, stillOpening } from "../src/guide/render.js";

const siteRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outRoot = resolve(siteRoot, "..", "docs");
const hashedBundle = /^[\w.-]+-[\w-]{8}\.(?:js|css)$/;

async function names(dir) {
  try {
    return (await readdir(dir, { withFileTypes: true })).filter((entry) => entry.isFile()).map((entry) => entry.name);
  } catch (error) {
    if (error.code === "ENOENT") return [];
    throw error;
  }
}

async function pages(dir) {
  const found = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) found.push(...await pages(path));
    else if (entry.name.endsWith(".html")) found.push(path);
  }
  return found;
}

/** A lesson's page as guide-html.mjs writes it: the lesson named in its body, its own address in its head. */
const isPageOf = (html, lang, id) =>
  html.includes(stillOpening(id)) && html.includes(`<link rel="canonical" href="${ORIGIN}${lessonPath(lang, id)}">`);

// The pages of lessons that have left go first, so that what only they loaded goes in this same run.
const removed = [];
const lessons = new Set(JSON.parse(await readFile(join(siteRoot, "guide", "text", "page.json"), "utf8")).sections.flatMap((section) => section.ids));
for (const [lang, dir, others] of [["en", "guide", ["fonts", "scenes", "ru"]], ["ru", join("guide", "ru"), []]]) {
  for (const entry of await readdir(join(outRoot, dir), { withFileTypes: true })) {
    if (!entry.isDirectory() || others.includes(entry.name) || lessons.has(entry.name)) continue;
    const folder = join(dir, entry.name), page = join(folder, "index.html");
    if (!(await names(join(outRoot, folder))).includes("index.html")) continue;
    if (!isPageOf(await readFile(join(outRoot, page), "utf8"), lang, entry.name)) continue;
    await rm(join(outRoot, page));
    removed.push(page);
    if (!(await readdir(join(outRoot, folder))).length) await rmdir(join(outRoot, folder)); // the page was all it held
  }
}

const assetsDir = join(outRoot, "assets");
const built = await names(assetsDir);
const stable = new Set(await names(join(siteRoot, "public", "assets")));
const loaded = new Set();
const unread = await Promise.all((await pages(outRoot)).map((page) => readFile(page, "utf8")));
for (const name of built) {
  if (stable.has(name) && /\.(?:js|css)$/.test(name)) {
    loaded.add(name);
    unread.push(await readFile(join(assetsDir, name), "utf8"));
  }
}
while (unread.length) {
  const text = unread.pop();
  for (const name of built) {
    if (loaded.has(name) || !text.includes(name)) continue;
    loaded.add(name);
    if (/\.(?:js|css)$/.test(name)) unread.push(await readFile(join(assetsDir, name), "utf8"));
  }
}
const unused = built
  .filter((name) => hashedBundle.test(name) && !loaded.has(name) && !stable.has(name))
  .map((name) => join("assets", name));
for (const dir of ["ui", "fonts", "media", "guide/scenes", "guide/fonts"]) {
  const kept = new Set(await names(join(siteRoot, "public", dir)));
  for (const name of await names(join(outRoot, dir))) {
    if (!kept.has(name)) unused.push(join(dir, name));
  }
}
await Promise.all(unused.map((path) => rm(join(outRoot, path)))); // files, each by its own name
removed.push(...unused);
if (removed.length) console.log(`pruned from docs: ${removed.sort().join(", ")}`);
