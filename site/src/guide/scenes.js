// Frozen screens of the real interface. One file per part of the product and device holds both languages:
//   { css: {class: [start, count, …]}, scenes: {"en" | "ru" | "any": {name: {w, h, cls, html, bodyAttrs, body}}} }
// css points into styles.json, the shared list of rules. body is a list of texts and pairs of numbers; a pair means
// "copy LENGTH characters from position START of everything decoded in this file so far", so repeated markup is stored once.
import index from "./scenes.index.json";

const files = new Map();

/** A connection may drop for a moment: three attempts, one and three seconds apart. */
async function get(name, pauses = [1000, 3000]) {
  try {
    const response = await fetch(`/guide/scenes/${name}.json?v=${index[name].v}`);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return await response.json();
  } catch (error) {
    if (!pauses.length) throw error;
    await new Promise((done) => setTimeout(done, pauses[0]));
    return get(name, pauses.slice(1));
  }
}

function load(name) {
  if (!files.has(name)) {
    const ready = get(name);
    ready.catch(() => files.delete(name)); // and a failure must not spoil the next request
    files.set(name, name === "styles" ? ready : ready.then(decode));
  }
  return files.get(name);
}

function decode(file) {
  let text = "";
  const scenes = {};
  for (const [set, named] of Object.entries(file.scenes)) {
    for (const [name, scene] of Object.entries(named)) {
      const start = text.length;
      for (let i = 0; i < scene.body.length; i += 1) {
        const part = scene.body[i];
        if (typeof part === "string") text += part;
        else text += text.slice(part, part + scene.body[(i += 1)]);
      }
      scenes[`${set}/${name}`] = { ...scene, body: text.slice(start) };
    }
  }
  return { css: file.css, scenes, sheets: {} };
}

function sheet(file, styles, name) {
  if (!file.sheets[name]) {
    const spans = file.css[name];
    let css = "";
    for (let i = 0; i < spans.length; i += 2) css += styles.slice(spans[i], spans[i] + spans[i + 1]).join("");
    file.sheets[name] = css;
  }
  return file.sheets[name];
}

/** Where a screen lives: its own device first, then the desktop one; its own language, then a screen without words. */
function locate(ref, device, lang) {
  const [part, name] = ref.split("/");
  for (const file of [`${part}-${device}`, `${part}-desk`]) {
    const set = [lang, "any", "en"].find((key) => index[file]?.[key]?.includes(name));
    if (set) return { file, key: `${set}/${name}` };
  }
  throw new Error(`no such screen: ${ref}`);
}

/** The screen "part/name": its size, markup and complete style sheet. */
export async function scene(ref, device, lang) {
  const at = locate(ref, device, lang);
  const [file, styles] = await Promise.all([load(at.file), load("styles")]);
  const found = file.scenes[at.key];
  return { ...found, css: sheet(file, styles, found.cls), sheetKey: `${at.file}|${found.cls}` };
}

/** Fetch ahead what a lesson is about to show. */
export const prefetch = (refs, device, lang) => refs.forEach((ref) => load(locate(ref, device, lang).file).catch(() => {}));
