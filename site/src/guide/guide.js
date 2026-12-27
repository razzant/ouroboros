// The guide: a wall of cards, and a card grows into a full lesson. The guide's page already holds the wall (render.js at
// build time); this script brings it to life. A lesson has its own page, /guide/<id>/, which reads without the script;
// with it the lesson stands there alone, and the wall is drawn when the reader goes back to the guide. "#/id", the address
// of the earlier guide, still leads to the lesson. Back and Forward move between them.
import "./guide.css";
import { openLesson } from "./lesson.js";
import { homeOf, lessonHead, lessonPath, lessonTitle, prepare, renderPage } from "./render.js";
import { calm } from "./stage.js";
import { VISUALS } from "./visuals.js";
import { createWall } from "./wall.js";

const LANGUAGE = "ouroboros-guide-lang"; // the reader's own choice; guide/index.html reads it before it paints
const PLACE = "ouroboros-guide-place"; // how far down the wall the reader was when they asked for the other language
const PART = "ouroboros-guide-part"; // where in a lesson they were reading then
// The parts of a lesson from its top: the same, in the same order, in both looks and languages. Only the list of all
// lessons, which comes last, is missing with the script.
const PARTS = ".ls-top, .when, .cmp, .ls-steps > li, .two, .rel, .ls-next, .pages";
const LINE = 0.4; // of the window's height: what stands there is what the reader is reading

/** The words stand in the guide's own page; a lesson page reads them there. */
async function guidePage(address) {
  const response = await fetch(address);
  if (!response.ok) throw new Error(`guide: ${response.status}`);
  return new DOMParser().parseFromString(await response.text(), "text/html");
}

const still = document.querySelector(".still-page"); // a lesson page as it reads so far
// if the words do not arrive, the page stays as it reads: a lesson with ordinary links
const source = still ? await guidePage(homeOf(document.documentElement.lang)) : document;
const guide = prepare(JSON.parse(source.getElementById("guide-data").textContent));
const home = homeOf(guide.lang), hubTitle = source.title;
const headTag = (page, tag, found) => page.head.querySelector(`${tag}[${found.replaceAll('" ', '"][')}]`);
// what the guide's main page says of itself, read before a lesson's words take its place in this head
const hubHead = lessonHead(guide, guide.order[0]).map(([tag, found, attribute]) =>
  [tag, found, attribute, headTag(source, tag, found)?.getAttribute(attribute)]);
if (still) {
  // words older than this page would not know its lesson: then it stays as it reads
  if (!guide.known(still.dataset.lesson)) throw new Error(`guide: no lesson ${still.dataset.lesson}`);
  document.documentElement.classList.add("js"); // the guide with its search and pictures, as its main page has it
}
const root = document.getElementById("guide"), skip = document.querySelector(".skip");
// Under a lesson's own page there is nothing but the lesson: no wall, and no second heading for a search engine to read.
let wall = still ? null : createWall(root, guide);
let opened = null;
document.documentElement.classList.add("live"); // the page itself hides the plain text only then

/** The guide's page takes its place under a lesson that was opened at its own address. */
function raiseWall() {
  root.innerHTML = renderPage(guide, VISUALS);
  wall = createWall(root, guide);
  skip.hidden = false;
}

const known = (id) => (guide.known(id) ? id : null);
/** The lesson the address names: "#/id" first, else the lesson's own page. */
const asked = () => known(location.hash.match(/^#\/([\w-]+)/)?.[1])
  || known(location.pathname.startsWith(home) ? location.pathname.slice(home.length).match(/^([\w-]+)\/?(?:index\.html)?$/)?.[1] : undefined);
/** Whether the guide's English page would send this reader to the Russian one; guide/index.html asks the same. */
function readsRussian() {
  let chosen = null;
  try { chosen = localStorage.getItem(LANGUAGE); } catch { /* private mode */ }
  return (chosen || navigator.language).startsWith("ru");
}
/** The reader's own query stays. "?en" holds the English main page for a reader of Russian; a lesson needs none. */
function query(id) {
  const kept = location.search.slice(1).split("&").filter((part) => part && !/^en(=|$)/.test(part));
  if (!id && guide.lang === "en" && readsRussian()) kept.push("en");
  return kept.length ? `?${kept.join("&")}` : "";
}
const address = (id) => (id ? lessonPath(guide.lang, id) : home) + query(id);
/** An "#/id" address becomes the lesson's own, without a new step in the history. */
function settle() {
  const id = asked();
  if (id && location.hash.startsWith("#/")) history.replaceState(history.state, "", address(id));
}

const ease = "cubic-bezier(.3,.9,.25,1)";
const around = (box) => `inset(${box.top}px ${innerWidth - box.right}px ${innerHeight - box.bottom}px ${box.left}px round 32px)`;
const WHOLE = "inset(0 0 0 0 round 0)";
function morph(card) {
  document.querySelectorAll(".morph, .fly").forEach((element) => element.remove()); // of a move the reader did not wait for
  const element = document.createElement("div");
  element.className = "morph";
  element.style.setProperty("--bg", card.style.getPropertyValue("--bg"));
  document.body.appendChild(element);
  return element;
}

/** The card grows into the lesson, its title flies to the new place. */
function grow(card, lesson) {
  const from = card.getBoundingClientRect(), title = card.querySelector("h3"), heading = lesson.element.querySelector("h1");
  const small = title.getBoundingClientRect(), large = heading.getBoundingClientRect(), size = (element) => parseFloat(getComputedStyle(element).fontSize);
  const shape = morph(card), flying = document.createElement("div"), options = { duration: calm() ? 1 : 560, easing: ease, fill: "forwards" };
  flying.className = "fly";
  flying.innerHTML = title.innerHTML;
  Object.assign(flying.style, { color: getComputedStyle(title).color, fontSize: `${size(heading)}px`, width: `${large.width}px` });
  document.body.appendChild(flying);
  flying.animate([
    { transform: `translate(${small.left}px,${small.top}px) scale(${size(title) / size(heading)})` },
    { transform: `translate(${large.left}px,${large.top}px) scale(1)` },
  ], options);
  shape.animate([{ clipPath: around(from) }, { clipPath: WHOLE }], options).finished.then(() => {
    lesson.element.classList.remove("pre");
    setTimeout(() => { shape.remove(); flying.remove(); }, 300);
  });
}

/** The head speaks of what stands on the page, as the page at this address does: the open lesson or the guide. */
function describe(id) {
  document.title = id ? lessonTitle(guide, id) : hubTitle;
  for (const [tag, found, attribute, value] of id ? lessonHead(guide, id) : hubHead) headTag(document, tag, found)?.setAttribute(attribute, value);
}

function open(id, { instant = false } = {}) {
  const card = wall?.card(id), before = opened, box = card?.getBoundingClientRect(); // no card: there is no wall yet
  const lesson = openLesson(id, guide, close, { instant });
  opened = lesson;
  if (before) setTimeout(before.remove, 320);
  else {
    wall?.pause();
    document.documentElement.style.overflow = "hidden";
  }
  if (card && !instant && !before && box.bottom > 0 && box.top < innerHeight) grow(card, lesson);
  else {
    requestAnimationFrame(() => lesson.element.classList.remove("pre"));
    card?.scrollIntoView({ block: "center", behavior: "instant" });
  }
  describe(id);
  lesson.element.focus({ preventScroll: true });
}

function shut() {
  const lesson = opened;
  if (!wall) {
    raiseWall();
    wall.card(lesson.id).scrollIntoView({ block: "center", behavior: "instant" }); // where the lesson's card is
  }
  const card = wall.card(lesson.id), shape = morph(card);
  opened = null;
  describe(null);
  lesson.element.before(shape);
  lesson.element.style.opacity = 0;
  document.documentElement.style.overflow = "";
  setTimeout(lesson.remove, 240);
  shape.animate([{ clipPath: WHOLE }, { clipPath: around(card.getBoundingClientRect()) }], { duration: calm() ? 1 : 460, easing: ease, fill: "forwards" }).finished
    .then(() => shape.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 160, fill: "forwards" }).finished)
    .then(() => shape.remove());
  wall.resume();
  card.querySelector(".hit").focus({ preventScroll: true });
}

function show(id) {
  if (id === (opened?.id || null)) return;
  if (id) open(id);
  else shut();
}
/** Open a lesson, or close it with null: the address follows, so Back returns. */
function go(id) {
  if (asked() !== id) history.pushState(null, "", address(id));
  show(id);
}
const close = () => go(null);
addEventListener("popstate", () => { settle(); show(asked()); });

document.addEventListener("click", (event) => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return; // a new tab, a window or a saved copy
  const link = event.target.closest("[data-open]"), language = event.target.closest("[data-lang]"), phrase = event.target.closest("[data-copy]");
  if (language) {
    try {
      localStorage.setItem(LANGUAGE, language.dataset.lang);
      // the reader keeps their place: in the open lesson, or the height of the wall
      if (opened?.element.contains(language)) sessionStorage.setItem(PART, JSON.stringify({ id: opened.id, lang: language.dataset.lang, position: partRead(opened.element, opened.element.scrollTop) }));
      else sessionStorage.setItem(PLACE, scrollY);
    } catch { /* private mode: the link works anyway */ }
    language.hash = location.hash;
  }
  if (phrase) copy(phrase);
  if (!link || !guide.known(link.dataset.open)) return;
  event.preventDefault();
  if (opened?.id === link.dataset.open) { opened.dismiss(); return; }
  go(link.dataset.open);
});

addEventListener("keydown", (event) => {
  if (event.key === "Escape" && opened && !opened.dismiss()) close();
  if (event.key === "/" && !opened && document.activeElement !== wall.field) { // no lesson open: the wall stands
    event.preventDefault();
    wall.field.focus();
  }
});

/** Where the words of a part stand, the same words in both looks: without the room a step keeps around them on a wide
 *  screen and without the picture under them on a narrow one. */
function words(part) {
  const inside = [...part.children].filter((child) => child.offsetHeight && !child.matches(".ls-m"));
  const top = (inside[0] || part).getBoundingClientRect().top;
  return { top, height: (inside.at(-1) || part).getBoundingClientRect().bottom - top };
}

/** Where the reader is: the number among PARTS of the part at LINE, the share of its words above the line, and the
 *  pixels by which the line is off the words (over their start or under their end); null near the top. */
function partRead(lesson, scrolled) {
  if (scrolled <= 200) return null;
  const line = innerHeight * LINE, parts = [...lesson.querySelectorAll(PARTS)];
  const at = parts.findIndex((part) => part.getBoundingClientRect().bottom > line);
  if (at < 0) return null;
  const { top, height } = words(parts[at]), share = height && Math.min(1, Math.max(0, (line - top) / height));
  return { at, share, off: line - top - share * height };
}

/** The reader's place in the open lesson comes back and stays while pictures above it are still being drawn, until the
 *  reader moves on. */
function returnTo(lesson, reading) {
  if (!reading) return;
  const part = lesson.querySelectorAll(PARTS)[reading.at];
  const put = () => {
    if (!part) { lesson.scrollTop = lesson.scrollHeight; return; } // they were in the list of all lessons: the end
    const { top, height } = words(part);
    lesson.scrollTop += top + reading.share * height + reading.off - innerHeight * LINE; // the lesson scrolls, not the page
  };
  const growing = new ResizeObserver(put), moves = ["wheel", "touchstart", "pointerdown", "keydown"];
  const leave = () => { growing.disconnect(); moves.forEach((type) => removeEventListener(type, leave)); };
  moves.forEach((type) => addEventListener(type, leave, { passive: true }));
  put();
  growing.observe(lesson.querySelector(".ls-top"));
  growing.observe(lesson.querySelector(".ls-body"));
  setTimeout(leave, 8000);
}

async function copy(button) {
  try { await navigator.clipboard.writeText(button.dataset.copy); } catch {
    // no clipboard on this page (an insecure address): the words stay selected for the reader
    getSelection().selectAllChildren(button.querySelector("span"));
    return;
  }
  button.classList.add("done");
  setTimeout(() => button.classList.remove("done"), 1500);
}

let place = null, part = null;
try {
  place = sessionStorage.getItem(PLACE);
  const saved = sessionStorage.getItem(PART);
  sessionStorage.removeItem(PLACE);
  sessionStorage.removeItem(PART);
  part = JSON.parse(saved);
} catch { /* private mode: from the top */ }

if (still) {
  // the lesson is already being read: it takes its full look in place, where the reader is in it; if they have not
  // scrolled it yet, where they were when they asked for this language
  const saved = part?.id === still.dataset.lesson && part.lang === guide.lang ? part.position : null;
  const reading = partRead(still, scrollY) ?? saved;
  skip.hidden = true; // its link leads into the wall, which is not there yet
  settle();
  open(asked() || still.dataset.lesson, { instant: true });
  still.remove();
  returnTo(opened.element, reading);
} else {
  if (place) scrollTo({ top: place, behavior: "instant" });
  // the first lesson waits for the fonts its title is measured with, but not for a slow network
  Promise.race([document.fonts.ready, new Promise((late) => setTimeout(late, 1200))]).then(() => {
    settle();
    show(asked());
  });
}
