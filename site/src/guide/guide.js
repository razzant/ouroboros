// The guide: a wall of cards, and a card grows into a full lesson. The page's HTML already holds the wall (render.js at
// build time); this script brings it to life. "#/id" is the address of a lesson, Back and Forward move between them.
import "./guide.css";
import { openLesson } from "./lesson.js";
import { prepare } from "./render.js";
import { calm } from "./stage.js";
import { createWall } from "./wall.js";

const LANGUAGE = "ouroboros-guide-lang"; // the reader's own choice; guide/index.html reads it before it paints
const PLACE = "ouroboros-guide-place"; // how far down the wall the reader was when they asked for the other language
const guide = prepare(JSON.parse(document.getElementById("guide-data").textContent));
const wall = createWall(document.getElementById("guide"), guide);
let opened = null;
document.documentElement.classList.add("live"); // the page itself hides the plain text only then

const asked = () => { const id = location.hash.match(/^#\/([\w-]+)/)?.[1]; return guide.known(id) ? id : null; };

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

function open(id) {
  const card = wall.card(id), before = opened, box = card.getBoundingClientRect();
  const lesson = openLesson(id, guide, close);
  opened = lesson;
  if (before) setTimeout(before.remove, 320);
  else {
    wall.pause();
    document.documentElement.style.overflow = "hidden";
  }
  if (!before && box.bottom > 0 && box.top < innerHeight) grow(card, lesson);
  else {
    requestAnimationFrame(() => lesson.element.classList.remove("pre"));
    card.scrollIntoView({ block: "center", behavior: "instant" });
  }
  document.title = `${lesson.element.getAttribute("aria-label")} · Ouroboros`;
  lesson.element.focus({ preventScroll: true });
}

const pageTitle = document.title;
function shut() {
  const lesson = opened, card = wall.card(lesson.id), shape = morph(card);
  opened = null;
  document.title = pageTitle;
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
  if (asked() !== id) history.pushState(null, "", id ? `#/${id}` : location.pathname + location.search);
  show(id);
}
const close = () => go(null);
addEventListener("popstate", () => show(asked()));

document.addEventListener("click", (event) => {
  if (event.metaKey || event.ctrlKey || event.shiftKey) return; // a new tab or window
  const link = event.target.closest("[data-open]"), language = event.target.closest("[data-lang]"), phrase = event.target.closest("[data-copy]");
  if (language) {
    try {
      localStorage.setItem(LANGUAGE, language.dataset.lang);
      sessionStorage.setItem(PLACE, scrollY);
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
  if (event.key === "/" && !opened && document.activeElement !== wall.field) {
    event.preventDefault();
    wall.field.focus();
  }
});

async function copy(button) {
  try { await navigator.clipboard.writeText(button.dataset.copy); } catch {
    // no clipboard on this page (an insecure address): the words stay selected for the reader
    getSelection().selectAllChildren(button.querySelector("span"));
    return;
  }
  button.classList.add("done");
  setTimeout(() => button.classList.remove("done"), 1500);
}

try {
  const place = sessionStorage.getItem(PLACE);
  sessionStorage.removeItem(PLACE);
  if (place) scrollTo({ top: place, behavior: "instant" });
} catch { /* private mode: from the top */ }

// the first lesson waits for the fonts its title is measured with, but not for a slow network
Promise.race([document.fonts.ready, new Promise((late) => setTimeout(late, 1200))]).then(() => {
  show(asked());
});
