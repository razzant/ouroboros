// How a step is shown: which part of a screen is in the picture, and what a hand does on it.
import { DIALOG, Shot, calm, sleep } from "./stage.js";
import { pick } from "./text.js";

/** One column: phones and narrow windows, where every step carries its own picture. */
export const narrow = () => innerWidth <= 900;

export const MENU = ".task-control-menu";
export const LAST_MESSAGE = "#chat-messages > :last-child";

export const isChat = (ref) => /^(main|work|swarm|auto|ex|more|comp|msg|sal)\/(?!project-menu)|^file\/(attach|answer)/.test(ref);
const isPage = (ref) => /^(dash|dashb|set|ext|wid|brw|abt|apr)\/|^(file\/page|places\/circles)/.test(ref);
/** Chats whose newest message matters most. */
const ENDS_BELOW = /^(work\/done|main\/(answered|question|empty)|swarm\/(done|typed)|ex\/(bug-ship|digest-|trip-|computer|desktop)|comp\/|file\/a)/;

/** A short talk is shown from its beginning even when its end matters: it fits whole. */
function fitsWhole(shot) {
  const last = shot.screen.rect(LAST_MESSAGE), column = shot.screen.rect(".page.active") || shot.screen.rect("#page-chat");
  const width = column?.w > 300 ? column.w : shot.screen.w;
  return last && ((last.y + last.h) * shot.box.clientWidth) / width < shot.box.clientHeight;
}

function aim(shot, ref, view, ring) {
  shot.low = view.low ?? (ENDS_BELOW.test(ref) && (/typed|empty/.test(ref) || !fitsWhole(shot)));
  const target = pick(view.aim, shot.screen.options.lang) || (narrow() && isPage(ref) && ring) || (shot.screen.query(MENU) && MENU)
    || (isChat(ref) ? "#chat-messages" : isPage(ref) ? ".page.active" : "body");
  const whole = target === "body";
  shot.aim(target, narrow() ? (whole ? 1 : 1.001) : view.zoom || (whole ? 1 : 1.2));
}

export function look(stage, ref, view = {}) {
  const { screen } = stage, { lang } = screen.options, ring = pick(view.ring, lang);
  if (!screen.w) return; // nothing arrived from the network
  for (const selector of view.hide || []) screen.find(selector)?.style.setProperty("visibility", "hidden", "important");
  if (view.at) screen.scroll(pick(view.at, lang), view.top);
  if (stage instanceof Shot) aim(stage, ref, view, ring);
  screen.mark(ring);
}

/** With motion turned off a step shows one screen: its own, a chosen still, or the answer to what it types. */
function stillOf(step) {
  const actions = step.do || [];
  if (step.still) return actions.find(([action, ref]) => action === "show" && ref === step.still) || ["show", step.still];
  return actions[0]?.[0] === "type" ? actions.filter(([action]) => action === "show").pop() : null;
}

/** One step: the first screen, then every action in turn. `alive` says whether the reader is still on it. */
export async function play(stage, step, say, alive = () => true) {
  const show = async (ref, view, options) => {
    await stage.show(ref, options);
    if (alive()) look(stage, ref, view);
  };
  stage.hideCursor();
  await show(step.scene, step, { animate: false });
  if (!alive()) return;
  if (calm()) {
    const still = stillOf(step);
    if (still) await show(still[1], { hide: step.hide, ...still[2] }, { animate: false });
    return;
  }
  if (step.do) await sleep(900);
  for (const [action, what, view] of step.do || []) {
    if (!alive()) return;
    if (action === "wait") await sleep(what);
    else if (action === "type") await stage.screen.type(say[what]);
    else if (action === "press") await stage.point(what);
    else {
      await show(what, { hide: step.hide, ...view });
      if (!alive()) return;
      stage.hideCursor();
      await sleep(700);
    }
  }
}

/** Every screen a step passes through. */
export const screensOf = (step) => [step.scene, step.still, step.piece?.ref, step.m?.scene, ...(step.piece?.loop || []), ...(step.do || []).filter(([action]) => action === "show").map(([, ref]) => ref)].filter(Boolean);

/** An open dialog or menu decides the height of a picture by itself. */
export const overlay = (shot) => shot.screen.rect(`${DIALOG}, .new-project-dialog, [role="menu"]`);
