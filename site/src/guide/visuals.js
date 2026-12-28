// What every lesson shows: its card on the wall and the picture of each step, in the order of the steps in the text.
//
// A screen is "part/name" (scenes.js). A selector is CSS, "text:Exact words", "text:Words#1" for the second match, or
// "text:Words^.ui-card" for the box around them. Where the words of the demo world differ, a [Russian, English] pair is allowed.
//
// A step is one of
//   scene                 a screen, with a camera:  aim (what must be in the picture), at + top (scroll a page there first),
//                         zoom, low (1 the end of a chat, 0 its beginning), ring (outline a control), hide (controls to leave out)
//     do                  what happens on it: ["type", phrase] ["press", control] ["show", screen, camera] ["wait", ms]
//     still               the screen for readers who turned motion off
//     dialog, phone       show the dialog on its own; show the screen inside a drawn phone
//   piece                 one object of a screen on its own: {ref, sel}, or parts for a picture in two halves
//   talk, terminal, tree  a drawn conversation, a terminal, a folder with its parts
// and may have
//   pins, pinAt           numbered controls and their sides (Shot.pins); half: the pin that opens the second half
//   m                     what differs on a narrow screen (mh: height of the picture there)
//
// A card has w (width in twelfths), tone, cap (width of its words, %), art (the objects on it) and play: [object, screen, ms],
// where "!control" presses a control instead.

const screen = (scene, view = {}) => ({ scene, ...view });
const dialog = (scene, view = {}) => ({ scene, dialog: true, ...view });
const ask = (phrase, answer, camera = {}, view = {}) => ({
  ...screen("main/empty", { aim: "#chat-input-area", zoom: 1.35 }),
  ...view,
  do: [["type", phrase], ["press", "#chat-send"], ["show", answer, camera]],
});
const piece = (ref, sel, view = {}) => ({ piece: { ref, sel, max: 1.28, pad: 26, ...view } });

const box = (words) => `text:${words}^.ui-card`;
const page = (name) => `[data-nav-page="${name}"]`;
const FIELD = ".chat-input-wrap && .ui-hint";
const PAIR = ".chat-bubble.user && .chat-bubble.assistant";
const LAST = "#chat-messages > :last-child";
const LAST_TWO = `${LAST} && #chat-messages > :nth-last-child(2)`;
const NO_ROOM = [".chat-page-header", "text:Turn into project"];

const windowArt = (ref, view = {}) => ({ kind: "window", ref, height: 58, bottom: 7, ...view });
const objectArt = (ref, sel, view = {}) => ({ kind: "object", ref, sel, device: "phone", left: 6, right: 6, bottom: 7, height: 60, ...view });
const talkArt = (talk, view = {}) => ({ kind: "talk", talk, left: "8%", right: "8%", bottom: "8%", ...view });

/** One section of a place's dialog on a white plate; the other sections are left out. */
const placeSection = (keep, view) => {
  const others = keep.map((name) => `:not([data-place-section="${name}"])`).join("");
  const only = `[data-place-section]${others}{display:none!important}`;
  return {
    piece: {
      ref: "places/silent", sel: keep.map((name) => `[data-place-section="${name}"]`).join(" && "), plate: "#fff", air: 26, pad: 14, max: 1.25,
      css: `${only}dialog[data-fz-modal]{width:600px!important;max-width:600px!important}`, mcss: only, ...view,
    },
  };
};
const REPLY_MODES = placeSection(["state", "accounts"], { h: 600, loop: ["places/active", "places/silent"] });

export const VISUALS = {
  // ---------- getting started
  about: {
    card: {
      w: 7, tone: "black",
      art: [
        objectArt("main/morning", PAIR, { left: 4, right: 52, bottom: 9, height: 52, m: { left: 6, right: 6 } }),
        objectArt("swarm/team7", ".chat-live-card", { left: 50, right: 4, m: { hide: true } }),
      ],
      play: [[1, "swarm/team2", 1200], [1, "swarm/team4", 1200], [1, "swarm/team7", 3000]],
    },
    v: [
      screen("main/morning", { aim: "body", m: { aim: "" } }),
      screen("swarm/team2", { do: [["wait", 900], ["show", "swarm/team4"], ["wait", 900], ["show", "swarm/team7"]] }),
      screen("main/question", { aim: ".chat-quiz-card", do: [["wait", 800], ["press", ".chat-quiz-option"], ["show", "main/answered"]] }),
      screen("auto/night"),
    ],
  },
  start: {
    card: {
      w: 5, tone: "red", art: [windowArt("wizard/models")],
      play: [[0, "wizard/accounts", 900], [0, "wizard/signed", 1100], [0, "wizard/models", 1300], [0, "wizard/review", 1300], [0, "main/morning", 2600]],
    },
    v: [
      screen("wizard/accounts"),
      screen("wizard/accounts", { ring: "text:Connect#0", do: [["press", "text:Connect#0"], ["show", "wizard/signed", { ring: "#next-btn" }]] }),
      screen("wizard/models", { ring: '[data-model-role="main"]' }),
      screen("wizard/access", { m: { aim: "text:Advanced" } }),
      screen("wizard/consciousness", { do: [["wait", 1700], ["show", "wizard/skills"]], m: { aim: "text:Also on its own" } }),
      screen("wizard/limits", { do: [["wait", 1700], ["show", "wizard/review", { ring: "#next-btn" }], ["wait", 900], ["press", "#next-btn"], ["show", "main/morning", { aim: "body" }]] }),
      screen("wizard/server"),
    ],
  },
  tour: {
    card: {
      w: 4,
      art: [objectArt("main/morning", [".nav-projects-find", "#nav-projects-add", ".nav-row-main", ...[1, 2, 3, 4].map((k) => `.nav-project-item:nth-of-type(${k})`)].join(" && "), { device: "desk", wide: true, plate: "#fff", air: 14, pad: 4 })],
    },
    v: [
      screen("main/morning", {
        aim: "body",
        pins: [".nav-find-input", "#nav-projects-add", page("chat"), ".nav-project-row", page("circles"), page("files"), page("widgets"), page("dashboard"), page("settings")],
        pinAt: ["T", "T", "r", "l", "L", "L", "L", "L", "L"],
        m: { scene: "project/list", pins: null },
      }),
      screen("main/morning", { aim: "body", pins: [".rw-trigger", ".cx-chip", "text:Restart", "text:Panic", "#chat-budget-pill"], pinAt: ["T", "T", "T", "T", "T"], m: { pins: null } }),
      screen("main/morning", {
        aim: "body",
        pins: ["#chat-plus", ".chat-model-head", ".chat-subagents-head", ".chat-context-head", ".chat-effort-head", "#chat-send"],
        pinAt: ["B", "t", "t", "t", "t", "B"],
        m: { aim: "#chat-messages", low: 1, pins: null, mh: 200 },
      }),
      screen("dash/activity", {
        pins: ["activity", "logs", "consciousness", "costs", "updates", "storage", "evolution"].map((name) => `[data-dashboard-tab="${name}"]`),
        pinAt: Array(7).fill("L"),
        m: { pins: null },
      }),
      {
        piece: { ref: "set/home", parts: [[1, 2, 3], [4, 5, 6]].map((half) => half.map((k) => `.settings-home-list > section:nth-of-type(${k})`).join(" && ")), plate: "#fff", h: 560, max: 1, pad: 30 },
        pins: [1, 2, 3, 4, 5, 6].map((k) => `.settings-home-list > section:nth-of-type(${k}) > h3`),
        pinAt: Array(6).fill("L"),
        half: 3,
        m: { scene: "set/home" },
      },
    ],
  },
  models: {
    card: { w: 4, art: [windowArt("set/models", { height: 47, bottom: 9 })] },
    v: [
      screen("set/accounts"),
      screen("set/models", { ring: box("Main model") }),
      screen("set/models", { at: box("Fallback models") }),
      screen("more/limit"),
    ],
  },
  appearance: {
    card: { w: 4, art: [windowArt("more/dark", { aim: "body" })], play: [[0, "main/morning", 1900], [0, "more/dark", 1900]] },
    v: [
      screen("apr/appearance", { m: { scene: "set/appearance" } }),
      screen("apr/appearance", { at: "text:Language^.ui-row", top: 260, aim: "text:Language^.ui-row", ring: "text:Language^.ui-row", m: { scene: "set/appearance" } }),
      screen("set/notifications"),
    ],
  },

  // ---------- chat, projects, tasks
  main: {
    card: { w: 5, art: [objectArt("main/morning", PAIR)] },
    v: [
      ask("morning_q", "main/morning"),
      screen("main/ask", { aim: "body", m: { aim: "" } }),
      screen("main/question", { aim: ".chat-quiz-card", do: [["wait", 700], ["press", ".chat-quiz-option"], ["show", "main/answered"]] }),
      screen("ex/search", { low: 0 }),
    ],
  },
  project: {
    card: { w: 7, tone: "black", art: [windowArt("project/room", { aim: "body" })], play: [[0, "project/list", 1000], [0, "project/new", 1900], [0, "project/room", 2900]] },
    v: [
      screen("project/list", { still: "project/new", ring: "#nav-projects-add", do: [["press", "#nav-projects-add"], ["show", "project/new"]] }),
      dialog("project/folder"),
      screen("project/room"),
      piece("comp/effort", FIELD),
      screen("work/step2", { ring: "text:Turn into project" }),
      screen("ex/project-menu"),
    ],
  },
  work: {
    card: {
      w: 7, art: [objectArt("work/step2", ".chat-live-card", { left: 9, right: 9, device: "desk", m: { left: 5, right: 5 } })],
      play: [[0, "work/step1", 1200], [0, "work/step2", 1200], [0, "work/step3", 2400]],
    },
    v: [
      ask("fix_q", "work/step1"),
      {
        piece: { ref: "work/step2", sel: ".chat-live-card", max: 1.45, pad: 46 },
        pins: [".chat-live-phase", ".chat-live-title", ".chat-live-activity", ".chat-live-toggle", "text:Turn into project", "text:Stop…"],
        pinAt: ["L", "L", "L", "T", "B", "B"],
        mpinAt: ["T", "r", "L", "T", "B", "B"],
      },
      screen("more/reply", { low: 1, mh: 230 }),
      screen("work/done"),
      screen("more/details", { at: ".chat-live-card", top: 54, still: "more/reviews", do: [["wait", 2100], ["show", "more/reviews", { at: ".chat-live-card", top: 54 }]] }),
    ],
  },
  swarm: {
    card: { w: 5, art: [objectArt("swarm/team7", ".chat-live-card", { height: 64 })], play: [[0, "swarm/team2", 1200], [0, "swarm/team4", 1200], [0, "swarm/team7", 3000]] },
    v: [
      piece("swarm/typed", FIELD),
      screen("swarm/team2", { do: [["wait", 800], ["show", "swarm/team4"], ["wait", 900], ["show", "swarm/team7"]] }),
      screen("swarm/team7", { ring: "text:Team7", do: [["wait", 700], ["press", "text:Team7"], ["show", "swarm/panel"]] }),
      screen("swarm/done"),
      screen("set/agents"),
    ],
  },
  messages: {
    card: { w: 7, art: [objectArt("msg/card", "dialog[data-fz-modal]", { device: "desk", msel: ".message-share-card", left: 12, right: 12, height: 56, m: { left: 4, right: 4 } })] },
    v: [
      piece("file/attach", ".chat-input-wrap"),
      screen("msg/quote", { do: [["wait", 1300], ["press", ".chat-reply-selection-action"], ["show", "msg/quoted", { low: 1 }]] }),
      screen("msg/menu", { aim: "#chat-messages" }),
      dialog("msg/share", { mh: 335, do: [["wait", 1500], ["show", "msg/card"]] }),
      screen("msg/plus", { low: 1 }),
    ],
  },
  composer: {
    card: {
      w: 5, tone: "black", art: [objectArt("comp/effort", FIELD, { left: 7, right: 7, bottom: 14, height: 42 })],
      play: [[0, "comp/subagents", 1900], [0, "comp/context", 1900], [0, "comp/effort", 2100]],
    },
    v: [
      { ...piece("comp/model", ".model-sheet && .chat-input-wrap", { max: 1.05 }), m: { scene: "comp/model", aim: "body", low: 1 } },
      piece("comp/context", FIELD),
      piece("comp/effort", FIELD),
    ],
  },
  files: {
    card: { w: 5, tone: "red", art: [objectArt("file/attach", ".chat-input-wrap")] },
    v: [piece("file/attach", ".chat-input-wrap"), screen("file/answer"), screen("file/page")],
  },
  widgets: {
    card: { w: 7, art: [windowArt("wid/board", { aim: "body" })] },
    v: [
      ask("spend_q", "work/spend", { low: 1 }),
      screen("work/spend", { low: 1, ring: "text:Keep on Widgets", do: [["wait", 700], ["press", "text:Keep on Widgets"]] }),
      screen("wid/board", { zoom: 1, aim: "body" }),
    ],
  },

  // ---------- examples
  "ex-bug": {
    card: { w: 7, tone: "black", art: [objectArt("work/done", LAST, { device: "desk", left: 9, right: 9, height: 58 })] },
    v: [
      dialog("project/folder"),
      ask("fix_q", "work/step1", {}, { hide: NO_ROOM }),
      screen("work/step1", { hide: NO_ROOM, do: [["wait", 1000], ["show", "work/step2"], ["wait", 1100], ["show", "work/step3"]] }),
      screen("work/done", { hide: NO_ROOM }),
      screen("ex/bug-ship", { hide: NO_ROOM }),
    ],
  },
  "ex-digest": {
    card: {
      w: 5, art: [objectArt("ex/digest-draft", ".chat-bubble:has(.chat-quiz-card)", { device: "desk", left: 8, right: 8 })],
      play: [[0, "ex/digest-draft", 2300], [0, "ex/digest-sent", 2500]],
    },
    v: [
      ask("cron_q", "auto/set"),
      screen("dash/activity", { at: box("Scheduled") }),
      screen("ex/digest-draft", { aim: ".chat-quiz-card" }),
      screen("ex/digest-sent"),
    ],
  },
  "ex-report": {
    card: { w: 5, art: [objectArt("file/answer", LAST_TWO)] },
    v: [piece("file/attach", ".chat-input-wrap"), screen("file/answer"), screen("sal/chart", { low: 1, ring: "text:Keep on Widgets" })],
  },
  "ex-trip": {
    card: {
      w: 7,
      art: [
        objectArt("ex/trip-done", ".chat-bubble:has(.chat-quiz-card)", { device: "desk", left: 4, right: 62, m: { left: 12, right: 12 } }),
        objectArt("ex/trip-options", "#chat-messages > :nth-last-child(2)", { device: "desk", left: 40, right: 4, height: 54, m: { hide: true } }),
      ],
    },
    v: [
      dialog("project/new"),
      screen("project/room"),
      screen("ex/trip-options", { aim: ".chat-quiz-card", do: [["wait", 1100], ["press", ".chat-quiz-option"], ["show", "ex/trip-done"]] }),
      screen("ex/trip-done"),
    ],
  },
  "ex-team": {
    card: {
      w: 7, tone: "red",
      art: [
        talkArt("team", { left: "7%", right: null, width: "45%", m: { width: "86%", bottom: "7%" } }),
        talkArt("slack", { left: null, right: "6%", width: "38%", bottom: "14%", m: { hide: true } }),
      ],
    },
    v: [screen("places/circles", { ring: "text:New circle" }), dialog("places/add-place"), REPLY_MODES, { talk: "group" }],
  },
  "ex-night": {
    card: {
      w: 5, tone: "black",
      art: [
        { kind: "word", text: "03:12", left: 7, bottom: 38, size: "clamp(84px, 9.4vw, 148px)", m: { bottom: 41 } },
        objectArt("auto/night", ".chat-bubble.assistant", { left: 3, right: 3, bottom: 5, height: 30 }),
      ],
    },
    v: [
      ask("night_q", "ex/night-set"),
      screen("dash/activity", { at: ["text:Проверка бэкапа сервера", "text:Home server backup check"], top: 250, aim: ["text:Проверка бэкапа сервера", "text:Home server backup check"] }),
      screen("set/computer", { ring: box("Start and background") }),
      screen("auto/night"),
    ],
  },

  // ---------- channels
  phone: {
    card: {
      w: 6, cap: 60, tone: "black",
      art: [
        talkArt("connected", { brief: true, left: "6%", right: null, width: "47%", bottom: "10%", m: { hide: true } }),
        { kind: "phone", ref: "main/question", right: 5, bottom: 6, m: { right: 0, left: 0, bottom: -26 } },
      ],
      play: [[1, "main/question", 1200], [1, "!.chat-quiz-option", 0], [1, "main/answered", 2900]],
    },
    v: [
      { talk: "botfather" },
      screen("wizard/token", { do: [["wait", 900], ["press", "text:Check"], ["show", "wizard/qr"]] }),
      { talk: "connected" },
      screen("main/question", { phone: true, do: [["wait", 800], ["press", ".chat-quiz-option"], ["show", "main/answered"]] }),
      screen("ext/telegram", { ring: "text:Skill settings" }),
    ],
  },
  circles: {
    card: {
      w: 6,
      art: [
        { kind: "circle", right: 5, bottom: 5, width: 53, m: { right: 9, bottom: 4, width: 82 } },
        talkArt("family", { left: "7%", right: null, width: "46%", bottom: "19%", m: { left: "6%", width: "66%", bottom: "24%" } }),
        {
          kind: "word", note: true, right: "10%", bottom: "32%", m: { right: "8%", bottom: "9%" },
          text: ["<small>Круг «Семья»</small>Пиши тепло. Не упоминай подарки.", "<small>“Family” circle</small>Write warmly. Do not mention presents."],
        },
      ],
    },
    v: [screen("places/circles", { ring: "text:New circle" }), dialog("places/add-place"), REPLY_MODES, placeSection(["wakes"], { h: 560 })],
  },
  places: {
    card: { w: 4, art: [talkArt("group")] },
    v: [
      screen("brw/telegram", { ring: "text:Install#0" }),
      dialog("places/where"),
      dialog("places/allow-groups", { do: [["wait", 900], ["press", "text:Allow @example_ouroboros_bot in groups"], ["show", "places/group-found"]] }),
      dialog("places/group-found", { do: [["wait", 900], ["press", "text:Connect"], ["show", "places/connected"]] }),
      REPLY_MODES,
      { talk: "group" },
    ],
  },
  connectors: {
    card: { w: 4, tone: "black", art: [talkArt("slack", { bottom: "9%" })] },
    v: [screen("brw/messaging"), screen("ext/grant", { ring: "text:Grant access#0" }), dialog("whr/where")],
  },
  voice: {
    card: {
      w: 4, art: [objectArt("extra/speak", ".call-capsule", { device: "desk", wide: true, plate: "#fdecec", left: 7, right: 7, bottom: 8, height: 51, pad: 4 })],
      play: [[0, "extra/speak", 2700], [0, "extra/owner", 2700]],
    },
    v: [
      screen("set/keys"),
      screen("set/calls"),
      { piece: { ref: "extra/idle", sel: ".chat-field", wide: true, css: ".chat-field{max-width:640px!important}", mcss: ".chat-field{max-width:400px!important}" } },
      { piece: { ref: "extra/speak", sel: ".call-capsule", wide: true, plate: "#fdecec", loop: ["extra/owner", "extra/speak"] } },
    ],
  },

  // ---------- on its own
  schedule: {
    card: { w: 5, art: [objectArt("auto/set", PAIR)] },
    v: [ask("cron_q", "auto/set"), screen("dash/activity", { at: box("Scheduled") }), screen("dash/activity", { at: box("Scheduled"), ring: "text:Disable#0" })],
  },
  consciousness: {
    card: { w: 7, tone: "black", art: [windowArt("dash/consciousness")] },
    v: [
      screen("dash/consciousness"),
      screen("dash/consciousness", { at: box("On its own"), ring: "text:Acts" }),
      screen("dash/costs", { at: box("Budget limits") }),
      screen("dash/consciousness", { at: "text:Its own wakes" }),
      screen("dash/consciousness", { ring: "text:Turn off" }),
    ],
  },
  evolution: {
    card: { w: 5, tone: "red", art: [objectArt("dashb/evolution-history", ".evo-story-head && .evo-chart", { device: "desk", left: 8, right: 8, height: 54, bottom: 10, plate: "#fff", air: 22, pad: 2, m: { left: 5, right: 5 } })] },
    v: [
      screen("set/permissions", { at: box("What it may change") }),
      screen("dashb/evolution", { ring: "text:Start campaign…" }),
      screen("dashb/evolution-history"),
      screen("dashb/updates", { at: "text:Recovery", top: 330, ring: "text:Recovery" }),
    ],
  },
  memory: {
    card: { w: 7, art: [objectArt("main/remember", PAIR, { left: 12, right: 12, m: { left: 5, right: 5 } })] },
    v: [
      screen("main/ask"),
      screen("main/remember"),
      {
        piece: {
          ref: "extra/notes", sel: ".nav && .pane", msel: ".pane h1 && .pane .controls && .pane .rows", wide: true, max: 1, pad: 26, h: 590, plate: "#fff",
          css: ".pane{max-width:480px!important}.pane .bar{display:none!important}.rows .row:nth-of-type(n+8){display:none!important}",
          mcss: ".pane{max-width:410px!important}.pane .bar,.pane .kicker,.rows .month{display:none!important}.rows .row:nth-of-type(n+6){display:none!important}",
        },
      },
    ],
  },

  // ---------- extensions
  skills: {
    card: { w: 7, art: [windowArt("ext/browse")] },
    v: [
      screen("ext/sheet", { ring: "[data-side='on']", do: [["wait", 900], ["press", "[data-side='on']"], ["show", "ext/skills"]] }),
      screen("ext/browse", { ring: "text:Install#0" }),
      screen("ext/grant", { ring: "text:Grant access#0", do: [["wait", 800], ["press", "text:Grant access#0"], ["show", "ext/grant-ask"]] }),
      screen("ext/skill-menu"),
      screen("ex/skill-made"),
    ],
  },
  computer: {
    card: { w: 5, tone: "black", art: [objectArt("ex/computer", LAST_TWO, { height: 54 })] },
    v: [
      screen("ext/skills"),
      {
        tree: {
          wide: true, root: "System Settings → Privacy & Security",
          rows: [
            ["Accessibility", ["включите Ouroboros: нажатия и ввод текста", "turn Ouroboros on: clicks and typing"]],
            ["Screen & System Audio Recording", ["включите Ouroboros: снимки экрана", "turn Ouroboros on: screenshots"]],
          ],
        },
      },
      screen("ex/computer"),
      screen("brw/chrome", { ring: "text:Install#0" }),
    ],
  },
  agents: { card: { w: 7, art: [windowArt("set/agents")] }, v: [screen("set/accounts"), screen("set/agents"), screen("ex/desktop")] },
  mcp: {
    card: { w: 5, art: [objectArt("ext/mcp", box("Servers"))] },
    v: [screen("ext/mcp", { ring: "text:Add server" }), screen("ext/mcp-add"), screen("ext/mcp-add", { aim: "[data-mcp-test]", ring: "[data-mcp-test]" })],
  },

  // ---------- control
  costs: {
    card: { w: 7, art: [objectArt("dash/costs", box("Budget limits"), { device: "desk", left: 8, right: 8 })] },
    v: [
      screen("main/morning", { aim: "body", ring: "#chat-budget-pill", do: [["wait", 1000], ["press", "#chat-budget-pill"], ["show", "dash/costs"]], m: { scene: "dash/costs", ring: "", do: [] } }),
      screen("dash/costs", { at: box("Budget limits") }),
      screen("more/budget"),
    ],
  },
  stop: {
    card: { w: 5, tone: "red", art: [objectArt("work/stop", ".task-control-menu", { left: 12, right: 12, bottom: 10, height: 52 })] },
    v: [
      screen("work/step2", { still: "work/stop", ring: "text:Stop…", do: [["wait", 700], ["press", "text:Stop…"], ["show", "work/stop"]] }),
      screen("more/paused", { ring: "text:Resume" }),
      screen("main/morning", { aim: "body", ring: "text:Panic", m: { aim: "#chat-messages" } }),
      screen("more/panic", { low: 1 }),
    ],
  },
  access: {
    card: { w: 7, tone: "black", art: [objectArt("set/permissions", box("What it may change"), { device: "desk", left: 10, right: 10 })] },
    v: [screen("set/permissions", { ring: "text:Advanced^button" }), screen("set/permissions", { at: box("Who watches its actions") }), screen("set/rules")],
  },
  updates: {
    card: { w: 5, art: [windowArt("dashb/updates")] },
    v: [
      screen("dashb/updates", { ring: "text:Check again" }),
      screen("dashb/updates", { ring: "#btn-update-primary" }),
      screen("dashb/updates", { at: "text:Recovery", top: 330, ring: "text:Recovery" }),
    ],
  },
  data: {
    card: { w: 4, art: [objectArt("dashb/storage", box("Space used by Ouroboros"), { left: 8, right: 8 })] },
    v: [
      screen("dashb/storage"),
      screen("dashb/storage", { at: box("Cleanup") }),
      {
        tree: {
          root: "~/Ouroboros",
          rows: [
            ["data", ["память, чаты, настройки и журналы", "memory, chats, settings and logs"]],
            ["projects", ["папки новых проектов", "folders of new projects"]],
            ["Deliverables", ["готовые файлы, которым вы не назвали место", "finished files you named no place for"]],
            ["repo", ["код программы", "the program’s code"]],
          ],
        },
      },
      screen("abt/about", { aim: "text:Reset all data…", ring: "text:Reset all data…" }),
    ],
  },
  remote: {
    card: {
      w: 4, tone: "black",
      art: [{ kind: "terminal", left: "8%", right: "8%", bottom: "9%", lines: ["ouroboros server", "ouroboros status", "ouroboros tasks list", ['ouroboros run "Собери отчёт"', 'ouroboros run "Weekly report"']] }],
    },
    v: [
      { terminal: ['uv tool install --python 3.12 "git+https://github.com/razzant/ouroboros.git@ouroboros"', "ouroboros server"] },
      { terminal: ["ouroboros status", ['ouroboros run "Собери отчёт за неделю"', 'ouroboros run "Prepare the weekly report"'], "ouroboros tasks list", "ouroboros schedule list"] },
      screen("set/computer", { aim: box("Who can reach it"), ring: box("Who can reach it") }),
    ],
  },
  help: {
    card: { w: 4, art: [objectArt("more/limit", ".chat-live-card", { left: 8, right: 8, bottom: 8, height: 53 })] },
    v: [screen("more/offline", { ring: ".rw-trigger" }), screen("ex/logs"), screen("dashb/logs"), screen("abt/about")],
  },
};
