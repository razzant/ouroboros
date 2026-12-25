// What stands outside the app and is drawn, not frozen: conversations in Telegram and Slack, a terminal, a folder.
import { ICONS } from "./icons.js";
import { escapeHtml, pick } from "./text.js";

const build = (tag, className, html) => Object.assign(document.createElement(tag), { className, innerHTML: html });

const OUROBOROS = `<i class="ava logo">${ICONS.logo}</i>`;
const avatar = (color, letters) => `<i class="ava" style="background:${color}">${letters}</i>`;
const MAYA = ['<b class="n" style="color:#7b5cd6">Майя</b>', '<b class="n" style="color:#7b5cd6">Maya</b>'];
const TIM = ['<b class="n" style="color:#1f8a5b">Тимур</b>', '<b class="n" style="color:#1f8a5b">Tim</b>'];
const BOT = '<b class="n" style="color:var(--red-deep)">Ouroboros</b>';
const CREW = { avatar: ["#7b5cd6", ["КЗ", "LC"]], name: ["Команда запуска", "Launch crew"], place: ["Telegram, 6 участников", "Telegram, 6 members"] };

// lines: [who, words]; who: "me" on the right, "ou" for Ouroboros, "" for others. brief: the lines a card has room for
const TALKS = {
  botfather: {
    avatar: ["#2f9be8", "BF"], name: "BotFather", place: ["бот", "bot"], brief: [0, 4, 5],
    lines: [
      ["me", "/newbot"],
      ["", "Alright, a new bot. How are we going to call it?"],
      ["me", ["Мой Ouroboros", "My Ouroboros"]],
      ["", "Good. Now let’s choose a username for your bot."],
      ["me", "your_ouroboros_bot"],
      ["", "Done! Use this token to access the HTTP API:<br><code>71••••••:AAE••••••••••••</code>"],
    ],
  },
  connected: {
    name: "Ouroboros", place: ["ваш бот", "your bot"], brief: [0, 1], menu: "Ouroboros",
    lines: [
      ["me", "/start"],
      ["ou", "✅ Connected"],
      ["me", ["Ты тут?", "Are you there?"]],
      ["ou", ["Тут. Компьютер включён, работа идёт.", "Here. The computer is on and the work goes on."]],
    ],
  },
  group: {
    ...CREW,
    lines: [
      ["", [`${MAYA[0]}<mark>@your_ouroboros_bot</mark>, когда запускаемся?`, `${MAYA[1]}<mark>@your_ouroboros_bot</mark>, when do we launch?`]],
      ["ou", [`${BOT}В пятницу в 9:00, сразу после дайджеста.`, `${BOT}Friday at 9:00, right after the digest.`]],
      ["", [`${TIM[0]}Супер, тогда я готовлю анонс.`, `${TIM[1]}Great, I’ll get the announcement ready.`]],
    ],
  },
  team: {
    ...CREW,
    lines: [
      ["", [`${TIM[0]}<mark>@your_ouroboros_bot</mark>, где последняя версия макета?`, `${TIM[1]}<mark>@your_ouroboros_bot</mark>, where is the latest version of the layout?`]],
      ["ou", [`${BOT}Файл launch-v4 в папке «Страница запуска». Майя обновила его сегодня в 11:20.`, `${BOT}The file launch-v4 in the Launch page folder. Maya updated it today at 11:20.`]],
      ["", [`${TIM[0]}Спасибо!`, `${TIM[1]}Thanks!`]],
    ],
  },
  slack: {
    avatar: ["#4a154b", "#"], name: "launch", place: "Slack · Acme · 14:02",
    lines: [
      ["", [`${MAYA[0]}<mark>@Ouroboros</mark>, когда запуск? Маркетингу нужна дата.`, `${MAYA[1]}<mark>@Ouroboros</mark>, when is the launch? Marketing needs the date.`]],
      ["ou", [`${BOT}В пятницу в 9:00. Заметку о выпуске положу сюда до 16:00.`, `${BOT}Friday at 9:00. I’ll post the release note here by 16:00.`]],
    ],
  },
  family: {
    avatar: ["#1f8a5b", ["С", "F"]], name: ["Семейный чат", "Family chat"], place: "Telegram",
    lines: [
      ["", ['<b class="n" style="color:#1f8a5b">Мама</b><mark>@your_ouroboros_bot</mark>, во сколько мы собираемся в субботу?', '<b class="n" style="color:#1f8a5b">Mom</b><mark>@your_ouroboros_bot</mark>, what time do we meet on Saturday?']],
      ["ou", [`${BOT}В 15:00 у бабушки. Стол заказан на семерых, адрес есть в календаре.`, `${BOT}At 15:00 at Grandma’s. The table is set for seven, the address is in the calendar.`]],
    ],
  },
};

/** play: the lines arrive one by one; brief: only the lines that matter on a card. */
export function talk(kind, lang, { play = false, brief = false } = {}) {
  const t = TALKS[kind], L = (pair) => pick(pair, lang);
  const lines = brief && t.brief ? t.brief.map((i) => t.lines[i]) : t.lines;
  return build("article", play ? "talk in" : "talk", `<header>${t.avatar ? avatar(t.avatar[0], L(t.avatar[1])) : OUROBOROS}<div><b>${L(t.name)}</b><span>${L(t.place)}</span></div></header>
<ol>${lines.map(([who, words], i) => `<li class="${who}" style="--i:${i}">${L(words)}</li>`).join("")}</ol>${t.menu ? `<div class="field"><i class="menu">${t.menu}</i><span>Message</span></div>` : ""}`);
}

/** The commands a reader types. */
export const terminal = (lines, lang) => build("div", "tty", lines.map((words) => `<p>${escapeHtml(pick(words, lang))}</p>`).join(""));

/** A folder with its parts, or a system panel with its switches. */
export const tree = ({ root, rows, wide }, lang) =>
  build("div", wide ? "ftree wide" : "ftree", `<b>${escapeHtml(root)}</b><dl>${rows.map(([name, words]) => `<div><dt>${escapeHtml(name)}</dt><dd>${escapeHtml(pick(words, lang))}</dd></div>`).join("")}</dl>`);
