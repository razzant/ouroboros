// Words of the guide. The interface strings live here; lessons live in site/guide/text/*.json as [Russian, English] pairs.
// A lesson text may use two marks:
//   `Name`         an on-screen name of the product, exactly as the interface spells it
//   [[id|words]]   a link to another lesson

const LANGS = ["ru", "en"];

/** One language of a [Russian, English] pair; anything else is returned as it is. */
export const pick = (pair, lang) => (Array.isArray(pair) ? pair[LANGS.indexOf(lang)] : pair);

const STRINGS = {
  title: ["Как работать <br>с Ouroboros", "How to use <br>Ouroboros"],
  search: ["Найти в руководстве", "Search the guide"],
  nothing: [
    "Ничего не нашлось. Попробуйте другое слово или спросите сам Ouroboros в Main: он знает свои настройки.",
    "Nothing found. Try another word, or ask Ouroboros itself in Main: it knows its own settings.",
  ],
  sections: ["Разделы", "Sections"],
  terms: ["Термины", "Terms"],
  termsLead: ["Названия из интерфейса и что они значат.", "Names you meet in the interface and what they mean."],
  lesson: ["Урок", "Lesson"],
  allLessons: ["Все уроки", "All lessons"],
  previous: ["Предыдущий урок", "Previous lesson"],
  next: ["Следующий урок", "Next lesson"],
  close: ["Закрыть", "Close"],
  need: ["Понадобится", "You will need"],
  takes: ["Займёт", "Takes"],
  when: ["Когда это нужно", "When to use it"],
  whenExample: ["Когда пригодится", "When it helps"],
  how: ["Как это сделать", "How to do it"],
  howExample: ["По шагам", "Step by step"],
  optional: ["Дополнительно", "Optional"],
  enlarge: ["Увеличить картинку", "Enlarge the picture"],
  again: ["Показать ещё раз", "Play again"],
  know: ["Важно знать", "Good to know"],
  fix: ["Если не получается", "If it does not work"],
  related: ["Связанные уроки", "Related lessons"],
  copy: ["Скопировать", "Copy"],
  language: ["Язык", "Language"],
  download: ["Скачать", "Download"],
  version: ["руководство к версии", "guide for version"],
  discussions: ["Вопросы", "Discussions"],
  guideName: ["Руководство Ouroboros", "Ouroboros guide"],
};

export const strings = (lang) => Object.fromEntries(Object.entries(STRINGS).map(([key, pair]) => [key, pick(pair, lang)]));

export function minutes(count, lang) {
  if (lang === "en") return `${count} ${count === 1 ? "minute" : "minutes"}`;
  const word = { one: "минута", few: "минуты" }[new Intl.PluralRules("ru").select(count)] || "минут";
  return `${count} ${word}`;
}

export const escapeHtml = (value) =>
  String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

// A short word stays with the next one, a dash or an arrow with the previous one, a compound word in one piece.
const SHORT_WORD = /(^|[\s(«])([А-Яа-яЁёA-Za-z]{1,2}|или|для|без|под|при|над|and|the) (?=\S)/g;
const COMPOUND = /((?:мини|онлайн)-[а-яё]+|[а-яё]+-(?:то|нибудь|либо|таки)(?![а-яё]))/gi;
const typography = (html) =>
  html.replace(SHORT_WORD, "$1$2\u00a0").replace(/ (—|→)/g, "\u00a0$1").replace(COMPOUND, '<span class="nb">$1</span>');

const LINK = /\[\[([\w-]+)\|([^\]]+)\]\]/g;

/** Lesson text to HTML. `known` says whether a lesson with this id exists, `href` gives its address. */
export const rich = (text, known, href) =>
  typography(escapeHtml(text || ""))
    .replace(/`([^`]+)`/g, '<b class="ui">$1</b>')
    .replace(LINK, (mark, id, words) => (known(id) ? `<a class="to" href="${href(id)}" data-open="${id}">${words}</a>` : words));

/** The same text without marks, for labels and search. */
export const plain = (text) => (text || "").replace(/`/g, "").replace(LINK, "$2");
