# The user guide

Published at <https://ouroboros-agent.ai/guide/> (English) and <https://ouroboros-agent.ai/guide/ru/> (Russian). A wall of cards; a card opens into a lesson whose steps show the real interface. Every lesson is also a page of its own, `/guide/<lesson>/` and `/guide/ru/<lesson>/`: without JavaScript it reads in the same words, without the pictures, and it opens the language it names. Only `/guide/` sends a reader of Russian on to `/guide/ru/`. The older address `/guide/#/<lesson>` leads to the lesson too.

| What | Where |
| --- | --- |
| Words of the lessons, both languages side by side | `site/guide/text/<lesson>.json` |
| Sections, their order, the version the guide describes | `site/guide/text/page.json` |
| Glossary; the phrases a reader copies into the chat | `site/guide/text/terms.json`, `say.json` |
| Which picture each step and card shows | `site/src/guide/visuals.js` |
| The pictures: frozen screens of the interface | `site/public/guide/scenes/`, listed in `site/src/guide/scenes.index.json` |
| How each of them is taken | `site/guide/screens/`, by `site/scripts/screens/take.py` |
| The page itself | `site/src/guide/*.js`, `guide.css`; `site/scripts/guide-html.mjs` writes the words into the HTML and makes the lesson pages |

## A lesson file

`name` and `sub` stand on the card, `what` is the definition under the title, `min` the minutes it takes, `need` what the reader must have, `when` when it helps, `table` a comparison. `steps` are `{t, p}`, a title and its text, with an optional `list` of parts (numbered if the picture has marks for them) and `extra` for an optional step. `know` is "Good to know", `fix` are `{q, a}` for "If it does not work", `rel` the related lessons, `keys` extra words for the search. `example` marks a scenario. Keep each lesson's `id` and filename stable. Renaming them breaks links to both language versions.

## Change a text

1. Edit the lesson's JSON. Every text is a `[Russian, English]` pair: change both.
   `` `Name` `` marks a control exactly as the interface spells it, `[[lesson|words]]` links to another lesson.
2. `pnpm --dir site build`, then commit `site/` and `docs/` together. A new lesson also takes its two `<url>` entries in `site/public/sitemap.xml`; the tests name a missing one. The tests below notice a forgotten build of words and pictures; one of the page's own code stays unnoticed until CI builds the site again, before a release or on request.
3. `python scripts/run_tests.py tests/test_public_site_guide.py tests/test_public_site_metadata.py`

Write as a manual does: what the thing is, then what to press. One step is one action and its picture.

## Pictures

A picture is not an image: it is the markup and the styles of the real `web/` front end, taken from a headless browser while it runs on invented data, so it stays sharp at any size and a step can point at a control by its words. Do not edit the files in `site/public/guide/scenes/`: take them again.

```sh
python site/scripts/screens/take.py set main                    # these parts; without names, all of them
python site/scripts/screens/take.py main/morning --look /tmp/x  # try one screen: a PNG to look at, nothing written
```

It shows this checkout's `web/`. It needs Playwright, this repository's `browser` extra, with its Chromium (`python -m playwright install chromium`), and no running Ouroboros, account, model or network. A screen is taken for a computer and for a phone, in both languages. The screens of a part share their styles, so a part is written whole: the command names its screens that have changed, and if one goes wrong the part keeps its old pictures. Then look at the lessons that show them, build and test as for a text. `--help` lists the rest. Taken again on the same computer, the pictures stay the same byte for byte; another system has other fonts, so a scrolled column may stop a little further there. One run at a time: of two that end together, one writes and the other says that it did not.

A part's recipes stand in `site/guide/screens/<part>.json`. Everything in them is invented or public: no name, account, path or key from a real installation.

```json
{"screens": {
  "thanks": {
    "rooms": {"1": [
      {"you": {"ru": "Спасибо!", "en": "Thank you!"}, "at": "8:10"},
      {"ouroboros": {"ru": "Не за что.", "en": "You are welcome."}, "at": "8:10:05"}
    ]},
    "do": [["end"], ["tap", "#chat-plus"]]
  }
}}
```

| Key | What it holds |
| --- | --- |
| `do` | The steps, in order (below) |
| `rooms` | Chats by their number, Main is 1. A row is what someone said and when, with whatever else the server sends with it, or the name of a row in `talk` |
| `talk` | Rows that several screens show, by their names; a change in one is a change of all these screens |
| `state` | What the interface reads as `/api/state` |
| `answers` | Any other answer of the server by its path, or by `POST /its/path` when the page sends something; `null` is an empty one, `{"file": name}` a file of this folder |
| `kept` | What the browser itself remembers (`localStorage`) |
| `like` | The screen of the same part this one starts from, not itself like another: what it does not say itself is taken from there |
| `theme`, `size`, `devices`, `focus` | Only if not light (`"dark"`), not the usual window (`{"desk": [1120, 1244]}`), not both devices (`["desk"]` or `["phone"]`), or if the field typed in must stay active (`true`) |
| `open`, `ready` | Another address to open, and what shows that it is ready: the setup wizard |

`world.json` holds what all parts share, a part what its screens share; a screen's own value wins over its part's, a part's over the world's. After a change in `world.json` take all parts. `{"ru": ..., "en": ...}` is a value that differs between the languages, `{version}` the version of the front end, `{next}` the one after it.

| Step | What it does |
| --- | --- |
| `["tap", where]`, `["hover", where]`, `["menu", where]` | Press a control; stand on it; its menu: the right button, a long press on a phone. `where` is a CSS selector (Playwright's own, `:has-text("Team")` or `role=tab[name="Skills"]`, work too), or `text:Its words` as the interface spells them |
| `["fill", where, words]`, `["key", keys]`, `["select", words]` | Type into a field; press keys; select words of a message |
| `["attach", {"name": ..., "file" or "size": ...}, ...]` | Add files to the composer |
| `["nav"]`, `["room", id]` | Open the list of pages, which a phone hides; open a project by its id |
| `["top", where]`, `["end"]` | Scroll a thing to the top of its column; the chat to its last message |
| `["offline"]`, `["run", script]` | Cut the connection; do what no control does |
| `["wait", seconds]` | Let time pass. Rarely needed: the tool waits by itself until the page comes to rest |

When a control has moved or changed its name, or the interface asks for something the recipes do not answer, the command names the screen and the step or the address: correct the recipe, then the lessons that name the control and the steps in `visuals.js` that point at it (`text:Its words` there too). A new screen is a new recipe, and its name in `visuals.js`: a lesson's `v` has one entry for each of its steps, and no screen may stay unused; a new part is a new file named in small letters; a screen that the recipes no longer have goes when its part is taken, a part without a file when all are. The four screens of the part `extra` (a live call and the Memory Atlas skill) have no recipe and stay as they are.
