# The user guide

Published at <https://ouroboros-agent.ai/guide/> (English) and <https://ouroboros-agent.ai/guide/ru/> (Russian). A wall of cards; a card opens into a lesson whose steps show the real interface.

| What | Where |
| --- | --- |
| Words of the lessons, both languages side by side | `site/guide/text/<lesson>.json` |
| Sections, their order, the version the guide describes | `site/guide/text/page.json` |
| Glossary; the phrases a reader copies into the chat | `site/guide/text/terms.json`, `say.json` |
| Which picture each step and card shows | `site/src/guide/visuals.js` |
| The pictures: frozen screens of the interface | `site/public/guide/scenes/`, listed in `site/src/guide/scenes.index.json` |
| How each of them is taken | `site/guide/screens/`, by `site/scripts/screens/take.py` |
| The page itself | `site/src/guide/*.js`, `guide.css`; `site/scripts/guide-html.mjs` writes the words into the HTML |

## A lesson file

`name` and `sub` stand on the card, `what` is the definition under the title, `min` the minutes it takes, `need` what the reader must have, `when` when it helps, `table` a comparison. `steps` are `{t, p}`, a title and its text, with an optional `list` of parts (numbered if the picture has marks for them) and `extra` for an optional step. `know` is "Good to know", `fix` are `{q, a}` for "If it does not work", `rel` the related lessons, `keys` extra words for the search. `example` marks a scenario.

## Change a text

1. Edit the lesson's JSON. Every text is a `[Russian, English]` pair: change both.
   `` `Name` `` marks a control exactly as the interface spells it, `[[lesson|words]]` links to another lesson.
2. `pnpm --dir site build`, then commit `site/` and `docs/` together: a forgotten build stays unnoticed until CI builds the site again, before a release or on request.
3. `python scripts/run_tests.py tests/test_public_site_guide.py tests/test_public_site_metadata.py`

Write as a manual does: what the thing is, then what to press. One step is one action and its picture.

## Pictures

A picture is not an image: it is the markup and the styles of the real `web/` front end, taken from a headless browser while it runs on invented data, so it stays sharp at any size and a step can point at a control by its words. Do not edit the files in `site/public/guide/scenes/`: take the screen again.

```sh
python site/scripts/screens/take.py set main/morning   # this part and this screen; without names, all of them
```

It shows this checkout's `web/` and needs Playwright's Chromium and nothing else: no running Ouroboros, account, model or network. Every screen is taken for a computer and for a phone, in both languages. The command names the screens that have changed and whatever went wrong; `--look DIR` also writes a PNG of each. Then look at the lessons that show them, build and test as for a text. A second run on the same computer changes nothing; another system has other fonts, so a scrolled column may stop a little further there.

A screen's recipe stands in `site/guide/screens/<part>.json`. Everything in it is invented: no real name, account, path or key.

| Key | What it holds |
| --- | --- |
| `state` | What the interface reads as `/api/state` |
| `rooms` | Chats by their number, Main is 1. A row is `{"you" or "ouroboros": words, "at": "8:02"}` with whatever else the server sends with it, or the name of a row in `talk` |
| `answers` | Any other answer of the server by its path, or by `POST /its/path` when the page sends something; `null` is an empty one, `{"file": name}` a file of this folder |
| `kept` | What the browser itself remembers (`localStorage`) |
| `do` | What to press, in order (below) |
| `like` | The screen of the same part this one starts from: what it does not say itself is taken from there |
| `theme`, `size`, `devices`, `focus` | Only if not light, not the usual window, not both devices, or if the field typed in must stay active |
| `open`, `ready` | Another address to open, and what shows that it is ready: the setup wizard |

`world.json` holds what all parts share, a part what its screens share; a screen's own value wins over its part's, a part's over the world's. After a change in `world.json` take every screen, after one in a part's shared keys the whole part. `{"ru": ..., "en": ...}` is a value that differs between the languages, `{version}` the version of the front end, `{next}` the one after it.

Steps: `tap`, `fill`, `hover` and `menu` (the right button, a long press on a phone) name a control by a CSS selector or as `text:Its words`; `nav` opens the list of pages on a phone; `room` opens a project; `key` presses keys; `select` selects words of a message; `attach` adds files to the composer; `top` scrolls a thing to the top of its column, `end` the chat to its last message; `offline` cuts the connection; `wait` lets seconds pass; `run` is a script for what no control does.

When a control has moved or changed its name, or the interface asks for something the recipes do not answer, the command names the screen, the step and the reason, and that screen keeps its old picture: correct the recipe, then the lessons that name the control. A new screen is a new recipe, and its name in `visuals.js`. The four screens of the part `extra` (a live call and the Memory Atlas skill) have no recipe and stay as they are.
