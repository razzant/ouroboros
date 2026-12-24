# The user guide

Published at <https://ouroboros-agent.ai/guide/> (English) and <https://ouroboros-agent.ai/guide/ru/> (Russian). A wall of cards; a card opens into a lesson whose steps show the real interface.

| What | Where |
| --- | --- |
| Words of the lessons, both languages side by side | `site/guide/text/<lesson>.json` |
| Sections, their order, the version the guide describes | `site/guide/text/page.json` |
| Glossary; the phrases a reader copies into the chat | `site/guide/text/terms.json`, `say.json` |
| Which picture each step and card shows | `site/src/guide/visuals.js` |
| The pictures: frozen screens of the interface | `site/public/guide/scenes/`, listed in `site/src/guide/scenes.index.json` |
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

A picture is not an image: it is the markup and the styles of the real `web/` front end, taken from a headless browser while it runs on invented data, so it stays sharp at any size and a step can point at a control by its words. Repeated markup is stored once (`site/src/guide/scenes.js` explains the format). Do not edit these files by hand. When a control moves or changes its name, take its screen again and correct the lessons that name it.
