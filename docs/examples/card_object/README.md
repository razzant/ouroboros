# A card that opens its object

One small museum, three ways to build its widget. Each stands alone: copy the
one you need. If you rename the skill, change the route prefix in the script.

| Tab | Files | Kind |
|---|---|---|
| `classic` | `widget.js` | `module`, an ordinary script |
| `native` | `widget.mjs` | `module` with `entry_type: "module"` |
| `page` | `page()` in `plugin.py` | `iframe`, HTML from the server with `/api/widget-bridge.js` |

A card in a message passes `{"exhibit": 7, "version": 3}`, and the widget opens
that exhibit. `read()` in `plugin.py` decides at every read whether it exists,
may be shown and is still that version, so the widget only repeats its words. A
number or version that is not a whole number goes no further than the widget: it
says so and leaves the list to a press.
Without the object, on the Widgets page and on an older core, all three open the
list. The rules behind each step are in `docs/CREATING_SKILLS.md`, "Your widget
inside Ouroboros's messages".

To see the answers, install and enable the skill, then ask Ouroboros to show in a
message:

- exhibit 7 in version 3: it opens;
- exhibit 7 in version 2: it has changed since the message;
- exhibit 12: you have no access to it;
- exhibit 4: it is not in the collection;
- exhibit "seven": the card names nothing that can be opened.
