---
name: Templates
version: 1.1.0
description: Starter buttons for the composer, and how to make your own buttons or change how the interface looks (a colour, a size) and what it says without editing the core.
type: instruction
when_to_use: The owner asks to make, change, or remove a composer button, to change a colour, size or spacing of the interface for themselves, or to rename something in it.
model_experience:
  what_model_sees: This short instruction body when helping the owner make a button or change the interface for themselves.
  token_effect: Small instruction context only when used; no tools or idle calls.
contributes:
  - id: explain_simpler
    placement: composer.plus
    order: 1
    label: Explain simpler
    action: {verb: draft.insert, text: "Explain your last answer more simply, with an example."}
  - id: summarize_chat
    placement: composer.plus
    order: 2
    label: Summarize this chat
    action: {verb: draft.insert, text: "Summarize what we decided in this chat and what is still open."}
  - id: check_text
    placement: composer.plus
    order: 3
    label: Check my text
    action: {verb: draft.insert, text: "Check the text below for mistakes and unclear places, then show a corrected version:\n\n"}
---

# Your own buttons

When the owner asks “make me a button that …”, create or edit `my-buttons/SKILL.md`
in the installation's data-plane external skills directory. Resolve that directory
from the current skill environment; do not put user skills in the source repository.
Never edit this bundled `templates` skill: updates reseed it.

Keep one contribution per button and preserve the owner's other entries. Use a
unique stable id, `placement: composer.plus`, a short label (at most 40 characters),
and `action.verb: draft.insert` with the full requested text. These buttons insert
an editable draft; only the owner's Send submits it.

Example user manifest:

```yaml
---
name: my-buttons
version: 1.0.0
description: My composer buttons.
type: instruction
contributes:
  - id: next_steps
    placement: composer.plus
    label: Next steps
    action:
      verb: draft.insert
      text: "Suggest the next steps for what we are working on."
---
My personal composer shortcuts.
```

Run the normal skill lifecycle: preflight → review → enable. Tell the owner the
button appears in the composer's “+” menu under `my-buttons` once enabled. For a
change or removal, edit that entry and repeat the lifecycle.

# Your own look

“Make Send green, just for me” is a skill, not an edit of `web/`: a stylesheet of the
owner's own, which updates keep and one switch takes off. Edit the core only when they
want the change for every install.

Keep one skill for all such wishes, `my-look`, beside `my-buttons`, with a few lines of
CSS for each. Its four files:

`SKILL.md`

```yaml
---
name: my-look
version: 1.0.0
description: My colours and sizes for the interface.
type: extension
runtime: python3
entry: plugin.py
plugin_api: "2.0"
permissions: [page_module]
contributes:
  - id: look
    placement: composer.plus
    label: My look
    action: {verb: notice, text: "My look is a skill: turn it off or on in Extensions, Skills, my-look."}
    render: {kind: host, entry: ui/look.js}
---
My look. Off returns the shipped one at once.
```

`plugin.py`

```python
def register(api):
    pass
```

`ui/look.js`

```js
export const mount = (ctx) => ctx.style('./look.css');
```

`ui/look.css`

```css
.chat-send-inline { --tone-crimson: #1f7a4d; --tone-crimson-hover: #19633e; }
```

Find the element's own rule in `web/style.css` or `web/ui.css` and change what it reads:
a token set on the element, as above, carries to every state and both themes. Touch only
what was asked, and never hide or cover Panic, Stop, a question or a warning. Then the
lifecycle above; once the skill is on (and has its `page_module` grant, where the owner
gives grants themselves) open windows show it within seconds. Look at the changed place in
light and dark (`ui_look`, naming it in `places`: a skill is no change of `web/`). Should a look make the page unusable, turn the skill off in
Extensions › Skills, with `ouroboros skills toggle my-look --no-enabled`, or open the page
with `?hold=all`.

# Your own words

To rename something the interface says, find its key with `search_ui_translations` and keep
the owner's words for it with `pin_ui_translation`: open windows show them in the language
the interface is in, updates keep them, and `unpin` takes them off. Look that the place the
owner meant did change (`ui_look`). A label of the
owner's own skill changes in that skill's manifest.
