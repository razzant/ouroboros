---
name: card_object
description: A small museum whose widget opens the exhibit that a card in a message names.
version: 0.1.0
type: extension
entry: plugin.py
plugin_api: "2.0"
permissions: [tool, route, widget]
when_to_use: Someone asks about an exhibit of the museum, or wants to see it in the chat.
---
# Museum exhibits

`list_exhibits` returns each exhibit's number, name and version. To show one in a message:

```
show_card(
  title="Brass astrolabe",
  fallback_text="Exhibit 7, the brass astrolabe, in its version 3.",
  widget={"skill": "card_object", "tab_id": "classic", "input": {"exhibit": 7, "version": 3}},
)
```

| Field of `input` | Value | Without it |
|---|---|---|
| `exhibit` | The exhibit's number, whole | The widget shows the whole collection |
| `version` | The version you read, a whole number | The widget shows the exhibit as it is now and cannot say that it changed |

Take both numbers from `list_exhibits`. Name the exhibit in `title` and
`fallback_text`: Telegram and a closed card show nothing else. The tabs
`classic`, `native` and `page` show the same collection and take the same fields.
