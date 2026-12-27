# 13.1 Built-in Skills and Live Calls

Through built-in skills my human reaches me in Telegram or by voice, and I operate a desktop or write to coding agents.

`skills/builtin.json` lists all built-in skills, and the `SKILL.md` of each states its conditions.

### Telegram built-in

`skills/telegram/` gives my human's phone a private chat with my bot and the Mini App, my whole interface inside Telegram. The Mini App reaches the phone through a Cloudflare tunnel, which leads to a small server of the skill's companion process and never to my own server, because mine trusts connections from this computer. That small server admits only my human.

**Who is the owner.** The bot serves one owner. While a link from the setup waits, only the private chat that opens it becomes the owner's; without a link it is the first private chat that writes to the bot. While the host cannot tell whether a link waits, nobody becomes the owner by writing. The connector skill `telegram-bot` never gets this bot's token. A group is served only after my human has allowed it. By default the skill gets the grants it asks for when it is installed.

**What comes again.** A message I could not take, because I am starting or my store is busy, is delivered again in order. If the host does not confirm a message, the bridge sends it again under its id, and I take it only once. A Panic sent since my start goes ahead of everything received with it and works even if my server does not answer. What was sent before it and not yet taken starts nothing later; after the next start one line asks my human to send it again.

**What it sends.** The mirror of the chat as a rule names the Project or work a message comes from. It leaves out the final report of a helper, but not what a helper writes to my human on purpose. Notices of finished works come only with `TELEGRAM_NOTIFY_TASKS`. `TELEGRAM_PROXY` covers the requests to Telegram, not the tunnel.

`skills/telegram/SKILL.md` tells more, also how to use a Bot API server of one's own (`TELEGRAM_API_BASE`, `TELEGRAM_API_FILES_DIR`).

Code, in `skills/telegram/`: `telegram_pairing.py`, `telegram_outbox.py`, `telegram_mind.py` (my wakes), `telegram_origin.py`, `telegram_i18n.py`, `telegram_token.py`, `telegram_connection.py`, `telegram_rich.py`. In the host: `skill_builtin.py`, `gateway/reply_preparation.py`, `supervisor/message_origin.py`.

### Desktop actions and letters to other agents

**Operating a desktop.** `skills/unix_computer_use/` sees and operates this Mac or Linux computer, and a Mac over SSH. `skills/windows_computer_use/` operates the named elements of Windows programs, without pictures. After an error or a broken connection during input, how much arrived can be unknown; nothing is repeated, and I look first.

My human can also connect a session that holds one window of this Mac (`window_session_server.py`). Its input is off by default. With Take, my human pauses this task's window actions on that application until they press Give for that Take or the task's run ends. If the server cannot read which Takes are in force, it treats every application as held.

**Letters.** `skills/desktop_agents/` writes into a chat that my human has open with Claude Code, Codex, Cursor or Antigravity. The letter says that it comes from me and that my human did not type it. An answer comes back only if the chat's own records prove that it answers this letter alone. A letter interrupts running work in Cursor only if I name the running turn and a last look shows it still running. A turn that begins right after that look can be stopped in its place.

Code, in the folders of these skills: `macos_capture.py`, `macos_stream.py`, `mac_input.py`, `ax_window.py`, `ax_semantics.py`, `window_stop.py`, `macos_window_input.py`, `macos_cursor.py` (desktop); `service.py`, `connect.py`, `store.py`, `authority.py`, `cursor.py`, `cursor_history.py`, `codex.py`, `codex_inbox.py`, `reports.py`, `notices.py` (letters).

### A live call: who does what

In a live call I talk by voice with my human or with a meeting. The voice is a vendor's speech model, here called the engine (not Claudexor). Calls (beta) are off until my human switches them on. A call is a turn of mine with my ordinary memory, whichever engine speaks. Three parts work together:

- The skill `live_conversation` carries sound, pictures and captions and draws the window of the call.
- A provider skill, such as `gemini_live`, `grok_realtime` or `openai_realtime`, speaks one vendor's protocol and reports usage (the contract is in CREATING_SKILLS).
- The host keeps history, tools, money and Stop in the app's own process.

**The speech model is only a voice.** Work that my human asks for is an ordinary `start_task` that names no model; it gets the model of the room it starts in, usually the call's. If the work starts from a call in Main and its model runs through Claudexor on a server, the host first checks that my human's consent covers this. The work answers in its own room and outlives the call. A call opened from an outside conversation keeps the limits of that conversation (§12.1).

**Money.** Each answer reserves an amount in the shared ledger and is settled by what the vendor reports. Connection time that a vendor bills is recorded without a reservation. At the shared spending limit the call ends with `budget_exhausted`; an answer already begun stays in the ledger, at unknown cost unless the vendor still reports it. An unknown price does not by itself stop the call (§6.2).

**The key** is checked before each connection opens. If `OPENAI_BASE_URL` names another server, the plain OpenAI key belongs to that server, and a call to OpenAI itself ends with `credential_source`.

Code: `live_conversation.py` and `gateway/call_ws.py` (host), `skills/live_conversation/call_setup.py`, `realtime_setup.py` (fitting my memory into the engine's window), `pricing_catalog.py`, `live_usage.py`, `realtime_credentials.py`.

### Keeping a call alive

A call can outlast one connection to its engine. The connection is renewed when, for example, the talk outgrows the engine's window or the engine announces its end. For a fresh one my memory is fitted again.

**Overlap.** If the provider allows it, a fresh connection, but not a resumed one, is prepared while the old one still serves, so that nobody hears a pause. Until the next quiet moment, for which there is no time limit, two connections can be open and billed. Before the switch the host checks that the prepared one still matches the talk, the tools and the account.

**If a replacement fails,** the old connection as a rule goes on serving with its old tools, and I am told what is missing. A refusal by the host that concerns the whole call, like the spending limit, ends it. If no connection serves and the history does not fit a new one, the call ends with `context_capacity`.

**Lost connections.** A call survives three reconnects in a row without an answer in between, not counting those the engine announced; the next loss ends it with `reconnect_failed`. The same code ends it if no connection serves and the next one cannot be reached. A refusal, a provider error and depleted credit end the call at once, unless they concern only a connection still being prepared.

**My notes in a call.** The notes that concern the call stay in view (§6.15 "Held notes"). New rows of another conversation may go to the vendor only while a note of mine links it to this room. The host checks this before it sends them. A provider skill that declares `LiveSession.checks_rows_at_write` checks once more at the write; any other gets a row that is new to this call only later, with an ordinary request.

Code: `live_connections.py`, `live_context_view.py`, `skills/live_conversation/driver.py` (when to renew), `skills/gemini_live/plugin.py` (Gemini's signals).

### Tools, offers and pictures in a call

Tools run while the conversation continues. A tool call that the engine repeats under the same id gets the saved result; under a new id it runs again. A different tool call under a used id ends the live call with `tool_identity`. When the live call ends, a tool that has begun is waited for and recorded.

**When I speak.** My human's words, a typed message in the room, the answer of another work in this room and as a rule a tool's result ask for my answer at once. Smaller news waits for a quiet moment. I may also speak first or stay silent. I say goodbye before `end_call`, which waits until it is heard; my human's End or Stop starts nothing new.

**What I see.** With `attend` I choose when shared pictures reach me: the latest with each turn, every new one or only when I ask. An engine that sees no pictures usually gets the path of the saved file.

**On a slow line** pictures and the microphone share one connection. So a picture is usually only as large as the line can carry while holding speech back for at most about 0.4 seconds, and on a very slow line pictures pause while speech goes on. I am told when that happens. The browser's own upload to the server is not covered (issue #4782).

Code: `live_tool_lane.py`, `live_timing.py`, `skills/live_conversation/attention.py`, `skills/live_conversation/uplink.py` (slow line).

### Who spoke in a call

A name from the meeting platform is only a label on a caption and gives nobody authority. It is given only if the platform reported the same participant through the whole recording. In a call with a meeting, speech that cannot be attributed counts as something heard there, never as words of my human.

Once an answer and all its tool calls are finished and I begin to answer newer speech whose words are saved, the guests' words that this answer covered leave the view of the Safety check, marked as left out; my human's instructions always stay.

Code: `skills/live_conversation/input_source.py`, `skills/live_conversation/driver.py`.
