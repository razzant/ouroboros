# 12. Host Service, Companion Processes, and Chat IDs

Skills' own processes (companions) reach me through the Host Service, a second server on this computer alone. A number names the one chat a message goes to: Main, a Project, an outside conversation, a chat between agents or the hidden one.

### Host Service boundary

A skill's process calls the Host Service with a token of its own (routes: §4). At each request the host checks that the skill is switched on, that its present files may run (§13) and that it has the needed **grant**, my human's permission. The token counts only for the files it was issued for and holds none of my human's secrets.

**Whose words.** The host never takes a skill's notice, a program's note, a quoted or a forwarded text for my human's own words. What they forward from their private Telegram chat is still their act: it wakes me, asks for a reply and reaches the work under way, under a line that names its writer; it gives no order, permission, limit or card answer, and a command in it stays text, except Panic. An earlier message of their own, when Telegram names its account, is marked as theirs: I answer it or act on it as on any message of theirs, but it permits nothing. A reviewed skill that carries my human's own messages, such as the Telegram bridge, may deliver their words and commands. For commands I record exactly one outside account, in one chat, as theirs (for places: §12.1), and an outside slash command runs only from there. If none is recorded, the first sender of a command other than Panic that the skill lets through becomes it and must send the command again; for Telegram, pairing decides who gets that far (§13.1). While certainly none is recorded, a Panic is taken from any sender whose number and chat number are above zero.

**Notices** start no turn of mine. `/notify` goes to the chat in `owner_chat_id`, else to Main, and the Telegram bridge shows it on the phone. `/project-notice` goes to one open Project or, if asked, to Main, and stays inside the app. If the Project is closed or unknown, the notice is refused and never moved to Main.

**Sign-ins.** A skill gets access tokens for its own sign-ins only (§13). For a scheduled read it gets a token that serves only sign-ins and ends with the read; if the account or its rights have changed, the schedule must be set up again.

Code: `gateway/host_service.py`, `skill_token.py`, `gateway/host_notify.py`, `gateway/host_project_notice.py`, `gateway/host_sign_in.py`, `gateway/agent_note.py`, `supervisor/state.py` (my human's account).

### Operation correlation

A skill can give its message an id. The same message sent again under that id in that chat joins the first; other content under it gets 409. The `operation_ref` in the reply lets the skill ask about the message or cancel it, even after the connection broke. The code `not_accepted` means that nothing was written or started, so the message or Panic may be sent again; after `panic_unconfirmed` it must not: I stop all the same.

If I crash after a message was handed to me and neither work nor answer is found, the message reads `lost`. The skill must not send it again, because its work may already have acted. A cancel stops the work the message started, with its helpers, and `unresolved` means that their end is not certain; a message I have not begun cannot be cancelled and is still handled.

A connector, or an unmodified skill that came with the app, may answer a tool call from Main or an open Project later (`POST /late_result`), if the tool declares `late_result: true`. The answer goes to the root of the work that asked. If that has ended normally, it starts one turn that can only answer or stay silent; after a Stop, a failure, an expiry or the closing of the Project it starts nothing and is at most saved in the room. Desktop grants recheck task revisions without loading operation histories.

Code: `supervisor/message_ingress.py`, `extension_late_result.py`, `gateway/host_late_result.py`.

### Companion processes

A **companion** is a long-running process that a skill declares. Only the server starts and stops companions, not each worker. A skill switched on during a task works in that task, its companion perhaps later.

A companion ends with its children when its skill is switched off or unloaded, when the server ends and on Panic. An ordinary stop usually leaves running what the companion put in a session of its own, such as my human's browser. After a crash of the server, the next one first ends the companions it can prove the last one left. If another program holds a declared port, the companion does not start; the skill's card names it.

Code: `extension_companion.py`, `extension_reconcile_queue.py`.

### Chat-id delivery

| Number | Destination |
|---|---|
| `1` | Main |
| `0` (`HIDDEN_CHAT_ID`) | Hidden: Skill Review outside a task, and work started without a Project by the API or command line |
| A Project's number | Its room, found in the registry, not by the size of the number |
| A place's number | One outside conversation, computed from its address |
| Below zero | Messages between agents, which no view for people shows |
| `None` | No destination: nothing is sent |

Code must test a destination for `None` and never for zero or empty, or hidden notices would go to Main; a lookup of a Project answers `0` for none. `/api/chat/history` returns Main's for `0`; my `chat_history` can search `0`. Work of a Project and its helpers report in its room.

Code: `contracts/chat_id_policy.py`.

### What I expect of a connector

- It reports every event except what I sent through it, and does not judge: what it leaves out is lost to me.
- It cannot make an account my human's, and it must mark each sender whom the service does not confirm, because an unmarked one counts as confirmed.
- It sends what I chose, once, and only while the place still allows it. If it does not know whether a message went out, it reports that and does not send again.

§12.1 says how places work, CREATING_SKILLS "Places and focus transport ingress" gives the formats.
