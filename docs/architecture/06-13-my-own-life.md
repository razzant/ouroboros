# 6.13 Agent Core — My Own Life

I wake (`set_next_wakeup`), improve my code (`toggle_evolution`) and ask for restarts (`request_restart`).

### Background consciousness and Evolution

**A wake** is an ordinary turn of Main that nobody typed, with Main's prompt, memory and tools. I read what has happened since the last wake, think, perhaps start work or write to my human, and end, often in silence. Silence is refused while my human waits for a reply.

**When the next one comes.** One interval after the last one ended. I choose the interval with `set_next_wakeup`, else it is 3,300 seconds; the host keeps it at `OUROBOROS_BG_WAKEUP_MIN` or more and at most `OUROBOROS_BG_WAKEUP_MAX`, if set. Messages, finished tasks and an available update do not bring a wake forward; they wait for it as facts. After a failed wake the interval doubles, as a rule up to four hours. A wake that is paused or waits holds back the next one. If no wake came, `toggle_consciousness(action='status')` shows the next time and the last skip.

**What it reads:** among other things my closing note of the previous wake, the notes I marked for every wake, new events with their author, open question cards, and works that failed and that nobody has taken up. What a wake was shown counts as seen even if the wake fails later, except at a spending limit.

**Switching it off.** Off tells my wake, the turns in outside chats and all work of my own with its helpers to stop, but not work that rests on cited words of my human. I may lift only a stop that I placed with `toggle_consciousness`. A stop by my human, by Panic or of unknown origin stays until my human's Start. A Stop that could not be saved holds only until a Start or a restart of the server.

Code: `consciousness.py` and `consciousness_clock.py` (the clock), `consciousness_wake.py`, `consciousness_observation_views.py` and `consciousness_standing.py` (what a wake reads), `prompts/CONSCIOUSNESS.md`, `context_input_selection.py` (a wake that does not fit), `safety_evidence.py` (what Safety reads of it), `update_letter.py`.

### What my own life may do and spend

What a wake or a turn in an outside chat starts is work of my own, helpers included, and never counts as my human's word. The exception is a root started on words or a card choice of my human that I cite and the host verifies: that is their work, bound by no level and not charged to my allowance.

**My human chooses one of three levels:**

- **Observe** (on the screen Advises) researches and keeps notes. It writes files only into its own scratch and results and starts only read-only helpers and runs.
- **Act** (Acts), the default, also starts work and acts in outside chats. It may not switch Evolution or the clock, ask for a Restart or change settings.
- **Full** (Changes itself) withholds no tool.

Below Full my own work runs in Light mode, even in a Cyber Pro installation: it may not change my repository, my data except memory, my settings or the permissions of skills. A command that does so without showing it in its text is not stopped. In Act it may change a skill's own files. A withheld tool stays in the list and is refused at the call, because my prompt must begin like that of my human's turns for both to share one cache.

Any task may read the schedules, and only a root may change them; a turn in an outside chat, or work for one, sees only the follow-ups of that place and may only withdraw them.

**The allowance** covers what my own life spent in the last 24 hours, helpers included. Zero lets nothing of my own start, even on free models; what runs goes on. If the ledger cannot be read, nothing of my own starts. The queue has `OUROBOROS_CONSCIOUSNESS_MAX_TASKS` places for new roots of my own; wakes take none. A wake that itself reaches the allowance or the total budget as a rule ends as Stopped. If a helper reached the allowance first, or the wake reached the limit for one task, the wake pauses. While the monthly limit is reached no wake on a paid model starts, and the next try comes at the latest when the month starts over. Changed settings do not resume a paused wake; a Resume does, my human's or mine. If the allowance caused the pause, only my human's Resume helps, once the allowance has room again.

Code: `consciousness_authority.py` (the levels), `consciousness_allowance.py`, `consciousness_hold.py` (the end at a limit), `tools/followup.py` (schedules).

### Asking for a restart

`request_restart` only asks. If the answer begins with "Restart requested.", new independent work is held, but the restart may still be refused. If it is `RESTART_UNCONFIRMED`, I must not even claim that work is held. My wakes and Evolution wait too, while my human's messages and outside chats start as usual.

Once the task that asked has ended, a message of my human is as a rule saved ("Saved for execution after Restart.") and runs once after the start. The supervisor waits for running tasks up to `OUROBOROS_RESTART_DRAIN_MAX_SEC`, but not for turns in outside chats. Then what has a saved state as a rule goes on after the start, and other work ends as interrupted (§9).

The request is dropped and held work starts if the server refuses ("Restart skipped: …"), for example because the checkout has local changes that could be lost. The same happens if the task that asked fails or is stopped, unless it is a cycle of Evolution whose commit still waits to run. After an unexpected error while the checkout is switched or the workers are stopped, new work waits until somebody restarts the server.

Code: `server_restart.py`.

### Evolution

A cycle starts only in an active campaign, with nothing queued or paused and no other tasks except conversations and wakes. Light and installed Python packages have no cycles.

**One cycle** is an ordinary task with the usual tests, review and limits. It takes the smallest sufficient means, from a setting or an external skill to the core: at most one reviewed commit, then one request for a restart. Ending without a commit is by itself neither failure nor success. Each step needs its claim: the campaign still names this cycle, and no Stop stands. A commit counts as taken into my body only when a later start runs it. It is pushed only if a full run of its tests is green, one from a copy of my body not before a start adopts it. With `OUROBOROS_EVOLUTION_AUTO_RESTART=false` one made in the running checkout waits for my human's Restart, one in a copy for a later task that takes it up (`prepare_self_change(resume=…)`) and calls `request_restart(adopt_commit=<sha>)`.

**Cleaning up.** After a cycle in the running checkout that landed nothing or was stopped, the host as a rule stashes uncommitted work, others' edits included, and keeps commits on a branch `evolution-leftover-…`. The card names the way back. After a Panic nothing is cleaned up.

**A proposal after a task.** If my human turned on `OUROBOROS_POST_TASK_EVOLUTION`, a chooser, one model call, may then propose one improvement. It sees the saved campaign, the last check of the official version, and past cycles with code, goal, judge and reviews apart. A yes as a rule becomes a campaign of one cycle. It is not asked, for example, after helpers, outside chats, wakes below Full and most work in Projects.

**Stopping it.** My human stops Evolution with `/evolve off` or Stop campaign; this ends every queued or running cycle and drops a waiting proposal. After their stop or a Panic only they can start it again; I may lift a stop that I placed with `toggle_evolution`, whose `OK` means only that my request is queued. A paused campaign that my own life began becomes my human's when they restart it, free of the levels and the allowance above. The host pauses a campaign and keeps it, for example in Light or after a refused restart. Failed cycles never stop it.

Code: `supervisor/evolution_lifecycle.py` (the campaign, `state/evolution_campaign.json`), `post_task_evolution.py` (the chooser), `evolution_checkpoints.py` (past cycles).
