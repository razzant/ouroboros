# 6.14 Agent Core — What I Can Read

How I read records (`query_data`), folders, the web and pictures.

The words used here are explained in §10 "Words used here". Which tools I have, how a call runs and which files I may touch is covered in §6.1, and how a video, an audio file or a PDF reaches a model in §6.2.

### Reading runtime records

**What `query_data` reads.** It reads records of the running system by name and never by a path: JSON documents, JSONL logs, SQL over task facts, money and the index of evidence packs, and evidence blobs by their SHA-256 (`ouroboros/tools/query_data.py`). A task can have a data folder of its own, so every answer says whose copy it read in `source.plane`: `caller`, `child` for a named helper, `canonical` for the installation, or `native_pin` for the data root that a review gave its reviewer. That root is not always a copy, because some reviews name the live data itself.

**Where each record is read.** The queue files and the money ledger come from the installation, since a task's own folder holds neither. Logs, the SQL over task facts (`db=current`) and the packs come from the caller's own folder. So a helper with its own folder gets `not_found` or `no_packs` there and reads tasks with `kind=task_result`. `child_task_id` selects a task below the caller and its folder instead; a task outside the tree is refused. For a log, `plane=canonical` selects the installation's. Task documents, review records, skill state and the kept final record of a delegated run always come from the installation. `storage`, `knowledge_history`, `update_letter` and `update_material` exist only there and refuse a `child_task_id`.

Except for the records that always come from the installation, a file outside the selected folder needs the read right that the caller already has for exactly that file. The same holds for each archived segment of a log and for each blob. A blob is looked for in the caller's folder first, and in the installation only if it is proven missing there. A refusal, a damaged copy and a folder that is busy end the read, and none of them goes on to the next copy.

**How much one call reads.** One call reads at most 8 MiB, shared by all its `ids`, and neither `select` nor `max_bytes` raises that, because `select` narrows the answer only after the record was read. A positive `tail` is the way into a larger log: it takes the newest rows that fit, goes on into archived segments and names what it left out (`source.rotation`, `scan_truncated`). `tail=0` reads the live file from its start and opens no archive. `knowledge_history` scans up to 256 MiB and leaves the texts of the notes out. The shared queue is the one exception: its file stores repeated values once, and with `select` only the file must fit, without it the whole expansion.

An answer over `max_bytes` (65,536 by default) returns its beginning and a `cut` that says how much is missing and how to get it. A log read for one id returns its newest whole rows, and SQL stops taking rows and says `truncated`. `save_as` stores the whole value as a file of the task with its size and hash. A name that already holds other bytes makes the whole call fail, so take a fresh one. `reconstructed: true` marks an answer that the host built and that no stored file holds in these bytes. An answer that is too large for my context is first saved whole as a source; what `max_bytes` had left out is not in that copy.

**SQL runs in a process of its own** (`ouroboros/query_data_sql.py`), because some SQLite functions cannot be interrupted, and the host ends that process in every case. `timeout_sec` is 1 second by default and 10 at most, and starting the process has 5 seconds of its own. Writers of tasks wait 10 seconds for the lock that such a read holds, so a direct read of the task store that asks for more than 5 is refused. A longer one needs `snapshot=true`, which queries a checked temporary copy and holds the lock only while it is made. A failed copy never falls back to the live store.

Only a spent time budget is called `deadline`, and a lock that stays busy until then counts as that. Everything else has a name of its own: `query_failed`, `memory_limit` (SQLite gets 128 MiB), `executor_failed`, `bindings_unavailable`, `evidence_unavailable`. `db=packs` never rebuilds its index; a missing or unfit one answers `evidence_unavailable` until maintenance has rebuilt it, and `no_packs` means that the folder holds no pack at all. Damage that only a check of the whole file would find goes unnoticed.

### Listing folders

`list_files` with `depth` above 1 or with `include` walks a tree. If anything was left out, it sets `complete: false` and names each gap: a limit, a folder at the last depth, a symbolic link, an unreadable or protected folder, entries that the rules hide. A folder that is deleted during the walk can be missing without a word. A walk looks at 2,000 entries by default and 20,000 at most, goes 20 levels deep and returns 500 names unless the call says otherwise. An ordinary listing of one level is a plain list, with a last line when it was cut.

Under `active_workspace`, `system_repo` and `skill_payload` the walk does not open folders with the names of generated or foreign code, among them `.git`, `node_modules`, `build`, `dist`, `venv` and `assets`, and names each as a gap. Such a folder is listed by asking for it directly. Under every other root, my human's files included, folders with these names are walked like any other, because they can hold documents. `read_file` on a folder returns no listing. It answers with `NOT_FOUND` and the one `list_files` call that lists it, and this does not count as a failed tool.

### Web access mechanisms (three distinct paths — do not conflate)

When I report a finding from the web, I say which of the three ways it came. No code checks that.

| | Native search | The tool `web_search` | The browser |
|---|---|---|---|
| What it is | a server tool of OpenRouter, `openrouter:web_search`, that the host adds to my own request | a tool that sends a query to a search source in a call of its own | `browse_page` and `browser_action`, a browser on this computer |
| Who reads the pages | the model that is answering at that moment | the source's own model, or only a list of hits from DDGS and DeepSeek | my own model, from the tool result; for a screenshot given to `analyze_screenshot` a vision model |
| Who fetches them | OpenRouter; this computer sees only the citations | the source | this computer |
| What is recorded | up to 20 cited pages in `web_search_sources` of the call's `llm_usage` row, and counts under `retrieval`; never the query | a row in `tools.jsonl` with the query, and for OpenAI, OpenRouter and Anthropic an `llm_usage` row of its own (`source: web_search`) | a row in `tools.jsonl` with the arguments and the address of the whole result |
| What switches it | `OUROBOROS_MAIN_WEB_SEARCH`, off by default, on OpenRouter routes only | Source and Model in Settings | nothing; the build must be installed |

A task that sets the web or the network to false stops all three. One that disables only the tool `web_search` still has native search.

**Which source answers `web_search`** (`ouroboros/search_routes.py`). On Auto the host tries OpenAI, OpenRouter, Anthropic and DDGS in this order, leaves out a source without its key or package and sends each its recommended model. A saved Model narrows this to the sources that can send it, with DDGS last. An old saved id without a prefix is not applied to a chosen Anthropic source and is named in `ignored_legacy_model`. A Source that my human names is the only one used, and DeepSeek or a skill is reached only that way. A named connection is used only when the saved Model or the call names it, as in `openai@work::gpt-5.5`. If the call names a model, only sources that send exactly this model are tried, and no other model replaces it.

My context shows the route before a call (`web_search_route`), with the cause if a source cannot be used, such as `no_credentials` or `package_missing`. After a failure Auto goes on to the next source, but it stops at an unknown outcome, because the query may have been paid for. The result lists what was tried in `legs_tried` and `backend_errors`, at its end, so a long answer pushes them out of the preview in the log; the whole result is at `result_ref`.

**A skill as the source** is written `plugin:<skill>` (`ouroboros/search_sources.py`). My human confirms its exact recipient once, and a new release or a new address needs a new confirmation (`OUROBOROS_WEBSEARCH_APPROVAL`). The adapter is in no list of tools; only `web_search` finds it and runs it through the ordinary tool runner, so grants, Safety, Pause and Stop apply. The host checks before the start and again after Safety that the skill is on, its settings are granted and the recipient is the confirmed one. The adapter must read the address and the key once, before it hands the work to another thread, because a later read could see settings that nobody confirmed. The host does not see what it then sends, so the skill's review checks in the code that exactly these values are used for the send.

If a check fails first, the answer says that the source did not get the query (`source_needs_confirmation`, `source_unavailable`). If the adapter was started and gave no readable answer, the outcome is unknown. In no case is the query repeated or sent to another source. The row in `tools.jsonl` says whether the adapter was started (`physical_dispatch`) and which release it was.

**The browser** (`ouroboros/browser_policy.py` holds its limits) is run by Playwright with the build of Chromium that `chromium_runtime.py` names, and with Playwright's own WebKit. If that Chromium is missing or cannot run in its sandbox, the call is refused, and no other build is started instead. A screenshot by `browse_page` enters my conversation. One by `browser_action` does not, nor does any by a helper (except an acting one in Cyber Pro), and `analyze_screenshot` must look at it. The answer to a `fill` never repeats the typed text.

A helper's browser may open public pages, local files and pages served on this computer. The host refuses it the addresses of cloud metadata, reserved and oddly spelled addresses, and my own control services. A private network address needs its exact origin in the task's `resource_policy.allowed_origins`. A top-level task may name such origins when it starts a helper, and a helper can pass on only what it has. Every redirect and every request of a page is checked. If a redirect leads to a forbidden address, the request has already gone out, and only its content is withheld. An acting helper may run JavaScript on the page it has open, a read-only one may not. My own browser is refused only cloud metadata and owner controls, and in Cyber Pro nothing. An acting helper has the same freedom there, while a read-only one keeps every limit. The codes are `BROWSER_LOCAL_READONLY_BLOCKED` for a forbidden address or script, `RESOURCE_POLICY_BLOCKED` for a private address without a grant, `BROWSER_POLICY_UNAVAILABLE` for a name that did not resolve and `BROWSER_ORIGIN_NOT_GRANTED` for a grant that the caller does not have.

How context is fitted and cached is covered in §6.6.

### Vision and local image evidence

**How a picture gets into my conversation.** `view_image` attaches a local picture, and so do the results of a skill that names one in `auto_attach_image` and of an MCP server. A relative path is looked up in the task's active workspace and never in the folder where my process runs, because a file of the same name there would answer for it. The pictures that my human sends come as pixels, at most five for each message and up to 8 MiB each. The others stay files that the message names, and a video, an audio or a PDF comes as a reference. If `view_image` fails, it says why. One gap remains: when a skill's picture cannot be attached, the result does not say so, and only the trace of the call names the cause.

**Old pictures become notes,** with the caption and the path for `view_image`. Above 25 live pictures Max keeps the newest 10, above 10 Low keeps 5, and above 4 Nano keeps 2 (`image_eviction` in `logs/events.jsonl`). Pictures always follow the answers of the whole batch of calls, or a provider would reject the order.

**Whether the pixels are sent** `ouroboros/vision_routing.py` decides for every send, by `OUROBOROS_IMAGE_INPUT_MODE`:

- **Auto** sends them unless the route's own catalog says that the model takes no images; then a caption or a note stands in.
- **Inline** sends them even then.
- **Caption** sends a caption or a note.
- **Off** sends a note and asks no vision model.

The host believes only a statement in the catalog of the route itself, read within the last 24 hours for exactly this provider, address and key; OpenRouter's public list holds for every key, and a subscription answers from its account's catalog. Whatever is not known counts as yes, because one refusal or a model's name proves nothing. For a video, an audio or a PDF it is the other way round: only a fresh yes lets the original in. A list that Settings reads for unsaved values records nothing, or a key that was only tried would decide what the saved one can do. A new list replaces the old one whole.

If a provider refuses a request with pictures (400, 404, 415, 422 or a lasting server error), the host repeats the round once with a caption or a note, and that picture stays out of this route for the rest of the task (`image_refusal_retry`). A refusal about access, money, policy or length and an unknown outcome are not repeated.

**Limits and changes** (`ouroboros/image_preparation.py`, `ouroboros/vision_image_limits.py`). A picture is converted only if its format or a known limit requires it: 8 MiB for an attached picture, 20 MiB for a file that I open, 6 MiB for the copy that an image tool sends. A direct Anthropic call takes 7.5 MB and 8,000 pixels a side, or 2,000 with more than 20 images; Claude Code through the engine takes the newest 20 pictures of up to 5 MiB. Only the copy that is sent is fitted, and the original is not touched. The result says when a picture was converted or could be read only in part. A picture that cannot be used is refused with `IMAGE_UNDECODABLE`, `IMAGE_FORMAT_UNSUPPORTED`, `VLM_IMAGE_TOO_LARGE` or `IMAGE_MEMORY_LIMIT` and the address of the original.

**The image tools** `vlm_query` and `analyze_screenshot` refuse if they have no pixels to send (`VLM_NO_IMAGE_PIXELS`, `VLM_NO_VISION_MODEL`, `VLM_NO_MODEL`), because an answer without the picture would be invented. My own round goes on in that case with a caption or a note. A blank Vision setting follows Main. For a picture I take the first of my current model, Main, Light and the fallbacks that is known to take images, else the first that is unknown. A Vision model that my human set or that the call names is asked even if the catalog says no. If the one from Settings cannot be used at all, the others are tried; a model named in the call has no substitute.

These tools run in a process that the host can end (`ouroboros/tools/vision_process.py`), and near the task's deadline nothing new is sent. An answer that is on its way is still awaited, for a limited time. If a subscription call is still open then, its outcome is unknown (`vlm_child_unsettled`). A Stop, a Pause or a change of the model interrupts my work and is never reported as a failure of the tool.
