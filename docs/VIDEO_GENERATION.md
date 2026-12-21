# Generating a video from text

Ask for a clip in the task, for example: “Make two four-second vertical
takes of a paper boat sailing across a puddle, at 720p. Use the OpenRouter
connection and keep both files here.” Each take can incur a charge. The
task can place the authorized orders without a confirmation card for each.
Attaching or watching a video never places an order.

## Choose a route before ordering

`list_video_models()` shows the connected sources and evidence for their
text-to-video models. Pass `model` to inspect a particular qualified name.
For a named connection the spelling is `source@name::model`. The selection
belongs to this call; it neither follows Main nor changes any setting.

* **OpenRouter:** the public [video catalog](https://openrouter.ai/api/v1/videos/models)
  supplies format choices and pricing units. Discovery sends no key or
  prompt. The catalog describes a representative endpoint. A particular
  account, region or provider can have different availability and prices.
  Video requires temporary storage, so a zero-retention requirement rules
  out this API. Each order uses the connection's routing policy and the
  standing and task preferences for the selected route. Unsupported routing
  constraints prevent submission.
* **Direct Gemini:** use an existing OpenAI-compatible connection to
  `https://generativelanguage.googleapis.com/v1beta/openai`. The generation
  transport uses Google's [Interactions API](https://aistudio.google.com/docs/omni)
  and that connection's key. `gemini-omni-1.2-flash` supports 3–15 seconds,
  16:9 or 9:16 and 360p, 720p, 1080p or 4k. Google stores the interaction
  for retrieval (paid default [55 days](https://aistudio.google.com/docs/interactions-overview),
  configurable). Download the output promptly; the file can expire sooner.
  The foreground request can time out before returning an ID, leaving a
  potentially billable order that the tool cannot collect.

These contracts were checked against provider documentation on 2026-12-20.
Discovery does not probe the account's access or remaining quota. A caller
may explicitly choose an unfamiliar ID on a supported connection; the
provider validates the model and parameters. Long and high-resolution clips
can exceed the host's **50 MiB** collection limit even if generation succeeds.

## Make and recover a take

```python
generate_video(prompt="A paper boat sails across a rain puddle.",
               model="openrouter::google/veo-3.1", duration=4,
               resolution="720p", aspect_ratio="9:16")
```

Use a positive integer duration in seconds. Omit `generate_audio` unless
the OpenRouter endpoint supports switching sound. The input is text only.
The host never submits the conversation, an attachment, a callback URL or
another job as input. An intentional second call with the same arguments
places a **new** order with a distinct `request_id`.

The tool waits within its deadline. `wait_sec=0` skips the polling wait.
A pending result means the provider has accepted the order. Once an order
may have left the machine, use recovery rather than generating again:

1. If a timeout left no `request_id`, call `recover_video()` to list this
   task's attempts. Pass `next_after_request_id` as `after_request_id` for
   older entries. A late worker can still record a receipt after the timeout.
2. Call `recover_video(request_id=...)` with the **host attempt ID**.
   With a retained provider ID and valid locator, the tool can check and
   download that job by GET. OpenRouter HTTP 202 with the exact job and
   polling URL keeps the order recoverable even if the status is absent.
   If the polling URL is missing or incompatible, check provider activity
   before considering any new order.
   If no job receipt or explicit refusal survives, the outcome stays unknown. Recovery
   never sends a second creation request. Stopping the local wait cannot
   cancel an order already accepted by the provider. Once a usable output
   address is saved, interrupted downloads can use it independently of price.
3. Collect before the **ordering task ends**, including when a helper orders
   the clip. A parent can receive a helper's saved files, but cannot collect
   an unfinished order. Keep the original connection and key available. A changed
   key can leave the job out of reach. The same task can reopen a verified
   local file without contacting the provider. Other tasks cannot claim the
   order by supplying its number. For a project task interrupted by a model
   quota limit, an outstanding take blocks manual Continue. A terminal
   recovery for that exact attempt resolves the outstanding operation.

Success returns an immutable MP4 task artifact with its path, size and
SHA-256. Use `send_video` separately for delivery. Discovery requires
network permission, as do both generation and recovery. Read-only helpers
and Observe can discover; acting helpers recover their own orders. Presence
turns in connected places follow the selected autonomy level. Act and Full
can order under ordinary Safety, network and budget checks. If a retained
task has a capability ceiling, it must also allow the requested tool.

## Cost of a take

One creation enters the [usage ledger](USAGE_STORE.md) under the task's
ordinary budget limits. The limits count known spend at admission. Pending
jobs and missing prices can leave additional charges outstanding. A paid
job can fail or its download can expire. Recovery records the bill even if
the clip could not be saved.

OpenRouter's [video API](https://openrouter.ai/docs/api_reference/videos)
reports USD in `usage.cost`. A confirmed refusal to create a job costs $0;
a timeout or a failed rendering job can still leave a charge. Catalog SKU
rates use dollars, or cents where the key says `cents`. They can exclude
an upstream minimum. If a job uses your own provider key (BYOK), the
gateway fee and upstream amount together make up the bill. A bare amount
without evidence of its billing mode may be only a fee; its total stays unknown. Use
`recover_video(request_id=..., refresh_price=True)` to ask OpenRouter for
a missing price, even after saving the file. The first retained outcome
and its first complete bill govern settlement. If the task ends after
keeping the bill but before recording the charge, maintenance can settle
from the retained receipt without contacting the provider. This includes
a complete bill supplied with a failed create, even without a job ID.

Direct Gemini reports usage in tokens; see [Google pricing](https://aistudio.google.com/docs/pricing).
The dollar amount stays unknown, including on a direct Gemini refusal.
