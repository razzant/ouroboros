# 6.16 Agent Core — Special Routes

Special rules for my calls: my human's servers, Kimi, Z.ai, Hopscotch, proxies.

### My human's own server: one line for everybody

A local engine shares one computer among all its callers, so calls to one server address wait in one line. One runs at a time unless my human sets another number in `OUROBOROS_MODEL_MAX_CONCURRENCY`; zero removes the line. The built-in model always counts as such an engine, a server at a private or tailnet address only on evidence that it runs the model itself. For any other API route only a set number makes a line, one for each account and model.

**My human goes first.** A call for a direct answer to a person goes before every background call; separate tasks, work after an answer and turns of outside chats count as background. If the engine is full, the host cuts background calls, the latest first, drops what they had written and sends each again behind that call if its caller still waits (`llm_call_yielded` in `logs/events.jsonl`). A cut call is free on the built-in model; elsewhere its price stays unknown. A request that may leave only once is never cut. Behind a proxy the host cannot cut a call, so there is no line by default. If a server computes on after the cut, my human's call waits inside it and the background call runs twice.

Code: `model_concurrency.py`, `local_model_server.py`, `llm_probe.py` and `local_model_probe.py` (the Tests), `tools/vision_process.py`.

### Local servers: what they can reuse

A model with recurrent layers, such as Qwen3.5, cannot go back to an earlier place in a prompt; a server resumes it only from a saved state, as a rule where a user message starts. So the host sends the changing part of my context, my notice, as several user messages, the pages. The next turn can then read only what is new. Where pages cannot be used, as in a small window or on a route that refuses two user messages in a row, the notice goes as one message; a gateway's model with `claude` in its name gets it in the system message. Code that reads a sent request finds the pages by the record `local_notice`, never by their headers.

The built-in server keeps at most three such states, in memory only, up to `OUROBOROS_LOCAL_CACHE_MAX_MIB` (0 switches them off). If a chat with another system text comes between, it drops them, and my next turn is read whole; when memory runs short, it keeps fewer. `GET /extras/cache_stats` shows what was reused.

Code: `local_request_pages.py`, `local_model_checkpoints.py`.

### Counting a request on the built-in model

Just before a send the server counts the whole request with the model's own template, and a request that does not fit is refused, never cut silently. A fresh start in Nano first tries shorter forms (§6.12 "How tokens are counted"). If no count can be had, the estimate decides, and such a start gets at most the headings of DESIGN. Saved counts hold hashes and numbers, never text of a prompt.

Code: `local_index_form.py`, `llm_local.py`.

### What Kimi, Z.ai and Hopscotch need

- **Kimi** knows the efforts `low`, `high` and `max`. The host never sends `none` where the effort can be set, because Kimi may refuse it or answer with another model. For a model that `kimi_code.py` or `kimi_payg.py` lists, no repair drops or changes the level: without one K3 on the Open Platform runs at `max`.
- **Z.ai's own API** gets its earlier reasoning back only on the connection, key and model that wrote it. If it refuses the field before any work, the request goes once more without it. A streamed reply with tool calls counts only after `[DONE]`. If a reply ends with an error such as `network_error`, none of its calls runs, and the host as a rule still reads to the end to record a late bill.
- **Hopscotch** is a gateway with a key of its own. Its two GLM models get no cache marks, and `medium` is sent as `high`; for the other models a mark of an hour becomes one of five minutes, because the gateway refused the hour.

Code: `kimi_code.py`, `kimi_payg.py`, `zai_chat.py`, `hopscotch.py`, `request_wire_recovery.py`.

### Proxies and certificates

Calls to a model over an API go through the proxy that the environment names or, if it has no proxy variable, not even `NO_PROXY`, the computer's settings; loopback, live voice and the exceptions are reached directly. A process forked on macOS knows only what the environment names, because asking the system there would kill it. The check whether a provider is back never asks a plain `http://` address through a proxy, which could answer in its place. A proxy setting blocks nothing that goes around it, so isolation must be enforced outside. SOCKS5 works for model calls, SOCKS4 as a rule does not, and Python's `urllib`, as in the update check, knows no SOCKS. If a request cannot get through a proxy, the message names at most the proxy's host and port.

Model clients trust the certificates that `SSL_CERT_FILE` names (or `SSL_CERT_DIR` when no file is set), for Anthropic's own API `REQUESTS_CA_BUNDLE`. With `OUROBOROS_EXTRA_CA_BUNDLE` they trust the standard roots plus that file and ignore those variables. First-party HTTP and SDK clients reuse one process-scoped `ssl.SSLContext` for the default roots, for `SSL_CERT_FILE` (rebuilt when the path or file metadata changes), and for each merged `OUROBOROS_EXTRA_CA_BUNDLE` file, and clear that cache after `os.fork()`. When `SSL_CERT_DIR` is set, each client gets a fresh context instead of a cached one so in-place certificate rotations inside the directory take effect immediately.

Code: `net_transport.py`, `net_tls.py`, `loopback_http.py`.
