# Local server reasoning fixtures

| File | Server, model | How obtained |
|---|---|---|
| `llama-b12421-qwen35-9b-think-tool-call.json` | llama.cpp b12421-75fd7f9ec, `--reasoning-format none`, Qwen3.5-9B Q8_0, thinking on | Real streamed `POST /v1/chat/completions` reply on the project stand (pair 00472, series b6-raw-file, 2026-11-16), its SSE deltas joined into one message; `source_sha256` is the raw stream's. Only the stand's absolute folder was replaced by `/stand` |
| `llama-b12421-qwen35-9b-think-text-answer.json` | the same server and model | Real streamed reply with a leading `<think>` and a text answer, no tool calls (pair 00045, series s2-1, 2026-11-17), deltas joined the same way; it holds no local paths |
| `llama-b12421-qwen35-9b-chat-template.jinja` | the same server and model | The `chat_template` field of that server's `GET /props` (2026-11-15), byte-equal to the GGUF's own template (SHA-256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`) |
| `llama-cpp-mistral-small-3.2-chat-template.jinja` | Mistral Small 3.2 24B Instruct 2506, as llama.cpp tests it | llama.cpp's own copy, `models/templates/Mistral-Small-3.2-24B-Instruct-2506.jinja` at commit `918fe468dbaae80bcdaf975c1b368023f2578ead` (2026-11-29), unchanged (SHA-256 `5b8f31f11198696548d544dbe424a3c1ef244d00a475f4e1bffb351fda085608`): a template that refuses any turn order but alternating user and assistant after the system message |
