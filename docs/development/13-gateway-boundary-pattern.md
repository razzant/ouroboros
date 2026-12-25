# Gateway Boundary Pattern

Read this before you add or change a route, a socket message, a request of the web page, an adapter to an outside service or a callback for skills. Why this boundary exists is in ARCHITECTURE §1 "Gateway Boundary v1".

### Which way calls go

**Requests come in through `ouroboros/gateway/`,** from the browser and the command line. A handler there calls the module that owns the decision and makes no rule of its own, or the same request could get different answers through different clients. Import nothing from the gateway into a core module (chapter 02 says how far the code keeps this).

**Adapters go out through `ouroboros/gateways/`** and carry no policy. They talk to the engine (Claudexor), a linked Ouroboros and image, video and search APIs. An adapter sends the request and returns the typed answer, and its caller decides what follows, or one rule would have two owners. `start_run` in `ouroboros/gateways/claudexor.py` does not keep this yet: for a request that belongs to a review thread it calls review code, which starts a turn there instead of a run. Calls to a chat model do not belong here but go through `LLMClient` (chapter 06.2, "LLM call rules").

**Every interface is a client of one published contract,** the built-in one included. Give the built-in page no private route or field, because an interface that replaces it could not see them. Reviewers judge these directions by CHECKLISTS item 11(b) and 11(e).

### Requests of the web page

**Send every HTTP request through `web/modules/api_client.js`.** Its `fetchJson` turns an HTTP refusal into an error with the status and the server's own sentence. Set `rejectOkFalse` where a route refuses with `ok: false` inside a successful response, and `requireBody` where an answer that cannot be read leaves open what happened. `apiFetch` returns the raw response to a caller that reads it itself. The main socket and a widget's event stream open connections of their own. One gap: the setup wizard still starts a local model without this file.

### A route or a socket message

**Declare it in Python, and `GET /api/contract` publishes it.** A route is mounted in `ouroboros/gateway/router.py`. In `ouroboros/gateway/endpoint_index.py` it is listed in `HTTP_ENDPOINTS` and, with the types of its request and answers, in `HTTP_SHAPES`, and it gets a row in ARCHITECTURE §4. A route served outside the router, such as sign-in, is listed in `AUTH_ENDPOINTS` instead. The door for letters from other Ouroboroses and the callbacks of Host Service are servers of their own with lists of their own, and neither belongs in this contract. A message of the main socket is listed in `WS_MESSAGE_TYPES` (`ouroboros/gateway/contracts.py`) and, with its types, in `WS_SHAPES` (`ouroboros/gateway/endpoint_index.py`); the socket of a live call has its own file, `ouroboros/gateway/call_contracts.py`. The tests compare all of this with each other and the answers of real handlers (`tests/test_gateway_parity.py`, `tests/test_client_contract_coverage.py`, `tests/test_client_contract_bindings.py`). They cannot tell whether a client does the right thing with an answer, so CHECKLISTS item 23 (`gateway_parity`) sends the reviewer to the producer and the real clients.

**Do not repeat a Python type in JSDoc.** JSDoc stays for what has no published type: the page's own views, open fields of an answer and old answers (ARCHITECTURE §11).

**Change CLIENT_CONTRACT together with the code when a client has to behave differently.** No type says in what order things happen, what an outcome means or whether a request may be repeated. If the second request after a timeout would now start a second piece of work, the types stay the same and the tests of shape stay green. So write a test of what a repeated request does, and correct `docs/CLIENT_CONTRACT.md`.

### A replaced interface and the way back

**The choice applied at the start, `ServedUI` in `ouroboros/server_web.py`, alone decides whose pages are served.** `OUROBOROS_UI_DIR` can name a folder with another interface, which may bring its own setup and sign-in page. Still only the core opens sessions (`ouroboros/server_auth.py`) and saves settings, so no page becomes a second way to do either. The built-in setup and sign-in pages use no file of that folder, because they are the way back when it is broken. A person asks for them with `?builtin=1`, since the server cannot notice a script that fails after the page was delivered (ARCHITECTURE §4; CLIENT_CONTRACT §§2–4; `tests/test_ui_serving.py`, `tests/test_server_auth.py`).

### Callbacks for skills

**Never make Host Service a general API for the owner or for tasks.** `ouroboros/gateway/host_service.py` answers the programs of reviewed skills on the loopback address, and a skill's token carries the rights of that skill, not the owner's (ARCHITECTURE §12 "Host Service boundary").

**A skill reads and stops only what its own message started.** When a skill gives its chat message a `client_message_id`, the host saves the message together with the duty to start work on it (`accept_local_message` in `supervisor/message_ingress.py`) and queues it afterwards. The same request sent again joins that work or starts what is still owed, and from then on `operation_ref` stands for the work. Every read and every stop checks that the saved message came from this skill and that the task or the direct turn names this very message as its origin. Notes in the chat about where a message went are not read. A stop is written only when the queue belongs to the data folder that was read, because another one may hold a task with the same id (ARCHITECTURE §12 "Operation correlation", also for repeats and the 409 answers; `tests/test_host_service_operation_identity.py`, `tests/test_host_service_operations.py`).

### How dialogue is stored

**A change of the storage must not change what clients read.** `tests/test_dialogue_reader_golden.py` compares history, the ends of the logs, the events of a task and what memory recalls with a recording, `tests/fixtures/dialogue_readers.json`. It ignores only the paths of the installation, the marks of files and views inside the cursors and the token of the memory snapshot. Renew the recording only when clients are meant to see something new, or it proves nothing about the storage.
