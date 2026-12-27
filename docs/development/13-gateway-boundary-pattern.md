# Gateway Boundary Pattern

Read this before you add or change a route, a socket message, a request of the web page, an adapter to an outside service or a callback for skills. Why this boundary exists is in ARCHITECTURE §1 "Gateway Boundary v1".

### Which way calls go

**Requests come in through `ouroboros/gateway/`.** A handler there calls the module that owns the decision and makes no rule of its own, or clients could get different answers. Import nothing from the gateway into a core module (chapter 02).

**Calls to outside services go out through the adapters in `ouroboros/gateways/`,** which carry no policy. An adapter returns the typed answer, and its caller decides what follows. `start_run` in `gateways/claudexor.py` does not keep this yet, and `gateways/peer.py` refuses letters to a Silent or Paused place. Calls to a chat model go through `LLMClient` instead (chapter 06.2, "LLM call rules").

**Every interface is a client of one published contract,** the built-in one included. Give the built-in page no private route or field, because another interface could not see them.

**Send every HTTP request of the page through `web/modules/api_client.js`.** Set `rejectOkFalse` where a route refuses with `ok: false` inside a successful response, and `requireBody` where an answer that cannot be read leaves open what happened.

### A route or a socket message

**Declare it in Python, and `GET /api/contract` publishes it.** Mount a route in `gateway/router.py`, list it in `HTTP_ENDPOINTS` and, with its types, in `HTTP_SHAPES` (`gateway/endpoint_index.py`), and give it a row in ARCHITECTURE §4. A route served outside the router, such as sign-in, stands in `AUTH_ENDPOINTS` instead. Routes that only Host Service or the door for letters from other Ouroboroses serves do not belong in this contract, except the two for calls. A message of the main socket stands in `WS_MESSAGE_TYPES` (`gateway/contracts.py`) and `WS_SHAPES`, one of a live call in `gateway/call_contracts.py`. Do not repeat a Python type in JSDoc.

**Change `docs/CLIENT_CONTRACT.md` together with the code when a client has to behave differently.** If a repeated request would now start a second piece of work, the types stay the same, so write a test of it.

Code: `tests/test_gateway_parity.py`, `tests/test_client_contract_coverage.py`, `tests/test_client_contract_bindings.py`.

### Replaced interfaces, skills and stored dialogue

**Keep the way back.** `OUROBOROS_UI_DIR` can name another interface's folder, and `ServedUI`, chosen at the start, alone decides whose pages are served. Only the core opens sessions and saves settings, and the built-in setup and sign-in pages use no file of that folder, because they are the way back (`?builtin=1`) when the other interface is broken (ARCHITECTURE §4).

**Never make Host Service a general API for the owner or for tasks.** It serves skills that may run, reviewed or not, and a token carries the rights of its skill, not the owner's. A skill reads and stops only what its own saved message started, but may pass on the owner's `/panic` (ARCHITECTURE §12 "Operation correlation").

**A change of the storage must not change what clients read of the dialogue.** `tests/test_dialogue_reader_golden.py` compares it with the recording `tests/fixtures/dialogue_readers.json`. Renew the recording only when clients are meant to see a change.

Code: `server_web.py`, `server_auth.py`, `gateway/host_service.py`, `supervisor/message_ingress.py`; `tests/test_ui_serving.py`, `tests/test_host_service_operations.py`.
