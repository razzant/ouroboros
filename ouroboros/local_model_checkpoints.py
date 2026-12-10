"""Partial-state checkpoints of the built-in model, so a call re-reads only what changed since the last one.

A hybrid or recurrent model (Qwen3.5: attention layers beside recurrent ones) cannot trim its memory back to an
arbitrary position: llama-cpp-python 0.3.38 then clears it and reads the whole prompt again (``Llama.generate``).
Its recurrent part can be saved and put back alone (``llama_state_seq_*_ext`` with ``PARTIAL_ONLY``) while the
attention cells of the same positions are still live. This module keeps at most three such states of the one loaded
model, each at a boundary of the chat prompt: ``H0`` where the first user message's text starts (behind the system
message and the tools), ``G`` where the reply's opening starts and, in a paged request (``local_request_pages``),
``T`` where the last user message its sender names starts (``local_model_server.TURN_START_FIELD``): the start the
model's next turn shares, so it reads only the new page and the turn's changing rest. ``Llama.generate``
(``install_hybrid_checkpoints``) puts back the deepest state that is still a prefix of the live sequence and of the prompt, reads on from there and
saves the states it passes. The prompt is the vendor's own. The reply equals a cold read in the same segments;
against the vendor's one long read its numbers differ slightly, as between two batch sizes. A state that does not
go back, a read of this layer that raises, a prompt the vendor rendered differently and a generation that is not a
chat drop the states, and the vendor serves the call as it does without them. A generation whose client has gone stops
between two batches and keeps them (``GenerationAbandoned``).

Memory: one buffer a state, written in place, and the tokens it stands behind, at most
``OUROBOROS_LOCAL_CACHE_MAX_MIB`` together at every moment in the process (160 by default, 0 turns the reuse off). The
request being served holds its own prompt's tokens beside them, a few bytes each, as the library does.
What a state replaces is freed before the new one is allocated, and a model that saves frees what the model served
before it held. Short of memory the number of states shrinks ``3 -> 2 -> 1 -> 0`` for the life of the process (three
states of a 9B, 50.25 MiB each, fit in 160 MiB), and each request keeps its most useful boundaries within it: ``T``
where its sender names one, then ``G``, then ``H0``; a request without ``T`` takes the place ``T`` held. Nothing is
written to disk, and all of it ends with the server process."""

import contextlib
import contextvars
import ctypes
import hashlib
import json
import os
import sys
import time
import weakref
from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CACHE_MAX_MIB_ENV = "OUROBOROS_LOCAL_CACHE_MAX_MIB"
DEFAULT_CACHE_MAX_MIB = 160
ROLES = ("H0", "G", "T")  # a request's boundaries, in the order it gives them up when memory is short
_PROBES = ("\u2060__ob_probe__", "\u2061__ob_probe_alt__")  # two first characters: a content starts with one at most
_CACHE_ATTRIBUTE = "_ouroboros_checkpoints"
_NO_STATS = {"id": None, "cache_n": 0, "prompt_n": 0, "prompt_ms": 0.0, "save_ms": 0.0, "restore_ms": 0.0,
             "tokenize_ms": 0.0, "reason": "inactive", "slots": {}, "bytes": 0}
# The request being served: an event ``local_model_server.TemplateArgumentsCarrier`` sets when its client closes the
# connection; ``None`` outside a request. Here, below the server, so this layer reads it without importing the server.
CLIENT_GONE: contextvars.ContextVar = contextvars.ContextVar("ouroboros_client_gone", default=None)


class GenerationAbandoned(Exception):
    """The client of the request being served has gone, so its generation stopped before a batch of ``Llama.eval``
    (``local_model_server.install_abandoned_request_stop``). The live sequence ends at a complete batch, the states
    behind it stay valid, and nothing is read again for it: this layer lets it pass instead of reading the whole
    prompt as it does after a failed read."""


def stop_if_client_gone() -> None:
    """Raise ``GenerationAbandoned`` when the client of the request being served has gone (``CLIENT_GONE``)."""
    gone = CLIENT_GONE.get()
    if gone is not None and gone.is_set():
        raise GenerationAbandoned("the client closed its connection")


def cache_max_mib(environ: Mapping[str, str]) -> int:
    """The memory limit the environment names: the default when it names none or no whole number, 0 for off."""
    try:
        return max(0, int(str(environ.get(CACHE_MAX_MIB_ENV, DEFAULT_CACHE_MAX_MIB)).strip()))
    except ValueError:
        return DEFAULT_CACHE_MAX_MIB


def with_cache_limit(environ: Mapping[str, str]) -> dict:
    """The managed launch's child environment with the limit written out (``cache_max_mib`` of what it inherits)."""
    return {**environ, CACHE_MAX_MIB_ENV: str(cache_max_mib(environ))}


def common_prefix(left, right) -> int:
    """The length of the longest common beginning of two strings or two lists (compared in slices)."""
    low, high = 0, min(len(left), len(right))
    while low < high:
        middle = (low + high + 1) // 2
        if left[low:middle] == right[low:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def _native():
    import llama_cpp

    return llama_cpp


def _allocate(size: int) -> bytearray:
    return bytearray(size)


@dataclass
class CheckpointSlot:
    """One saved partial state and the tokens it stands behind."""
    role: str
    n_tokens: int = 0
    ids: array = field(default_factory=lambda: array("i"))
    buf: bytearray = field(default_factory=bytearray)
    valid: bool = False
    key: str = ""  # what stands before it, for a boundary that moves with the conversation (``T``)


@dataclass
class CheckpointPlan:
    """One chat request: the prompt its formatter rendered, the boundaries in it, and what its generation did."""
    prompt: array
    bps: dict
    restored: int | None = None  # tokens not read again; unknown until this request's own generation ran
    stats: dict = field(default_factory=dict)
    keys: dict = field(default_factory=dict)  # a moving boundary's ``key`` (``CheckpointSlot``), by role


_HOLDERS = weakref.WeakSet()  # the cache whose states the process holds: one at most


class PartialCheckpointCache:
    """The saved states of one ``Llama``. The server's ``llama_inner_lock`` on the model is held around every use
    but one: an abandoned stream's generators are closed later, and their end touches nothing (``_finish``)."""

    def __init__(self, max_mib: int = DEFAULT_CACHE_MAX_MIB):
        self.max_bytes = max(0, int(max_mib)) * 1024 * 1024
        self.capacity = len(ROLES)  # the states memory still holds (``save_role`` lowers it, never raises it)
        self.slots: dict[str, CheckpointSlot] = {}
        self.last: dict = {}
        # ``serving``: the plan of the chat request being served; only its end writes. ``pending``: that plan until
        # its generation takes it (here, not in a context variable: a stream's generation starts at a later
        # ``next()``, in another worker's copy of the context). A plan no one ever read waits until the next chat
        # replaces it; a generation of the very same tokens may use it, because a plan is only the boundaries of
        # exactly that prompt and every state is still checked against the live sequence.
        self.pending = self.serving = None

    def active(self, llama: Any) -> bool:
        """Whether this model's calls go through the states: a hybrid or recurrent model (not by the size of a partial
        state, which is 8 bytes of header on a plain transformer), no vendor cache, a context that serves no
        embeddings (``Llama.embed`` clears the memory without passing ``generate``, and one that fails leaves the
        token count standing over an empty memory), the partial-state functions in the installed library (0.3.19
        has none), the patched ``generate`` and a limit above zero."""
        return bool(
            self.max_bytes > 0 and self.capacity
            and (getattr(llama, "_is_hybrid", False) or getattr(llama, "_is_recurrent", False))
            and getattr(llama, "cache", None) is None
            and getattr(getattr(llama, "context_params", None), "embeddings", False) is False
            and hasattr(_native(), "llama_state_seq_get_data_ext")
            and hasattr(_native(), "llama_state_seq_set_data_ext")
            and getattr(type(llama).generate, "_ouroboros_checkpoints", False))

    @property
    def bytes(self) -> int:
        """What the states hold: their buffers and the token ids they stand behind."""
        return sum(len(slot.buf) + slot.ids.itemsize * len(slot.ids) for slot in self.slots.values())

    def valid_slots(self) -> dict:
        return {role: slot.n_tokens for role, slot in self.slots.items() if slot.valid}

    def invalidate_all(self, reason: str) -> None:
        """No state may be put back any more; the buffers stay for the next save."""
        for slot in self.slots.values():
            slot.valid = False
        self.last = {**self.last, "reason": reason, "slots": {}}

    def prune_stale(self, tokens: memoryview) -> None:
        """A state stays only while it stands behind a beginning of the prompt, token for token."""
        for slot in self.slots.values():
            if slot.valid and memoryview(slot.ids) != tokens[:slot.n_tokens]:
                slot.valid = False

    def best_slot(self, limit: int) -> CheckpointSlot | None:
        """The deepest state within ``limit`` tokens: the beginning the live sequence and the prompt share, so the
        tokens in front of it are the state's own (``prune_stale``)."""
        fit = [slot for slot in self.slots.values() if slot.valid and 0 < slot.n_tokens <= limit]
        return max(fit, key=lambda slot: slot.n_tokens) if fit else None

    def restore_slot(self, llama: Any, slot: CheckpointSlot) -> bool:
        """Put ``slot`` back: its whole buffer read by the library, then everything from its position on trimmed
        (the recurrent part now stands at ``n_tokens - 1``, so the trim is whole cells of the attention part). False
        when the library read another size or the trim is refused (``Llama.eval`` would ignore that answer and
        decode on): the caller resets. The logits are still the last read's, so they are marked stale at once: a call
        that fails before the next read (the vendor builds its sampler first) leaves none to sample from."""
        native, size = _native(), len(slot.buf)
        source = (ctypes.c_uint8 * size).from_buffer(slot.buf)
        read = native.llama_state_seq_set_data_ext(
            llama.ctx, source, size, 0, native.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        if read != size or not llama._ctx.kv_cache_seq_rm(-1, slot.n_tokens, -1):
            return False
        llama.n_tokens, llama._requires_eval = slot.n_tokens, True
        return True

    def kept(self, planned) -> list:
        """The roles of ``planned`` a request saves within ``capacity``: its most useful ones (``ROLES`` gives the
        order they go in), the first of them given up first."""
        order = [role for role in ROLES if role in planned]
        return order[max(0, len(order) - self.capacity):]

    def free(self, *roles: str) -> None:
        """What these roles hold (every role's, when none is named) is freed now, also a state a request was just
        put back from (``_prefill`` still names it)."""
        for role in roles or list(self.slots):
            slot = self.slots.pop(role, None)
            if slot is not None:
                slot.valid, slot.buf, slot.ids = False, bytearray(), array("i")

    def save_role(self, llama: Any, role: str, n_tokens: int, tokens: array, key: str = "",
                  keep: list | None = None) -> bool:
        """Save the live partial state as ``role``, behind the first ``n_tokens`` of ``tokens``, while it is one of
        the request's ``keep`` (``kept``, one list for all of its saves; every role within ``capacity`` when none is
        named). One model serves at
        a time and the limit is the process's: what the model before this one held is freed first, at once and not
        when Python collects the closed model. What the role held is freed first too (a buffer of the same size is
        written in place), so the limit holds while it is replaced; over the limit or out of memory, for the buffer
        or for the ids, a state the request does not keep is freed, else one state fewer is held from now on and the
        request's least useful one goes, and the save is tried again while ``role`` is still kept. The state counts
        only once the library wrote all of it (it answers 0 on an error)."""
        native = _native()
        flags = native.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
        size = int(native.llama_state_seq_get_size_ext(llama.ctx, 0, flags))
        if self not in _HOLDERS:
            while _HOLDERS:
                _HOLDERS.pop().free()
            _HOLDERS.add(self)
        keep = list(ROLES[len(ROLES) - self.capacity:]) if keep is None else keep
        while role in keep:
            slot = self.slots.setdefault(role, CheckpointSlot(role))
            slot.valid, slot.ids = False, array("i")
            if size <= 0:
                return False
            try:
                if len(slot.buf) != size:
                    slot.buf = bytearray()
                if self.bytes + size + slot.ids.itemsize * n_tokens > self.max_bytes + len(slot.buf):
                    raise MemoryError("checkpoint memory limit")
                if len(slot.buf) != size:
                    slot.buf = _allocate(size)
                ids = tokens[:n_tokens]  # an array of exactly these ids, no list of the prompt
            except MemoryError:
                spare = next((name for name in self.slots if name not in keep), None)  # another request's boundary
                if spare is None:
                    self.capacity, spare = self.capacity - 1, keep.pop(0)
                self.free(spare)
                continue
            target = (ctypes.c_uint8 * size).from_buffer(slot.buf)
            if native.llama_state_seq_get_data_ext(llama.ctx, target, size, 0, flags) != size:
                return False
            slot.ids, slot.n_tokens, slot.valid, slot.key = ids, n_tokens, True, key
            return True
        return False


def cache_for(llama: Any) -> PartialCheckpointCache | None:
    """This model's states where its calls go through them (``PartialCheckpointCache.active``), else none: a model
    without them never carries a cache."""
    cache = getattr(llama, _CACHE_ATTRIBUTE, None)
    try:
        if not isinstance(cache, PartialCheckpointCache):
            cache = PartialCheckpointCache(cache_max_mib(os.environ))
            if cache.active(llama):
                setattr(llama, _CACHE_ATTRIBUTE, cache)
        return cache if cache.active(llama) else None
    except Exception:
        return None


def no_generation_formatter(chat_formatter: Any) -> Any | None:
    """The Jinja formatter under ``chat_formatter`` once more, ending before the reply's opening: built once and
    kept on it. The switch is the formatter's own field, never a render keyword (the render names it itself)."""
    formatter = getattr(chat_formatter, "__wrapped__", chat_formatter)
    jinja = getattr(getattr(_native(), "llama_chat_format", None), "Jinja2ChatFormatter", None)
    if jinja is None or not isinstance(formatter, jinja):
        return None
    pair = getattr(formatter, "_ouroboros_no_generation", None)
    if pair is None:
        stops = getattr(formatter, "stop_token_ids", None)
        pair = jinja(formatter.template, formatter.eos_token, formatter.bos_token,
                     add_generation_prompt=False, stop_token_ids=None if stops is None else list(stops))
        formatter._ouroboros_no_generation = pair
    return pair


def probe_mutated_msg(render, messages: list, idx: int, full_prompt: str) -> int:
    """Where message ``idx``'s content starts in ``full_prompt``, in characters: the whole conversation rendered
    again with that one content replaced (never a shorter list: Qwen's template refuses a conversation without a
    user query), and the common beginning of the texts taken."""
    shared = len(full_prompt)
    for probe in _PROBES:  # both: the content as the template prints it (trimmed, or from parts) can start with one
        mutated = [*messages[:idx], {**messages[idx], "content": probe}, *messages[idx + 1:]]
        shared = min(shared, common_prefix(full_prompt, render(mutated).prompt))
    return shared


def plan_boundaries(llama: Any, chat_formatter: Any, messages: list, template_arguments: Mapping | None = None,
                    cache: PartialCheckpointCache | None = None, turn_start: Any = None, **request) -> CheckpointPlan:
    """The prompt ``chat_formatter`` renders for this request, tokenized as the vendor's handler tokenizes it, and
    the boundaries in it. Every render is of the whole conversation; a boundary whose render the template refuses
    is left out, alone. ``request`` is what the handler hands its formatter beside the messages. ``turn_start``: the
    sender's last user message of a paged request, where ``T`` stands; with none named there is no ``T``."""
    started = time.perf_counter()
    full = chat_formatter(messages=messages, **request)

    def tokenize(text: str) -> memoryview:
        return memoryview(array("i", llama.tokenize(text.encode("utf-8"), add_bos=not full.added_special, special=True)))

    prompt = tokenize(full.prompt)
    plan = CheckpointPlan(prompt=prompt.obj, bps={})

    def mark(role: str, shared: int) -> None:
        """A boundary behind the prompt's first ``shared`` characters: the tokens they share with the prompt."""
        position = min(common_prefix(prompt, tokenize(full.prompt[:shared])), len(prompt) - 1)
        if position > 0:
            plan.bps[role] = position

    if len(prompt) < 2:
        return plan
    if (len(messages) >= 2 and all(isinstance(message, Mapping) for message in messages[:2])
            and messages[0].get("role") == "system" and messages[1].get("role") == "user"):
        kept = cache.slots.get("H0") if cache is not None else None
        if kept is not None and kept.valid and memoryview(kept.ids) == prompt[:kept.n_tokens]:
            plan.bps["H0"] = kept.n_tokens  # the same tokens in front: the boundary has not moved, no render needed
        else:
            with contextlib.suppress(Exception):
                mark("H0", probe_mutated_msg(lambda changed: chat_formatter(messages=changed, **request),
                                             messages, 1, full.prompt))
    if (type(turn_start) is int and 2 <= turn_start < len(messages) and isinstance(messages[turn_start], Mapping)
            and messages[turn_start].get("role") == "user" and (cache is None or cache.capacity)):
        plan.keys["T"] = key = hashlib.sha256(json.dumps(messages[:turn_start], sort_keys=True, default=str)
                                              .encode("utf-8")).hexdigest()
        kept = cache.slots.get("T") if cache is not None else None
        if kept is not None and kept.valid and kept.key == key and memoryview(kept.ids) == prompt[:kept.n_tokens]:
            plan.bps["T"] = kept.n_tokens  # the same messages before it: a later round of the same turn
        else:
            with contextlib.suppress(Exception):
                mark("T", probe_mutated_msg(lambda changed: chat_formatter(messages=changed, **request),
                                            messages, turn_start, full.prompt))
    pair = no_generation_formatter(chat_formatter)
    if pair is not None:
        with contextlib.suppress(Exception):
            before = pair(messages=messages, **{**request, **dict(template_arguments or {})})
            mark("G", common_prefix(full.prompt, before.prompt))
    if "T" in plan.bps and plan.bps["T"] in (plan.bps.get("H0"), plan.bps.get("G")):
        plan.bps.pop("T")  # a boundary another one already stands at is no second state
    plan.stats["tokenize_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return plan


def _finish(cache: PartialCheckpointCache, plan: CheckpointPlan, reply: Any = None) -> None:
    """The end of the request being served: its numbers under its reply's id, kept for ``/extras/cache_stats`` and
    written to the server's log. A request that never generated read nothing. An abandoned stream is closed later,
    outside the server's lock and possibly while the next request runs: no longer the one served, it writes
    nothing."""
    if cache.serving is not plan:
        return
    cache.serving, cache.pending = None, None if cache.pending is plan else cache.pending
    if not cache.capacity:  # every state was given up: from now on a model without the layer, and no numbers of one
        cache.last = {}
        return
    cache.last = {**_NO_STATS, "reason": "not_generated", **plan.stats, "cache_n": plan.restored or 0,
                  "id": reply.get("id") if isinstance(reply, Mapping) else None,
                  "slots": cache.valid_slots(), "bytes": cache.bytes}
    print("ouroboros local cache: " + json.dumps(cache.last, sort_keys=True), file=sys.stderr, flush=True)


def _prefill(llama: Any, cache: PartialCheckpointCache, plan: CheckpointPlan, tokens) -> tuple[int, str]:
    """Bring the live sequence to the deepest point of ``tokens`` (the plan's prompt) that needs no reading, save
    the states of the boundaries behind it, and say how many tokens are kept and why. Token ids are compared as
    buffers (the library's ``input_ids``, ``array("i")``), never as Python lists of them. A request whose client has
    gone touches nothing: it stops before the memory is trimmed, put back or emptied, and before a state is saved."""
    stop_if_client_gone()
    prompt, stats = memoryview(plan.prompt), plan.stats
    live = common_prefix(memoryview(llama.input_ids)[:llama.n_tokens], prompt)
    cache.prune_stale(prompt)
    if live == llama.n_tokens == len(prompt) and not llama._requires_eval:
        return live, "exact"  # the live sequence is the prompt and its logits are ready: the vendor samples at once
    # Continuing the live sequence, the memory is first asked to trim where the sequence ends: nothing to remove
    # where it agrees, a refusal where a failed read left it further than the count (the vendor would then reset).
    if live == llama.n_tokens < len(prompt) and (not live or llama._ctx.kv_cache_seq_rm(-1, live, -1)):
        kept, reason = live, "continuation" if live else "cold"
    else:
        slot, clock = cache.best_slot(min(live, len(prompt) - 1)), time.perf_counter()
        if slot is not None and cache.restore_slot(llama, slot):
            kept, reason = slot.n_tokens, f"slot:{slot.role}"
        else:
            kept, reason = 0, "no_hit" if slot is None else "restore_failed"
            cache.invalidate_all(reason)
            llama.reset()
        stats["restore_ms"] = round((time.perf_counter() - clock) * 1000, 3)
    saving, keep = 0.0, cache.kept(plan.bps)
    for boundary, role in sorted((at, role) for role, at in plan.bps.items() if llama.n_tokens < at < len(prompt)):
        llama.eval(tokens[llama.n_tokens:boundary])
        stop_if_client_gone()
        clock = time.perf_counter()
        cache.save_role(llama, role, boundary, plan.prompt, plan.keys.get(role, ""), keep)
        saving += time.perf_counter() - clock
    stats["save_ms"] = round(saving * 1000, 3)
    return kept, reason


def _generate_with_plan(vendor, llama, cache: PartialCheckpointCache, plan: CheckpointPlan, tokens, args, kwargs):
    started, stats = time.perf_counter(), plan.stats
    try:
        if array("i", tokens) == plan.prompt:
            plan.restored, stats["reason"] = _prefill(llama, cache, plan, tokens)
            stats["prompt_n"] = len(tokens) - plan.restored
        else:  # the vendor's render differs (a template that reads the clock): how much it reads is its own matter
            stop_if_client_gone()  # but a request whose client has gone touches no state, as in ``_prefill``
            cache.invalidate_all("render_mismatch")
            stats.update(reason="render_mismatch", prompt_n=None)
    except GenerationAbandoned:
        raise  # its client is gone: the memory ends at a complete batch, the states stay, nothing more is read
    except Exception as error:  # the vendor reads the whole prompt
        cache.invalidate_all("prefill_failed")
        llama.reset()
        plan.restored = 0
        stats.update(reason=f"prefill_failed:{type(error).__name__}", prompt_n=len(tokens))
    # The live sequence now ends at a boundary before the prompt's last token, is the whole prompt or is empty: the
    # vendor's own trim there removes nothing, and it reads the rest.
    inner, sent = vendor(llama, tokens, *args, **kwargs), None
    try:
        while True:
            try:
                token = inner.send(sent)
            except StopIteration:
                return
            finally:
                stats.setdefault("prompt_ms", round((time.perf_counter() - started) * 1000, 3))
            sent = yield token
    finally:
        inner.close()


def install_hybrid_checkpoints(llama_class: Any = None) -> None:
    """Patch this server process once: ``Llama.generate`` puts back and saves partial states for the chat request
    whose plan waits on the model's cache (``serve_chat``), after the vendor's own checks of the window and of its
    cache (``Llama._create_completion``); any other generation (``/v1/completions``) drops the states first. An
    embedding on a chat model is refused before the memory is touched, and the states stay."""
    llama_class = llama_class or getattr(_native(), "Llama", None)
    vendor = getattr(llama_class, "generate", None)
    if vendor is None or getattr(vendor, "_ouroboros_checkpoints", False):
        return  # installed already, or a vendor without the class: its own generation stays

    def generate(self, tokens, *args, **kwargs):  # a generator: each branch yields the vendor's tokens, then returns
        cache = getattr(self, _CACHE_ATTRIBUTE, None)
        if not isinstance(cache, PartialCheckpointCache) or not cache.capacity:  # no states, or all of them given up
            yield from vendor(self, tokens, *args, **kwargs)
            return
        plan, cache.pending = cache.pending, None
        if plan is None or not cache.active(self):
            cache.serving = None  # whatever was being served, its end is no longer the newest
            cache.invalidate_all("foreign_eval")
            yield from vendor(self, tokens, *args, **kwargs)
            return
        yield from _generate_with_plan(vendor, self, cache, plan, tokens, args, kwargs)

    generate._ouroboros_checkpoints = True
    generate.__wrapped__ = vendor
    llama_class.generate = generate


def _stream(chunks, cache: PartialCheckpointCache, plan: CheckpointPlan):
    """Exactly the vendor's chunks; the request's numbers are written at their end. A stream closed early ends the
    vendor's generator too."""
    last = None
    try:
        for last in chunks:
            yield last
    except GenerationAbandoned:
        plan.stats["abandoned"] = True
        raise
    finally:
        with contextlib.suppress(Exception):
            chunks.close()
        _finish(cache, plan, last)


def serve_chat(call, chat_formatter, template_arguments: Mapping, *, llama, messages, request: Mapping,
               stream: bool = False, turn_start: Any = None):
    """One chat request of ``llama`` served by ``call`` (the vendor's own chat completion, its handler untouched),
    through this model's states where it has them. ``chat_formatter`` is the handler's formatter and ``request``
    what the handler hands it beside the messages; ``turn_start`` the sender's last user message of a paged request.

    The reply says how many prompt tokens were not read again in the standard
    ``usage.prompt_tokens_details.cached_tokens``, when this request's generation established it; a stream is the
    vendor's chunks alone, its numbers in ``/extras/cache_stats``. A model without states, and a request whose
    plan cannot be made, get the vendor's reply unchanged."""
    cache = cache_for(llama)
    if cache is None:
        return call()
    try:
        plan = plan_boundaries(llama, chat_formatter, messages, template_arguments, cache, turn_start, **request)
    except Exception:
        return call()  # the vendor's own render answers
    cache.pending = cache.serving = plan
    try:
        reply = call()
    except BaseException as error:
        if isinstance(error, GenerationAbandoned):
            plan.stats["abandoned"] = True
        _finish(cache, plan)
        raise
    if stream and not isinstance(reply, Mapping):
        return _stream(iter(reply), cache, plan)
    _finish(cache, plan, reply)
    usage = reply.get("usage") if isinstance(reply, dict) else None
    if isinstance(usage, dict) and plan.restored is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": plan.restored}
    return reply


def cache_stats(llama: Any) -> dict:
    """The last chat request's numbers on ``llama`` (``/extras/cache_stats``); ``inactive`` where it keeps no states."""
    cache = getattr(llama, _CACHE_ATTRIBUTE, None)
    return {**_NO_STATS, **(cache.last if isinstance(cache, PartialCheckpointCache) else {})}
