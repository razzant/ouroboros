"""Partial-state checkpoints of the built-in model, so a call re-reads only what changed since the last one.

A hybrid or recurrent model (Qwen3.5: attention layers beside recurrent ones) cannot trim its memory back to an
arbitrary position: llama-cpp-python 0.3.38 then clears it and reads the whole prompt again (``Llama.generate``).
Its recurrent part can be saved and put back alone (``llama_state_seq_*_ext`` with ``PARTIAL_ONLY``) while the
attention cells of the same positions are still live. This module keeps at most two such states of the one loaded
model, each at a boundary of the chat prompt: ``H0`` where the first user message's text starts (behind the system
message and the tools) and ``G`` where the reply's opening starts. ``Llama.generate`` (``install_hybrid_checkpoints``)
puts back the deepest state that is still a prefix of the live sequence and of the prompt, reads on from there and
saves the states it passes. Whatever fails (a state that does not go back, a memory error, a prompt the vendor
rendered differently, a call that is not a chat) drops the states and the vendor reads the whole prompt, as before.

Memory: one buffer a state, written in place, at most ``OUROBOROS_LOCAL_CACHE_MAX_MIB`` together (160 by default,
0 turns the reuse off); short of memory the states shrink ``H0+G -> G -> none`` for the life of the process. Nothing
is written to disk, and all of it ends with the server process."""

import contextlib
import contextvars
import ctypes
import hashlib
import json
import os
import sys
import time
from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CACHE_MAX_MIB_ENV = "OUROBOROS_LOCAL_CACHE_MAX_MIB"
DEFAULT_CACHE_MAX_MIB = 160
ROLES = ("H0", "G")  # the order they are given up in when memory is short
_PROBES = ("\u2060__ob_probe__", "\u2061__ob_probe_alt__")  # two first characters: a content starts with one at most
_CACHE_ATTRIBUTE = "_ouroboros_checkpoints"
_STAT_FIELDS = ("cache_n", "prompt_n", "prompt_ms", "save_ms", "restore_ms", "tokenize_ms", "reason", "slots", "bytes")

# The plan of the chat request being served; a generation without one is a foreign call (``/v1/completions``).
_ACTIVE_PLAN: contextvars.ContextVar = contextvars.ContextVar("ouroboros_checkpoint_plan", default=None)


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


def _ids(tokens) -> list:
    return tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)


def _sha(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _native():
    import llama_cpp

    return llama_cpp


def _allocate(size: int) -> bytearray:
    return bytearray(size)


@dataclass
class CheckpointSlot:
    """One saved partial state: the tokens it stands behind and whose prompt family it belongs to."""
    role: str
    n_tokens: int = 0
    ids: array = field(default_factory=lambda: array("i"))
    buf: bytearray = field(default_factory=bytearray)
    valid: bool = False
    epoch: tuple = ()
    key: str = ""  # what fixed this boundary (``H0``: the system message), so the next plan need not render it again


@dataclass
class CheckpointPlan:
    """One chat request: the prompt its formatter rendered, the boundaries in it, and what its generation did."""
    prompt: list
    bps: dict
    epoch: tuple
    keys: dict = field(default_factory=dict)
    restored: int | None = None  # tokens not read again; unknown until this request's own generation ran
    completion: int = 0
    stats: dict = field(default_factory=dict)


class PartialCheckpointCache:
    """The saved states of one ``Llama``; every use is under the server's ``llama_inner_lock``."""

    def __init__(self, llama: Any, max_mib: int = DEFAULT_CACHE_MAX_MIB):
        self.model_id = id(llama)
        self.max_bytes = max(0, int(max_mib)) * 1024 * 1024
        self.roles = list(ROLES)
        self.slots: dict[str, CheckpointSlot] = {}
        self.last: dict = {}

    def active(self, llama: Any) -> bool:
        """Whether this model's calls go through the states: a hybrid or recurrent model (not by the size of a partial
        state, which is 8 bytes of header on a plain transformer), no vendor cache, the partial-state functions in
        the installed library (0.3.19 has none), the patched ``generate`` and a limit above zero."""
        return bool(
            self.max_bytes > 0 and self.roles
            and (getattr(llama, "_is_hybrid", False) or getattr(llama, "_is_recurrent", False))
            and getattr(llama, "cache", None) is None
            and hasattr(_native(), "llama_state_seq_get_data_ext")
            and hasattr(_native(), "llama_state_seq_set_data_ext")
            and getattr(type(llama).generate, "_ouroboros_checkpoints", False))

    @property
    def bytes(self) -> int:
        return sum(len(slot.buf) for slot in self.slots.values())

    def valid_slots(self) -> dict:
        return {role: slot.n_tokens for role, slot in self.slots.items() if slot.valid}

    def invalidate_all(self, reason: str) -> None:
        """No state may be put back any more; the buffers stay for the next save."""
        for slot in self.slots.values():
            slot.valid = False
        self.last = {**self.last, "reason": reason, "slots": {}}

    def prune_stale(self, live: int, tokens: list, epoch: tuple) -> None:
        """Freshness: a state stays only while it stands behind a beginning of both the live sequence (``live``
        tokens of it are the prompt's) and the prompt, token for token, in the same model, template and tools."""
        for slot in self.slots.values():
            if slot.valid and (slot.n_tokens > live or slot.epoch != epoch
                               or slot.ids.tolist() != tokens[:slot.n_tokens]):
                slot.valid = False

    def best_slot(self, limit: int) -> CheckpointSlot | None:
        fit = [slot for slot in self.slots.values() if slot.valid and 0 < slot.n_tokens <= limit]
        return max(fit, key=lambda slot: slot.n_tokens) if fit else None

    def restore_slot(self, llama: Any, slot: CheckpointSlot) -> bool:
        """Put ``slot`` back: its whole buffer read by the library, then everything behind it trimmed (the recurrent
        part now stands at ``n_tokens - 1``, so the trim is whole cells of the attention part)."""
        native, size = _native(), len(slot.buf)
        source = (ctypes.c_uint8 * size).from_buffer(slot.buf)
        read = native.llama_state_seq_set_data_ext(
            llama.ctx, source, size, 0, native.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        if read != size or not llama._ctx.kv_cache_seq_rm(0, slot.n_tokens, -1):
            return False
        llama.n_tokens = slot.n_tokens
        llama._requires_eval = True  # the logits are not this position's: the suffix read refreshes them
        return True

    def _give_up_one(self) -> None:
        role = self.roles.pop(0)
        self.slots.pop(role, None)

    def save_role(self, llama: Any, role: str, n_tokens: int, ids: list, epoch: tuple, key: str = "") -> bool:
        """Save the live partial state as ``role``, in place. Over the limit or out of memory the roles shrink
        (``_give_up_one``) and the save is tried again while ``role`` is still kept."""
        native = _native()
        flags = native.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
        slot = self.slots.get(role)
        if slot is not None:
            slot.valid = False
        size = int(native.llama_state_seq_get_size_ext(llama.ctx, 0, flags))
        if size <= 0:
            return False
        while role in self.roles:
            slot = self.slots.get(role) or CheckpointSlot(role)
            try:
                if self.bytes - len(slot.buf) + size > self.max_bytes:
                    raise MemoryError("checkpoint memory limit")
                if len(slot.buf) != size:
                    slot.buf = bytearray()  # the old buffer goes before the new one comes
                    slot.buf = _allocate(size)
            except MemoryError:
                self._give_up_one()
                continue
            self.slots[role] = slot
            target = (ctypes.c_uint8 * size).from_buffer(slot.buf)
            if native.llama_state_seq_get_data_ext(llama.ctx, target, size, 0, flags) != size:
                return False
            slot.n_tokens, slot.ids, slot.epoch, slot.key, slot.valid = n_tokens, array("i", ids), epoch, key, True
            return True
        return False


def cache_for(llama: Any) -> PartialCheckpointCache | None:
    """This model's states where its calls go through them (``PartialCheckpointCache.active``), else none."""
    cache = getattr(llama, _CACHE_ATTRIBUTE, None)
    try:
        if not isinstance(cache, PartialCheckpointCache) or cache.model_id != id(llama):
            cache = PartialCheckpointCache(llama, cache_max_mib(os.environ))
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


def probe_mutated_msg(render, tokenize, messages: list, idx: int, full_prompt: str, prompt: list) -> int | None:
    """Where message ``idx``'s content starts in ``prompt``, in tokens: the whole conversation rendered again with
    that one content replaced (never a shorter list: Qwen's template refuses a conversation without a user query),
    the common beginning of the two texts tokenized, and the tokens it shares with the prompt counted."""
    shared = len(full_prompt)
    for probe in _PROBES:  # both: the content as the template prints it (trimmed, or from parts) can start with one
        mutated = [*messages[:idx], {**messages[idx], "content": probe}, *messages[idx + 1:]]
        shared = min(shared, common_prefix(full_prompt, render(mutated).prompt))
    position = min(common_prefix(prompt, tokenize(full_prompt[:shared])), len(prompt) - 1)
    return position if position > 0 else None


def plan_boundaries(llama: Any, chat_formatter: Any, messages: list, template_arguments: Mapping | None = None,
                    cache: PartialCheckpointCache | None = None, **request) -> CheckpointPlan:
    """The prompt ``chat_formatter`` renders for this request, tokenized as the vendor's handler tokenizes it, and
    the boundaries in it. Every render is of the whole conversation; a boundary whose render the template refuses
    is left out, alone. ``request`` is what the handler hands its formatter beside the messages."""
    started = time.perf_counter()
    full = chat_formatter(messages=messages, **request)

    def tokenize(text: str) -> list:
        return _ids(llama.tokenize(text.encode("utf-8"), add_bos=not full.added_special, special=True))

    prompt = tokenize(full.prompt)
    formatter = getattr(chat_formatter, "__wrapped__", chat_formatter)
    arguments = dict(template_arguments or {})
    epoch = (id(llama), _sha(getattr(formatter, "template", type(formatter).__name__)), _sha([request, arguments]))
    plan = CheckpointPlan(prompt=prompt, bps={}, epoch=epoch)
    if len(prompt) < 2:
        return plan
    if (len(messages) >= 2 and all(isinstance(message, Mapping) for message in messages[:2])
            and messages[0].get("role") == "system" and messages[1].get("role") == "user"):
        plan.keys["H0"] = key = _sha(messages[0])
        kept = cache.slots.get("H0") if cache is not None else None
        if (kept is not None and kept.valid and kept.epoch == epoch and kept.key == key
                and kept.ids.tolist() == prompt[:kept.n_tokens]):
            plan.bps["H0"] = kept.n_tokens  # the same system message and tools in front: the boundary has not moved
        else:
            with contextlib.suppress(Exception):
                position = probe_mutated_msg(lambda changed: chat_formatter(messages=changed, **request), tokenize,
                                             messages, 1, full.prompt, prompt)
                if position:
                    plan.bps["H0"] = position
    pair = no_generation_formatter(chat_formatter)
    if pair is not None:
        with contextlib.suppress(Exception):
            before = pair(messages=messages, **{**request, **arguments})
            shared = common_prefix(full.prompt, before.prompt)
            position = min(common_prefix(prompt, tokenize(full.prompt[:shared])), len(prompt) - 1)
            if position > 0:
                plan.bps["G"] = position
    plan.stats["tokenize_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return plan


def _finish(cache: PartialCheckpointCache, plan: CheckpointPlan) -> None:
    """The request's numbers, kept for ``/extras/cache_stats`` and written to the server's log."""
    restored = plan.restored or 0
    stats = {"cache_n": restored, "prompt_n": len(plan.prompt) - restored, "prompt_ms": 0.0, "save_ms": 0.0,
             "restore_ms": 0.0, "tokenize_ms": 0.0, "reason": "not_generated", **plan.stats,
             "slots": cache.valid_slots(), "bytes": cache.bytes}
    cache.last = {name: stats[name] for name in _STAT_FIELDS}
    print("ouroboros local cache: " + json.dumps(cache.last, sort_keys=True), file=sys.stderr, flush=True)


def _ends_reply(llama: Any, token: int) -> bool:
    try:  # the reply's end token is no completion token (``Llama._create_completion``)
        return bool(_native().llama_vocab_is_eog(llama._model.vocab, token))
    except Exception:
        return False


def _generate_with_plan(vendor, llama, cache: PartialCheckpointCache, plan: CheckpointPlan, tokens, args, kwargs):
    tokens, stats = list(tokens), plan.stats
    started = time.perf_counter()
    held = None  # how far the prefill left the live sequence equal to the prompt
    if tokens != plan.prompt:  # the vendor's own render differs from the plan's (a template that reads the clock)
        cache.invalidate_all("render_mismatch")
        stats["reason"] = "render_mismatch"
    else:
        try:
            live = common_prefix(_ids(llama._input_ids), tokens)
            cache.prune_stale(live, tokens, plan.epoch)
            slot = None
            if live == llama.n_tokens < len(tokens):
                restored, reason = live, "continuation" if live else "cold"
            elif (slot := cache.best_slot(min(live, len(tokens) - 1))) is not None:
                clock = time.perf_counter()
                put_back = cache.restore_slot(llama, slot)
                stats["restore_ms"] = round((time.perf_counter() - clock) * 1000, 3)
                if put_back:
                    restored, reason = slot.n_tokens, f"slot:{slot.role}"
                else:
                    cache.invalidate_all("restore_failed")
                    llama.reset()
                    restored, reason = 0, "restore_failed"
            else:
                cache.invalidate_all("no_hit")
                llama.reset()
                restored, reason = 0, "no_hit"
            saving = 0.0
            for boundary, role in sorted((n, r) for r, n in plan.bps.items() if llama.n_tokens < n < len(tokens)):
                llama.eval(tokens[llama.n_tokens:boundary])
                clock = time.perf_counter()
                cache.save_role(llama, role, boundary, tokens[:boundary], plan.epoch, plan.keys.get(role, ""))
                saving += time.perf_counter() - clock
            stats["save_ms"] = round(saving * 1000, 3)
            plan.restored, stats["reason"], held = restored, reason, llama.n_tokens
        except Exception as error:  # the vendor reads the whole prompt, as it did before
            cache.invalidate_all("prefill_failed")
            llama.reset()
            plan.restored, stats["reason"], held = 0, f"prefill_failed:{type(error).__name__}", None
    # The live sequence now ends at a boundary before the prompt's last token (or is empty): the vendor's own trim
    # there removes nothing, and it reads the rest.
    inner = vendor(llama, tokens, *args, **kwargs)
    sent = None
    try:
        while True:
            try:
                token = next(inner) if sent is None else inner.send(sent)
            except StopIteration:
                break
            stats.setdefault("prompt_ms", round((time.perf_counter() - started) * 1000, 3))
            plan.completion += not _ends_reply(llama, token)
            sent = yield token
    finally:
        inner.close()
        stats.setdefault("prompt_ms", round((time.perf_counter() - started) * 1000, 3))
        if held and (llama.n_tokens < held or _ids(llama._input_ids[:held]) != tokens[:held]):
            cache.invalidate_all("sequence_moved")


def install_hybrid_checkpoints(llama_class: Any = None) -> None:
    """Patch this server process once: ``Llama.generate`` puts back and saves partial states for the chat request
    whose plan is bound (``serve_chat``), after the vendor's own checks of the window and of its cache
    (``Llama._create_completion``); any other generation, and an embedding, drops the states first."""
    llama_class = llama_class or _native().Llama
    vendor = llama_class.generate
    if getattr(vendor, "_ouroboros_checkpoints", False):
        return

    def generate(self, tokens, *args, **kwargs):
        cache = getattr(self, _CACHE_ATTRIBUTE, None)
        if not isinstance(cache, PartialCheckpointCache):
            return vendor(self, tokens, *args, **kwargs)
        plan = _ACTIVE_PLAN.get()
        if plan is None or not cache.active(self):
            cache.invalidate_all("foreign_eval")
            return vendor(self, tokens, *args, **kwargs)
        return _generate_with_plan(vendor, self, cache, plan, tokens, args, kwargs)

    generate._ouroboros_checkpoints = True
    generate.__wrapped__ = vendor
    llama_class.generate = generate
    embed = getattr(llama_class, "embed", None)
    if embed is not None:
        def embed_dropping_states(self, *args, **kwargs):
            cache = getattr(self, _CACHE_ATTRIBUTE, None)
            if isinstance(cache, PartialCheckpointCache):
                cache.invalidate_all("foreign_eval")
            return embed(self, *args, **kwargs)

        embed_dropping_states.__wrapped__ = embed
        llama_class.embed = embed_dropping_states


def _usage_chunk(last: Mapping, plan: CheckpointPlan) -> dict:
    prompt = len(plan.prompt)
    return {"id": last.get("id"), "object": "chat.completion.chunk", "created": last.get("created"),
            "model": last.get("model"), "choices": [],
            "usage": {"prompt_tokens": prompt, "completion_tokens": plan.completion,
                      "total_tokens": prompt + plan.completion,
                      "prompt_tokens_details": {"cached_tokens": plan.restored}}}


def _stream(chunks, cache: PartialCheckpointCache, plan: CheckpointPlan):
    """The vendor's chunks, each produced with the plan bound (every one may be asked for from another thread's copy
    of the context), then one usage chunk in OpenAI's shape. A stream closed early ends the vendor's generator too."""
    last = None
    try:
        while True:
            token = _ACTIVE_PLAN.set(plan)
            try:
                chunk = next(chunks)
            except StopIteration:
                break
            finally:
                _ACTIVE_PLAN.reset(token)
            if isinstance(chunk, Mapping):
                last = chunk
            yield chunk
        if last is not None and plan.restored is not None:
            yield _usage_chunk(last, plan)
    finally:
        with contextlib.suppress(Exception):
            chunks.close()
        _finish(cache, plan)


def serve_chat(handler, chat_formatter, formatter_arguments, template_arguments: Mapping, *, llama, messages,
               **kwargs):
    """The vendor's chat ``handler`` called for one request, through this model's states where it has them.

    The reply says how many prompt tokens were not read again in the standard
    ``usage.prompt_tokens_details.cached_tokens`` (in a stream: one last chunk carrying ``usage``), when this
    request's generation established it. A model without states, and a request whose plan cannot be made, get the
    vendor's handler and reply unchanged."""
    cache = cache_for(llama)
    if cache is None:
        return handler(llama=llama, messages=messages, **kwargs)
    try:
        plan = plan_boundaries(llama, chat_formatter, messages, template_arguments, cache,
                               **{name: kwargs.get(name) for name in ("functions", "function_call", "tools",
                                                                      "tool_choice")},
                               **{name: value for name, value in kwargs.items() if name not in formatter_arguments})
    except Exception:
        return handler(llama=llama, messages=messages, **kwargs)  # the vendor's own render answers, as before
    with contextlib.suppress(Exception):
        _native().llama_perf_context_reset(llama.ctx)
    token = _ACTIVE_PLAN.set(plan)
    try:
        reply = handler(llama=llama, messages=messages, **kwargs)
    except BaseException:
        _finish(cache, plan)
        raise
    finally:
        _ACTIVE_PLAN.reset(token)
    if kwargs.get("stream") and not isinstance(reply, Mapping):
        return _stream(iter(reply), cache, plan)
    _finish(cache, plan)
    usage = reply.get("usage") if isinstance(reply, dict) else None
    if isinstance(usage, dict) and plan.restored is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": plan.restored}
    return reply


def cache_stats(llama: Any) -> dict:
    """The last chat request's numbers on ``llama`` (``/extras/cache_stats``); zeros where it keeps no states."""
    cache = getattr(llama, _CACHE_ATTRIBUTE, None)
    known = cache.last if isinstance(cache, PartialCheckpointCache) else {}
    empty = {"cache_n": 0, "prompt_n": 0, "prompt_ms": 0.0, "save_ms": 0.0, "restore_ms": 0.0, "tokenize_ms": 0.0,
             "reason": "inactive", "slots": {}, "bytes": 0}
    return {name: known.get(name, empty[name]) for name in _STAT_FIELDS}
