"""Bounded semantic evidence for a displayed sample, independent of tool arguments and pointer presentation.

The session thread owns both retained trees. Native capture callbacks own the frame store; no AX, pixel copy or CF
release runs under its condition. An AX tree collected after a sample's display time cannot attest to that sample.

A survey (one bounded tree read, its ``boundary`` the host time after the read) vouches for a sample in two ways.
The sample was already the held picture when the survey began and was still the window's content after the boundary:
an ``idle`` report or a repeat of the sample displayed then says so, or one more sample asked then shows the same pixels
(``confirm_still``). The tree was then read wholly while that picture was on screen. Or the stream displayed the
sample after the boundary, at most ``PAIR_S`` after it (for a survey read before the stream started, after that
start): the tree precedes the picture, by no more than that. A survey taken before an action or a drop of the
held picture, or under a picture that a later one replaced without being vouched for, describes nothing served.
"""
from __future__ import annotations

from collections import Counter, deque
import importlib.util
import math
from pathlib import Path
import threading
import zlib

if __package__:
    from . import ax_semantics as _semantic
else:
    _spec = importlib.util.spec_from_file_location("_unix_computer_use_ax_semantics", Path(__file__).with_name("ax_semantics.py"))
    _semantic = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_semantic)

ANCHOR_PATCH_PT = 10.0  # half-side, in points, compared when the element itself is too large to compare whole
ANCHOR_MAX_PX = 4_000_000  # above this an element's own rectangle is the window: only the hit's patch is compared
SAMPLE_CAP_B = 192 << 20  # the served pixels are kept for the anchor only while they fit this

LEASE_S = 300  # a served observation may outlive a slow model turn, but cannot pin AX references indefinitely
PAIR_S = 0.5  # how much older than a picture shown after it a survey may be: two to three samples at 5 fps
STILL_AFTER_S = 0.25  # the stream's own word on a still picture is awaited this long before one more sample is asked
STILL_S = 1.0  # how long that one more sample of the window is awaited
PAIR_KEYS = ('seq', 'at_s', 'time_basis', 'received_s', 'still_s', 'still_received_s')
TEXT_CHARS = 1 << 20


def item_levels(path, index):
    return [n for n in range(index, 0, -1) if path[n].facts['role'] in _semantic.RECORD_ROLES]


def context_frame(path, levels):
    row = next((n for n in levels if path[n].facts['role'] != 'AXCell'), levels[0] if levels else None)
    return path[row].facts['frame'] if row is not None else None


def value_key(value):
    return type(value), value  # a boolean and an equal number are different AX answers


def evidence_chars(facts):
    return sum(len(v) for v in (*facts['raw'], facts['value'], facts['url']) if isinstance(v, str))


def landmarks(row, children, bounds, depth, check):
    """Labels in this record, including cells behind layout wrappers; None means an incomplete observation.

    Another row owns its own labels. Compare title, description and value independently and without sibling order.
    """
    found, chars = Counter(), 0
    pending = deque([(row, depth, None)])
    while pending:
        check()
        node, level, parent = pending.popleft()
        f = node.facts
        if f is None or f['role'] is None:
            return None
        role, frame = f['role'], f['frame']
        if node is not row and role in _semantic.RECORD_BOUNDARIES:
            continue
        if f['frame_unreadable']:
            return None
        if node is not row and (frame is None or _visible(frame, bounds)) and role in _semantic.RECORD_LABELS:
            if any(a in f['unread'] for a in ('AXTitle', 'AXDescription', 'AXValue')):
                return None
            chars += evidence_chars(f)
            if chars > TEXT_CHARS:
                return None
            if any(v is not None for v in (*f['raw'][2:], f['value'])):
                found[(frame, f['raw'], value_key(f['value']))] += 1
        scope = _semantic.record_scope(role, parent)
        if scope and (frame is None or _visible(frame, bounds)):
            kids = children(node, level)
            if kids is None:
                return None
            pending.extend((kid, level + 1, scope) for kid in kids)
    return found


class Node:
    __slots__ = ('ref', 'facts', 'children', 'actions')

    def __init__(self, ref):
        self.ref, self.facts, self.children, self.actions = ref, None, None, None


class Tree:
    def __init__(self, ax, window, bounds):
        ref = ax.CFRetain(window)
        self.ax, self.refs, self.root = ax, [ref], Node(ref)
        self.bounds, self.closed = bounds, False

    def close(self):
        refs, self.refs = self.refs, []
        self.closed, self.root = True, None
        for ref in refs:
            self.ax.CFRelease(ref)

    def same_window(self, ax, window):
        return not self.closed and equal(ax, window, self.root.ref)

    def partial(self):
        """Whether the walk left something unread (a failed read, a bound, its deadline). ``compare`` refuses only the
        points that need the unread part; every other point of the same picture keeps its proof."""
        pending = [(self.root, True)]
        while pending:
            node, hit_path = pending.pop()
            facts = node.facts
            if facts is None or facts['frame_unreadable'] or node.children is None:
                return True
            hit_path = hit_path and _visible(facts['frame'], self.bounds)
            if hit_path and node is not self.root and node.actions is None:
                return True  # a branch walked only for a row's labels is never asked for its actions
            pending.extend((child, hit_path) for child in node.children)
        return False

    def compare(self, ax, chain, index, point, context_at, signature, contains, press, *, check, point_read=False):
        """Return (reason, context frame, issued survey incomplete). A live read failure is not a defect in this tree."""
        if self.closed:
            return 'ax_frame_unproven', None, False
        path = [self.root]
        while True:
            children = path[-1].children
            if children is None or any(c.facts is None or c.facts['frame_unreadable'] for c in children):
                return 'ax_frame_unproven', None, True
            hit = [c for c in children if c.facts['frame'] is not None and contains(c.facts['frame'], point)]
            if len(hit) > 1:
                return 'ax_frame_unproven', None, True  # the live resolver already proved a unique path
            if not hit:
                break
            path.append(hit[0])
        press_at = None
        for depth in range(len(path) - 1, 0, -1):
            names = path[depth].actions
            if names is None:
                return 'ax_frame_unproven', None, True
            if press in names:
                press_at = depth
                break
        selected = len(path) - 1 if point_read and press_at is None else press_at
        if selected != index or len(path) != len(chain):
            return 'target_changed', None, False
        for depth, ((ref, _owned, facts), then) in enumerate(zip(chain, path)):
            # Descendant labels can re-render without replacing the control; compare their facts, not their refs.
            if signature(facts) != signature(then.facts) or ((point_read or depth <= index) and not equal(ax, ref, then.ref)):
                return 'target_changed', None, False
        levels = item_levels(path, index)
        for n in levels:
            then = landmarks(path[n], lambda node, _depth: node.children, self.bounds, n + 1, check)
            if then is None:
                return 'ax_frame_unproven', None, True
            now = context_at(n)
            if now is None:
                return 'ax_frame_unproven', None, False
            if then != now:
                return 'target_changed', None, False
        return '', context_frame(path, levels), False


def equal(ax, a, b):
    try:
        return bool(ax.same_element(a, b))
    except Exception:  # noqa: BLE001 - a failed comparison confers no identity
        return False


def _visible(rect, bounds):
    if rect is None:
        return False
    x, y, w, h = rect
    bx, by, bw, bh = bounds
    return w > 0 and h > 0 and x < bx + bw and bx < x + w and y < by + bh and by < y + h


def read_tree(ax, window, bounds, read, absent, max_nodes, max_children, max_depth, expired):
    """A bounded survey, with missing reads on the relevant path left incomplete, not silently pruned."""
    tree = Tree(ax, window, bounds)
    pending, chars = deque([(tree.root, 0, None, True)]), 0
    try:
        while pending and not expired():
            node, depth, parent, hit_path = pending.popleft()
            facts, _unread = read(ax, node.ref)
            if facts is None:
                continue
            chars += evidence_chars(facts)
            if chars > TEXT_CHARS:
                break
            node.facts = facts
            role = facts['role']
            visible = _visible(facts['frame'], bounds)
            hit_path = hit_path and visible
            scope = (None if not hit_path and role in _semantic.RECORD_BOUNDARIES
                     else _semantic.record_scope(role, parent))
            # Unplaced wrappers and cells can own AX labels, but neither they nor their descendants take a pixel hit.
            # Once walking only for labels, do not open a nested record or an unrelated branch.
            labels_only = scope == 'cell' or (scope == 'row' and role not in _semantic.RECORD_ROLES)
            if not hit_path and (not labels_only or facts['frame_unreadable'] or
                                 (facts['frame'] is not None and not visible)):
                node.children = ()
                continue
            if hit_path and depth and not expired():
                names, err = ax.action_names(node.ref)
                if err in (0,) + absent:
                    # Click needs only the advertised press fact, not unbounded diagnostic action names.
                    node.actions = frozenset(('AXPress',)) if 'AXPress' in names else frozenset()
            if depth >= max_depth or expired():
                continue
            # A failed native count can look like a complete range. Ask for one element past the accepted cap.
            err, refs, total = ax.children(node.ref, max_children + 1)
            if (err not in (0,) + absent or len(refs) > max_children or (total is not None and total > len(refs))
                    or len(tree.refs) + len(refs) > max_nodes):
                for ref in refs:
                    ax.CFRelease(ref)
                continue
            tree.refs.extend(refs)
            node.children = tuple(Node(ref) for ref in refs)
            pending.extend((child, depth + 1, scope, hit_path) for child in node.children)
        return tree
    except BaseException:
        tree.close()
        raise


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


class Lease:
    """One survey: ``seq`` is the store's sample count when it began, ``boundary`` the host time after its read and
    ``fresh`` the latest display time of a later picture it describes."""

    def __init__(self, tree, seq, discards, boundary, now):
        self.tree, self.seq, self.discards, self.boundary = tree, seq, discards, boundary
        self.until, self.key, self.fresh = now + LEASE_S, None, boundary + PAIR_S

    def attests(self, frame):
        """Whether this survey vouches for the held ``frame`` (a snapshot, or the keys ``held`` reads with the discard
        count): never for a picture held after a drop the survey did not see."""
        if frame.get('discards', self.discards) != self.discards:
            return False
        if frame['seq'] == self.seq:  # the picture on screen as the read began: did it last past the read?
            still, seen = frame.get('still_s'), frame.get('still_received_s')
            if _number(still) and _number(seen) and self.boundary <= still <= seen:
                return True
        stamp = frame.get('at_s')
        return (frame['seq'] >= self.seq and frame.get('time_basis') == 'display' and _number(stamp)
                and self.boundary <= stamp <= frame['received_s'] and stamp <= self.fresh)

    def awaits(self, frame):
        """Whether a report still to come may let this survey vouch for ``frame`` or the picture after it."""
        if self.attests(frame):
            return False
        if frame['seq'] == self.seq:
            return True  # an idle report or one more sample may follow
        still, stamp = frame.get('still_s'), frame.get('at_s')
        if _number(still) and still >= self.boundary:
            return False  # the window rests on a picture this survey did not see whole
        return not (_number(stamp) and stamp > self.fresh)


class FrameEvidence:
    """At most one pending survey and one bound sample per input-enabled session, on the server thread."""

    def __init__(self):
        self.pending = self.issued = None

    def vouched(self, frame):
        """Whether a retained survey vouches for this held sample now."""
        issued, pending = self.issued, self.pending
        return ((issued is not None and issued.key[0] == frame['seq'])
                or (pending is not None and pending.attests(frame)))

    def needs_survey(self, frame):
        """Whether ``frame``, the sample about to be served (None: the stream's first), needs a new survey. A
        pending survey taken under an earlier picture that this one replaced without being vouched for is let go."""
        pending = self.pending
        if frame is None:
            return pending is None and self.issued is None
        if self.vouched(frame) or (pending is not None and frame['seq'] == pending.seq):
            return False
        self.drop_pending()
        return True

    def replaced(self, frame):
        """Whether the held picture replaced the pending survey's own one and the survey cannot vouch for it."""
        pending = self.pending
        return pending is not None and frame['seq'] != pending.seq and not pending.attests(frame)

    def waiting(self, frame):
        pending = self.pending
        return (pending is not None and frame is not None and frame['discards'] == pending.discards
                and pending.awaits(frame))

    def arm(self, tree, seq, discards, boundary, now):
        assert self.pending is None
        self.pending = Lease(tree, seq, discards, boundary, now)

    def started(self, now):
        """The stream answered its start at host time ``now``: a survey read before any sample describes a first
        picture displayed up to ``PAIR_S`` after that, since the stream could show nothing before it."""
        pending = self.pending
        if pending is not None and pending.seq == 0 and _number(now):
            pending.fresh = max(pending.fresh, now + PAIR_S)

    def select(self, frame, image, sample, ax, window):
        """The survey bound to the served ``image``: the pending one once it vouches for this sample, or the one
        already bound to exactly this sample. A survey whose window element changed is let go."""
        for lease in (self.pending, self.issued):
            if lease is not None and not lease.tree.same_window(ax, window):
                self.forget(lease)
        if 'blob' not in sample:
            return None
        pending, issued = self.pending, self.issued
        key = image[:5]
        if pending is not None and image[1] == pending.discards and pending.attests(frame):
            pending.key = key
            self.pending, self.issued = None, pending
            if issued is not None:
                issued.tree.close()
            return pending
        # The same displayed sample, served again: its tree and pixels remain paired. Another sample is not.
        return issued if issued is not None and issued.key == key else None

    def holds(self):
        return self.pending is not None or self.issued is not None

    def drop_pending(self):
        """A survey read under a picture that another replaced describes nothing that will be served."""
        lease, self.pending = self.pending, None
        if lease is not None:
            lease.tree.close()

    def forget(self, lease):
        """Release exactly this survey when contradicted or proved incomplete for the clicked point."""
        for attr in ('pending', 'issued'):
            if lease is not None and getattr(self, attr) is lease:
                setattr(self, attr, None)
                lease.tree.close()

    def prune_store(self, store, now):
        with store.cond:
            discards = store.discards if store.stop is None else None
        self.prune(now, discards)

    def prune(self, now, discards):
        for attr in ('pending', 'issued'):
            lease = getattr(self, attr)
            if lease is not None and (now >= lease.until or lease.discards != discards):
                setattr(self, attr, None)
                lease.tree.close()

    def close(self):
        self.prune(float('inf'), None)


def held(store):
    """The held frame's pairing keys and the discard count, read under the store's condition; no buffer is kept."""
    with store.cond:
        frame = store.frame if store.stop is None else None
        return None if frame is None else {**{k: frame.get(k) for k in PAIR_KEYS}, 'discards': store.discards}


def shown_since(frame, after):
    """Whether the stream itself says the held picture (``held``) was the window's content after host time ``after``:
    an ``idle`` report or a sample DISPLAYED later than it. Arrival alone says nothing."""
    if frame is None:
        return False
    still, seen = frame.get('still_s'), frame.get('still_received_s')
    if _number(still) and _number(seen) and after < still <= seen:
        return True
    stamp, received = frame.get('at_s'), frame.get('received_s')
    return frame.get('time_basis') == 'display' and _number(stamp) and _number(received) and after < stamp <= received


def ask_still(still, now, earliest, wait, settled, cancelled):
    """Ask ``still(handler)`` for one sample no earlier than host time ``earliest`` -> (sample, host time asked), or
    (None, None). ``wait(ready, seconds)`` services the run loop until the answer, ``settled()`` or ``cancelled()``.
    The request closes when that wait ends: only its first answer, come in time to a call not cancelled, is read; a
    later one is neither read nor kept."""
    got, lock, ready = [], threading.Lock(), False  # the first answer while the request is open; [None] once closed

    def answered(value, error):
        with lock:
            if not got:
                got.append((value, error, now()))

    try:
        asked = now()
        if not (_number(asked) and asked >= earliest):
            return None, None
        still(answered)
        ready = wait(lambda: bool(got) or settled() or cancelled(), STILL_S)
    except Exception:  # noqa: BLE001 - a look that cannot be asked or awaited proves nothing
        ready = False
    finally:
        with lock:
            value, error, arrived = got[0] if got and got[0] is not None else (None, 'unanswered', None)
            got[:] = [None]
    if (not ready or cancelled() or error is not None or not isinstance(value, dict)
            or not _number(arrived) or not asked <= arrived <= asked + STILL_S):
        return None, None
    return value, asked


def confirm_still(store, still, crop, now, bounds, lease, wait, settled, cancelled):
    """Ask ``still(handler)`` for one more sample of the window (the stream's own filter and configuration) after
    ``lease``'s survey, while the picture it was read under is held. The same pixels over the served content, sampled
    after the request (``now``: the host clock of display times), are kept on that picture as an ``idle`` report is
    (``FrameStore.still``) -> whether they were. ``wait(ready, seconds)`` services the run loop until the answer,
    ``settled()`` or ``cancelled()``. The request closes when that wait ends: only its first answer, come in time to
    a call not cancelled, is read; a later one is neither read nor kept. No pixel copy runs under the store's
    condition."""
    with store.cond:
        frame = dict(store.frame) if store.stop is None and store.frame is not None else None
        discards = store.discards
    if lease is None or frame is None or frame['seq'] != lease.seq or discards != lease.discards:
        return False
    rect = pixel_rect(frame, bounds)
    box = None if rect is None else content_box(frame, rect)
    if box is None or box[2] <= 0 or box[3] <= 0:
        return False
    value, asked = ask_still(still, now, lease.boundary, wait, settled, cancelled)
    if value is None or (value.get('width'), value.get('height')) != (frame['width'], frame['height']):
        return False
    try:
        same = crop(frame['buffer'], box) == crop(value['buffer'], box)
    except Exception:  # noqa: BLE001 - a copy that fails is no proof
        return False
    return same and store.still(frame['seq'], discards, asked)


def still_pixels(still, crop, now, after, size, areas, served, sample, wait, settled, cancelled):
    """One more sample, asked after host time ``after``, compared with the SERVED pixels in each ``(part, box)`` of
    ``areas`` -> ('unchanged', None), ('changed', part) or ('unanswered', None)."""
    value, _asked = ask_still(still, now, after, wait, settled, cancelled)
    if value is None or (value.get('width'), value.get('height')) != size:
        return 'unanswered', None
    try:
        for part, area in areas:
            expected, seen = crop_bytes(area, served, sample), crop(value['buffer'], area)
            if expected is None or len(expected) != len(seen):
                return 'unanswered', None
            if expected != seen:
                return 'changed', part
    except Exception:  # noqa: BLE001 - a copy that fails is no proof
        return 'unanswered', None
    return 'unchanged', None


def pixel_rect(frame, bounds):
    """The SCK image content in encoded pixels, or None for an ambiguous mapping."""
    reported = frame["reported"]
    rect = reported.get("content_rect")
    factor = reported.get("scale_factor")
    scale = reported.get("content_scale")
    if rect is None or factor is None or scale is None or not all(
        math.isfinite(n) for n in (*rect, factor, scale)
    ) or not (factor > 0 and scale > 0):
        return None
    x, y, w, h = (v * factor for v in rect)
    # Attachment sizes can round at the output edge. Allow a pixel of rounding,
    # but never extend the admitted pixel domain outside the PNG.
    if not (x >= 0 and y >= 0 and w > 0 and h > 0
            and x + w <= frame["width"] + 1 and y + h <= frame["height"] + 1
            and abs(w - bounds[2] * factor * scale) <= 1
            and abs(h - bounds[3] * factor * scale) <= 1):
        return None
    return x, y, w, h


def pixel_point(pixel, rect, bounds):
    """Where a served pixel lies in the window's points: its top-left corner. A click presses there and a viewer's
    question asks there, so where two controls meet both mean the same one."""
    (sx, sy, sw, sh), (ox, oy, w, h) = rect, bounds
    return ox + (pixel[0] - sx) * w / sw, oy + (pixel[1] - sy) * h / sh


def content_box(frame, rect):
    """The whole pixels of ``frame`` that the content ``rect`` covers -> (x, y, w, h); a side may be empty."""
    x, y, w, h = rect
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    return x0, y0, min(frame["width"], int(math.ceil(x + w))) - x0, min(frame["height"], int(math.ceil(y + h))) - y0


def sample_pixels(crop, frame, rect):
    """The served pixels themselves, compressed, as the anchor a semantic press is proved against. The copy is
    made from the frame this call serves, with the store unlocked, exactly as its PNG is written."""
    box = content_box(frame, rect)
    if box[2] <= 0 or box[3] <= 0:
        return {"problem": "empty_content"}
    if box[2] * box[3] * 3 > SAMPLE_CAP_B:
        return {"problem": "image_too_large"}
    try:
        raw = crop(frame["buffer"], box)
    except Exception as exc:  # noqa: BLE001 - without the served pixels a semantic press has no anchor and says so
        return {"problem": f"{type(exc).__name__}: {exc}"}
    if len(raw) != box[2] * box[3] * 3:
        return {"problem": "short_copy"}
    return {"box": box, "blob": zlib.compress(raw, 1), "bytes": len(raw)}


def served_pixels(sample):
    """The served sample's own RGB bytes, or None. Kept compressed between calls and expanded once per click."""
    if sample is None or "blob" not in sample:
        return None
    raw = zlib.decompress(sample["blob"])
    return raw if len(raw) == sample["bytes"] else None


def anchor_box(bounds, image, point_px, frame_pt, sample):
    """The pixel box that must still look as it was served, and how much of the element it covers.

    The element's OWN rectangle, clipped to the served content: a change anywhere inside the thing about to be
    pressed -- its far-side label, its icon, its state -- counts, while a caret or a clock in the element
    beside it does not. An element larger than ``ANCHOR_MAX_PX`` would make that comparison a whole-window one,
    so there only the chosen pixel's neighbourhood is compared and the receipt says so (``neighbourhood``).
    Returns (box, scope) or None."""
    sx, sy, sw, sh = image[2]
    ox, oy, w, h = bounds
    fx, fy, fw, fh = frame_pt
    ex0, ey0 = sx + (fx - ox) * sw / w, sy + (fy - oy) * sh / h
    ex1, ey1 = ex0 + fw * sw / w, ey0 + fh * sh / h
    bx, by, bw, bh = sample["box"]
    x0, y0 = max(ex0, sx, bx), max(ey0, sy, by)
    x1, y1 = min(ex1, sx + sw, bx + bw), min(ey1, sy + sh, by + bh)
    if not (x0 < x1 and y0 < y1):
        return None  # rounding must not give an empty intersection a pixel
    scope = "element"
    if (math.ceil(x1) - math.floor(x0)) * (math.ceil(y1) - math.floor(y0)) > ANCHOR_MAX_PX:
        scope = "neighbourhood"
        rx, ry = ANCHOR_PATCH_PT * sw / w, ANCHOR_PATCH_PT * sh / h
        x0, y0 = max(x0, point_px[0] - rx), max(y0, point_px[1] - ry)
        x1, y1 = min(x1, point_px[0] + rx), min(y1, point_px[1] + ry)
        if not (x0 < x1 and y0 < y1):
            return None
    return (math.floor(x0), math.floor(y0), math.ceil(x1) - math.floor(x0), math.ceil(y1) - math.floor(y0)), scope


def crop_bytes(box, pixels, sample):
    sx, sy, sw, sh = sample['box']
    x, y, w, h = box
    if not (sx <= x < x + w <= sx + sw and sy <= y < y + h <= sy + sh):
        return None
    return b''.join(pixels[i:i + 3 * w] for i in (((row - sy) * sw + x - sx) * 3 for row in range(y, y + h)))


def live_pixels(store, crop, image, box, served, sample, context, bounds):
    """Compare the control and context against one settled live frame without holding its native surface afterwards."""
    extra = {} if context is None or context == box else {'context_box': list(context)}
    facts = {'box': list(box), **extra}
    with store.cond:
        current, seq = store.frame, store.seq
        if store.stop is not None or store.discards != image[1] or current is None:
            return False, {**facts, 'anchor': 'no_live_frame'}
        if current['seq'] != seq:
            return False, {**facts, 'anchor': 'unsettled', 'live_seq': seq}
    if (current['mapping_epoch'] != image[4] or (current['width'], current['height']) != image[3]
            or pixel_rect(current, bounds) != image[2]):
        return False, {**facts, 'anchor': 'mapping_changed'}
    failure = {}
    try:
        for part, area in [('element', box)] + ([('context', context)] if extra else []):
            expected, live = crop_bytes(area, served, sample), crop(current['buffer'], area)
            if expected is None or len(expected) != len(live) or len(live) != 3 * area[2] * area[3]:
                failure = {'anchor': 'short_copy', 'anchor_part': part}
            elif expected != live:
                failure = {'anchor': 'changed', 'anchor_part': part}
            if failure:
                break
    except Exception as exc:  # noqa: BLE001 - a missing crop is no visual proof
        failure = {'anchor': f'{type(exc).__name__}: {exc}'}
    with store.cond:
        if store.stop is not None or store.discards != image[1] or store.frame is not current or store.seq != seq:
            return False, {**facts, 'anchor': 'unsettled', 'live_seq': store.seq}
    return not failure, {**facts, 'anchor': 'unchanged', 'live_seq': seq, **failure}
