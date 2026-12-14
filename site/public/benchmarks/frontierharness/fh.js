/* FrontierHarness results page: ranking, formatting, brand marks, the leaderboard, the scatter and the page's start.
   Data: window.FH (data.js), marks: window.MARKS (marks.js). No network, no dependencies. The data is needed; the
   marks are not: they load on their own, and until they are in (or if they never come) every harness shows the plain mark. */
(function () {
  const FH = window.FH;
  let MARKS = window.MARKS || {};
  const X = (window.FHX = {});
  if (!FH) { X.missing = 'data.js'; return; }
  X.useMarks = () => { MARKS = window.MARKS || {}; }; // marks.js may land after this script
  const PLAIN = { viewBox: '0 0 24 24', path: 'M12 2 22 12 12 22 2 12Z' }; // the diamond of a harness without a vendor mark
  X.FH = FH;
  X.models = FH.models;
  X.ouro = FH.harnesses[0];
  X.modelLabel = (m) => (m === 'all' ? 'All 5 models' : FH.models.find((x) => x.id === m).label);
  X.stat = (h, m) => (m === 'all' ? h.all : h.per[m]);

  /* Rows of one view, best pass rate first; equal rates share a rank (1, 2, 2, 4). Ouroboros leads its own ties. */
  X.rows = function (m) {
    const rows = FH.harnesses.map((h) => ({ h, s: X.stat(h, m) }));
    rows.sort((a, b) => b.s.p - a.s.p || (a.h.id === 'ouroboros' ? -1 : b.h.id === 'ouroboros' ? 1 : a.h.label.localeCompare(b.h.label)));
    let prev = null, rank = 0;
    rows.forEach((r, i) => { if (r.s.p !== prev) { rank = i + 1; prev = r.s.p; } r.rank = rank; });
    rows.forEach((r) => { r.tied = rows.filter((o) => o.s.p === r.s.p).length > 1; });
    return rows;
  };
  X.ouroRow = (m) => X.rows(m).find((r) => r.h.id === 'ouroboros');
  X.bestOther = (m) => X.rows(m).find((r) => r.h.id !== 'ouroboros');
  /* Ouroboros' standing on a view in a few words: "#1 of 23, +4.84 points" or "#6 of 23". */
  X.standing = function (m) {
    const o = X.ouroRow(m), b = X.bestOther(m);
    const lead = Math.round((o.s.p - b.s.p) * 100) / 100; // the difference of the rates as shown, so the reader's own subtraction matches
    if (o.rank === 1 && !o.tied) return { rank: 1, text: '#1 of 23', lead, best: b };
    return { rank: o.rank, text: '#' + o.rank + ' of 23' + (o.tied ? ' (tied)' : ''), lead, best: b };
  };

  /* Harnesses no other harness beats on both pass rate and cost (cheapest first). */
  X.frontier = function (m) {
    const pts = FH.harnesses.map((h) => ({ h, s: X.stat(h, m) })).sort((a, b) => a.s.cost - b.s.cost || b.s.p - a.s.p);
    const out = []; let best = -1;
    pts.forEach((p) => { if (p.s.p > best) { out.push(p); best = p.s.p; } });
    return out;
  };

  X.pct = (v, d = 2) => v.toFixed(d) + '%';
  X.usd = (v) => '$' + (v < 0.3 ? v.toFixed(3) : v.toFixed(2));
  X.pts = (v) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2) + ' pp';
  X.esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

  /* A mark: a vendor's own mark in its own colours (marks.js; source and license in LICENSE-brand-marks.txt), the
     Ouroboros app icon as a tile, and a plain diamond where no vendor mark is known (never a letter or an invented logo). */
  X.mark = function (key, size, cls) {
    const m = MARKS[key] || MARKS.generic || PLAIN;
    cls = cls || '';
    if (key === 'ouroboros' && m.body) {
      return `<svg class="mk mk-ouro ${cls}" width="${size}" height="${size}" viewBox="0 0 1024 1024" aria-hidden="true"><rect width="1024" height="1024" rx="236" fill="${m.bg}"/><path d="${m.body}" fill="${m.ink}"/><circle cx="${m.eye[0]}" cy="${m.eye[1]}" r="${m.eye[2]}" fill="${m.red}"/></svg>`;
    }
    const k = MARKS[key] ? key : 'generic';
    return `<svg class="mk mk-${k} ${cls}" width="${size}" height="${size}" viewBox="${m.viewBox}" aria-hidden="true">${X.markInner(m, 'currentColor')}</svg>`;
  };
  /* The drawing of a mark: a brand's own colours where its mark has them, one ink where the mark is monochrome. */
  let drawn = 0;
  X.markInner = function (m, ink) {
    if (m.inner && m.mono) return `<g fill="${ink}" fill-rule="evenodd">${m.inner}</g>`;
    if (m.inner) { // a coloured mark may carry gradients: each drawing gets ids of its own
      const n = ++drawn;
      return m.inner.replace(/currentColor/g, ink).replace(/ id="([^"]+)"/g, ` id="$1-${n}"`).replace(/url\(#([^)]+)\)/g, `url(#$1-${n})`);
    }
    return `<path d="${m.path}" fill="${ink}" fill-rule="evenodd"/>`;
  };
  X.hasBrand = (h) => h.mark !== 'generic' && !!MARKS[h.mark];
  X.name = (h) => h.label.replace('DeepSeek Harness: ', 'DeepSeek ');

  /* ---------------- leaderboard (HTML rows) ---------------- */
  /* opts: {model, limit, domain:[lo,hi], cols:['p','cost','cache'], sort:'p'|'cost'|'cache', keep:[ids always shown]} */
  X.boardRows = function (opts) {
    const m = opts.model || 'all';
    let rows = X.rows(m);
    const sort = opts.sort || 'p';
    if (sort === 'cost') rows = rows.slice().sort((a, b) => a.s.cost - b.s.cost);
    if (sort === 'cache') rows = rows.slice().sort((a, b) => b.s.cache - a.s.cache);
    if (!opts.limit || opts.limit >= rows.length) return rows;
    const ids = new Set([...rows.slice(0, opts.limit).map((r) => r.h.id), ...(opts.keep || [])]);
    return rows.filter((r) => ids.has(r.h.id)); // a kept row stands where the chosen order puts it
  };
  X.barWidth = function (v, domain) {
    const [lo, hi] = domain; return Math.max(1.5, Math.min(100, ((v - lo) / (hi - lo)) * 100));
  };

  /* ---------------- scatter (SVG string) ---------------- */
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  X.textWidth = (text, font) => { ctx.font = font; return ctx.measureText(text).width; };

  function niceLogTicks(lo, hi) {
    const cand = [0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 2.5, 3];
    let t = cand.filter((v) => v >= lo && v <= hi);
    while (t.length > 6) t = t.filter((_, i) => i % 2 === 0);
    return t;
  }
  function niceLinTicks(lo, hi, maxTicks) {
    const span = hi - lo, raw = span / (maxTicks || 6);
    const steps = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10];
    const step = steps.find((s) => s >= raw) || 10;
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(4));
    return out;
  }

  /* opts: {model, w, h, theme:'dark'|'light', pad:{l,r,t,b}, scale:'log'|'lin', xDomain, yDomain, xTicks, yTicks,
            labels:'auto'|'few'|ids[], frontier:'line'|'steps'|null, shade:bool, ui:1 (font scale), bigOuro:bool,
            dotR, brandR, ouroSize, valueLabels:bool, axisTitles:bool, xTitle, yTitle, betterHint:bool,
            labelSlack: px a label may reach left of the plot (default 40 * ui),
            headroom: percentage points of empty axis kept above the top point (default 0)} */
  X.scatter = function (o) {
    const m = o.model || 'all', W = o.w, H = o.h, ui = o.ui || 1, dark = o.theme !== 'light';
    const pad = Object.assign({ l: 64 * ui, r: 28 * ui, t: 24 * ui, b: 58 * ui }, o.pad || {});
    const pts = FH.harnesses.map((h) => ({ h, s: X.stat(h, m) }));
    const costs = pts.map((p) => p.s.cost), ps = pts.map((p) => p.s.p);
    const useLog = o.scale ? o.scale === 'log' : Math.max(...costs) / Math.min(...costs) > 2.5; // log only when prices spread wide
    let [x0, x1] = o.xDomain || [Math.min(...costs) * 0.88, Math.max(...costs) * 1.05];
    let [y0, y1] = o.yDomain || [Math.floor(Math.min(...ps) - 1.5), Math.ceil(Math.max(...ps) + 1.8) + (o.headroom || 0)];
    const fx = useLog ? (v) => pad.l + ((Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0))) * (W - pad.l - pad.r)
                      : (v) => pad.l + ((v - x0) / (x1 - x0)) * (W - pad.l - pad.r);
    const fy = (v) => pad.t + (1 - (v - y0) / (y1 - y0)) * (H - pad.t - pad.b);
    const C = dark
      ? { grid: 'rgba(255,255,255,0.07)', tick: 'rgba(255,255,255,0.52)', dot: '#5e5e60', dotHi: '#a2a2a4', disc: '#f4f4f5', discInk: '#0b0b0c', name: 'rgba(255,255,255,0.94)', sub: 'rgba(255,255,255,0.56)', red: '#e0263c', redText: '#ff5a6a', shade: 'rgba(255,255,255,0.035)', axis: 'rgba(255,255,255,0.14)' }
      : { grid: 'rgba(11,11,12,0.07)', tick: 'rgba(11,11,12,0.5)', dot: '#bbbbbc', dotHi: '#858586', disc: '#ffffff', discInk: '#0b0b0c', name: '#0b0b0c', sub: 'rgba(11,11,12,0.58)', red: '#e0263c', redText: '#c3202f', shade: 'rgba(11,11,12,0.035)', axis: 'rgba(11,11,12,0.14)' };
    const F = (wgt, size) => `${wgt} ${size * ui}px Inter, -apple-system, system-ui, sans-serif`;
    let s = '';
    const xt = o.xTicks || (useLog ? niceLogTicks(x0, x1) : niceLinTicks(x0, x1, 6));
    const yt = o.yTicks || niceLinTicks(y0, y1, 6).filter((v) => Number.isInteger(v));
    // grid
    yt.forEach((v) => { s += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${fy(v)}" y2="${fy(v)}" stroke="${C.grid}" stroke-width="${1 * ui}"/>`; s += `<text x="${pad.l - 14 * ui}" y="${fy(v) + 4.5 * ui}" text-anchor="end" fill="${C.tick}" style="font:${F(600, 13)}">${v}%</text>`; });
    xt.forEach((v) => { s += `<line x1="${fx(v)}" x2="${fx(v)}" y1="${pad.t}" y2="${H - pad.b}" stroke="${C.grid}" stroke-width="${1 * ui}"/>`; s += `<text x="${fx(v)}" y="${H - pad.b + 26 * ui}" text-anchor="middle" fill="${C.tick}" style="font:${F(600, 13)}">$${v < 1 ? v.toFixed(2) : v.toFixed(1)}</text>`; });
    if (o.axisTitles !== false) {
      s += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 8 * ui}" text-anchor="middle" fill="${C.tick}" style="font:${F(600, 13)}">${o.xTitle || (useLog ? 'Cost per task, USD (log scale) →' : 'Cost per task, USD →')}</text>`;
      s += `<text transform="translate(${16 * ui} ${(pad.t + H - pad.b) / 2}) rotate(-90)" text-anchor="middle" fill="${C.tick}" style="font:${F(600, 13)}">${o.yTitle || 'Pass rate →'}</text>`;
    }
    const front = X.frontier(m);
    const frontIds = new Set(front.map((p) => p.h.id));
    // dominated zone: everything right of and below the frontier's top point
    if (o.shade) {
      const top = front[front.length - 1];
      s += `<rect x="${fx(top.s.cost)}" y="${fy(top.s.p)}" width="${W - pad.r - fx(top.s.cost)}" height="${H - pad.b - fy(top.s.p)}" fill="${C.shade}"/>`;
    }
    if (o.frontier) {
      let d = '';
      front.forEach((p, i) => {
        const x = fx(p.s.cost), y = fy(p.s.p);
        if (i === 0) d += `M${x} ${y}`;
        else if (o.frontier === 'steps') { const py = fy(front[i - 1].s.p); d += `L${x} ${py}L${x} ${y}`; }
        else d += `L${x} ${y}`;
      });
      s += `<path d="${d}" fill="none" stroke="${C.red}" stroke-width="${3 * ui}" stroke-linejoin="round" stroke-linecap="round" ${o.frontierDash ? `stroke-dasharray="${2 * ui} ${7 * ui}"` : ''} opacity="0.95"/>`;
    }
    // which points get a label
    let labelIds;
    if (Array.isArray(o.labels)) labelIds = new Set(o.labels);
    else if (o.labels === 'frontier') labelIds = new Set(['ouroboros', 'claude-code', ...front.map((p) => p.h.id)]);
    else {
      const top = X.rows(m).slice(0, o.labels === 'few' ? 3 : 6).map((r) => r.h.id);
      labelIds = new Set(['ouroboros', 'claude-code', 'codex', ...front.map((p) => p.h.id), ...top]);
      if (o.labels !== 'few') { ['antigravity-cli', 'copilot-cli'].forEach((id) => labelIds.add(id)); FH.harnesses.filter(X.hasBrand).forEach((h) => labelIds.add(h.id)); }
    }
    const dotR = (o.dotR || 5) * ui, brandR = (o.brandR || 15) * ui, ouroSize = (o.ouroSize || 40) * ui;
    const W0 = pad.l, W1 = W - pad.r, H0 = pad.t, H1 = H - pad.b;
    const hit = (b, q) => !(b.x1 < q.x0 || b.x0 > q.x1 || b.y1 < q.y0 || b.y0 > q.y1);
    const inside = (b) => b.x0 >= W0 - (o.labelSlack == null ? 40 * ui : o.labelSlack) && b.x1 <= W1 + 4 && b.y0 >= H0 - 6 && b.y1 <= H1 + 2;
    const square = (x, y, r) => ({ x0: x - r, y0: y - r, x1: x + r, y1: y + r });
    /* A label: its text, its size and the places it may take around a mark of radius r, nearest first. */
    const label = (p, r) => {
      const big = p.h.id === 'ouroboros', x = fx(p.s.cost), y = fy(p.s.p);
      const nameF = big ? F(800, 19) : F(700, 14.5), subF = big ? F(700, 13.5) : F(600, 12.5);
      const name = X.name(p.h), sub = o.valueLabels === false ? '' : `${X.pct(p.s.p)} · ${X.usd(p.s.cost)}`;
      const tw = Math.max(X.textWidth(name, nameF), sub ? X.textWidth(sub, subF) : 0), th = (big ? 21 : 16) * ui + (sub ? 16 * ui : 0), gap = 8 * ui;
      const at = [
        ['r', x + r + gap, y - th / 2], ['l', x - r - gap - tw, y - th / 2], ['t', x - tw / 2, y - r - gap - th], ['b', x - tw / 2, y + r + gap],
        ['tr', x + r * 0.6, y - r - th - 2 * ui], ['br', x + r * 0.6, y + r + 2 * ui], ['tl', x - r * 0.6 - tw, y - r - th - 2 * ui], ['bl', x - r * 0.6 - tw, y + r + 2 * ui],
        ['l', x - r - gap - tw - 22 * ui, y - th / 2 - 18 * ui], ['l', x - r - gap - tw - 22 * ui, y - th / 2 + 18 * ui], ['r', x + r + gap + 26 * ui, y - th / 2 - 22 * ui], ['r', x + r + gap + 26 * ui, y - th / 2 + 22 * ui],
        ['t', x - tw / 2, y - r - gap - th - 24 * ui], ['b', x - tw / 2, y + r + gap + 24 * ui],
      ].map(([side, tx, ty]) => ({ side, tx, ty, x0: tx - 3, y0: ty - 2, x1: tx + tw + 3, y1: ty + th + 2 }));
      return { big, name, sub, nameF, subF, tw, at };
    };
    const line = []; // the frontier line as small boxes
    if (o.frontier) {
      front.forEach((p, i) => {
        if (!i) return;
        const a = front[i - 1], ax = fx(a.s.cost), ay = fy(a.s.p), bx = fx(p.s.cost), by = fy(p.s.p);
        const segs = o.frontier === 'steps' ? [[ax, ay, bx, ay], [bx, ay, bx, by]] : [[ax, ay, bx, by]];
        segs.forEach(([x0s, y0s, x1s, y1s]) => {
          const n = Math.max(2, Math.ceil(Math.hypot(x1s - x0s, y1s - y0s) / (5 * ui)));
          for (let k = 0; k <= n; k++) { const t = k / n; line.push(square(x0s + (x1s - x0s) * t, y0s + (y1s - y0s) * t, 3 * ui)); }
        });
      });
    }
    /* Ouroboros is always named, and its label takes its place before any logo does: clear of the frontier line and of
       every other harness's point where it can be, clear of the points otherwise, inside the picture at the least. */
    const me = pts.find((p) => p.h.id === 'ouroboros'), mine = label(me, ouroSize / 2);
    const tile = square(fx(me.s.cost), fy(me.s.p), ouroSize / 2);
    const others = pts.filter((p) => p !== me).map((p) => square(fx(p.s.cost), fy(p.s.p), dotR));
    const named = !labelIds.has('ouroboros') ? null
      : [(b) => !line.some((q) => hit(b, q)) && !others.some((q) => hit(b, q)), (b) => !others.some((q) => hit(b, q)), () => true]
        .reduce((got, ok) => got || mine.at.find((b) => inside(b) && ok(b)), null);
    /* Who keeps a logo. In turn (the two harnesses the page compares Ouroboros with, the frontier, then by pass rate) a
       logo is drawn only where it reaches neither into the Ouroboros tile or its label, nor onto a logo already placed,
       nor onto another harness's point; a harness without a logo is a dot. So no mark sits on a logo, and where the
       harnesses crowd the plot shows dots. Dots are drawn last: one that falls on the Ouroboros tile stays in sight. */
    const logo = new Set(['ouroboros']), discs = [], kept = named ? [tile, named] : [tile];
    const reaches = (c, b) => Math.hypot(Math.max(b.x0 - c.x, 0, c.x - b.x1), Math.max(b.y0 - c.y, 0, c.y - b.y1)) < c.r;
    const turn = (p) => (p.h.id === 'claude-code' || p.h.id === 'codex' ? 0 : frontIds.has(p.h.id) ? 1 : 2);
    pts.filter((p) => p !== me && X.hasBrand(p.h)).sort((a, b) => turn(a) - turn(b) || b.s.p - a.s.p).forEach((p) => {
      const c = { x: fx(p.s.cost), y: fy(p.s.p), r: brandR };
      if (kept.some((b) => reaches(c, b)) || discs.some((q) => Math.hypot(c.x - q.x, c.y - q.y) < c.r + q.r)) return;
      if (pts.some((q) => q !== p && q !== me && Math.hypot(c.x - fx(q.s.cost), c.y - fy(q.s.p)) < c.r + dotR)) return;
      discs.push(c); logo.add(p.h.id);
    });
    const radius = (p) => (p === me ? ouroSize / 2 : logo.has(p.h.id) ? brandR : dotR);
    const layer = (p) => (p === me ? 1 : logo.has(p.h.id) ? 0 : frontIds.has(p.h.id) || labelIds.has(p.h.id) ? 3 : 2);
    const order = pts.slice().sort((a, b) => layer(a) - layer(b));
    let pg = '';
    order.forEach((p) => {
      const x = fx(p.s.cost), y = fy(p.s.p), id = p.h.id;
      const tip = `data-id="${id}" data-x="${x.toFixed(1)}" data-y="${y.toFixed(1)}"`;
      if (id === 'ouroboros' && !MARKS.ouroboros) {
        pg += `<g class="pt pt-ouro" ${tip}><circle cx="${x}" cy="${y}" r="${ouroSize / 3}" fill="${C.red}"/></g>`;
      } else if (id === 'ouroboros') {
        const z = ouroSize;
        pg += `<g class="pt pt-ouro" ${tip}><svg x="${x - z / 2}" y="${y - z / 2}" width="${z}" height="${z}" viewBox="0 0 1024 1024"><rect width="1024" height="1024" rx="236" fill="${MARKS.ouroboros.bg}"/><path d="${MARKS.ouroboros.body}" fill="${MARKS.ouroboros.ink}"/><circle cx="${MARKS.ouroboros.eye[0]}" cy="${MARKS.ouroboros.eye[1]}" r="${MARKS.ouroboros.eye[2]}" fill="${MARKS.ouroboros.red}"/></svg></g>`;
      } else if (logo.has(id)) {
        const mk = MARKS[p.h.mark], [, , vw, vh] = mk.viewBox.split(' ').map(Number), z = brandR * 1.08;
        pg += `<g class="pt" ${tip}><circle cx="${x}" cy="${y}" r="${brandR}" fill="${C.disc}" ${dark ? '' : `style="filter:drop-shadow(0 1px 2px rgba(28,33,51,.10)) drop-shadow(0 4px 10px rgba(28,33,51,.10))"`}/><svg x="${x - z / 2}" y="${y - z / 2}" width="${z}" height="${z}" viewBox="${mk.viewBox}">${X.markInner(mk, C.discInk)}</svg></g>`;
      } else {
        const hi = frontIds.has(id) || labelIds.has(id);
        pg += `<g class="pt" ${tip}><circle cx="${x}" cy="${y}" r="${hi ? dotR * 1.15 : dotR}" fill="${hi ? C.dotHi : C.dot}" stroke="${dark ? '#0b0b0c' : '#ffffff'}" stroke-width="${2.2 * ui}"/></g>`;
      }
    });
    // labels: Ouroboros in its place, then the frontier, then harnesses with a logo, then the rest, each in the first free place
    const boxes = line.concat(order.map((p) => square(fx(p.s.cost), fy(p.s.p), radius(p) + 2)), named ? [named] : []);
    let lg = '';
    const write = (L, b) => {
      const end = b.side === 'l' || b.side === 'tl' || b.side === 'bl', mid = b.side === 't' || b.side === 'b';
      const ax = end ? b.tx + L.tw : mid ? b.tx + L.tw / 2 : b.tx, anchor = end ? 'end' : mid ? 'middle' : 'start', y = b.ty + (L.big ? 17 : 13) * ui;
      const edge = `paint-order="stroke" stroke="${dark ? '#0b0b0c' : '#ffffff'}" stroke-width="${3 * ui}" stroke-linejoin="round"`; // letters stay readable over a line or a dot
      lg += `<text x="${ax}" y="${y}" text-anchor="${anchor}" fill="${L.big ? C.redText : C.name}" ${edge} style="font:${L.nameF}">${X.esc(L.name)}</text>`;
      if (L.sub) lg += `<text x="${ax}" y="${y + 16 * ui}" text-anchor="${anchor}" fill="${L.big ? C.name : C.sub}" ${edge} style="font:${L.subF}">${L.sub}</text>`;
    };
    /* Where the Ouroboros label found no place clear of the other points, it is drawn under the marks: a point it
       crosses stays in sight and keeps its tip. */
    let under = '';
    if (named) { write(mine, named); if (others.some((q) => hit(named, q))) { under = lg; lg = ''; } }
    const rank = (p) => (frontIds.has(p.h.id) ? 1 : logo.has(p.h.id) ? 2 : 3);
    order.filter((p) => p !== me && labelIds.has(p.h.id)).sort((a, b) => rank(a) - rank(b) || b.s.p - a.s.p).forEach((p) => {
      const L = label(p, radius(p)), b = L.at.find((q) => inside(q) && !boxes.some((x) => hit(q, x)));
      if (!b) return; // no room: the point keeps its tip
      boxes.push(b); write(L, b);
    });
    const svg = `<svg class="scatter" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Pass rate against cost per task for 23 harnesses, ${X.esc(X.modelLabel(m))}">${s}${under}${pg}${lg}</svg>`;
    return { svg, front, fx, fy };
  };

  /* hover/tap tooltips for a rendered scatter: host is a positioned element containing the svg */
  X.bindTips = function (host, m, theme) {
    let tip = host.querySelector('.tip');
    if (!tip) { tip = document.createElement('div'); tip.className = 'tip ' + (theme || ''); host.appendChild(tip); }
    if (!host.dataset.tips) { // once per plot: a tap anywhere but on a point closes the open tip
      host.dataset.tips = '1';
      document.addEventListener('pointerdown', (e) => {
        const open = host.querySelector('.tip.on');
        if (open && !(e.target.closest && e.target.closest('.pt'))) open.classList.remove('on');
      });
    }
    const svg = host.querySelector('svg.scatter');
    const marks = [...svg.querySelectorAll('.pt')];
    const show = (g) => {
      const vb = svg.viewBox.baseVal, sc = svg.getBoundingClientRect().width / vb.width;
      /* Harnesses that share one spot are named together, best first: the tip never shows one of them for the other. */
      const here = new Set(marks.filter((q) => Math.hypot(+q.dataset.x - +g.dataset.x, +q.dataset.y - +g.dataset.y) * sc < 3).map((q) => q.dataset.id));
      tip.innerHTML = X.rows(m).filter((r) => here.has(r.h.id)).map((r) =>
        `<b>${X.esc(r.h.label)}</b><span>#${r.rank} · ${X.pct(r.s.p)} pass rate</span><span>${X.usd(r.s.cost)} per task · ${r.s.cache.toFixed(1)}% cache</span>`).join('');
      const x = +g.dataset.x * sc, y = +g.dataset.y * sc, reach = g.getBoundingClientRect().height / 2 + 10;
      // the tip stands over its point, or under it where there is no room above, and never on it
      tip.style.left = '0px'; // measured at full width, not squeezed by where the last tip stood
      tip.style.left = Math.max(0, Math.min(x - tip.offsetWidth / 2, svg.getBoundingClientRect().width - tip.offsetWidth)) + 'px';
      tip.style.top = (y - reach - tip.offsetHeight >= 0 ? y - reach - tip.offsetHeight : y + reach) + 'px';
      tip.classList.add('on');
    };
    /* The pointer picks the nearest point: among the marks it is on, or, for a click or a tap that is on none, within
       reach of one. Hover and click so name the same harness, and a point beside or under a neighbour can still be
       read. The Ouroboros tile is a square: the pointer is on it up to its corners. */
    const shape = new Map(marks.map((g) => [g, { r: g.getBoundingClientRect().width / 2, square: g.classList.contains('pt-ouro') && !!g.querySelector('svg') }]));
    const on = (g, dx, dy, d) => { const m = shape.get(g); return (m.square ? Math.max(Math.abs(dx), Math.abs(dy)) : d) <= m.r + 2; };
    const pick = (e, within) => {
      const box = svg.getBoundingClientRect(), k = svg.viewBox.baseVal.width / box.width;
      const x = (e.clientX - box.left) * k, y = (e.clientY - box.top) * k;
      let near = null, best = Infinity;
      marks.forEach((g) => {
        const dx = (+g.dataset.x - x) / k, dy = (+g.dataset.y - y) / k, d = Math.hypot(dx, dy);
        if (d < best && within(g, dx, dy, d)) { best = d; near = g; }
      });
      return near;
    };
    /* over: the mark under the pointer. pinned: the mark a click chose; its tip stays open while the pointer is on that
       mark or on none, until another mark is entered, the tip is closed by a click elsewhere, or the pointer leaves. */
    let over = null, pinned = null;
    svg.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'touch') return; // a finger taps
      const g = pick(e, on), shown = tip.classList.contains('on');
      if (!shown) pinned = null; // closed by a click elsewhere
      if (!g) { over = null; if (!pinned) tip.classList.remove('on'); return; }
      if (g !== pinned) { pinned = null; if (g !== over || !shown) show(g); }
      over = g;
    });
    svg.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') { over = null; pinned = null; tip.classList.remove('on'); } });
    svg.addEventListener('click', (e) => { const g = pick(e, on) || pick(e, (q, dx, dy, d) => d <= 30); if (g) { over = g; pinned = g; show(g); } });
  };

  /* FLIP: animate rows from their old place to the new one after a re-render */
  X.flip = function (container, render) {
    const before = new Map();
    container.querySelectorAll('[data-id]').forEach((el) => before.set(el.dataset.id, el.getBoundingClientRect().top));
    render();
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    container.querySelectorAll('[data-id]').forEach((el) => {
      const b = before.get(el.dataset.id);
      if (b === undefined) { el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 220, easing: 'ease-out' }); return; }
      const dy = b - el.getBoundingClientRect().top;
      if (Math.abs(dy) > 1) el.animate([{ transform: `translateY(${dy}px)` }, { transform: 'none' }], { duration: 340, easing: 'cubic-bezier(.2,.7,.2,1)' });
    });
  };
})();

/* Leaderboard renderer: header with sortable numbers, rows, a scale under the bars. */
(function () {
  const X = window.FHX;
  X.DOMAIN = [40, 70];
  X.renderBoard = function (el, o) {
    const m = o.model || 'all', domain = o.domain || X.DOMAIN;
    const sort = matchMedia('(max-width: 760px)').matches ? 'p' : o.sort || 'p'; // the sort header is hidden at this width
    const rows = X.boardRows({ model: m, limit: o.limit, keep: o.keep, sort });
    const focused = el.contains(document.activeElement) ? document.activeElement.dataset.sort : '';
    const ticks = []; for (let v = domain[0]; v <= domain[1]; v += 10) ticks.push(v);
    const head = `<li class="hd" aria-hidden="false"><span>#</span><span></span><span>Harness</span>
      <span></span>
      <button type="button" data-sort="p" ${sort === 'p' ? 'aria-sort="descending"' : ''}>Pass rate</button>
      <button type="button" data-sort="cost" ${sort === 'cost' ? 'aria-sort="ascending"' : ''}>$ / task</button>
      <button type="button" data-sort="cache" ${sort === 'cache' ? 'aria-sort="descending"' : ''}>Cache hits</button></li>`;
    const body = rows.map((r) => {
      const ou = r.h.id === 'ouroboros';
      return `<li class="row${ou ? ' ouro' : ''}" data-id="${r.h.id}">
        <span class="rank">${r.rank}</span>${X.mark(r.h.mark, 22)}
        <span class="nm" title="${X.esc(r.h.label + ' ' + r.h.version)}">${X.esc(X.name(r.h))}</span><span class="m2">${X.usd(r.s.cost)} per task · ${r.s.cache.toFixed(1)}% cache</span>
        <span class="bar"><i style="width:${X.barWidth(r.s.p, domain)}%"></i></span>
        <span class="v">${X.pct(r.s.p)}</span><span class="c">${X.usd(r.s.cost)}</span><span class="k">${r.s.cache.toFixed(1)}%</span></li>`;
    }).join('');
    const scale = `<li class="row scale-row" aria-hidden="true" style="min-height:22px"><span></span><span></span><span></span><span class="scale">${ticks.map((t) => `<span style="left:${X.barWidth(t, domain)}%">${t}%</span>`).join('')}</span><span></span><span></span><span></span></li>`;
    X.flip(el, () => { el.innerHTML = head + body + (o.scale === false ? '' : scale); });
    el.querySelectorAll('.hd button').forEach((b) => b.addEventListener('click', () => o.onSort && o.onSort(b.dataset.sort)));
    if (focused) el.querySelector(`.hd button[data-sort="${focused}"]`).focus();
  };

  /* Model capsules: All 5 models + each model, with Ouroboros' rank on that model */
  X.renderCaps = function (el, current, onPick, withRank) {
    const ids = ['all', ...X.models.map((m) => m.id)];
    const focused = el.contains(document.activeElement) ? document.activeElement.dataset.m : '';
    el.innerHTML = ids.map((id) => {
      const st = X.standing(id);
      const rk = withRank ? `<span class="cap-rank">#${st.rank}</span>` : '';
      return `<li><button type="button" class="cap" data-m="${id}" aria-pressed="${id === current}">${X.esc(X.modelLabel(id))}${rk}</button></li>`;
    }).join('');
    el.querySelectorAll('.cap').forEach((b) => b.addEventListener('click', () => onPick(b.dataset.m)));
    if (focused) el.querySelector(`.cap[data-m="${focused}"]`).focus({ preventScroll: true });
    const on = el.querySelector('.cap[aria-pressed="true"]');
    if (on && el.scrollWidth > el.clientWidth) el.scrollLeft += on.getBoundingClientRect().left - el.getBoundingClientRect().left - 16;
  };
})();

/* Text is measured for label placement, so the page draws again once every Inter weight is in. It never waits for them:
   a font that is slow, blocked or missing leaves the fallback face, not an empty page. */
const FH_WEIGHTS = ['500', '600', '700', '800', '900'];
window.FHX.fontsReady = function () {
  try {
    if (!document.fonts || !document.fonts.load) return Promise.resolve();
    return Promise.all(FH_WEIGHTS.map((w) => document.fonts.load(w + ' 16px Inter'))).then(() => document.fonts.ready).catch(() => {});
  } catch (e) { return Promise.resolve(); }
};

/* A scatter sized to its host. At 1240 px, the page's full width, it is the wide picture. Below that it is drawn at the host's own width, so
   type and marks keep their real size on a phone, a tablet and a narrow window alike; there a label has no room beside
   the tick column, so none may reach it, and the axis keeps room above the top point for the label that goes over it.
   Under 560 px the plot names few harnesses and its marks are smaller. */
window.FHX.fitScatter = function (host, o) {
  const cw = host.clientWidth || 1200;
  if (cw >= 1240) return window.FHX.scatter(o);
  const phone = cw < 560;
  return window.FHX.scatter(Object.assign({}, o, {
    w: cw, h: Math.round(phone ? cw * 1.25 : Math.min(560, Math.max(420, cw * 0.72))), ui: 1,
    labels: phone ? 'few' : 'auto', ouroSize: phone ? 40 : 44, brandR: phone ? 12 : 14, dotR: 5,
    pad: { l: 72, r: 16, t: 18, b: 60 }, labelSlack: 0, headroom: phone ? 3 : 2,
  }));
};
window.FHX.onResize = function (fn) {
  let w = window.innerWidth, t = 0;
  const mq = matchMedia('(max-width: 760px)'); // the board loses its sort header at this width
  if (mq.addEventListener) mq.addEventListener('change', fn); else if (mq.addListener) mq.addListener(fn);
  window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() => { if (Math.abs(window.innerWidth - w) > 40) { w = window.innerWidth; fn(); } }, 180); });
};

/* The five per-model cards: a click opens that model's leaderboard. */
(function () {
  const X = window.FHX;
  X.modelCards = function (el, onPick) {
    el.innerHTML = `<div class="grid5">${X.models.map((mm) => {
      const m = mm.id, rows = X.rows(m), s = X.standing(m), o = X.ouroRow(m);
      const pick = [o, rows.find((r) => r.h.id !== 'ouroboros'), rows.find((r) => r.h.id === 'claude-code'), rows.find((r) => r.h.id === 'codex')];
      const seen = new Set(); const list = pick.filter((r) => r && !seen.has(r.h.id) && seen.add(r.h.id)).sort((a, b) => b.s.p - a.s.p);
      const lead = s.rank === 1 ? `of 23 · ${X.pts(s.lead)} over ${X.esc(s.best.h.label)}` : `of 23${o.tied ? ' (tied)' : ''} · best: ${X.esc(s.best.h.label)} ${X.pct(s.best.s.p)}`;
      return `<button type="button" class="mcard" data-m="${m}"><h3>${X.esc(mm.label)}</h3>
        <div class="big ${s.rank === 1 ? 'win' : ''}">#${s.rank}</div><div class="lead">${lead}</div>
        <ul class="mrows">${list.map((r) => `<li class="${r.h.id === 'ouroboros' ? 'ou' : ''}"><span class="r">${r.rank}</span>${X.mark(r.h.mark, 16)}<span class="n">${X.esc(X.name(r.h))}</span><span class="v">${r.s.p.toFixed(1)}%</span><span class="b"><i style="width:${X.barWidth(r.s.p, X.DOMAIN)}%"></i></span></li>`).join('')}</ul>
        <span class="go">All 23 on this model →</span></button>`;
    }).join('')}</div>`;
    el.querySelectorAll('.mcard').forEach((c) => c.addEventListener('click', () => onPick(c.dataset.m)));
  };
})();

/* The page's start. It draws with what has arrived and draws again when the fonts land. A part that cannot be drawn
   keeps its waiting line and says why, so the page is never an empty field without a word. */
(function () {
  const X = window.FHX, $ = (id) => document.getElementById(id);
  if (!$('board1')) return;
  const waiting = {}; ['board1', 'plot2', 'mcards'].forEach((id) => { waiting[id] = $(id).innerHTML; });
  const fail = (id, why) => {
    const el = $(id); el.innerHTML = waiting[id];
    const line = el.querySelector('.late'); if (!line) return;
    line.classList.add('now');
    const note = document.createElement('small'); note.textContent = why; line.appendChild(note);
  };
  const part = (id, fn) => { try { fn(); } catch (e) { fail(id, 'Reason: ' + ((e && e.message) || e)); } };
  if (X.missing) { Object.keys(waiting).forEach((id) => fail(id, 'Reason: ' + X.missing + ' did not arrive.')); return; }

  const st = { model: 'all', sort: 'p', all: false };
  const more = $('more1');
  function verdict(m) {
    const s = X.standing(m);
    if (s.rank === 1) return `Ouroboros: <b>#1 of 23</b>, ${X.pts(s.lead)} over ${X.esc(s.best.h.label)}`;
    return `Ouroboros: <b>${s.text}</b> on ${X.esc(X.modelLabel(m))}`;
  }
  function pick(m) { st.model = m; draw(); }
  function draw() {
    part('board1', () => {
      X.renderCaps($('caps1'), st.model, pick, false);
      $('verdict1').innerHTML = verdict(st.model);
      X.renderBoard($('board1'), { model: st.model, limit: st.all ? 0 : 10, keep: ['ouroboros', 'claude-code', 'codex'], sort: st.sort, onSort: (k) => { st.sort = k; draw(); } });
      more.textContent = st.all ? 'Show fewer' : 'Show all 23';
      more.hidden = false;
    });
    part('plot2', () => {
      X.renderCaps($('caps2'), st.model, pick, false);
      const host = $('plot2');
      const sc = X.fitScatter(host, { model: st.model, w: 1240, h: 640, theme: 'dark', frontier: 'steps', shade: true, ui: 1.05, ouroSize: 44 });
      host.innerHTML = sc.svg;
      X.bindTips(host, st.model, 'dark');
      const o = X.ouroRow(st.model), cc = X.rows(st.model).find((r) => r.h.id === 'claude-code');
      const onFront = sc.front.some((p) => p.h.id === 'ouroboros');
      $('t3').innerHTML = o.rank === 1 && !o.tied
        ? 'Highest pass rate.<br><span class="red">On the cost frontier.</span>'
        : `Pass rate against cost.<br><span class="red">${X.esc(X.modelLabel(st.model))}.</span>`;
      $('legend2').hidden = false;
      $('verdict2').innerHTML = onFront
        ? `Ouroboros is <b>on the frontier</b> · ${X.usd(o.s.cost)} vs Claude Code ${X.usd(cc.s.cost)}`
        : `${X.usd(o.s.cost)} per task · Claude Code ${X.usd(cc.s.cost)}`;
    });
  }
  const cards = () => part('mcards', () => X.modelCards($('mcards'), (m) => {
    st.model = m; st.all = true; draw();
    $('board').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }));
  X.useMarks(); cards();
  const marks = $('marks'); // the marks load on their own: when they land, the logos replace the plain marks where they stand
  if (marks && !window.MARKS) marks.addEventListener('load', () => { X.useMarks(); cards(); draw(); });
  more.addEventListener('click', () => { st.all = !st.all; draw(); });
  draw();
  X.fontsReady().then(draw); // labels are measured: the plot is laid out again in the real face
  X.onResize(draw);
})();
