// Writes the table of all harnesses into the FrontierHarness page while Vite builds it, so the comparison reads
// without JavaScript. The numbers are the page's own published data.js; the ranks and their formatting come from the
// page's own fh.js, so the table and the interactive board cannot disagree.
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { runInNewContext } from "node:vm";

const PUBLISHED = resolve(import.meta.dirname, "../public/benchmarks/frontierharness");

/** fh.js outside a browser: it finds no board to draw and leaves its ranking and formatting in window.FHX. */
function pageScript() {
  const window = {};
  const document = { createElement: () => ({ getContext: () => ({}) }), getElementById: () => null };
  for (const name of ["data.js", "fh.js"]) runInNewContext(readFileSync(join(PUBLISHED, name), "utf8"), { window, document }, { filename: name });
  return window.FHX;
}

function renderTable() {
  const X = pageScript(), { FH, esc, pct, usd } = X;
  const { tasks, attempts, trials } = FH.meta;
  const odd = FH.harnesses.find((h) => h.all.n !== trials);
  if (odd) throw new Error(`${odd.label} has ${odd.all.n} attempts, not ${trials}: the "Passes of" column needs one denominator`);
  const lead = ["#", "Harness", "Pass rate", "Cost per task", "Cache hits", `Passes of ${trials.toLocaleString("en-US")}`];
  const rows = X.rows("all").map(({ h, s, rank }) => {
    const version = h.label.endsWith(h.version) ? "" : ` <small>${esc(h.version)}</small>`;
    const cells = [pct(s.p), usd(s.cost), `${s.cache.toFixed(1)}%`, s.clean, ...FH.models.map((m) => pct(h.per[m.id].p))];
    return `<tr data-harness="${esc(h.id)}"><td>${rank}</td><th scope="row">${esc(h.label)}${version}</th>${cells.map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
  });
  return [
    `<div class="figures-wrap" tabindex="0" role="region" aria-labelledby="t6"><table class="figures">`,
    `<caption class="visually-hidden">${esc(FH.meta.suite)}: ${FH.harnesses.length} harnesses on the same ${tasks} tasks and ${FH.models.length} open models, ${attempts} attempts each</caption>`,
    `<thead><tr>${lead.map((name) => `<th scope="col" rowspan="2">${name}</th>`).join("")}<th scope="colgroup" colspan="${FH.models.length}">Pass rate on each model</th></tr>`,
    `<tr>${FH.models.map((m) => `<th scope="col">${esc(m.label)}</th>`).join("")}</tr></thead>`,
    `<tbody>`, ...rows, `</tbody>`,
    `</table></div>`,
  ].join("\n");
}

export function frontierharnessTable() {
  return {
    name: "frontierharness-table",
    transformIndexHtml: {
      order: "pre",
      handler: (html, { path }) => (path.startsWith("/benchmarks/frontierharness/") ? html.replace("<!-- harness table -->", renderTable) : html),
    },
  };
}
