// The product's mark and the few line icons of the page.
const line = (path, width = 2.3, extra = "") =>
  `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra}>${path}</svg>`;

const MARK =
  '<path fill="currentColor" d="M589.99 252.1A8 8 0 0 1 598.78 242.47A267.08 267.08 0 0 1 757.16 320.68C801.52 365.95 822.7 419.83 832.3 463.36A328 328 0 0 1 255.12 737.96C245.26 725.54 232.08 707.09 215.94 678.26C201.86 653.11 184.64 618.47 169.64 577.52C150.3 524.72 143.13 484.58 143.13 448.22C143.13 401.88 154.77 348.74 188.14 302.02C205.09 278.29 238.92 240.44 301.52 213.68C334.55 199.56 368.47 191.57 405.94 185.98C420.08 183.87 433.73 182.25 443.23 181.33C451.69 180.51 459.49 179.99 466.9 180.05C475.2 180.12 483.01 180.92 490.81 182.72A98 98 0 0 1 542.47 342.81C512.01 377.56 465.28 381.32 425.15 409.26A152 152 0 1 0 661.69 507.61C657.37 483.11 641.06 425.78 566.84 367.01A8 8 0 0 1 565.56 355.74A124 124 0 0 0 589.99 252.1Z"/><circle fill="#e0200a" cx="354.2" cy="276.1" r="58"/>';

export const ICONS = {
  logo: `<svg viewBox="0 0 1024 1024" aria-hidden="true"><rect width="1024" height="1024" fill="#e5dcdc"/><g color="#130d11">${MARK}</g></svg>`,
  search: line('<circle cx="8.6" cy="8.6" r="5.6"/><path d="m13 13 4.4 4.4"/>', 2.2),
  list: line('<path d="M3 5.5h14M3 10h14M3 14.5h9"/>'),
  arrow: '<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 24h34M27 10l14 14-14 14"/></svg>',
  plus: line('<path d="M10 3.5v13M3.5 10h13"/>', 2.6),
  close: line('<path d="m4 4 12 12M16 4 4 16"/>', 2.4),
  enlarge: line('<path d="M12 3h5v5M8 17H3v-5M17 3l-6 6M3 17l6-6"/>', 2.2, ' class="a"'),
  shrink: line('<path d="m4 4 12 12M16 4 4 16"/>', 2.4, ' class="b"'),
  again: line('<path d="M16.2 10a6.2 6.2 0 1 1-1.9-4.4M16.4 2.8v3.4H13"/>', 2.2),
  copy:
    line('<rect x="7" y="7" width="10" height="10" rx="2.6"/><path d="M13 7V5.6A2.6 2.6 0 0 0 10.4 3H5.6A2.6 2.6 0 0 0 3 5.6v4.8A2.6 2.6 0 0 0 5.6 13H7"/>', 1.8, ' class="cp"') +
    line('<path d="m4 10.5 4 4 8-9"/>', 2.4, ' class="ok"'),
  cursor:
    '<svg viewBox="0 0 24 24" width="30" height="30"><path d="M5 2.6v17.2l4.6-4.3 2.9 6.6 3-1.3-2.9-6.5h6.2z" fill="#0b0b0c" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>',
};
