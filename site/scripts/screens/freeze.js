// Runs inside the product's own page and returns this moment of it: the visible markup and the CSS rules that touch it.
// Nothing is redrawn. The guide's stage (site/src/guide/stage.js) shows the result in a frame without scripts.
async () => {
  const root = document.documentElement, page = document.body;

  // ---- what lives outside the markup is written into it: values, choices, scroll positions, open dialogs
  for (const field of document.querySelectorAll("textarea")) field.textContent = field.value;
  for (const field of document.querySelectorAll("input")) {
    if (/^(checkbox|radio)$/.test(field.type)) field.toggleAttribute("checked", field.checked);
    else field.setAttribute("value", field.value);
  }
  for (const option of document.querySelectorAll("option")) option.toggleAttribute("selected", option.selected);
  const matches = (element, state) => { try { return element.matches(state); } catch { return false; } };
  const all = [...page.querySelectorAll("*")];
  for (const element of all) {
    if (element.scrollTop > 0 || element.scrollLeft > 0) {
      element.setAttribute("data-fz-scroll", `${Math.round(element.scrollTop)},${Math.round(element.scrollLeft)}`);
    }
    if (element.tagName === "DIALOG") element.toggleAttribute("data-fz-modal", element.open && matches(element, ":modal"));
    if (element.hasAttribute("popover")) element.toggleAttribute("data-fz-pop", matches(element, ":popover-open"));
  }

  // ---- a copy without what is not shown; pictures come along as data
  all.forEach((element, number) => element.setAttribute("data-fz", number));
  const copy = page.cloneNode(true);
  const twin = (element) => copy.querySelector(`[data-fz="${element.getAttribute("data-fz")}"]`);
  const drop = (element) => {
    if (/^(SCRIPT|LINK|TEMPLATE|NOSCRIPT|STYLE)$/.test(element.tagName)) return twin(element)?.remove();
    if (element.tagName !== "OPTION" && getComputedStyle(element).display === "none") return twin(element)?.remove();
    for (const child of element.children) drop(child);
  };
  for (const child of page.children) drop(child);

  /** A picture as a data: address, no larger than `most` pixels; a drawing (SVG) stays as it is. */
  async function picture(url, most = 4096) {
    const blob = await taking.read(url).then((response) => (response.ok ? response.blob() : null)).catch(() => null);
    if (!blob) { taking.lost.add(url); return ""; }
    if (blob.type.startsWith("image/svg")) return `data:image/svg+xml;base64,${btoa(unescape(encodeURIComponent(await blob.text())))}`;
    const image = await createImageBitmap(blob).catch(() => null);
    if (!image) { taking.lost.add(url); return ""; }
    const scale = Math.min(1, most / Math.max(image.width, image.height)), canvas = document.createElement("canvas");
    canvas.width = Math.round(image.width * scale);
    canvas.height = Math.round(image.height * scale);
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/webp", 0.88);
  }
  for (const canvas of all.filter((element) => element.tagName === "CANVAS" && twin(element))) {
    const image = document.createElement("img"), box = canvas.getBoundingClientRect();
    for (const { name, value } of twin(canvas).attributes) if (!/^(width|height)$/.test(name)) image.setAttribute(name, value);
    image.src = canvas.toDataURL("image/webp", 0.88);
    Object.assign(image.style, { width: `${box.width}px`, height: `${box.height}px` });
    twin(canvas).replaceWith(image);
  }
  for (const image of all.filter((element) => element.tagName === "IMG" && element.src && twin(element))) {
    const box = image.getBoundingClientRect(), data = await picture(image.src, 2 * Math.max(box.width, box.height, 1));
    if (data) twin(image).setAttribute("src", data); else twin(image).removeAttribute("src");
    for (const name of ["srcset", "loading"]) twin(image).removeAttribute(name);
  }
  const chosen = getSelection();
  if (!chosen.isCollapsed && chosen.anchorNode === chosen.focusNode && chosen.anchorNode.nodeType === Node.TEXT_NODE) {
    const { startContainer: text, startOffset, endOffset } = chosen.getRangeAt(0), range = document.createRange();
    const same = twin(text.parentElement).childNodes[[...text.parentElement.childNodes].indexOf(text)], mark = document.createElement("span");
    mark.style.cssText = "background: #b9d6fb; border-radius: 3px";
    range.setStart(same, startOffset);
    range.setEnd(same, endOffset);
    range.surroundContents(mark);
  }
  for (const element of [...all, copy, ...copy.querySelectorAll("*")]) element.removeAttribute("data-fz");
  for (const element of copy.querySelectorAll("[title]")) element.removeAttribute("title");
  const comments = document.createNodeIterator(copy, NodeFilter.SHOW_COMMENT);
  for (let comment = comments.nextNode(); comment; comment = comments.nextNode()) comment.remove();
  // the interface sets attributes in whatever order its answers arrive: here they stand by name, the same each time
  for (const element of copy.querySelectorAll("*")) {
    const named = [...element.attributes].sort((one, other) => (one.name < other.name ? -1 : 1));
    for (const attribute of named) element.setAttributeNode(element.removeAttributeNode(attribute));
  }

  // ---- the rules that match this copy in either theme; media queries are answered for this window
  const shadow = document.implementation.createHTMLDocument("");
  const shell = shadow.importNode(root.cloneNode(false), true);
  shell.appendChild(shadow.importNode(copy, true));
  shadow.replaceChild(shell, shadow.documentElement);
  const PARTS = /::?(before|after|placeholder|marker|selection|backdrop|file-selector-button|first-letter|first-line|details-content|-(?:webkit|moz)-[\w-]+|view-transition[\w-]*(\([^)]*\))?)/g;
  const MOMENTS = /:(hover|focus-visible|focus-within|focus|active|visited|target|popover-open|modal|autofill|placeholder-shown|user-invalid|fullscreen)\b/g;
  /** "a, b:is(c, d)" → ["a", "b:is(c, d)"] */
  function alternatives(selector) {
    const found = [""];
    let depth = 0;
    for (const char of selector) {
      if ("([".includes(char)) depth += 1;
      if (")]".includes(char)) depth -= 1;
      if (char === "," && !depth) found.push(""); else found[found.length - 1] += char;
    }
    return found;
  }
  const used = (selector) => alternatives(selector).some((one) => {
    let plain = one.replace(PARTS, "").replace(MOMENTS, "").trim() || "*";
    if (/[>+~]$/.test(plain)) plain += " *";
    if (/^[>+~]/.test(plain)) plain = `* ${plain}`;
    return ["light", "dark"].some((theme) => {
      shell.setAttribute("data-theme", theme);
      try { return Boolean(shadow.querySelector(plain)); } catch { return true; }
    });
  });
  const rules = [];
  let home = ""; // the address of the sheet being read: its pictures are named from there
  function walk(list, place, wraps) {
    [...list].forEach((rule, number) => {
      const at = `${place}.${String(number).padStart(5, "0")}`, kind = rule.constructor.name;
      if (kind === "CSSStyleRule") { if (used(rule.selectorText)) rules.push({ at, wraps, text: rule.cssText, home }); }
      else if (kind === "CSSMediaRule") {
        if (!/prefers-reduced-motion/.test(rule.conditionText) && matchMedia(rule.conditionText).matches) walk(rule.cssRules, at, wraps);
      } else if (kind === "CSSSupportsRule") { if (CSS.supports(rule.conditionText)) walk(rule.cssRules, at, wraps); }
      else if (kind === "CSSLayerBlockRule") walk(rule.cssRules, at, [...wraps, `@layer ${rule.name}`]);
      else if (kind === "CSSContainerRule") walk(rule.cssRules, at, [...wraps, `@container ${rule.conditionText}`]);
      else if (kind === "CSSImportRule") { if (rule.styleSheet) walk(rule.styleSheet.cssRules, at, wraps); }
      else if (kind === "CSSKeyframesRule") rules.push({ at, wraps, text: rule.cssText, frames: rule.name });
      else if (!/^CSS(StartingStyle|Page|ViewTransition|FontFace)Rule$/.test(kind)) rules.push({ at, wraps, text: rule.cssText });
    });
  }
  [...document.styleSheets].forEach((sheet, number) => {
    let list;
    try { list = sheet.cssRules; } catch { return; } // a sheet of another origin
    home = sheet.href || location.href;
    if (!sheet.media.mediaText || matchMedia(sheet.media.mediaText).matches) walk(list, String(number).padStart(3, "0"), []);
  });
  // a picture named by a rule: small ones travel inside the rule
  for (const rule of rules) {
    for (const [whole, address] of rule.text.matchAll(/url\("?((?!data:)[^")]+)"?\)/g)) {
      const data = await picture(new URL(address, rule.home), 88);
      rule.text = rule.text.replace(whole, data ? `url("${data}")` : "none");
    }
    delete rule.home;
  }

  const attributes = (element) => Object.fromEntries([...element.attributes].map(({ name, value }) => [name, value]));
  return { w: innerWidth, h: innerHeight, html: attributes(root), bodyAttrs: attributes(page), body: copy.innerHTML, rules, lost: [...taking.lost] };
}
