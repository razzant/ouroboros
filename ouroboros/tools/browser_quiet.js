// Source: ouroboros/tools/browser_quiet.js. Copy unchanged to skills/ui_design/references/ for standalone use.
(engine => {
  // System speech can bypass the browser's audio output.
  const speech = window.SpeechSynthesis?.prototype ?? window.speechSynthesis;
  if (speech) {
    speech.speak = function (utterance) {
      queueMicrotask(() => utterance.dispatchEvent(
        Object.assign(new Event("error"), { utterance, error: "not-allowed" })));
    };
  }
  if (engine === "chromium") return;  // Launch flags preserve player controls.

  // WebKit has no process mute. Set the native bit before playback.
  const media = HTMLMediaElement.prototype;
  const muted = Object.getOwnPropertyDescriptor(media, "muted");
  const mute = element => {
    if (element instanceof HTMLMediaElement && !muted.get.call(element)) muted.set.call(element, true);
    return element;
  };
  Object.defineProperty(media, "muted", { ...muted, set() { mute(this); } });
  // A detached player can autoplay through any attribute API, outside the observer.
  for (const name of ["createElement", "createElementNS"]) {
    const create = Document.prototype[name];
    Document.prototype[name] = function (...args) { return mute(create.apply(this, args)); };
  }
  const play = media.play;
  media.play = function (...args) { return play.apply(mute(this), args); };
  window.Audio = new Proxy(window.Audio, {
    construct: (...args) => mute(Reflect.construct(...args))
  });

  // Native autoplay bypasses play(). Mutations and media events stay inside each shadow tree.
  const observer = new MutationObserver(records => {
    for (const { target, addedNodes } of records) {
      mute(target);
      for (const node of addedNodes) if (node.nodeType === Node.ELEMENT_NODE) scan(node);
    }
  });
  // Native controls can unmute before volumechange. Leave the event visible.
  const onMediaEvent = e => mute(e.target);
  function watch(root) {
    observer.observe(root, { subtree: true, childList: true, attributeFilter: ["muted", "autoplay"] });
    for (const event of ["loadstart", "play", "volumechange"]) {
      root.addEventListener(event, onMediaEvent, true);
    }
  }
  watch(document);
  const attachShadow = Element.prototype.attachShadow;
  Element.prototype.attachShadow = function (options) {
    const root = attachShadow.call(this, options);
    watch(root);
    return root;
  };

  // Declarative roots bypass attachShadow. A parseHTMLUnsafe subtree can hide hosts at any depth.
  function scan(tree) {
    if (tree instanceof Element) inspect(tree);
    if (tree.firstElementChild) tree.querySelectorAll("*").forEach(inspect);
  }
  const shadowRoot = Object.getOwnPropertyDescriptor(Element.prototype, "shadowRoot");
  function inspect(element) {
    mute(element);
    const root = shadowRoot.get.call(element);
    if (!root) return;
    watch(root);
    scan(root);
  }
  document.addEventListener("DOMContentLoaded", () => scan(document), { once: true });
  for (const prototype of [Element.prototype, ShadowRoot.prototype]) {
    const parse = prototype.setHTMLUnsafe;
    if (!parse) continue;
    prototype.setHTMLUnsafe = function (html) {
      const result = parse.apply(this, arguments);
      scan(this);
      return result;
    };
  }

  // Capture processors need a live path to the speakers. Keep its last gain private.
  if (window.AudioNode) {
    const { connect, disconnect } = AudioNode.prototype;
    const outputs = new WeakMap(), Gain = window.GainNode;
    AudioNode.prototype.connect = function (destination, ...args) {
      const context = this.context;
      if (destination !== context.destination || typeof context.startRendering === "function") {
        return connect.apply(this, arguments);
      }
      let output = outputs.get(destination);
      if (!output) {
        output = new Gain(context, { gain: 0 });
        connect.call(output, destination);
        outputs.set(destination, output);
      }
      const result = connect.call(this, output, ...args);
      return result === output ? destination : result;
    };
    AudioNode.prototype.disconnect = function (...args) {
      if (outputs.has(args[0])) args[0] = outputs.get(args[0]);
      return disconnect.apply(this, args);
    };
  }
})
