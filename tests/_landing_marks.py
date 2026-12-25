"""The record of the rows a quote landing marks, kept as each mark is set.

A landing marks its row for 1.6 s (chat_reply.js markTarget, TARGET_MS), which a slow runner can outlast.
The observer records a transition to ``is-quote-target`` only if the class is still present when the callback runs.
It records each DOM element at most once per landing. ``record_marks`` installs the recorder in every document the
page opens; ``start_landing`` clears its record for the next landing. A shared fixture
module, never a test: a test imports it from here, not from another test (docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

_RECORD_QUOTE_TARGET = """() => {
    window.__quoteMarks = [];
    const marked = value => String(value || '').split(/\\s+/).includes('is-quote-target');
    new MutationObserver(changes => {
        const after = new Map();  // a row's class right after the change being read, newest change first
        for (let index = changes.length - 1; index >= 0; index -= 1) {
            const {target, oldValue} = changes[index];
            const value = after.has(target) ? after.get(target) : target.getAttribute('class');
            if (!marked(oldValue) && marked(value) && target.classList.contains('is-quote-target')
                && !window.__quoteMarks.includes(target)) window.__quoteMarks.push(target);
            after.set(target, oldValue);
        }
    }).observe(document, {subtree: true, attributes: true, attributeFilter: ['class'], attributeOldValue: true});
}"""


def record_marks(page):
    """Install the quote-target recorder in each new document, including reloads."""
    page.add_init_script(f"({_RECORD_QUOTE_TARGET})()")


def start_landing(page):
    """Start the record of the landing about to happen, so it holds what that landing marks alone."""
    page.evaluate("() => { window.__quoteMarks = []; }")
