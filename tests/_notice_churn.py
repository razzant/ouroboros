"""What a page notice that waits for room costs the page while it waits.

A neutral ``tests/_*.py`` module (docs/development/02-naming-and-boundaries.md): browser tests share it without
importing another collected test module.
"""
from __future__ import annotations

# Counts what a waiting arrival costs the page: notices added to the column and the opportunities it is given.
CHURN_WATCH = """() => {
    window.__churn = { added: 0, opportunities: 0 };
    const stack = document.getElementById('toast-stack');
    new MutationObserver((records) => {
        for (const r of records) window.__churn.added += r.addedNodes.length;
    }).observe(stack, { childList: true });
    window.addEventListener('ouro:toast-held', (e) => { if (e.detail?.held === false) window.__churn.opportunities += 1; });
    return true;
}"""
