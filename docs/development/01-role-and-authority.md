# Role and authority

This handbook says how to change Ouroboros's body, its own code, by the kind of change. The owner it speaks of is the person whom ARCHITECTURE, told in Ouroboros's own voice, calls "my human". Read this chapter when a book and the code disagree, or before you add, move or delete a Python module.

### What this handbook decides

**Every kind of fact has one document that decides it** (BIBLE P7 "DRY / SSOT"). DEVELOPMENT has only the rules for making a change.

**When a book and the code disagree, neither is right by default.** Read the implementation and its history, decide which one is wrong, and correct that side everywhere in the same change.

**A rule that is not obvious names the failure it prevents.** Keep that reason when you shorten or move the rule.

### Which domain a module belongs to

**`ouroboros/domains.toml` assigns every runtime module to exactly one domain** and names the manuals of each. Add, move or delete the row with the module, and give a new one a docstring that says what it does: outside Cyber Pro a commit that adds one without either is refused, except that an `__init__.py` needs no docstring. No program writes the row, because where a module belongs is a judgment. `query_code(op="architecture", query="owner_of <path>")` names a module's domain, `python scripts/check_domains.py --map` prints all.

**The manifest also records which domain imports which,** and `tests/test_domain_manifest.py` fails when the code differs. `python scripts/check_domains.py --write` records whatever the code does: this check then passes, but nothing is approved. Three cases ask for more:

- **A domain imports another one for the first time at the top of a module,** even inside an `if`, but not under `if TYPE_CHECKING`. The owner decides whether it may, and no check can tell whether the owner has agreed. An import under `if __name__ == "__main__"` or in a `try` that swallows the error needs that decision too, but only `scripts/domain_report.py` shows it.
- **A circle of domains that import each other grows.** Break the new import.
- **A function of ten lines or more stands word for word in two domains.** Import the one that exists.

**Run `python scripts/check_domains.py` yourself after adding an import,** because a commit that only adds an import does not run the test.

`scripts/regenerate_inventories.py` rewrites `docs/inventories/UI_CONTROL_TEXT_INVENTORY.md`, the one inventory kept in Git.
