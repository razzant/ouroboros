# Role and authority

This handbook says how to change Ouroboros's body, its own code, by the kind of change. The owner it speaks of is the person whom ARCHITECTURE, told in Ouroboros's own voice, calls "my human". Read this chapter when a book and the code disagree, or before you add, move or delete a Python module.

### What this handbook decides

**Every kind of fact has one document that decides it.** BIBLE P7 "DRY / SSOT" says which one. DEVELOPMENT has the rules for making a change. It does not repeat the lists of the other documents and keeps no record of past changes. What a rule here must say is in chapter 02, "Documentation contract".

**When a book and the code disagree, neither is right by default.** A rule here states what the body does now or a standard that is kept on purpose, so the mistake can be on either side. Read the implementation and its history, decide which one is wrong, and correct that side everywhere in the same change. A text that follows a bug would make the bug a rule, and code that follows a stale sentence would bring old behaviour back.

**A rule that is not obvious names the failure it prevents.** Keep that reason when you shorten or move the rule, or the next editor cannot tell whether it is still needed.

### Which domain a module belongs to

**The manifest `ouroboros/domains.toml` assigns every runtime module to exactly one domain,** a group with one subject such as "Review stack". Runtime modules are the Python files that Git tracks in `ouroboros/` and `supervisor/`, and the main files of the server and the launcher. A new file counts from `git add` on. The manifest also names the manuals of each domain. Look there before you move code: `query_code(op="architecture", query="owner_of <path>")` answers for one module, and `python scripts/check_domains.py --map` prints everything. Add, move or delete the row together with the module, and give a new one a docstring that says what it does: outside Cyber Pro a commit without either is refused, except that the `__init__.py` of a package needs no docstring (ARCHITECTURE §6.4 "A new module must be findable"). No program writes the row, because where a module belongs is a judgment.

**The manifest also records which domain imports which,** and `tests/test_domain_manifest.py` fails when the code no longer agrees with it. `python scripts/check_domains.py --write` rewrites the whole record from the code as it stands and writes nothing else; after it the test finds nothing wrong with any import or copy, whatever the code now does. That is enough when a recorded dependency or copy no longer exists, or when a new dependency arises only inside a function or through a dynamic import. Three cases ask for more:

- **A domain imports another one for the first time at the top of a module,** even inside an `if`. The owner decides whether it may. `--write` shows the new direction in the diff, but recording it is not that decision, and no check can tell whether the owner has agreed. Three imports the check does not count, and only `python scripts/domain_report.py` shows them: one under `if TYPE_CHECKING`, one under `if __name__ == "__main__"`, and one in a `try` that swallows the import error. The last two need the owner's decision as well, and only review asks for it.
- **A group of domains that import each other in a circle grows.** Break the new import.
- **A function of at least ten lines stands word for word in two domains.** Import the one that exists. A copy only hides the dependency from the check and leaves two places to repair.

**Run `python scripts/check_domains.py` yourself after you have added an import.** An ordinary commit with `commit_reviewed` (chapter 05) runs the test when `domains.toml` has changed, but not when only an import has. `python scripts/domain_report.py` lists the single imports behind each direction.

Other maps of the code are printed on demand too and not kept in Git (ARCHITECTURE §10 "Closed roads"). `python scripts/regenerate_inventories.py --show facades` prints the facades, modules that pass on names of others, `--show data-layout` the data layout and `--show frozen` the frozen contracts. Without an option the same script rewrites `docs/inventories/UI_CONTROL_TEXT_INVENTORY.md`, the one inventory that is kept in Git; with `--check` it writes nothing, compares this file and checks the three others for errors.
