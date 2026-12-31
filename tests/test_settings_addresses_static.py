"""Written settings addresses must name a page that survives the Settings rework."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LIVING = (
    "Models", "Agents", "Your rules", "Permissions and checks", "Accounts and keys", "Claudexor engines",
    "Extensions", "Appearance", "Notifications", "Voice and calls", "Host computer",
    # The pages a Settings row opens under Settings' own list as the Dashboard shows them (web/modules/live_pages.js).
    "Consciousness", "Evolution", "Costs", "Updates", "Storage",
)
PENDING = {}
# The public install pages tell people where to look in Settings too.
INSTALL_PAGES = ("site/install/index.html", "docs/install/index.html")
# A release's row of README's Version History says what that release called a page; history is not rewritten, and
# every release moves the rows, so they are known by their shape and not by a line number.
RELEASE_ROW = re.compile(r"^\| \d+\.\d+\.\d+\S* \| \d{4}-\d{2}-\d{2} \|")
# Exact (file, line) exceptions only: blocked bundled-skill releases.
# Each entry must explain the debt; new addresses elsewhere in these files still fail.
PROTECTED_KNOWN = {}
ADDRESS = re.compile(r"\bSettings\s*(?:→|›|->|>)\s*(?=[A-Za-z])")
PAGE = re.compile(r"(?:" + "|".join(re.escape(page) for page in LIVING) + r")(?![\w-])")


def dead_addresses(text):
    # Join wrapped Python literals while retaining newlines for source line numbers.
    text = re.sub(r'''["']\s*\n\s*[furb]*["']''',
                  lambda match: "\n" * match.group().count("\n"), text)
    for match in ADDRESS.finditer(text):
        # macOS System Settings, Windows Settings, and claude.ai Settings are other products, not Ouroboros addresses.
        if re.search(r"\b(?:System|Windows)\s+$", text[:match.start()]) or re.search(r"\bon\s+claude\.ai\b", text[match.end():match.end() + 40]):
            continue
        if not PAGE.match(text, match.end()):
            line = text.count("\n", 0, match.start()) + 1
            yield line, text[match.start():match.end() + 90].splitlines()[0]


def test_written_settings_addresses_name_living_pages():
    # MCP servers are in Extensions. The old Tools route still opens them, but no Settings row bears that name. This
    # computer is the old name of Host computer: search still finds the page by it, a written address names it anew.
    broken = "Settings→Behavior; Settings › Advanced; Settings > Secrets; Settings->Providers; Settings → Accounts; Settings › Review; Settings > Runtime Limits; Settings → Tools; Settings › Computers; Settings › This computer › About"
    living = "Settings→Models; Settings › Agents; Settings > Your rules; Settings->Permissions and checks; Settings → Accounts and keys; Settings › Claudexor engines › Add engine; Settings › Extensions; Settings > Appearance; Settings->Notifications; Settings → Voice and calls; Settings › Host computer › Advanced; System Settings → Privacy & Security; Windows Settings → System → Optional features"
    # The five pages Settings opens in place are addresses of Settings too; a page it never had stays dead beside them.
    shared = "Settings › Consciousness; Settings → Evolution; Settings > Costs › Total budget; Settings->Updates; Settings › Storage"
    assert len(list(dead_addresses(broken))) == 10
    assert list(dead_addresses(living)) == []
    assert [address for _line, address in dead_addresses(shared + "; Settings › Logs")] == ["Settings › Logs"]
    assert RELEASE_ROW.match("| 7.9.0 | 2026-10-28 | **feat: Settings → Accounts holds several API keys.**")
    assert not RELEASE_ROW.match("Add the key in Settings → Secrets.")
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "ouroboros/", "supervisor/", "skills/",
         "web/modules/", "docs/", "prompts/", "README.md", *INSTALL_PAGES], cwd=ROOT,
    ).decode("utf-8").split("\0")
    failures, seen = [], set()
    for name in tracked:
        if Path(name).suffix not in {".py", ".js", ".md"} and name not in INSTALL_PAGES:
            continue
        if any(name.startswith(path) if path.endswith("/") else name == path for path in PENDING):
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        rows = text.splitlines()
        for line, address in dead_addresses(text):
            if name == "README.md" and RELEASE_ROW.match(rows[line - 1]):
                continue
            location = (name, line)
            if location in PROTECTED_KNOWN:
                seen.add(location)
            else:
                failures.append(f"{name}:{line}: {address}")
    assert seen == set(PROTECTED_KNOWN), "Remove stale protected-address exceptions"
    assert not failures, "Dead Settings addresses:\n" + "\n".join(failures)
