"""What a release proves about its macOS build: Apple's acceptance and the checks of the installed app.

release_proof.py records, assembles and describes this proof; promote_stable.py reads it back
from a published release. Both load this file by path, because release jobs install only
Python, not the package.
"""

from __future__ import annotations

from typing import Iterable


NOTARIZATION_PROOF_ID = "macos-arm64"
# Like Windows signing, configuration selects the macOS state: a signed stable
# build must prove both stapled tickets and Gatekeeper acceptance of the
# copied-out app or the release stops; every other build is not_notarized, which
# an official stable release may not ship.
NOTARIZATION_SMOKE_CHECKS = frozenset(
    {"stapled_app", "stapled_dmg", "gatekeeper_app", "gatekeeper_dmg"}
)
# Owner decision of 2026-12-24: the Mac that builds the DMG also proves these before
# publication, and the remaining macOS checks run after it. scripts/macos_release_smoke.py
# reports each name once the check has really passed. The scope says what a result speaks
# for; the words are what the release notes call it.
APP_CHECKS = {
    # In the app installed from this release's DMG.
    "installedApp": {
        "install": "installation",
        "chat": "a chat reply",
        "stop": "Stop",
        "panic": "Panic",
        "update": "an update to another commit",
        "skill_install": "a skill installation",
    },
    # In tests run on the release tag's own code.
    "taggedCode": {
        "stop_review_race": "Stop while a review is being restarted",
    },
}
# The first release-evidence.json schema that carries these results. A release published
# under an older one is read under the terms it was built with.
APP_CHECKS_SCHEMA = 7
# A release's macOS checks as jobs of ci.yml, by the event that started the run: `release` waits
# for the first list, and the second starts once it has published. Only the push of a tag leaves
# the test suite for later; the Claudexor gate follows every release.
CHECKS_BY_EVENT = {
    "push": {
        "beforePublication": ["build"],
        "afterPublication": ["macos-full-test", "macos-skill-smoke", "macos-claudexor-platform-gate"],
    },
    "workflow_dispatch": {
        "beforePublication": ["build", "full-test", "skill-smoke"],
        "afterPublication": ["macos-claudexor-platform-gate"],
    },
}


def notarization_state(smoke: dict, checks: list) -> dict:
    state = smoke.get("notarization")
    claimed = NOTARIZATION_SMOKE_CHECKS & set(checks)
    if state == {"status": "notarized"} and claimed == NOTARIZATION_SMOKE_CHECKS:
        return state
    if state == {"status": "not_notarized"} and not claimed:
        return state
    raise ValueError(
        "macos-arm64 receipt does not record a consistent notarization state: a notarized "
        f"DMG needs the checks {sorted(NOTARIZATION_SMOKE_CHECKS)}, an unnotarized one claims none"
    )


def require_notarized(record: dict) -> None:
    """The macOS artifact of an official stable release. Prereleases are built unsigned by policy
    and a fork may have no Apple certificate, so only those two may ship an unnotarized DMG."""
    if record["notarization"]["status"] != "notarized":
        raise ValueError(
            "official razzant/ouroboros stable releases require a signed DMG with both stapled Apple tickets "
            "and Gatekeeper acceptance (an unnotarized DMG is allowed only in prereleases and on forks)"
        )


def _require_all_passed(results: object, names: Iterable[str], source: str) -> None:
    """Exactly *names*, each "passed": a lost, failed or unknown check refuses the release."""
    results = results if isinstance(results, dict) else {}
    expected = dict.fromkeys(names, "passed")
    if results != expected:
        not_passed = [name for name in expected if results.get(name) != "passed"]
        raise ValueError(f"{source}: macOS app checks not passed {not_passed}, "
                         f"unknown {sorted(set(results) - set(expected))}")


def app_checks_from_report(report: object, *, commit: str, tag: str, sha256: str) -> dict:
    """The smoke's report as results by scope, once it is bound to this commit, tag and DMG."""
    report = report if isinstance(report, dict) else {}
    identity = {"sourceCommit": commit, "releaseTag": tag, "sha256": sha256}
    if set(report) != {*identity, "checks"}:
        raise ValueError(f"macOS app check report has the fields {sorted(report)}, "
                         f"not exactly {sorted([*identity, 'checks'])}")
    for field, expected in identity.items():
        if report[field] != expected:
            raise ValueError(f"macOS app check report has {field} {report[field]!r}, not {expected!r}")
    _require_all_passed(report["checks"], [name for names in APP_CHECKS.values() for name in names],
                        "macOS app check report")
    return {scope: dict.fromkeys(names, "passed") for scope, names in APP_CHECKS.items()}


def app_checks_state(carrier: dict, source: str) -> dict:
    """The complete results by scope that a smoke receipt or a published evidence record carries."""
    state = carrier.get("appChecks")
    if not isinstance(state, dict) or set(state) != set(APP_CHECKS):
        raise ValueError(f"{source} does not record macOS app checks for exactly {list(APP_CHECKS)}")
    for scope, names in APP_CHECKS.items():
        _require_all_passed(state[scope], names, f"{source}, {scope}")
    return state


def download_note(notarization: dict) -> str:
    """What someone opening the downloaded app should expect from Gatekeeper."""
    if notarization["status"] == "notarized":
        return ("macOS: Apple notarized both the app and the DMG, each carries its stapled "
                "ticket, and Gatekeeper accepted the app copied out of the DMG before publication.")
    return ("macOS: this DMG is not notarized by Apple, so on macOS 15 and later open the "
            "app once, then choose Open Anyway in System Settings → Privacy & Security.")


def proof_note(checks: dict, run_url: str) -> list[str]:
    """What macOS had passed at publication, and where the results of the jobs left for later appear.

    *checks* is the CHECKS_BY_EVENT entry that the evidence of the same release records."""
    installed = ", ".join(APP_CHECKS["installedApp"].values())
    tagged = ", ".join(APP_CHECKS["taggedCode"].values())
    later = ("The remaining macOS checks, the full test suite among them,"
             if "macos-full-test" in checks["afterPublication"] else
             "The macOS checks of the bundled Claudexor engine")
    return [
        f"On macOS, one Mac checked the app installed from this DMG before publication ({installed}), "
        f"and tests on this tag's code checked {tagged}.",
        f"{later} were left to run after publication on the same commit. Follow them in "
        f"[this workflow run]({run_url}); these notes were written before their results.",
    ]
