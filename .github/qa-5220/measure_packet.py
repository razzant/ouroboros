"""Private measuring probe (never committed): repeat ``test_a_tool_less_packet_delivers_at_least_its_measured_delivery``'s
own loop for chosen rows on the checkout it is copied into, recording the outermost fit's prompt size, its estimate,
the input limit and what in the prompt could vary by platform. Inputs (environment):
  MEASURE_OUT   JSON lines output file
  MEASURE_ROWS  "touched:added[:window],..."   (default 150:564,150:565,150:566 at 100000)
  MEASURE_EOL   "lf" | "crlf" -- force the bytes the test's text-mode append writes on POSIX / on Windows;
                "native" -- the test's own text-mode append (use this on a real Windows host)
  MEASURE_LABEL free text copied into each record
Copy into <checkout>/tests/ and run that one file; it reads the books of the checkout it sits in.
"""
import json
import os
import pathlib
import re

from tests.test_two_part_brief import (
    PACKET, _fixture_js, _git, _installed_and_subject, build_two_part_brief, freeze_subject, ReviewSubjectSpec,
)


def _rows():
    spec = os.environ.get("MEASURE_ROWS", "150:564,150:565,150:566")
    for item in spec.split(","):
        parts = [int(x) for x in item.split(":")]
        yield parts[0], parts[1], parts[2] if len(parts) > 2 else 100_000


def test_measure(tmp_path, monkeypatch):
    from ouroboros.tools import review as review_tool
    from ouroboros.tools import review_admission as ra
    from ouroboros.tools.registry import ToolContext
    from ouroboros.utils import estimate_tokens

    root = pathlib.Path(__file__).resolve().parents[1]  # the governance root the original test uses
    mode = os.environ.get("MEASURE_EOL", "native")
    eol = {"lf": "\n", "crlf": "\r\n", "native": None}[mode]
    out = pathlib.Path(os.environ["MEASURE_OUT"])
    records = []
    real_fit, real_limit = ra.fit_triad_prompt, review_tool.calibrated_input_token_limit
    for index, (touched, added, window) in enumerate(_rows()):
        seen = {"depth": 0, "outer": None, "limits": []}

        def fit(*args, **kwargs):
            seen["depth"] += 1
            try:
                result = real_fit(*args, **kwargs)
            finally:
                seen["depth"] -= 1
            if seen["depth"] == 0:
                seen["outer"] = result
            return result

        def limit(*args, **kwargs):
            value = real_limit(*args, **kwargs)
            seen["limits"].append(value)
            return value

        work = tmp_path / str(index)
        _installed, subject = _installed_and_subject(work)
        (subject / "web" / "modules").mkdir(parents=True)
        (subject / "web" / "modules" / "fixture.js").write_bytes(_fixture_js(touched))
        _git(subject, "add", "-A")
        _git(subject, "commit", "-qm", "fixture source")
        if eol is None:  # exactly the test's append: text mode, so "\r\n" on Windows
            with (subject / "web" / "modules" / "fixture.js").open("a", encoding="utf-8") as stream:
                stream.write("// Review one trailing comment.\n")
        else:
            with (subject / "web" / "modules" / "fixture.js").open("ab") as stream:
                stream.write(("// Review one trailing comment." + eol).encode("utf-8"))
        if added:
            (subject / "web" / "tests").mkdir(parents=True)
            (subject / "web" / "tests" / "fixture.test.js").write_bytes(_fixture_js(added, "testing"))
        _git(subject, "add", "-A")
        import subprocess
        staged_blob = subprocess.run(["git", "-C", str(subject), "show", ":web/modules/fixture.js"],
                                     capture_output=True, check=True).stdout
        ctx = ToolContext(repo_dir=subject, drive_root=work / "drive")
        ctx._review_iteration_count = 0
        frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(subject), "index", surface="commit_gate",
                                                       governance_root=str(root), layer="body"))
        monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: window)
        monkeypatch.setattr(ra, "fit_triad_prompt", fit)
        monkeypatch.setattr(review_tool, "calibrated_input_token_limit", limit)
        try:
            build_two_part_brief(frozen, PACKET, drive_root=work / "drive", goal="Review these edits")
            refused = ""
        except ValueError as refusal:
            refused = str(refusal)
        prompt, _stable, fit_error = seen["outer"]
        omitted = "Full post-change snapshots were omitted" in prompt
        sections = {}
        for heading, body in zip(re.findall(r"(?m)^## ([^\n]*)$", prompt), re.split(r"(?m)^## [^\n]*$", prompt)[1:]):
            sections[heading] = sections.get(heading, 0) + len(body)
        tmp_hits = {name: prompt.count(str(value)) for name, value in
                    (("tmp_path", tmp_path), ("subject", subject), ("drive", work / "drive"), ("root", root))}
        staged = (prompt.split("## Staged diff\n\n", 1)[1].split("\n\n## Changed files", 1)[0]
                  if "## Staged diff\n\n" in prompt else "")
        records.append({
            "label": os.environ.get("MEASURE_LABEL", ""), "row": [touched, added, window],
            "eol": mode,
            "prompt_chars": len(prompt), "estimate": estimate_tokens(prompt),
            "limits": sorted(set(seen["limits"])), "fit_error": fit_error[:220], "refused": bool(refused),
            "rung": "refused" if refused else ("diff" if omitted else "full"),
            "cr_in_prompt": prompt.count("\r"), "cr_in_staged_blob": staged_blob.count(b"\r"),
            "staged_diff_chars": len(staged),
            "staged_diff_is_U0": bool(staged) and staged.strip() == frozen.render_prompt_diff(0).strip(),
            "tmp_path_chars": len(str(tmp_path)), "tmp_hits": tmp_hits,
            "governance_units": re.findall(r"(?m)^## (docs/[^\n]*)$", prompt),
            "sections": sections,
        })
    with out.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
