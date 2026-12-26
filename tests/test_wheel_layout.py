"""The Python wheel is one private body with everything the running server reads beside its code (#6067).

A wheel once carried the packages alone: ``ouroboros --help`` worked while the server ran without its Constitution,
prompts, books and built-in skills. These checks read the declarations; the installed server itself is started by
``tests/system_e2e/test_installed_package.py``.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import types

from ouroboros.launch_roots import PACKAGE_FOLDER, PACKAGED_ESSENTIALS
from ouroboros.reference_books import BOOK_ENTRYPOINTS
from tests._wheel_layout import BODY, HOOK, REPO, root_files, source_files, wheel_payload, wheel_target

BODY_TREES = ("ouroboros", "supervisor", "web", "prompts", "skills")
NOT_SHIPPED = {"web/package.json", "web/package-lock.json", "web/eslint.config.js"}


def test_the_body_carries_every_program_file_and_no_development_tree():
    payload = wheel_payload()
    assert set(PACKAGED_ESSENTIALS) <= payload
    dropped = {rel for rel in source_files() if rel.split("/")[0] in BODY_TREES} - payload
    assert {rel for rel in dropped if not rel.startswith("web/tests/")} == NOT_SHIPPED
    books = set(BOOK_ENTRYPOINTS.values())
    chapters = {rel for rel in source_files() if re.match(r"docs/(architecture|development)/", rel)}
    assert books | chapters <= payload, sorted((books | chapters) - payload)
    assert {rel.split("/")[0] for rel in payload if "/" in rel} == {*BODY_TREES, "docs", "scripts"}
    assert {rel for rel in payload if rel.startswith("scripts/")} == {"scripts/unicode/LICENSE.txt"}, "a notice only"
    assert "web/modules/unicode_case_folding.js" in payload, "the generated table that names the notice"
    website = {rel for rel in payload if rel.startswith("docs/") and re.search(r"\.(html|css|png|jpg|webp)$", rel)}
    assert {rel for rel in website if not rel.startswith("docs/examples/")} == set(), "the public website is not the server's"


def test_nothing_lands_beside_the_body_but_the_path_file():
    """Without its ``sources`` row a folder would be a second top-level ``ouroboros`` or ``web`` in site-packages."""
    target = wheel_target()
    assert BODY == PACKAGE_FOLDER, "the program knows its installer's folder by this name"
    assert (REPO / "packaging").is_dir() and not any(rel.startswith("packaging/") for rel in wheel_payload()), (
        "and by the build recipes, which every source holds and no wheel")
    folders = {pattern[1:].split("/")[0] for pattern in target["include"]}
    assert target["sources"] == {folder: f"{BODY}/{folder}" for folder in folders}
    assert "force-include" not in target, "hatchling copies those into an editable install too, past every exclude"
    assert (HOOK.parent / "ouroboros.pth").read_text(encoding="utf-8") == f"{BODY}\n", "a relative path, no code"


def test_the_root_files_join_an_installed_wheel_alone(monkeypatch):
    interface = types.ModuleType("hatchling.builders.hooks.plugin.interface")
    interface.BuildHookInterface = object
    for name in ("hatchling", "hatchling.builders", "hatchling.builders.hooks", "hatchling.builders.hooks.plugin"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    spec = importlib.util.spec_from_file_location("wheel_build_hook", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    placed = {}
    for version in ("standard", "editable"):
        module.BodyRootFiles().initialize(version, data := {"force_include": {}})
        placed[version] = data["force_include"]
    assert placed["editable"] == {} and wheel_target()["dev-mode-dirs"] == ["."], "an editable install is the checkout"
    assert placed["standard"] == {
        "packaging/wheel/ouroboros.pth": "ouroboros.pth",
        **{name: f"{BODY}/{name}" for name in root_files()}}
    assert all((REPO / source).is_file() for source in placed["standard"])


def test_every_asset_the_interface_page_loads_is_in_the_wheel():
    """``web/index.html`` loads ``/static/...`` unconditionally: a file the wheel dropped is a 404 in every install."""
    html = (REPO / "web" / "index.html").read_text(encoding="utf-8")
    refs = {f"web/{ref}" for ref in re.findall(r'(?:href|src)="/static/([^"#?]+)', html)}
    vendor = {rel for rel in source_files() if rel.startswith("web/vendor/")}
    assert any(ref.startswith("web/vendor/") for ref in refs) and vendor, "update this test with the vendor removal"
    assert refs | vendor <= wheel_payload(), sorted((refs | vendor) - wheel_payload())


def test_the_server_side_mermaid_check_and_node_pin_ship_in_the_wheel():
    """The server's Mermaid check (#4927) runs ``ouroboros/mermaid_env/`` under the pin's Node, which
    ``claudexor_runtime_pin.json`` names: a wheel without them leaves every diagram unchecked."""
    needed = {f"ouroboros/mermaid_env/{name}" for name in
              ("check.mjs", "env.json", "jsdom-env.tar.gz", "package.json", "package-lock.json")}
    assert needed | {"ouroboros/claudexor_runtime_pin.json"} <= wheel_payload()
