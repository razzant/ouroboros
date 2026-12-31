"""The wheel's root files (pyproject ``[tool.hatch.build.targets.wheel]``).

hatchling's ``sources`` moves folders into the private body; a file of the repository root needs a forced mapping,
which hatchling also applies to an editable install. This hook adds the mapping to the installed wheel alone, so an
editable install stays the checkout itself. A listed file that is missing fails the build.
"""

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

BODY = "_ouroboros_body"
ROOT_FILES = ("server.py", "BIBLE.md", "README.md", "CONTRIBUTING.md", "LICENSE", "VERSION", "pyproject.toml",
              "requirements.txt", "requirements-runtime.lock")


class BodyRootFiles(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        build_data["force_include"].update({
            "packaging/wheel/ouroboros.pth": "ouroboros.pth",
            **{name: f"{BODY}/{name}" for name in ROOT_FILES},
        })
