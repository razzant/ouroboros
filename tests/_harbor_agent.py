"""What the tests of the shared Harbor agent have in common: one built without Harbor, and an environment that names none of its settings."""

import pytest

from devtools.benchmarks.harbor_agent import container_profile
from devtools.benchmarks.harbor_agent.agent import OuroborosHarborAgent

MODEL = "openai::measured"


@pytest.fixture(autouse=True)
def own_environment(monkeypatch):
    """Works in each module that imports it."""
    for key in (*container_profile.FORWARDED_KEYS, *container_profile.SECRET_KEYS, container_profile.SECRET_OPT_IN,
                "OUROBOROS_FINALIZATION_GRACE_SEC"):
        monkeypatch.delenv(key, raising=False)


def build_agent(tmp_path, cls=OuroborosHarborAgent, **kwargs):
    kwargs = {"ouroboros_model": MODEL, "host_settings_path": str(tmp_path / "none.json"), **kwargs}
    return cls(logs_dir=tmp_path / "agent", **kwargs)
