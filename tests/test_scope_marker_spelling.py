"""Scope markers survive the Windows environment round trip (``ouroboros.process_census``).

Windows keeps environment names upper-cased (``os.environ`` there upper-cases every key a process sets or inherits),
so a minted ``OURO_INSTALL_SCOPE_<hex>`` reads back as ``OURO_INSTALL_SCOPE_<HEX>``. Every environment reader of the
grammar must still know it: the installation marker is kept under its minted name and a task or engine-run marker is
shed, in either spelling. Runs on every system: the upper-cased spelling is built directly, and the real round trip
goes through this process's own ``os.environ``.
"""
from __future__ import annotations

import os

import pytest

from ouroboros import process_census as pc

INSTALL = pc.INSTALL_SCOPE_PREFIX + "a1" * 16
TASK = pc.TASK_SCOPE_PREFIX + "b2" * 16
RUN = pc.RUN_SCOPE_PREFIX + "c3" * 16
LAUNCH = pc.LAUNCH_SCOPE_PREFIX + "d4" * 16


@pytest.mark.parametrize("spell", [str, str.upper], ids=["minted", "windows"])
def test_the_installation_marker_is_kept_and_shorter_lived_ones_shed_in_either_spelling(spell):
    env = {spell(INSTALL): "1", spell(TASK): "1", spell(RUN): "1", spell(LAUNCH): "1", "PATH": "/bin", "HOME": "/h"}
    assert pc.shed_scopes(env) == {INSTALL: "1", "PATH": "/bin", "HOME": "/h"}  # kept under its minted name
    assert pc.shed_scopes(env, keep_prefixes=()) == {"PATH": "/bin", "HOME": "/h"}  # the census child carries none
    assert pc.scope_entries(env) == {INSTALL: "1", TASK: "1", RUN: "1", LAUNCH: "1"}
    assert pc.installation_scope_entries(env) == {INSTALL: "1"}
    assert pc.scope_entries({spell(TASK): "0"}) == {}  # the value is exactly "1"


def test_only_the_two_spellings_name_a_marker():
    assert pc.env_scope_name(INSTALL) == pc.env_scope_name(INSTALL.upper()) == INSTALL
    mixed = pc.INSTALL_SCOPE_PREFIX + "aB" * 16
    for other in (mixed, "ouro_install_scope_" + "a1" * 16, INSTALL + "0", pc.INSTALL_SCOPE_PREFIX + "g" * 32, "PATH"):
        assert pc.env_scope_name(other) == ""
    assert pc.shed_scopes({mixed: "1"}) == {mixed: "1"}  # not a marker: an ordinary variable, passed as it is
    assert pc.is_scope_name(INSTALL) and not pc.is_scope_name(INSTALL.upper())  # stored identities stay as minted


def test_this_process_environment_round_trip_keeps_the_marker_identity(monkeypatch):
    monkeypatch.setenv(INSTALL, "1")
    monkeypatch.setenv(TASK, "1")
    copied = dict(os.environ)  # on Windows the keys come back upper-cased here
    assert pc.installation_scope_entries() == {INSTALL: "1"}
    shed = pc.shed_scopes(copied)
    assert shed[INSTALL] == "1"
    assert TASK.upper() not in {key.upper() for key in shed}
