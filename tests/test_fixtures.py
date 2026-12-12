# SPDX-License-Identifier: Apache-2.0
"""The committed fixtures must be exactly what tests/fixtures/build.py generates."""

from meshwright.glb.read import summarize

import build
from conftest import DATA


def test_fixtures_are_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "DATA", tmp_path)
    for path in build.build_all():
        committed = DATA / path.name
        hint = f"{path.name} is stale; regenerate with: python tests/fixtures/build.py"
        assert committed.read_bytes() == path.read_bytes(), hint


def test_fixtures_are_valid_glb():
    for name in ("packed.glb", "humanoid.glb"):
        summarize(DATA / name)
