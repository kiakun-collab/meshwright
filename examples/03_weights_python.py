# SPDX-License-Identifier: Apache-2.0
"""Blend the left forearm 25% into the upper arm with the Python API, then verify with a diff.

Run from the repository root:  python examples/03_weights_python.py
"""

import tempfile
from pathlib import Path

from meshwright.glb import Edit, accessor, compare, read_glb

source = Path("tests/data/humanoid.glb")
doc, blob = read_glb(source)
attrs = doc["meshes"][0]["primitives"][0]["attributes"]
first_joint = accessor(doc, blob, attrs["JOINTS_0"], normalized=False)[:, 0]
bones = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
forearm = first_joint == bones.index("LeftForeArm")
upper = first_joint == bones.index("LeftArm")

edit = Edit(source)
# A column sets that bone's weight on every vertex of the primitive; rows are renormalized.
edit.set_weights(mesh="Body", columns={"LeftArm": upper * 1.0 + forearm * 0.25})
out = edit.write(Path(tempfile.mkdtemp()) / "blended.glb")  # verified read-back, atomic

report = compare(source, out)
print("changed:", report["changed_channels"])            # ['weights']
row = report["channels"]["weights"][0]
print("vertices:", row["vertices"], "bones:", sorted(row["bones"]))
