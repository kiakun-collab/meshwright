#!/usr/bin/env bash
# Scaffold, check and run a Blender script through the guarded runner.
# Needs Blender 5.x (set MESHWRIGHT_BLENDER if it is not on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)

mw blender doctor
mw blender new "$work/roundtrip.py"
mw blender check --no-pyright "$work/roundtrip.py"
mw blender run "$work/roundtrip.py" --out-dir "$work" -- \
  tests/data/humanoid.glb "$work/out.glb" "$work/result.json"
mw q "$work/result.json" --fields status,meshes,timing_ms
