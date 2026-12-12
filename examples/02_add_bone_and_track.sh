#!/usr/bin/env bash
# Two guarded edits, each with a receipt, then a diff that proves nothing else moved.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)

mw edit add-bone tests/data/humanoid.glb --spec examples/specs/tail_bone.json --out "$work/1_bone"
mw edit track "$work/1_bone/model.glb" --spec examples/specs/tail_wag.json --out "$work/2_wag"

mw q "$work/2_wag/receipt.json" --fields status,allowed_channels,changed_channels
mw diff tests/data/humanoid.glb "$work/2_wag/model.glb" --out "$work/diff.json"
echo "outputs in $work"
