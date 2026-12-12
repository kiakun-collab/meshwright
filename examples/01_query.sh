#!/usr/bin/env bash
# Read-only queries. Every command prints one line of JSON.
set -euo pipefail
cd "$(dirname "$0")/.."
model=tests/data/humanoid.glb

mw q "$model"                                              # overview: meshes, clips, bone count
mw q "$model" bones --match arm --fields name,parent       # bones whose name contains "arm"
mw q "$model" tracks --clip walk --match UpLeg --time 0.25 # sample a track between keys
mw q "$model" weights --mesh Body --by bone --where vertices=0 --fields bone   # bones with no weights
mw q "$model" morphs                                       # morph targets and default weights
mw inspect "$model"                                        # health summary
