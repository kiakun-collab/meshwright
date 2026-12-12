# Examples

Run from the repository root after `pip install -e .`. All examples use the synthetic
models in `tests/data/` and write into a fresh temporary directory.

| file | shows |
| --- | --- |
| `01_query.sh` | read-only queries: overview, bones, sampled tracks, weights, morphs |
| `02_add_bone_and_track.sh` | two guarded edits with receipts, then a channel diff |
| `03_weights_python.py` | the Python API: blend weights, verify with `compare` |
| `04_blender_script.sh` | scaffold → static check → headless run of a Blender script (needs Blender 5.x) |
