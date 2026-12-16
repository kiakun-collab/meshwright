---
name: meshwright
description: Inspect, compare and safely edit 3D assets (glTF/GLB, and Blender scripts run headless) with the `mw` CLI. Use before writing ad-hoc Python or bpy code to read a model's bones, animation tracks, skin weights or morph targets; to change weights, add bones, write animation tracks or zero a morph without touching anything else; to prove what changed between two GLBs; or to run a Blender 5.x script in the background with timeouts, logs and clear exit codes.
---

# meshwright

`mw` (also installed as `meshwright`) gives you three things you would otherwise
re-implement in throwaway scripts:

1. **Read-only queries** of GLB and JSON files, in-process and in milliseconds.
2. **Guarded edits**: each edit declares the channels it may change, is verified by
   reading the written file back, and leaves a `receipt.json`.
3. **One entry point for Blender**: script files only, version check, timeout that
   kills the whole process group, log file, and exit codes that separate "blocked by
   a check" from "crashed".

Install: `pip install meshwright` (or `uv tool install meshwright`). Check with `mw --help`.

## Decide what to use

| You want to... | Use | Not |
| --- | --- | --- |
| look at bones, clips, weights, morphs, materials | `mw q model.glb <topic>` | writing a pygltflib/numpy script |
| know what changed between two versions | `mw diff a.glb b.glb` | comparing file hashes or eyeballing renders |
| change skin weights, add bones, write tracks, zero a morph | `mw edit <op>` or `meshwright.glb.Edit` | importing into Blender and re-exporting |
| anything that needs Blender (camera moves, rendering, modeling, lights, materials, modifiers, anim, physics, IO) | `mw scene <action>` or `mw scene apply --spec ops.json` | writing throwaway `bpy` scripts |
| custom Blender Python scripts that go beyond the 65 built-in verbs | `mw blender new` → `check` → `run` | `blender -b --python-expr ...` |

Re-exporting through Blender rewrites the whole file (vertex order, accessors,
materials). If the change can be expressed on the GLB directly, do it with `mw edit`
or `Edit` so everything else stays byte-identical.

## Read first

```bash
mw q model.glb                                   # meshes, clips, bone count
mw q model.glb bones --match Arm                 # name, parent, rest position (world)
mw q model.glb tracks --clip walk --match Hips --channel rotation --time 0.25
mw q model.glb weights --mesh Body --by bone --match Arm
mw q model.glb morphs
mw inspect model.glb                             # influences > 4, VRAM estimate, bad tangents
```

Output is one line of JSON: `{"count", "truncated", "result"}`. When `truncated` is
true, add `--out file.json` (full result to disk) rather than `--full` to keep your
context small. The same selectors work on any JSON file (receipts, reports):
`--path a.b.0`, `--items`, `--where field=value`, `--fields x,y`, `--count list`, `--issues`.

## Edit with a declared scope

```bash
mw edit add-bone  in.glb --spec bone.json  --out work/1    # may change: bones
mw edit track     in.glb --spec track.json --out work/2    # may change: tracks
mw edit weights   in.glb --spec w.json     --out work/3    # may change: weights
mw edit zero-morph in.glb --spec m.json    --out work/4    # may change: morphs
```

`mw edit <op> --help` prints a spec example. Rules:

- `--out` must be a new or empty directory. It receives `model.glb` and `receipt.json`.
  The input is never modified.
- Rotations are unit quaternions in **xyzw** order; times are seconds, strictly increasing.
- A weight `columns` entry sets that bone's weight on **every** vertex of the primitive
  (use a per-vertex list to touch only some), then rows are renormalized and trimmed to 4.
- After writing, the tool diffs input and output. If any channel outside the declared
  ones changed, the output is deleted and the receipt says `UNDECLARED_CHANNEL_CHANGE`.

Several edits in one go, from Python:

```python
from meshwright.glb import Edit
edit = Edit("in.glb")
(tail,) = edit.add_bone(bones=[{"name": "Tail", "parent": "Hips", "translation": [0, 0, -0.1]}])
edit.write_track(animation="walk", node=tail, path="rotation", times=[0, 1],
                 values=[[0, 0, 0, 1], [0, 0, 0, 1]])
edit.write("out.glb")   # raises CheckError(code=...) and writes nothing if verification fails
```

For changes not covered by an operation, modify `edit.doc` yourself, add new data
with `edit.append(values, "VEC3")`, and declare each JSON path you touch with
`edit.allow(...)` / `edit.allow_append(...)`; `write()` rejects anything undeclared.

## Read the result, then verify

- Exit code: `0` ok/warn, `2` blocked (your input or a check refused it: fix and
  retry), `1` error (tool or Blender failure: retrying unchanged will not help),
  `3` nothing to do, `124` timeout.
- `mw q work/1/receipt.json --fields status,changed_channels,warnings`
- `mw diff in.glb work/1/model.glb` and confirm only the channels you intended changed.
  Numbers do not tell you whether a deformation *looks* right; render or ask a human
  for anything visual.

## Declarative Blender scenes (`mw scene` & `mw mcp`, everything except VSE editing)

80 verified Blender 5.x verbs run on a warm persistent headless Blender daemon (auto-started by default; auto-exits when idle): scene/collections/append, objects/transforms/aim/hierarchy, relational spatial placement & BVH clash/clearance/visibility checks, non-destructive `look.at`/`look.sheet`/`look.turntable` contact sheets, **one-step film/studio macros** (`light.rig`, `camera.rig`, `material.preset`, `object.scatter`), instant named checkpoints/rollback + `.blend` structural diff, BMesh modeling/UV, modifiers/Geometry Nodes, cameras/cinematography moves, lights with Kelvin + world/HDRI/volume, Principled BSDF + shader node graphs, armatures/poses/constraints/slotted-action keyframes, physics, EEVEE/Cycles GPU/Workbench rendering + Blender 5.x compositor, and multi-format I/O:

```bash
mw scene verbs [--category preset] [--json]               # inspect all 80 verbs & parameters (no Blender boot)
mw scene info scene.blend --detailed                      # objects, cameras, lights, materials, timeline, render
mw scene place scene.blend --name Cup --on-top-of Table --align center --out out.blend
mw scene check scene.blend clash --objects Props --against Table
mw scene check scene.blend visibility --objects Hero --camera MainCam
mw scene look scene.blend --target Hero --sheet --mode clay --out sheet.png
mw scene look scene.blend --target Hero --turntable 6 --out turn.png
mw scene preset scene.blend light --preset top_chiaroscuro --target Hero --out out.blend
mw scene preset scene.blend camera --preset orbit_shot --target Hero --start 1 --end 48 --out out.blend
mw scene preset scene.blend material --preset brushed_metal --object Hero --out out.blend
mw scene preset scene.blend scatter --preset stack --source Chip --count 10 --out out.blend
mw scene camera scene.blend --dolly 0.8 --pan 10 --aim Hero --out moved.blend --render preview.png
mw scene render scene.blend --out out.png --engine cycles --samples 32 --view-transform AgX --gpu
mw scene diff before.blend after.blend --out diff.json
mw scene convert model.blend model.glb                    # BLEND/GLB/glTF/FBX/OBJ/STL/PLY/USD/Alembic
mw scene apply [in.blend] --spec ops.json --out out.blend --receipt receipt.json --gpu
mw scene daemon start --blend scene.blend                 # persistent warm headless worker (auto-started by default; auto-exits when idle)
mw scene checkpoint v1 && mw scene camera - --dolly 0.5 && mw scene rollback v1   # '-' edits in RAM (~2-15ms RPC)
mw scene save out.blend                                   # save the warm worker's in-memory scene to disk (pass --no-daemon for isolated runs)
mw mcp --blend scene.blend                                # ultra-thin stdio MCP server (9 tools / 80 verbs, 3-15 ms/call, zero dependencies)
mw scene repl --blend scene.blend                         # streaming JSONL pipe directly to the warm daemon
```

## Blender custom scripts (`mw blender`)

```bash
mw blender doctor                       # which Blender, which version, usable or not
mw blender new work/fix_normals.py      # guarded template: import → edit → export with read-back
mw blender check work/fix_normals.py    # removed 4.x/5.x APIs, ruff, pyright (if installed)
mw blender run work/fix_normals.py --timeout 300 --out-dir work -- in.glb out.glb result.json
mw blender run work/inspect.py --blend scene.blend --out-dir work -- --flag   # open an existing .blend first
```

- Always write a script file. `--python-expr` is refused.
- Inside the script, `import meshwright.bpy_ops` gives verified helpers (GLB import/export
  with fingerprint check, slotted-action F-curves, shape keys, vertex-group weights,
  normals, EEVEE preview). They raise `CheckError` instead of failing silently.
- In the script, exit `2` means "refused by a check" and `3` "nothing to do".
  `run_guarded()` from the template does this for you and writes a result JSON.
- Blender 5.x removed APIs that most examples online still use. Read
  [references/blender5-api-notes.md](references/blender5-api-notes.md) before writing bpy code.
- `mw blender usage` lists ad-hoc scripts that were run repeatedly: candidates to turn
  into a reusable function.

Configuration: `MESHWRIGHT_BLENDER` (executable; auto-discovers versioned Windows `Blender 5.x` installs too), `MESHWRIGHT_BLENDER_MIN` (default 5.0),
`MESHWRIGHT_BLENDER_DEPS` (extra wheels for Blender's Python), `MESHWRIGHT_GPU_LOCK`
(serialize GPU-heavy runs across processes with `--gpu` on POSIX and Windows).
