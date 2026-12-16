# Blender 5.x API notes for headless scripts

Most bpy examples online, and most of what language models learned from, target
Blender 2.8–4.x. These are the differences that break scripts most often. The
`meshwright.bpy_ops` helpers already handle them; `mw blender check` catches the
rule-coded ones (BL5-xxx) before you pay for a Blender start.

## Animation: slotted Actions (BL5-006)

`Action.fcurves` and the other legacy (un-slotted) Action accessors were removed in 5.0. F-curves live in a
channelbag for a slot on a layer strip:

```python
from meshwright.bpy_ops.actions import ensure_action_channelbag, write_fcurve, read_fcurve, list_fcurves

action, slot, bag = ensure_action_channelbag(armature_obj, "walk")
write_fcurve(action, slot, 'pose.bones["Spine"].rotation_quaternion', 0, frames, values)
```

Raw equivalent: `anim_utils.action_ensure_channelbag_for_slot(action, slot).fcurves`.
Assign both `anim.action` and `anim.action_slot`.

## Render engine name (BL5-001)

`scene.render.engine = "BLENDER_EEVEE"`. The 4.2–4.4 name `BLENDER_EEVEE_NEXT` is gone.
Set `image_settings.media_type = "IMAGE"` before `file_format`.

## glTF exporter enums (BL5-002)

`export_image_format` accepts `AUTO`, `JPEG`, `WEBP`, `NONE` (not `PNG`; `AUTO` keeps
PNG sources as PNG). `export_materials` accepts `EXPORT`, `PLACEHOLDER`, `NONE`.

## Smoothing (BL5-003)

`mesh.use_auto_smooth` was removed in 4.1. Custom split normals stay on the mesh until
cleared; `meshwright.bpy_ops.normals.clear_custom_normals()` clears and verifies,
`recalculate_normals()` recalculates and reads back.

## Context overrides (BL5-004)

Passing a dict as the first argument to an operator, or `bpy.context.copy()` overrides,
no longer works. Use:

```python
with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
    bpy.ops.object.mode_set(mode="OBJECT")
```

## Never `--python-expr` (BL5-005)

Inline code is unreviewable and leaves no trace. Write a file and run it with
`mw blender run`; the runner hashes and logs every script it runs.

## Compositor node group (BL5-007)

`CompositorNodeComposite` was removed in Blender 5.0. Use a `CompositorNodeTree` assigned to
`scene.compositing_node_group` with an `OUTPUT` color socket (`ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")`)
and connect `CompositorNodeRLayers` → effects → `NodeGroupOutput`, or use `meshwright.bpy_ops.rendering.configure_compositor()`.

## Data access

- Bulk read/write mesh and vertex-group data with `foreach_get` / `foreach_set` into
  NumPy arrays, then read back and compare. `meshwright.bpy_ops.weights.write_weights`
  and `shape_keys.write_shape_key` do this and refuse to silently empty a group.
- glTF import with `merge_vertices=True` changes vertex order and count. Keep it
  `False` (the helper default) when you will map data back to the source GLB;
  `import_glb(..., verify_vertex_order=True)` checks it.
- Writing 8-bit images: pixels you already have in sRGB get converted twice if you
  push them through a float image buffer. Use `render_preview.write_srgb_byte_image`.

## Process hygiene

- Start every script from a known state: `bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)`.
- The runner passes `--factory-startup --disable-autoexec`, so user add-ons and
  `.blend`-embedded scripts never run.
- Arguments after `--` reach your script; `script_skeleton.parse_script_args()` returns them.
- Exit `2` for "input refused by a check", `3` for "nothing to do". `run_guarded()` maps
  `CheckError` to these and writes a JSON result with timings.
