# USD I/O for simulatable objects

**A simulatable object is NOT round-tripped through the plain geometry writers.** Its material, learned
skinning weights, and link to the visual representation are stored with dedicated functions in
`kaolin/io/usd/physics_materials.py` (re-exported under `kal.io.usd.*`). These layer custom schemas
(`KaolinPhysicsMaterialAPI`, `KaolinSkinnedPhysicsAPI`, defined in `kaolin/io/usd/custom_schema/`) onto a
**geometry prim** — so geometry + material + weights live together on one prim.

## Physics-specific functions

```python
kal.io.usd.add_physics_material(file_path_or_stage, path_or_prim, physics_points,
                                material_name='default', time=None, overwrite=False)
kal.io.usd.add_skinned_physics(file_path_or_stage, path_or_prim, skinned_physics_points,
                               instance_name='default', time=None, overwrite=False)

kal.io.usd.get_physics_material(file_path_or_stage, prim_or_path, material_name='default', time=None)
kal.io.usd.get_skinned_physics(file_path_or_stage, prim_or_path, instance_name='default',
                               time=None, attribute=None)

# discovery / bulk
kal.io.usd.get_physics_materials_instance_names(file_path_or_stage, prim_or_path)
kal.io.usd.get_skinned_physics_instance_names(file_path_or_stage, prim_or_path)
kal.io.usd.get_all_physics_materials(file_path_or_stage, prim_or_path, time=None)
kal.io.usd.get_all_skinned_physics(file_path_or_stage, prim_or_path, time=None, attribute=None)
```
- **`add_physics_material`** stores the untrained material: `PhysicsPoints` params (`pts, yms, prs, rhos,
  appx_vol`). This is the input to training.
- **`add_skinned_physics`** stores a **baked** `SkinnedPhysicsPoints`: material + `skinning_weights` +
  `dwdx` + `renderable_skinning_weights` (the learned field that drives the visual representation).
  Saving a baked object lets you **skip retraining** on reload.
- **`get_skinned_physics`** returns a ready-to-simulate `SkinnedPhysicsPoints` and **auto-extracts the
  renderable points from the prim geometry** (Mesh, Points, PointInstancer, ParticleField3DGaussianSplat)
  into `.renderable`. Pass it straight to `scene.add_object(...)`.
- Multiple named instances per prim are supported via `material_name` / `instance_name`.
- Reloaded tensors come back on **CPU / float32** → call `.cuda()` before simulating.

## Canonical round-trip (mesh)

Write the visual representation onto a prim, then attach the physics APIs to that **same** prim path.
```python
fp = 'fox_sim.usdc'
# 1. visual representation (substrate the physics APIs attach to)
kal.io.usd.export_mesh(fp, '/World/Mesh/obj', vertices=mesh.vertices, faces=mesh.faces,
                       uvs=mesh.uvs, face_uvs_idx=mesh.face_uvs_idx, face_normals=mesh.face_normals,
                       material_assignments=mesh.material_assignments, materials=mesh.materials,
                       overwrite=True)
# 2. physics material + baked skinned physics on the SAME prim
kal.io.usd.add_physics_material(fp, '/World/Mesh/obj', physics_points=physics_points)
kal.io.usd.add_skinned_physics(fp, '/World/Mesh/obj', skinned_physics_points=baked_obj)

# ---- later: reload without retraining ----
mesh   = kal.io.usd.import_mesh(fp, scene_path='/World/Mesh/obj', with_materials=True, with_normals=True).cuda()
phys   = kal.io.usd.get_physics_material(fp, '/World/Mesh/obj', material_name='default').cuda()
baked  = kal.io.usd.get_skinned_physics(fp, '/World/Mesh/obj', instance_name='default').cuda()
obj_idx = scene.add_object(baked)                       # .renderable recovered from prim geometry
```
> **Gotcha:** when adding a **pre-baked** object, do **not** pass `num_qp` — that triggers a subsample
> that **drops the recovered `.renderable`** (then `get_object_deformed_pts(..,'rendered')` raises
> "no renderable points"). Control the sim point count at **bake time** (`bake(num_qps=…)`) instead.
> `num_qp` on `add_object` is for a freshly-trained `SimplicitsObject`, which bakes internally.

## Canonical round-trip (gaussian splat)

Same pattern, splat geometry via `add_gaussiancloud`. Build the geom kwargs from the model:
```python
stage = kal.io.usd.create_stage('doll_sim.usdc', up_axis='Y')
params = gaussians.as_dict(); del params['sh_degree']
prim = kal.io.usd.add_gaussiancloud(stage, '/World/Gaussians/doll', **params)
kal.io.usd.add_physics_material(stage, prim, physics_points=physics_points)
kal.io.usd.add_skinned_physics(stage, prim, skinned_physics_points=baked_obj)
stage.Save()

# reload
clouds = kal.io.usd.import_gaussianclouds('doll_sim.usdc', return_list=False)   # dict[path -> GaussianSplatModel]
baked  = kal.io.usd.get_skinned_physics('doll_sim.usdc', path, instance_name='default').cuda()
```

## Plain geometry writers (substrate only)

These write/read the **visual representation** the physics APIs attach to — not the simulatable state.
Stage mgmt + per-type `add_* / export_* / import_*` in `kaolin/io/usd/`:
`utils.create_stage(path, up_axis)`, `get_scene_paths`, and `mesh.py`, `pointcloud.py`, `gaussians.py`,
`voxelgrid.py` (all reachable as `kal.io.usd.<fn>`). For per-frame playback, write deformed geometry at
USD **time samples** (pass `time=Usd.TimeCode(frame)` to the `add_*` calls) and scrub in a USD viewer.

For extracting one *segment* out of a multi-object USD scene (`GeomSubset` point-index sets), see
`references/inputs.md`'s "Segmented / multi-object scenes" section — that's a raw `pxr` read, not one of
the `kal.io.usd.*` wrappers above.
