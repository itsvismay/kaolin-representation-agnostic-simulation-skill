---
name: kaolin-physics-sim
description: >-
  Set up, run, debug, and visualize physics simulation with NVIDIA kaolin (Simplicits).
  Use when working with kaolin physics — simulating meshes, SDFs, pointclouds, or gaussian
  splats; configuring gravity / floor / boundary / collision forces; reading or writing the
  simulatable object to USD; visualizing a sim with k3d, gsplat, polyscope, 3dgrut, or dash3d;
  or coupling a soft-body sim with NVIDIA Newton (rigid bodies, robot/articulated manipulation,
  MPM granular materials).
---

# Kaolin Physics Simulation

Kaolin's physics engine is **Simplicits** (`kaolin.physics.simplicits`): a mesh-free,
representation-agnostic reduced-order elastic simulator. The same pipeline drives meshes, SDFs,
pointclouds, and gaussian splats. A **CUDA GPU is required** (the solver runs on NVIDIA warp kernels;
there is no CPU path — see `references/environments.md`).

## Mental model

Sample points inside the object → learn a small set of skinning **handles** (reduced DOFs) → **bake**
the object → **add** it to a scene → set **forces** → **step** → read back **deformed points**. The
object carries an optional *renderable* point set (mesh vertices, splat centers) that deforms along with
the sim so you can visualize it.

```
PhysicsPoints ── create_with_mlp/rkpm/rigid ──▶ SimplicitsObject
      │                                              │ bake(num_qps, renderable_pts=…)
      │                                              ▼
      └── material (yms, prs, rhos, appx_vol)   SkinnedPhysicsPoints
                                                     │ scene.add_object(…)
   SimplicitsScene ── set_scene_gravity/floor ──▶ run_sim_step() ──▶ get_object_deformed_pts(…)
                      set_object_boundary_condition
                      enable_collisions
```

Need the soft object to interact with **rigid bodies, a robot arm, or MPM granular material**? That's a
different pipeline — `SimplicitsModelBuilder`/`SimplicitsSolver` coupling with NVIDIA Newton instead of a
bare `SimplicitsScene`. See `references/newton-coupling.md`.

## Step 0 — intent → refined spec (ALWAYS do this first)

Users describe sims loosely ("simulate a fox dropping on the floor"). Before writing any code, turn the
request into an explicit, kaolin-physics-aware spec with **every knob resolved**. Use
`references/prompt-to-spec.md`:

1. Parse the prompt; resolve the asset (e.g. "fox" → `sample_data/meshes/fox.obj`) and input type.
2. Fill unstated fields from the **defaults table**.
3. **Ask the user a short round of targeted questions** (via the question tool) on only the high-impact /
   ambiguous slots — deformable vs rigid, fidelity↔speed (`num_handles`/`num_qp`), scene setup
   (floor height, boundary conditions, other objects/collisions), material feel, visualization method,
   and whether to save to USD — each with the recommended default preselected. Skip anything the prompt
   already answered; always ask when the asset can't be found.
4. **Echo the finalized spec back** in one sentence, then execute.

Example refined spec:
> *Simulate `fox.obj` as a deformable Simplicits object (`num_handles=5`, `num_qp=1000`, MLP training),
> dropping under gravity onto a floor at height `-0.8` on axis Y; no boundary conditions, no other
> objects. Material `yms=1e4`, `prs=0.45`, `rho=500`, `appx_vol=0.5`. Save the baked object (material +
> skinning weights + mesh vertices) to `fox_sim.usdc`. Visualize with k3d.*

## End-to-end workflow

```python
import torch, kaolin as kal

# 0. GPU guard (see references/environments.md)
assert torch.cuda.is_available(), "kaolin Simplicits requires a CUDA GPU."
device = 'cuda'

# 1. Load geometry + build simulatable points  →  references/inputs.md
#    (mesh: interior points via kal.ops.mesh.check_sign; gsplat: kal.ops.gaussians.sample_points_in_volume)
physics_points = kal.physics.simplicits.PhysicsPoints(pts=pts, yms=yms, prs=prs, rhos=rhos, appx_vol=vol)

# 2. Train + bake the object  →  references/physics-sim.md
sim_obj = kal.physics.simplicits.SimplicitsObject.create_with_mlp(
    physics_points=physics_points, num_handles=5, num_samples=1000, model_layers=6,
    training_num_steps=10000, normalize_for_training=True)

# 3. Scene + object + forces  →  references/physics-sim.md
scene = kal.physics.simplicits.SimplicitsScene()
scene.max_newton_steps = 5; scene.timestep = 0.03
obj_idx = scene.add_object(sim_obj, num_qp=1000, renderable_pts=renderable_pts)  # bakes internally
scene.set_scene_gravity(acc_gravity=torch.tensor([0, 9.8, 0]))
scene.set_scene_floor(floor_height=-0.8, floor_axis=1, floor_penalty=1000)

# 4. Step + read deformed geometry
for _ in range(100):
    scene.run_sim_step()
    deformed = scene.get_object_deformed_pts(obj_idx, 'rendered')  # or 'simulated'

# 5. (optional) Save simulatable object to USD  →  references/io-usd.md
# 6. Visualize  →  references/visualization.md
```

## Which reference do I need?

| I want to…                                              | Read |
|---------------------------------------------------------|------|
| Turn a loose request into a runnable spec               | `references/prompt-to-spec.md` |
| Set up the object, scene, forces, run loop, tune params | `references/physics-sim.md` |
| Convert a mesh / SDF / pointcloud / gsplat (incl. segmented scenes) into a sim | `references/inputs.md` |
| Save/load the simulatable object (material + weights)   | `references/io-usd.md` |
| Render the sim (k3d / gsplat / polyscope / 3dgrut / dash3d) | `references/visualization.md` |
| Set up the environment: GPU/device, CUDA compiler (gsplat), Jupyter/notebook, headless viz, missing deps | `references/environments.md` |
| Understand behavior, tune, or debug a bad sim           | `references/intuition-debugging.md` |
| Couple a soft sim with rigid bodies / a robot / MPM (NVIDIA Newton) | `references/newton-coupling.md` |

Runnable end-to-end scripts: `examples/sim_mesh.py`, `examples/sim_gaussians.py`, `examples/viz_snippets.py`.

## Source-of-truth notebooks

These live in the kaolin repo and are the ground truth this skill distills:
`examples/tutorial/physics/simplicits_mesh.ipynb`,
`examples/tutorial/physics/simplicits_gaussians_splatting.ipynb`,
`examples/tutorial/physics/simulatable_3dgrut.ipynb`, `examples/tutorial/physics/physics_overview.md`,
and for Newton coupling: `examples/tutorial/physics/newton_rigidbody_coupling.ipynb`,
`examples/tutorial/physics/newton_mpm_coupling_oneway.ipynb`,
`examples/tutorial/physics/newton_franka_coupling.ipynb`, and
`kaolin/experimental/newton/README.md`.
