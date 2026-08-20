# Physics sim: engine, forces, run loop

All signatures below are verified against `kaolin/physics/simplicits/` (module:
`kaolin.physics.simplicits`, re-exported under `kal.physics.simplicits`).

## 1. Material + object

### PhysicsPoints — geometry + material
`kaolin/physics/simplicits/training.py`
```python
PhysicsPoints(pts, yms, prs, rhos, appx_vol, strict_checks=True)
```
- `pts` `(N,3)` float — sample points **inside** the object (meters). See `references/inputs.md` for how
  to get these per input type.
- `yms` — Young's modulus (Pa). Scalar or `(N,)`. Stiffness. Soft≈2e3–2e4, medium≈1e6, stiff≈1e7.
- `prs` — Poisson ratio (0–0.5). Scalar or `(N,)`. Compressibility (0.45 typical).
- `rhos` — density (kg/m³). Scalar or `(N,)`.
- `appx_vol` — approximate total volume (m³), scalar. Sets object mass with `rhos`.

Material model is **neohookean** (nonlinear); Young's/Poisson are internally converted to Lamé
parameters (`kaolin/physics/materials/material_utils.py::to_lame`).

### SimplicitsObject — learn reduced DOFs
`training.py`. Three constructors:
```python
SimplicitsObject.create_with_mlp(
    physics_points, num_handles, num_samples, model_layers,
    training_batch_size=10, training_num_steps=10000,
    training_lr_start=1e-3, training_lr_end=1e-3,
    training_le_coeff=1e-1, training_lo_coeff=1e6,
    training_log_every=1000, normalize_for_training=True, display_progress=False)

SimplicitsObject.create_with_rkpm(physics_points, num_handles, num_nodes, num_points=None, dtype=torch.float64)

SimplicitsObject.create_rigid(pts=None, yms=None, prs=None, rhos=None, appx_vol=None, physics_points=None)
```
- **MLP** (default for mesh input): flexible, trains a small network; slower to build (kaolin's own
  splat tutorial notes RKPM now trains in seconds vs. MLP's ~10k-step/couple-minute run).
  `num_handles=1` ⇒ auto-rigid. See `references/prompt-to-spec.md` for which to pick per input type.
- **RKPM**: FEM-accurate, better convergence, often *softer* than MLP for the same material; faster to
  build. Freeform method. Defaults to float64.
- **rigid**: no deformation, one 12-DOF handle.
- `display_progress=True` shows a tqdm bar during MLP training.

### bake — precompute skinning for simulation
```python
skinned = sim_obj.bake(num_qps=None, sampling_indices=None, renderable_pts=None)  # -> SkinnedPhysicsPoints
```
- `num_qps` — quadrature (integration) points to sample for the sim.
- `renderable_pts` `(M,3)` — points that ride along with the sim for rendering (mesh vertices, splat
  centers). Retrieve later with `get_object_deformed_pts(idx, 'rendered')`.
- Baking is optional here: `scene.add_object` will bake a `SimplicitsObject` internally (see below).

## 2. Scene

`kaolin/physics/simplicits/simulation.py`
```python
scene = SimplicitsScene(
    device='cuda', direct_solve=True, use_cuda_graphs=False,
    timestep=0.03, max_newton_steps=5, max_ls_steps=10,
    newton_hessian_regularizer=1e-4, cg_tol=1e-4, cg_iters=100, conv_tol=1e-4)
```
Scene computes in **float32**. Attributes can also be set after construction
(`scene.timestep = 0.03`, `scene.max_newton_steps = 5`).

### add_object
```python
obj_idx = scene.add_object(
    sim_object,                 # SimplicitsObject (baked internally) OR SkinnedPhysicsPoints
    num_qp=None,                # required when passing a SimplicitsObject
    init_transform=None,        # 3x4 or 4x4 standard transform (identity subtracted internally)
    is_kinematic=False,         # kinematic objects are scripted, not solved
    renderable_pts=None,        # only with a SimplicitsObject; not with a pre-baked object
    normalize_weights_by_samples=True, apply_qr=True)   # conditioning of the Newton system
```
Returns an integer `obj_idx` used by all `get_object_*` / `set_object_*` calls. Add multiple objects for
multi-body scenes.

## 3. Forces (methods on the scene)

`simulation.py` (kernels in `kaolin/physics/common/scene_forces.py` + `collisions.py`).
```python
scene.set_scene_gravity(acc_gravity=torch.tensor([0, 9.8, 0]), gravity_coeff=1.0)   # applies to all objects
scene.set_scene_floor(floor_height=0.0, floor_axis=1, floor_penalty=10000.0, flip_floor=False)
scene.set_object_boundary_condition(obj_idx, name, fcn, bdry_penalty=10000.0, pinned_x=None)
scene.enable_collisions(collision_particle_radius=0.1, detection_ratio=1.5,
                        impenetrable_barrier_ratio=0.25, collision_penalty=1000.0,
                        max_contact_pairs=10000, friction=0.5)
```
Notes / gotchas:
- **Gravity here points +Y for "down"** (`[0, 9.8, 0]`), matching the notebooks. Floor `floor_axis=1`
  is the Y axis; place `floor_height` just below the object's lower bound.
- **Boundary condition** — `fcn` takes the object's deformed points `(n,3)` and returns a **boolean mask
  `(n,)`** of which points to pin. `pinned_x` optionally sets target positions (defaults to current
  positions = pin in place). Returns the pinned positions.
  ```python
  scene.set_object_boundary_condition(obj_idx, "left", lambda p: p[:, 0] < -0.4)
  ```
- **Collisions** are scene-wide and particle-based; tune `collision_particle_radius` to object scale.
  A multi-object scene without `enable_collisions` warns. `friction` in [0,1].
- Penalty-based forces (floor/boundary/collision): stiffness ↑ = less penetration but stiffer Newton
  system (can destabilize). See `references/intuition-debugging.md`.

## 4. Run loop + reading state

```python
scene.reset_scene()                                   # back to rest state
scene.run_sim_step()                                  # one implicit-Euler + Newton step
pts = scene.get_object_deformed_pts(obj_idx, points='simulated')  # or 'rendered'
T   = scene.get_object_transforms(obj_idx)            # (num_handles, 4, 4)
Tp  = scene.get_object_point_transforms(obj_idx, points='simulated')  # (num_points, 4, 4)
```
- `get_object_deformed_pts(..., 'rendered')` requires the object to have been added/baked with
  `renderable_pts`. `'simulated'` returns the quadrature-point positions.
- For a viz that only needs translation, `get_object_point_transforms(idx, 'rendered')[..., :3, 3]`
  gives per-point translation (used in the notebook's reset).
- Kinematic objects can be scripted mid-sim: `scene.set_kinematic_object_transform(obj_idx, T)`.

## 5. Time integration (intuition)

Implicit Euler in a reduced (skinning) subspace, solved each step by Newton's method with line search;
linear solves are direct (Cholesky) when `direct_solve=True`, else conjugate gradient (`cg_iters`,
`cg_tol`). `newton_hessian_regularizer` stabilizes the Hessian. Details:
`examples/tutorial/physics/physics_overview.md`.
