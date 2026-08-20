# Coupling Simplicits with NVIDIA Newton

`kaolin.experimental.newton` (**experimental — API in flux**) bridges Simplicits soft-body objects with
[NVIDIA Newton](https://newton-physics.github.io/newton/stable/guide/overview.html), a separate,
general-purpose physics engine (rigid bodies, articulated robots, MPM granular materials). Use this when
a sim needs soft objects to coexist/interact with rigid bodies, a robot arm, or granular material — not
for pure soft-body sims (use the base `SimplicitsScene` pipeline in `references/physics-sim.md` instead).

## When to reach for this

| Scenario | Pattern | Coupling |
|----------|---------|----------|
| Soft object + falling/static rigid bodies | shared `SimplicitsModel` + `SolverSemiImplicit` | two-way |
| Soft object as an obstacle for MPM sand/granular material | separate models, mirror positions each frame | one-way |
| Robot arm manipulating a soft object | shared model + `SolverFeatherstone` + Jacobian IK | two-way |

## Install

`newton` is a **separate pip package**, not a kaolin dependency (`warp-lang` is already bundled with
kaolin, no separate install needed).
```bash
pip install "newton[examples]"
```
**Version caveat:** the module's `README.md` states it supports Newton release `1.0` only, but the
working example notebooks pin `newton[examples]==1.2.0`. These disagree — treat the *notebooks'* pin as
the more trustworthy signal (they're runnable, the README may be stale) and confirm compatibility before
committing to a version:
```bash
pip install "newton[examples]==1.2.0"
```
Requires Python ≥ 3.10 (a Newton requirement).

## Mental model: shared model, multiple solvers

Newton supports **multi-solver composition**: several solvers step in sequence each frame, optionally
sharing one `Model`/`State`.
```
SimplicitsModelBuilder ── add_simplicits_object / add_shape_* / add_simplicits_collisions ──▶ finalize()
                                                                                                  │
                                                                                                  ▼
                                                                                          SimplicitsModel
                                                                                     (extends newton.Model;
                                                                                holds SimplicitsScene + a
                                                                                particle index range)
                                                                                                  │
                                                        ┌─────────────────────────────────────────┤
                                                        ▼                                         ▼
                                              SimplicitsSolver.step()               SolverSemiImplicit / SolverFeatherstone /
                                              (owns the Simplicits                   SolverImplicitMPM.step()
                                               particle index range)                 (owns everything else)
```
Both solvers read `state_in` and write `state_out` each frame; `SimplicitsSolver` only touches indices
`[model.simplicits_particle_start, model.simplicits_particle_end)` of the particle arrays — everything
else (rigid bodies, robot joints, MPM particles) is untouched by it.

**Key classes** (`kaolin.experimental.newton`, all under active development):

| Class | Extends | Role |
|-------|---------|------|
| `SimplicitsModelBuilder` | `newton.ModelBuilder` | register soft objects, shapes, collisions; deferred until `finalize()` |
| `SimplicitsModel` | `newton.Model` | holds `.simplicits_scene` (a `SimplicitsScene`) + the particle index range |
| `SimplicitsState` | `newton.State` | adds `sim_z`, `sim_z_dot`, `sim_z_prev` (reduced DOFs) alongside Newton's state |
| `SimplicitsSolver` | `newton.solvers.SolverBase` | per-frame: copies DOFs into the scene, runs `SimplicitsScene.run_sim_step()`, writes results back |

## Setup pipeline

```python
import torch, warp as wp, newton
from newton.solvers import SolverSemiImplicit
from kaolin.physics.simplicits import SimplicitsObject
from kaolin.experimental.newton.builder import SimplicitsModelBuilder
from kaolin.experimental.newton.solver import SimplicitsSolver

# 1. A Simplicits object, same as the base pipeline (references/physics-sim.md, references/inputs.md).
sim_obj = SimplicitsObject.create_with_rkpm(physics_points=physics_points, num_handles=20, num_nodes=512)
# create_rigid(physics_points=...) is common here too: a 1-handle, affinely-deforming object that acts
# rigid at high stiffness -- handy when the soft object is mostly along for the ride in a rigid-body scene.

# 2. Build the coupled model.
builder = SimplicitsModelBuilder(up_axis="y", gravity=-9.81)   # note: gravity is negative here, unlike
                                                                 # base SimplicitsScene's +9.8 convention
builder.add_simplicits_object(sim_obj, num_qp=1000, renderable_pts=mesh.vertices)
builder.add_shape_plane(plane=(*builder.up_vector, -1.0), width=0.0, length=0.0)   # a Newton rigid shape
builder.add_simplicits_collisions(                              # soft-soft + soft-rigid contact, same
    collision_particle_radius=0.1, detection_ratio=1.5,          # knobs as SimplicitsScene.enable_collisions
    impenetrable_barrier_ratio=0.25, collision_penalty=1000.0,
    max_contact_pairs=10000, friction=0.5)
model = builder.finalize(device="cuda")

# 3. Solvers + double-buffered states.
simplicits_solver = SimplicitsSolver(model)
rigid_solver = SolverSemiImplicit(model)            # or SolverFeatherstone (robots), SolverImplicitMPM
state_0, state_1 = model.state(), model.state()

# 4. Per-frame loop.
dt = 0.03
for frame in range(300):
    state_0.clear_forces()
    contacts = model.collide(state_0)
    simplicits_solver.step(state_0, state_1, None, contacts, dt)
    rigid_solver.step(state_0, state_1, None, contacts, dt)
    state_0, state_1 = state_1, state_0

# 5. Read back deformed points for rendering (same call as the base pipeline).
model.simplicits_scene.sim_z = state_0.sim_z
deformed = model.simplicits_scene.get_object_deformed_pts(obj_idx, 'rendered')
```
**Gotcha:** when a scene has both soft and rigid solvers, the rigid solver must not see Simplicits
particles as its own DOFs. Toggle them out around its `step()` call:
```python
particle_count = model.particle_count
model.particle_count = 0            # rigid solver now ignores the soft-body particle range
contacts = model.collide(state_0)
rigid_solver.step(state_0, state_1, None, contacts, dt)
model.particle_count = particle_count
```
This host-side mutation of `model.particle_count` is also why **CUDA graph capture doesn't apply** to
this pattern — don't try to wrap the loop in one.

## Pattern: soft ↔ rigid body (two-way)

Both solvers share one `SimplicitsModel`; see the setup pipeline above. Contacts flow both ways each
frame: Newton's broadphase (`model.collide(...)`) finds soft-rigid contact pairs and feeds them into
`SimplicitsSolver.step()`'s Newton–Raphson solve (as a `SimplicitsParticleNewtonShapeSoftContact` penalty
energy term); the resulting deformed soft-body positions are written back into the shared state, so rigid
bodies see the updated soft geometry next frame. Full worked example:
`examples/tutorial/physics/newton_rigidbody_coupling.ipynb` (two soft cubes + one rigid falling cube).

## Pattern: soft object as an MPM obstacle (one-way)

MPM (granular material — sand, etc.) uses its **own separate** `newton.Model`/`ModelBuilder`, since each
particle solver owns its own particle array; there's no shared state. Each frame, mirror the Simplicits
object's *current* positions into a set of **static** (non-integrated) MPM particles so the sand sees it
as an obstacle — no force flows back to the soft object:
```python
# Spawn the Simplicits object's quadrature points as static MPM particles (flags=0 = not integrated).
sim_pts = simplicits_model.sim_z_to_full(simplicits_state_0.sim_z).numpy()
mpm_builder.add_particles(pos=[p for p in sim_pts], vel=[(0,0,0)]*len(sim_pts),
                          mass=[1.0]*len(sim_pts), radius=[0.1]*len(sim_pts), flags=[0]*len(sim_pts))
...
# Each frame: step Simplicits, then push its updated state into the MPM static particles, then step MPM.
simplicits_solver.step(simplicits_state_0, simplicits_state_1, None, contacts, frame_dt)
wp_sim_pts = simplicits_model.sim_z_to_full(simplicits_state_1.sim_z)
wp_sim_vel = simplicits_model.sim_z_dot_to_full(simplicits_state_0.sim_z_dot)
wp.launch(move_static_particles_kernel, dim=len(mpm_static_idx),
         inputs=[mpm_static_idx, mpm_state_0.particle_q, mpm_state_0.particle_qd, wp_sim_pts, wp_sim_vel])
for _ in range(sim_substeps):
    mpm_solver.step(mpm_state_0, mpm_state_1, None, None, sim_dt)
    mpm_state_0, mpm_state_1 = mpm_state_1, mpm_state_0
```
`move_static_particles_kernel` is a small custom `wp.kernel` that copies `sim_pts`/`sim_vel` into the
static particle slice — see the full example for its definition:
`examples/tutorial/physics/newton_mpm_coupling_oneway.ipynb`.

## Pattern: robot manipulation (two-way, via Jacobian IK)

An articulated robot (e.g. a Franka arm, loaded via `builder.add_urdf(...)`) is merged into the same
`SimplicitsModelBuilder` via `builder.add_builder(franka_builder)`, then driven with
`newton.solvers.SolverFeatherstone`. There's no built-in task-space controller — the example computes a
Jacobian via Warp autodiff (`wp.Tape()` over `eval_fk(...)`), pseudo-inverts it
(`np.linalg.pinv`), and combines a task-space term with a null-space posture term each frame to get
target joint velocities, similar to classic robotics inverse-kinematics control. Per frame, run the
**robot** step with soft-body particles and gravity disabled (so the articulated solve doesn't see them),
then restore both and run the **Simplicits** step (which does see robot-body contacts):
```python
model.particle_count = 0; model.gravity.assign(gravity_zero); model.shape_contact_pair_count = 0
state_0.joint_qd.assign(target_joint_qd)          # from the Jacobian-IK controller
robot_solver.step(state_0, state_1, control, None, sim_dt)

model.particle_count = particle_count; model.gravity.assign(gravity_earth)
contacts = model.collide(state_0)
simplicits_solver.step(state_0, state_1, None, contacts, sim_dt)
```
Full IK math + robot mesh rendering: `examples/tutorial/physics/newton_franka_coupling.ipynb`.

## Gotchas

- **Not differentiable yet:** `finalize(requires_grad=True)` issues a warning and silently proceeds with
  `requires_grad=False` — don't rely on gradients through this coupling.
- **Gravity sign differs from base `SimplicitsScene`:** `SimplicitsModelBuilder(gravity=-9.81)` takes a
  *negative* scalar (down = -up_axis), unlike base `SimplicitsScene.set_scene_gravity`'s positive-vector
  convention (`[0, 9.8, 0]` for down). Don't copy-paste the sign between the two APIs.
- **Contact/material tuning happens in more than one place**, and defaults vary a lot by example (soft
  contact stiffness in the `1e2`–`1e5` range depending on scenario): per-shape via
  `builder.shape_material_ke/kd/kf/mu`, and post-`finalize()` via `model.soft_contact_ke/kd/kf/mu` and
  `model.rigid_contact_ke`. Tune iteratively; there's no single "right" default the way base
  `SimplicitsScene` has one.
- Device/dtype requirements are the same as the base pipeline (CUDA required, float32 throughout —
  see `references/environments.md`), plus a CUDA GPU is required for `newton`/`warp` kernels too.

## Source-of-truth notebooks

`examples/tutorial/physics/newton_rigidbody_coupling.ipynb`,
`examples/tutorial/physics/newton_mpm_coupling_oneway.ipynb`,
`examples/tutorial/physics/newton_franka_coupling.ipynb`, and
`kaolin/experimental/newton/README.md` (has its own quick-start, worth cross-checking against these
notebooks since — per the version caveat above — the README isn't always in sync with the examples).
