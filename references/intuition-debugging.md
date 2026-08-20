# Intuition & debugging

> **DRAFT — first pass distilled from `examples/tutorial/physics/physics_overview.md` and the physics
> notebooks. The user (a kaolin developer) will refine with hard-won intuition and tricks.**
> <!-- USER TO REFINE: add your own intuition and debugging tricks; correct anything below. -->

## Simplicits is reduced-order — `num_handles` is not just a speed knob

Simplicits solves in a **low-dimensional subspace** spanned by `num_handles` skinning-weight basis
functions, not the full per-point DOF space. Too few handles cause **numerical stiffness**: the object
looks stiffer than its material (`yms`) would suggest, because the reduced basis can't express the true
deformation modes — not because the material is actually stiff. This is a distinct failure mode from
`yms` being too high; lowering `yms` further won't fix under-resolved handles. As `num_handles`
increases, the reduced solution converges toward true (full-order) behavior. The *quality* of the
learned basis matters too, not just its size — a poorly-trained basis (too few `num_samples`/
`training_num_steps` for MLP, or too few `num_nodes` for RKPM) can behave stiffly even at a given
`num_handles`.

## `appx_vol` is approximate, and float32 can zero out forces at small scale

`PhysicsPoints`'s `appx_vol` is a **user-supplied approximation** of the object's volume (bbox volume ×
a fill fraction, or measured from a densified/voxelized point set) — kaolin does not compute it exactly
from geometry. Together with `rhos` it sets mass (`mass = rho × appx_vol`), which scales gravity and
elastic forces.

Because `SimplicitsScene` computes in **float32**, a small real-world volume (a few cm across, in true
m³) combined with a small `timestep` can produce forces that **numerically underflow to zero** — the sim
looks like "nothing moves" even though gravity/forces/floor are all wired correctly. Fix: artificially
inflate `appx_vol` (and `rhos` together, if you care about relative mass between multiple objects) for
tiny objects so the resulting forces stay in a well-conditioned float32 range, rather than chasing
literal real-world SI values. This is one more reason to treat raw scene units as sim units and tune
visually (see `references/inputs.md`'s real-world-scale note) instead of insisting on true SI units.

## Parameter intuition

| Knob | Effect | Increase when… |
|------|--------|----------------|
| `timestep` | larger = faster but less stable / more damping-like error | motion is slow & stable; lower it if it explodes |
| `max_newton_steps` | more = better convergence per step, slower | sim looks mushy / non-convergent (notebooks use 5, few but fast) |
| `conv_tol` / `cg_tol` | tighter = more accurate solves, slower | accuracy matters more than speed |
| `newton_hessian_regularizer` | stabilizes the Newton system | blow-ups / ill-conditioning (raise it) |
| `num_handles` | few = numerical stiffness (reduced basis can't express true deformation modes, independent of `yms`) & fast; many = converges toward true behavior, slower/harder to train | object looks artificially stiff even with soft `yms`, or you need richer deformation |
| `num_qp` (quadrature) | integration accuracy vs speed | under-integrated, inaccurate volume/forces |
| `num_samples` / `training_num_steps` | training coverage & quality | weights look bad / object deforms wrong |
| `yms` (Young's) | stiffness | object too floppy (raise) / too rigid (lower) |
| `prs` (Poisson) | compressibility (→0.5 = incompressible) | volume changes too much |
| `rhos`, `appx_vol` | mass (= density × volume) → inertia & gravity response | object too light/heavy |
| floor/boundary/collision `*_penalty` | contact stiffness; too low penetrates, too high destabilizes | objects sink/tunnel (raise, carefully) |

RKPM (`create_with_rkpm`) is FEM-accurate and often converges better than MLP; it can look *softer* than
MLP at the same material. Try it when MLP results look wrong or too stiff. For gaussian splat objects
it's now the practical default — it trained in seconds vs. MLP's default ~10k-step/couple-minute run in
testing, matching kaolin's current splat tutorial.

## Common failure modes → fixes

- **Sim explodes / NaNs:** lower `timestep`; raise `newton_hessian_regularizer`; lower penalty
  stiffnesses; check material isn't absurd (`yms` too high with a big `timestep`). Verify all tensors are
  on CUDA and float32 (RKPM float64 → keep consistent).
- **Object falls through the floor:** raise `floor_penalty`; check `floor_axis` (Y=1) and that
  `floor_height` is just below the object; `flip_floor` if the half-space is inverted.
- **Objects interpenetrate / tunnel:** `enable_collisions` (multi-object scenes warn without it); tune
  `collision_particle_radius` to object scale; raise `collision_penalty`; increase `max_contact_pairs`
  if contacts are missed.
- **Nothing moves:** gravity axis/sign (down is **+Y** = `[0,9.8,0]` here); boundary condition pinning
  too many points; object added `is_kinematic=True`; forgot `run_sim_step()`; **or** `appx_vol` (hence
  mass) is too small in real-world units, underflowing forces to numerically zero in float32 — inflate
  `appx_vol` for tiny objects.
- **Deformation looks wrong / mushy:** more `num_handles`, more `num_samples`/`training_num_steps`, or
  switch to `create_with_rkpm`. Check interior sampling actually filled the volume (not a thin shell).
- **Object looks too stiff even with a soft `yms`:** likely numerical stiffness from too few
  `num_handles`, not the material — Simplicits is reduced-order, and a small handle count can't
  represent soft deformation modes regardless of `yms`. Raise `num_handles` (and/or basis quality: more
  `num_samples`/`training_num_steps` for MLP, `num_nodes` for RKPM) rather than lowering `yms` further.
- **`get_object_deformed_pts(..,'rendered')` errors ("no renderable points"):** the object wasn't
  added/baked with `renderable_pts`. **Also** happens when you add a *pre-baked* (e.g. USD-reloaded)
  object with `num_qp` — subsampling drops the recovered `.renderable`. Add it **without** `num_qp` and
  set the sim point count at bake time (`bake(num_qps=…)`). See `references/io-usd.md`.
- **`gsplat: No CUDA toolkit found` / `AttributeError: 'NoneType' object has no attribute
  'CameraModelType'`:** missing `nvcc`, not just the CUDA runtime — see `references/environments.md`.
- **gsplat's first render takes 10+ minutes or times out:** set `TORCH_CUDA_ARCH_LIST` before the first
  JIT build — see `references/environments.md`.
- **A notebook's "Run Sim" button does nothing when executed headlessly:** ipywidgets click handlers
  don't fire under `nbconvert`/`nbmake` — add a plain non-widget sanity-check cell — see
  `references/environments.md`.
- **Only part of a scene moves, or the whole merged splat scene drops together instead of one segment:**
  confirm you're indexing the segment via a `GeomSubset` mask, not simulating the full merged cloud — see
  `references/inputs.md`.
- **Pointcloud interior-fill (`voxelgrid.fill`) silently returns almost nothing:** the voxelized shell
  had gaps (too few points for the chosen `resolution`), so the flood-fill leaked through and barely grew
  past the raw shell — it does **not** raise an error on its own. Compare occupied fraction before/after
  `fill()`; if roughly equal, lower `resolution` or use more points. See `references/inputs.md`.

## Sanity checks (do these first)

1. **GPU guard** and consistent device/dtype (see `references/environments.md`).
2. **Visualize the sim points** before simulating — `k3d.points(pts)` — to confirm interior sampling
   filled the volume, not just the surface.
3. **Start minimal:** one object + gravity + floor, ~100 steps. Confirm it moves and settles before
   adding boundary conditions or collisions.
4. **Check displacement:** compare `get_object_deformed_pts` at step 0 vs the end; near-zero max
   displacement means no effective force (see "Nothing moves").
5. **Save the baked object to USD** (`add_skinned_physics`) so you can reload and iterate on forces/viz
   without retraining.
6. **Verifying a notebook headlessly?** Smoke-test gsplat with a tiny synthetic rasterization call in the
   background first — isolates an environment/build issue from a bug in your sim code. See
   `references/environments.md`.
