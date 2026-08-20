# Prompt → spec (the front door)

Turn a loose request into an explicit, kaolin-physics-aware simulation spec with every knob resolved.
This is **Step 0** of every sim task. Do it before writing code.

## Flow

1. **Parse** the prompt for: object/asset, motion ("dropping", "shaking", "pinned"), material feel
   ("soft", "rubbery", "stiff"), scene ("floor", "two objects colliding"), and any viz request.
2. **Resolve the asset & input type.** Map names to files (e.g. "fox" → `sample_data/meshes/fox.obj`).
   Determine input type from extension/content: mesh (`.obj/.usd/.gltf`), pointcloud (USD Points),
   gaussian splat (`.ply/.usdc` splat), or an analytic/loaded SDF. If the asset can't be found, **ask**.
3. **Fill defaults** for every unstated slot from the table below.
4. **Ask a short round of clarifying questions** (interactive) — only the high-impact / ambiguous slots,
   each with the recommended default preselected. See "Clarifying questions".
5. **Echo the finalized spec** back in one sentence and execute.

**Branch — Newton coupling:** if the request involves the soft object interacting with **rigid bodies, a
robot/manipulator, or granular material (sand/MPM)**, this is a different pipeline
(`SimplicitsModelBuilder`/`SimplicitsSolver` coupled with NVIDIA Newton, not a bare `SimplicitsScene`).
Resolve the asset/material/training-method slots the same way below, but for scene setup, forces, and the
run loop, follow `references/newton-coupling.md` instead of the rest of this doc.

## Slots to resolve

| Slot | How to infer | Default |
|------|--------------|---------|
| asset / file | name→path resolution; ask if missing | — (required) |
| input type | file extension / content | mesh |
| role | "rigid"/"deformable" wording; `num_handles=1` ⇒ rigid | deformable |
| training method | gsplat input → RKPM (fast, FEM-accurate, now the practical default for splats); mesh input → MLP unless user wants FEM-accurate/softer; rigid if role=rigid | `create_with_rkpm` (gsplat) / `create_with_mlp` (mesh) |
| `num_handles` | fidelity↔speed (few=stiffer/faster, more=flexible/slower) | 5 |
| `num_samples` (training) | training coverage | 1000 |
| `model_layers` | MLP depth | 6 |
| `training_num_steps` | training budget | 10000 |
| `num_qp` (sim quadrature) | integration accuracy vs speed | 1000 |
| `yms` (Young's modulus, Pa) | material feel (soft≈2e3–2e4, medium≈1e6, stiff≈1e7) | 1e4 |
| `prs` (Poisson ratio) | compressibility (0–0.5) | 0.45 |
| `rhos` (density, kg/m³) | heaviness | 500 |
| `appx_vol` (m³) | rough object volume | 0.5 |
| gravity | on unless "no gravity"; down = +Y here | `[0, 9.8, 0]` |
| floor | on if "floor"/"ground"/"drop"; set height below object | on, height at object's lower bound |
| `floor_axis` | up axis (Y=1) | 1 |
| `floor_penalty` | stiffness | 1000 |
| boundary conditions | "pinned"/"fixed"/"held" → pin mask fn | none |
| other objects / collisions | "two objects", "stack", "collide" → `enable_collisions`; "rigid body"/"robot"/"sand"/"MPM" → Newton coupling (see branch above) | none |
| `timestep` | stability vs speed | 0.03 |
| `max_newton_steps` | convergence vs speed | 5 |
| steps to run | requested duration | 100 |
| save to USD | "save"/"export" | ask (default no) |
| visualization | requested method, constrained by environment | k3d (notebook) / offscreen (script) |

Sources for these defaults: `simplicits_mesh.ipynb`, `simplicits_gaussians_splatting.ipynb`, and
`references/intuition-debugging.md`. For Newton-coupled scenes, defaults for contact/material tuning
vary a lot by scenario — see `references/newton-coupling.md`'s gotchas rather than this table.

## Clarifying questions (interactive refinement)

Refinement is a dialogue, not a one-shot. Before finalizing, ask a **short** round of questions on the
slots that materially change the result — each with the recommended default preselected so the user can
just accept. Canonical set (ask only the ones the prompt left open):

- **Deformable or rigid?** (drives training method + `num_handles`)
- **Fidelity vs speed?** (drives `num_handles`, `num_qp`, MLP vs RKPM)
- **Scene setup?** floor height; any boundary conditions (what to pin); other objects + collisions; or
  coupling with rigid bodies/a robot/MPM (Newton — see the branch above)
- **Material feel?** soft ↔ stiff → `yms`/`prs`
- **Visualization method?** (constrained by the detected environment — see `references/environments.md`)
- **Save the simulatable object to USD?**

Rules: skip questions the prompt already answered; only surface genuinely ambiguous or result-changing
ones; always ask when the asset can't be resolved. Never block on a question whose answer wouldn't change
the sim — assume the default and state it.

## Refined-prompt template

Emit this back (filled in) as the final confirmation before executing:

> Simulate `<asset>` as a **<rigid|deformable>** Simplicits object (`num_handles=<H>`, `num_qp=<Q>`,
> `<mlp|rkpm|rigid>` training), under gravity `<g>` onto a floor at height `<h>` on axis `<a>`;
> boundary conditions: `<none|desc>`; other objects/collisions: `<none|desc>`. Material `yms=<E>`,
> `prs=<ν>`, `rho=<ρ>`, `appx_vol=<V>`. Run `<N>` steps at `timestep=<dt>`.
> `<Save the baked object to <path>.usdc | Do not save>`. Visualize with `<method>`.
