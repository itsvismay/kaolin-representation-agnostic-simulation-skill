# Kaolin Physics Simulation — a Claude Code Skill

A [Claude Code](https://claude.com/claude-code) **skill** that guides an AI agent through physics
simulation with **NVIDIA [kaolin](https://github.com/NVIDIAGameWorks/kaolin)** — specifically the
**Simplicits** reduced-order elastic solver (`kaolin.physics.simplicits`).

It knows how to set up, run, debug, and visualize a sim across every supported input representation
(meshes, SDFs, pointclouds, gaussian splats), read/write the simulatable object to USD, visualize with
k3d / gsplat / polyscope / 3dgrut / dash3d, and **couple a soft-body sim with NVIDIA Newton** (rigid
bodies, articulated robots, MPM granular materials).

## Demo

A soft Simplicits cube dropped onto a Newton rigid-body cube — built end-to-end with the skill's
`references/newton-coupling.md` pipeline (shared `SimplicitsModel`, `SimplicitsSolver` + Newton
`SolverSemiImplicit`) and rendered headlessly in polyscope:

![Simplicits soft cube falling onto a Newton rigid body, rendered in polyscope](examples/newton_coupling_demo.gif)

## What it does

- **Prompt → spec:** turns a loose request ("drop a fox on the floor") into an explicit, fully-resolved
  simulation spec before writing code.
- **Inputs → simulatable points:** volume-sampling recipes per representation (mesh `check_sign`, gsplat
  `sample_points_in_volume`, pointcloud voxelize+fill, SDF grid), including segmented gaussian-splat
  scenes (`GeomSubset`).
- **Sim engine:** object/material/scene/forces/run-loop API, with parameter intuition and a
  failure-mode → fix debugging guide.
- **USD I/O:** save/load the baked simulatable object (material + skinning weights) so you can reload
  without retraining.
- **Visualization:** method-per-environment guidance, including fully headless rendering.
- **Newton coupling:** shared-model / multi-solver setup for soft↔rigid, soft-as-MPM-obstacle, and
  robot-manipulation scenes.

## Requirements

The skill assumes a **working kaolin install with a CUDA GPU** — Simplicits runs on NVIDIA warp kernels
and has no CPU fallback. Individual features pull in optional extras:

| Feature | Needs |
|---------|-------|
| Core sim | `torch` (CUDA), `kaolin`, `pxr` (USD) |
| Gaussian-splat render | `gsplat` (+ a CUDA **compiler**/`nvcc`, not just the runtime — see `references/environments.md`) |
| In-notebook viz | `k3d` or `gsplat` + Jupyter (`jupyter`, `ipykernel`) |
| Desktop viz | `polyscope` (GL display, or Xvfb for headless) |
| Newton coupling | `newton` (separate pip package) + `warp-lang` (bundled with kaolin) |

See `references/environments.md` for setup gotchas (the `nvcc` requirement, conda CUDA layout, headless
rendering, Jupyter setup).

## Install

Clone directly into your Claude Code skills directory:

```bash
git clone <this-repo-url> ~/.claude/skills/kaolin-physics-sim
```

Claude Code discovers it automatically (it reads `SKILL.md`). Then either describe a kaolin physics task
in natural language, or invoke it explicitly with `/kaolin-physics-sim`.

For a project-scoped install instead, clone into `<project>/.claude/skills/kaolin-physics-sim`.

## What's inside

`SKILL.md` is the entry point; it routes to focused reference docs:

| Reference | Covers |
|-----------|--------|
| `references/prompt-to-spec.md` | Turn a loose request into a runnable spec |
| `references/physics-sim.md` | Object, scene, forces, run loop, tuning |
| `references/inputs.md` | Mesh / SDF / pointcloud / gsplat (incl. segmented) → sim points |
| `references/io-usd.md` | Save/load the simulatable object |
| `references/visualization.md` | k3d / gsplat / polyscope / 3dgrut / dash3d |
| `references/environments.md` | GPU/device, CUDA compiler, Jupyter, headless, missing deps |
| `references/intuition-debugging.md` | Behavior intuition + failure-mode → fix |
| `references/newton-coupling.md` | Couple with rigid bodies / robots / MPM (NVIDIA Newton) |

Runnable end-to-end scripts live in `examples/` (`sim_mesh.py`, `sim_gaussians.py`, `viz_snippets.py`).

## Origin

Distilled from kaolin's own physics tutorial notebooks (`examples/tutorial/physics/`) and refined
against real end-to-end runs. See individual reference docs for the source notebooks each one is based on.
