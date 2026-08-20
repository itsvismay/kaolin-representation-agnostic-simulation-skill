# Environments & robustness

Assumes a **working kaolin install**. This skill does not install or configure kaolin or its
dependencies — that is the user's responsibility.

## CUDA GPU is required (hard requirement)

The Simplicits sim runs on NVIDIA **warp** kernels and **does not support CPU-only machines**. There is
no graceful CPU fallback. Guard up front and fail with a clear message:
```python
import torch
if not torch.cuda.is_available():
    raise SystemExit("kaolin Simplicits requires a CUDA GPU; none is available. "
                     "Run on a CUDA machine — there is no CPU fallback.")
device = 'cuda'
```
Do this **before** building objects, so the user gets an actionable message instead of a deep warp/CUDA
stack trace. Thread a single CUDA `device` through geometry loading, `PhysicsPoints`, the
`SimplicitsScene(device='cuda')`, and every force tensor so nothing lands on the wrong device.

## gsplat needs a CUDA *compiler* (nvcc), not just the runtime

This is a **separate** requirement from the CUDA GPU/runtime above. `gsplat` JIT-compiles its CUDA
kernels via `torch.utils.cpp_extension.load()` the first time `gsplat.rendering.rasterization(...)` is
called — true regardless of gsplat version or which script/notebook triggers it. A box can have a
working GPU + driver and still lack a compiler.

**Symptom:** `gsplat: No CUDA toolkit found. gsplat will be disabled.` followed by
`AttributeError: 'NoneType' object has no attribute 'CameraModelType'`.

**Dead end:** `pip install nvidia-cuda-nvcc-cu12` alone — this wheel has been observed to ship only
`ptxas`, not the actual `nvcc` frontend binary.

**Working fix**, into the target conda env:
```bash
conda install -c nvidia/label/cuda-<version> cuda-nvcc cuda-cudart-dev
```
`cuda-nvcc` is the real compiler; `cuda-cudart-dev` supplies the runtime headers (`cuda_runtime_api.h`)
nvcc needs — an easy-to-forget separate package.

**Header/lib layout gotcha:** conda's CUDA packages use a multi-arch layout —
`$CONDA_PREFIX/targets/x86_64-linux/{include,lib}`. A `lib64 -> targets/.../lib` symlink usually already
exists, but top-level `$CONDA_PREFIX/include` is often already a *real* directory shared by unrelated
packages (e.g. OpenCL/X11 headers) — don't try to symlink over it (it silently nests instead of
replacing). Safe fix: `export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH`.

**Also required**, in the *same process* that imports/uses gsplat:
```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
```
Exporting these in an unrelated shell doesn't help a background job launched without them.

**Set the target architecture before the first build:**
```bash
export TORCH_CUDA_ARCH_LIST="8.9"   # match torch.cuda.get_device_capability(), e.g. 8.9 = Ada/L40
```
Without this, `cpp_extension` builds for *all* archs visible to the card, which can take 10+ minutes and
blow past command timeouts — even on a single-GPU box. Keep the exact same value on every later
invocation to hit ninja's build cache; a dropped/changed value triggers a full rebuild again.

**Before trusting gsplat in a real notebook:** smoke-test it first — rasterize ~100 random splats in the
background — so a slow first-time JIT build isn't mistaken for a bug in your sim code.

kaolin's own `tools/ci_requirements.txt` already pins `gsplat>=1.4.0`, `k3d`, `polyscope` at versions
kaolin's CI tests against — see "Jupyter / notebook setup" below for installing from it rather than
duplicating version pins by hand. The nvcc/compiler issue above still applies regardless of install
method — pip/conda can't provide a working compiler for you.

## dtype consistency

`SimplicitsScene` computes in **float32**. `create_with_rkpm` defaults to **float64**. Keep the object,
scene, and force tensors consistent — mixing dtypes raises errors deep in the solver. `gsplat`
rasterization also expects float32. float32 also means very small real-world object volumes can
underflow forces to numerically zero — see `references/intuition-debugging.md`.

## Jupyter / notebook setup

Prefer installing from kaolin's own CI requirements rather than an ad-hoc list:
```bash
pip install -r <kaolin-repo>/tools/ci_requirements.txt
```
This pins `jupyter`, `nbmake` (a pytest plugin for executing/testing notebooks — see below), plus
`gsplat`, `k3d`, `polyscope` at kaolin's own tested versions. Add `jupyterlab` separately if you
specifically want the JupyterLab browser UI (not guaranteed to be pulled in by the `jupyter`
meta-package).

Regardless of install method, register the target conda env as a named kernel:
```bash
python -m ipykernel install --user --name <env> --display-name "Python (<env>)"
```

**Headless verification** — two valid options:
- `pytest --nbmake <notebook>.ipynb` — matches kaolin's own CI convention (uses the `nbmake` package
  above); quick pass/fail, no separate output file.
- `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=<env>
  --ExecutePreprocessor.timeout=<seconds> --output out.ipynb in.ipynb` — produces a saved executed
  notebook with outputs, useful when you want to inspect printed/asserted results afterward.

**Gotcha:** interactive `ipywidgets` cells (e.g. `IpyTurntableVisualizer`'s "Run Sim" button, which
starts a background thread looping `run_sim_step()`) do **not** fire their click handlers under either
headless method above. Give notebooks meant for headless verification a separate, plain, non-widget
cell that runs the sim loop directly and asserts real movement:
```python
start = scene.get_object_deformed_pts(obj_idx, 'rendered').clone()
for _ in range(num_steps):
    scene.run_sim_step()
end = scene.get_object_deformed_pts(obj_idx, 'rendered')
assert (end - start).norm(dim=-1).max() > 1e-3, "object did not move"
```
For stronger confidence than a scalar check, render a couple of static before/after frames to PNG via a
plain (non-widget) script and inspect them — catches degenerate renders (black, scattered, wrong colors)
a displacement check alone would miss.

## Headless / no display (the real portability axis — GPU is assumed present)

| Situation | Use |
|-----------|-----|
| Jupyter kernel + browser | k3d (mesh/points), gsplat + IpyTurntableVisualizer (splats) |
| Local machine with a GL display | polyscope |
| No display at all (script / remote) | offscreen easy_render → PNG/GIF, or write USD + `kaolin-dash3d` (ssh port-forward) |

k3d needs a live notebook; polyscope needs a GL context. On a headless box neither works — steer to
offscreen `easy_render` or dash3d (see `references/visualization.md`). Detect a notebook with
`"ipykernel" in sys.modules`.

## Missing optional viz dependencies

`gsplat`, `polyscope`, and `k3d` are **optional extras** that may be absent. Detect the import and steer
to an available method instead of hard-assuming one is installed (detection/selection only — do not print
install instructions):
```python
import importlib.util
def have(mod): return importlib.util.find_spec(mod) is not None
# e.g. choose: k3d if have('k3d') and in_notebook else offscreen easy_render
```
`kaolin` itself and USD (`pxr`) are assumed present (working install).

Note: this detect-and-redirect guidance is for *absent* packages. gsplat's CUDA-compiler failure above
is different — the package is installed but its kernels fail to build, and there's no alternative
renderer for real splat output, so install instructions are warranted there.

## Assets & network

The gaussian example downloads sample assets from NVIDIA S3
(`https://nvidia-kaolin.s3.us-east-2.amazonaws.com/data/...`). This needs network access. Cache to a
local dir and skip re-download if present; on an offline box, point the example at a local file and fail
with a clear message if it's missing.
