# Inputs → simulatable points

The sim needs a `PhysicsPoints(pts, yms, prs, rhos, appx_vol)` where `pts` are points sampled **inside**
the object's volume, plus optional **renderable** points (the visual representation that rides along).
**Every input type needs some form of volume sampling** — none of mesh surfaces, gaussian splats, raw
pointclouds, or SDFs hand you interior points directly; solids need volumetric mass, so a thin surface
shell of points isn't enough regardless of representation. Only the *method* differs per type (below).
All tensors go on the CUDA device.

## Mesh (`SurfaceMesh`) — the common case

Load, center/normalize, then sample **interior** points with `check_sign` (inside-mesh test), not
surface sampling — solids need volumetric mass.
```python
import torch, kaolin as kal

mesh = kal.io.import_mesh("sample_data/meshes/fox.obj", triangulate=True).cuda()
mesh.vertices = kal.ops.pointcloud.center_points(mesh.vertices.unsqueeze(0), normalize=True).squeeze(0)
orig_vertices = mesh.vertices.clone()          # renderable point set

# Random points in the bbox, keep those inside the mesh
lo, hi = orig_vertices.min(0).values, orig_vertices.max(0).values
cand = torch.rand(1_000_000, 3, device='cuda') * (hi - lo) + lo
inside = kal.ops.mesh.check_sign(mesh.vertices.unsqueeze(0), mesh.faces,
                                 cand.unsqueeze(0), hash_resolution=512).squeeze()
pts = cand[inside]

phys = kal.physics.simplicits.PhysicsPoints(
    pts=pts, yms=1e4, prs=0.45, rhos=500.0, appx_vol=0.5)
# renderable_pts = mesh.vertices  (pass to bake()/add_object; deform with get_object_deformed_pts(..,'rendered'))
```
- `kal.io.import_mesh(path, triangulate=True)` auto-detects OBJ/USD/glTF/PLY/OFF. `.cuda()` after load.
- Material `yms/prs/rhos` may be scalars (broadcast) or per-point `(N,)`.

## Gaussian splat (`GaussianSplatModel`)

Splats are a hollow shell — densify to fill the interior for volumetric mass with
`kal.ops.gaussians.sample_points_in_volume`. Use the splat centers as the renderable set so the splats
deform with the sim. (For a segmented multi-object scene, see below.)
```python
g = kal.io.import_gaussiancloud("model.ply").cuda()      # auto-detects .ply / .usd(c)
densified = kal.ops.gaussians.sample_points_in_volume(
    xyz=g.positions, scale=g.scales, rotation=g.orientations, opacity=g.opacities,
    clip_samples_to_input_bbox=False)                    # tune octree_level / opacity_threshold per model
phys = kal.physics.simplicits.PhysicsPoints(
    pts=densified, yms=21000, prs=0.45, rhos=100.0, appx_vol=3.0)
# renderable_pts = g.positions   (so the splats ride along; re-render with gsplat — see visualization.md)
```
`GaussianSplatModel` fields: `positions (N,3)`, `orientations (N,4)` wxyz quats, `scales (N,3)`,
`opacities (N,)`, `sh_coeff (N,S,3)`, `sh_degree`.

### Segmented / multi-object scenes (`GeomSubset`)

A "segmented" capture (several named objects in one scene) is usually stored as a **single** gaussian
splat prim (schema `ParticleField3DGaussianSplat`) with each named segment as a child `GeomSubset` prim
holding a point-index set — not as separate top-level gaussian prims. `kal.io.usd.import_gaussiancloud` /
`import_gaussianclouds` don't currently thread `GeomSubset` info through (kaolin's own
`simplicits_gaussians_splatting.ipynb` has a `# TODO(cfujitsang): support for subsets` comment), so
extracting one segment is manual:
```python
from pxr import Usd, UsdGeom

GAUSSIAN_PRIM_PATH = "/World/Gaussians/gaussian_0"
SEGMENT_NAME = "hammer"

# 1. Load the full merged cloud.
full = kal.io.usd.import_gaussiancloud(usd_path, scene_path=GAUSSIAN_PRIM_PATH).cuda()

# 2-3. Read this segment's point indices via its GeomSubset.
stage = Usd.Stage.Open(usd_path)
subset_prim = stage.GetPrimAtPath(f"{GAUSSIAN_PRIM_PATH}/{SEGMENT_NAME}")
indices = torch.as_tensor(UsdGeom.Subset(subset_prim).GetIndicesAttr().Get(), dtype=torch.long, device='cuda')
mask = torch.zeros(len(full), dtype=torch.bool, device='cuda')
mask[indices] = True

# 4. Subset — GaussianSplatModel extends PointSamples, which implements masked __getitem__.
segment = full[mask]

# 5. Densify *this segment's* interior (gaussians are surface-only — see above). Densify AFTER
# subsetting, not before: densifying `full` first would mix in every other segment's interior points.
densified = kal.ops.gaussians.sample_points_in_volume(
    xyz=segment.positions, scale=segment.scales, rotation=segment.orientations,
    opacity=segment.opacities, clip_samples_to_input_bbox=False)
phys = kal.physics.simplicits.PhysicsPoints(
    pts=densified, yms=1e7, prs=0.45, rhos=500.0, appx_vol=0.5)
# renderable_pts = segment.positions
```
**Discover segment names/sizes first:**
`for prim in stage.Traverse(): print(prim.GetPath(), prim.GetTypeName())` — `GeomSubset` children appear
directly under the gaussian prim. Check `len(indices)` per segment for size, and
`positions[idx].max(0) - positions[idx].min(0)` for a raw bbox, before picking material/scene params.

**Real-world scale:** raw captured-scene coordinates usually aren't reliably calibrated to true meters
even when the stage declares `metersPerUnit` — treat raw stage-unit coordinates directly as sim units
(don't blindly multiply by `metersPerUnit`), recenter the segment (subtract its centroid) so it starts
near the origin, and tune stiffness/timestep visually rather than chasing "real" units.

## Pointcloud

Raw pointclouds are typically a **surface** sample too (a depth scan, LIDAR capture, or points lifted
off a mesh/splat surface) — same problem as mesh/splat inputs, just without face connectivity or
per-point scale/orientation to lean on. If you know the points already fill the volume (e.g. sampled
from a solid voxelgrid), use them directly; otherwise voxelize + solidify + take occupied voxel centers:
```python
pc = kal.io.usd.import_pointcloud("examples/samples/bear_pointcloud.usd")
pts = pc.points.cuda()

resolution = 64
voxels = kal.ops.conversions.pointclouds_to_voxelgrids(pts.unsqueeze(0), resolution=resolution)
filled = kal.ops.voxelgrid.fill(voxels.cpu())[0].cuda()          # fill() is CPU-only as of this writing

# Gotcha: fill() flood-fills from the outside; if the voxelized shell has gaps (too few points for
# this resolution), the flood leaks straight through the "interior" and fill silently no-ops instead
# of erroring (filled_frac stays ~equal to shell_frac). Catch it explicitly:
shell_frac, filled_frac = voxels.float().mean().item(), filled.float().mean().item()
assert filled_frac > shell_frac * 1.5, (
    "flood-fill barely grew past the raw shell -- points are too sparse for this resolution "
    "(gaps let the fill leak through). Lower `resolution` or use more points.")

origin = pts.min(0).values
extent = (pts.max(0).values - origin).max()
idx = filled.nonzero().float()                                   # occupied voxel indices (M,3)
interior_pts = (idx + 0.5) / resolution * extent + origin        # voxel centers -> world coords

appx_vol = float(filled_frac * extent.item() ** 3)                # occupied fraction × bbox volume
phys = kal.physics.simplicits.PhysicsPoints(pts=interior_pts, yms=1e4, prs=0.45, rhos=500.0, appx_vol=appx_vol)
# renderable_pts = pts   (the original raw points ride along with the sim, unaffected by voxelization)
```
If the points are already known to fill the volume, skip straight to `PhysicsPoints(pts=pts, ...)` and
estimate `appx_vol` from the point bbox (e.g. bbox volume × a fill fraction).

## SDF

No direct interior sampler — evaluate the SDF on a grid and keep the inside (`sdf < 0`) samples, or
voxelize via `kal.ops.conversions.sdf_to_voxelgrids` and take occupied-voxel centers.
```python
def sphere_sdf(p): return p.norm(dim=-1) - 0.5

n = 64
lin = torch.linspace(-1, 1, n, device='cuda')
grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), -1).reshape(-1, 3)
pts = grid[sphere_sdf(grid) < 0]
frac = pts.shape[0] / grid.shape[0]
appx_vol = frac * (2.0 ** 3)                             # inside fraction × bbox volume
phys = kal.physics.simplicits.PhysicsPoints(pts=pts, yms=1e4, prs=0.45, rhos=500.0, appx_vol=appx_vol)
```
Alternative: `kal.ops.conversions.sdf_to_voxelgrids([sphere_sdf], bbox_center=0., bbox_dim=2., init_res=64)`.
For rendering an SDF, mesh it (e.g. marching cubes / flexicubes) and use those vertices as `renderable_pts`.

## Conversions (kaolin/ops/conversions/)

| From → To | Function |
|-----------|----------|
| mesh → interior points | `kal.ops.mesh.check_sign` (mask) |
| gsplat → interior points | `kal.ops.gaussians.sample_points_in_volume` |
| mesh → voxelgrid | `trianglemeshes_to_voxelgrids` |
| points → voxelgrid | `pointclouds_to_voxelgrids` (surface shell, not filled) |
| hollow voxelgrid → filled/solid voxelgrid | `kal.ops.voxelgrid.fill` |
| sdf → voxelgrid | `sdf_to_voxelgrids` |
| mesh surface → points | `kal.ops.mesh.sample_points` (surface only; not for solid mass) |

Sampling more interior points improves accuracy but costs training/sim time; `num_qp`/`num_samples`
control how many are actually used (see `references/physics-sim.md`).
