# Visualizing a simulation

Pick a method that matches the environment (see `references/environments.md`). Each entry lists its
requirement and a headless fallback. Update the visual each step from
`scene.get_object_deformed_pts(obj_idx, 'rendered')` (or the per-point transforms).

## k3d — in-notebook, default (needs a live Jupyter kernel + browser)

Used raw in the physics notebooks; no kaolin wrapper. Great for points and meshes.
```python
import k3d
plot = k3d.plot()
pts_plot = k3d.points(pts.detach().cpu().numpy().astype('float32'), point_size=0.01)
plot += pts_plot
plot.display()
# per step:
scene.run_sim_step()
pts_plot.positions = scene.get_object_deformed_pts(obj_idx, 'rendered').detach().cpu().numpy().astype('float32')
```
Meshes: `k3d.mesh(vertices, indices)`. **Headless fallback:** render frames with easy_render → PNG/GIF
(below), or write USD + dash3d.

## Offscreen mesh render (headless-friendly; GPU) — easy_render

Works in scripts with no display. Use for GIFs/frames and as the k3d/polyscope fallback.
```python
cam = kal.render.easy_render.default_camera(512).cuda()
light = kal.render.easy_render.default_lighting().cuda()
def render(camera):
    out = kal.render.easy_render.render_mesh(camera, mesh, lighting=light)
    img = out[kal.render.easy_render.RenderPass.render]         # (1,H,W,3) float
    return (img[0].clamp(0, 1) * 255).to(torch.uint8).cpu()
# save render(cam) frames each step (e.g. with imageio) -> GIF/MP4
```
`RenderPass` also exposes `normals`, `albedo`, `alpha`, etc. In a notebook, drive it interactively with
`kal.visualize.IpyTurntableVisualizer(512, 512, camera, render, fast_render=..., world_up_axis=1)`.

## Gaussian splats — in-notebook (GPU required for rasterization)

Render with the `gsplat` library via kaolin's camera bridge. Re-render each step after updating the splat
centers to the deformed positions.
```python
import gsplat
def render_gaussians(camera, g):
    cam_params = kal.render.camera.kaolin_camera_to_gsplat_nerfstudio(camera.cuda())
    colors, alphas, info = gsplat.rendering.rasterization(
        g.positions, g.orientations, g.scales, g.opacities, g.sh_coeff,
        sh_degree=g.sh_degree, **cam_params)
    return (colors[0].clamp(0, 1) * 255).to(torch.uint8).cpu()
# per step: g.positions = scene.get_object_deformed_pts(obj_idx, 'rendered'); re-render
```
Drive interactively with `IpyTurntableVisualizer(res, res, camera, GaussianRenderer(g), world_up_axis=2,
img_format='JPEG')`. **Headless fallback:** call `render_gaussians` directly and save images (no widget).

## polyscope — desktop (needs an OpenGL display)

For standalone desktop apps; camera bridged from kaolin.
```python
import polyscope as ps
ps.init()
m = ps.register_surface_mesh("obj", mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy())
# each step: m.update_vertex_positions(scene.get_object_deformed_pts(obj_idx, 'rendered').cpu().numpy())
# camera: kal.render.camera.kaolin_camera_to_polyscope(cam) / polyscope_camera_to_kaolin(ps_cam, W, H)
```
Requires a GL context/display — on headless machines use offscreen easy_render or dash3d instead.

## 3dgrut — splat + mesh, notebook or script

Renders gaussian splats together with meshes (ray-traced). Load splats with
`kal.io.import_gaussiancloud` / `GaussianSplatModel`; see the worked example
`examples/tutorial/physics/simulatable_3dgrut.ipynb` for the combined splat+mesh render loop driven by a
simulation.

## dash3d — web, headless-friendly (remote via ssh port-forward)

Best when there is no local display. Write checkpoints with `kal.visualize.Timelapse`, then serve:
```bash
kaolin-dash3d --logdir=/path/to/output --port=8080   # open http://localhost:8080 (ssh -L for remote)
```
```python
tl = kal.visualize.Timelapse('/path/to/output')
# each step: tl.add_mesh_batch(category='sim', iteration=s, faces_list=[mesh.faces],
#                              vertices_list=[scene.get_object_deformed_pts(obj_idx,'rendered')])
```
Current dash3d (beta) displays **meshes + pointclouds only** (no color/texture).
<!-- STUB: kaolin recently added a dash3d-based visualizer for gaussian splats. User to provide the
     branch/PR and its API; document the gsplat dash3d workflow here once available. -->

## Choosing (quick guide)

| Environment | Recommended |
|-------------|-------------|
| Notebook + browser, mesh/points | k3d |
| Notebook + browser, gaussian splats | gsplat + IpyTurntableVisualizer |
| Script, no display | offscreen easy_render → GIF, or dash3d |
| Local desktop with display | polyscope |
| Splat + mesh together | 3dgrut |
| Remote/headless, watch over time | dash3d |
