"""Visualization snippets for a running kaolin Simplicits sim — one per method.

These are reference snippets, not a runnable script (each needs a different environment/deps).
Assume `scene`, `obj_idx`, `mesh`, and/or gaussian model `g` already exist and the sim is stepping.
See references/visualization.md for the full guidance and environment requirements.
"""

# --- k3d (in-notebook; mesh/points) -----------------------------------------
def k3d_points_loop(scene, obj_idx, num_steps=100):
    import k3d
    pts0 = scene.get_object_deformed_pts(obj_idx, "rendered").detach().cpu().numpy().astype("float32")
    plot = k3d.plot()
    pts_plot = k3d.points(pts0, point_size=0.01)
    plot += pts_plot
    plot.display()
    for _ in range(num_steps):
        scene.run_sim_step()
        pts_plot.positions = scene.get_object_deformed_pts(
            obj_idx, "rendered").detach().cpu().numpy().astype("float32")


# --- offscreen mesh render -> frames (headless; GPU) ------------------------
def offscreen_mesh_frames(scene, obj_idx, mesh, num_steps=100):
    import torch, kaolin as kal
    cam = kal.render.easy_render.default_camera(512).cuda()
    light = kal.render.easy_render.default_lighting().cuda()
    frames = []
    for _ in range(num_steps):
        scene.run_sim_step()
        mesh.vertices = scene.get_object_deformed_pts(obj_idx, "rendered")
        out = kal.render.easy_render.render_mesh(cam, mesh, lighting=light)
        img = out[kal.render.easy_render.RenderPass.render]
        frames.append((img[0].clamp(0, 1) * 255).to(torch.uint8).cpu())
    return frames  # e.g. imageio.mimsave("sim.gif", [f.numpy() for f in frames], fps=24)


# --- gaussian splats via gsplat (in-notebook / offscreen; GPU) --------------
def render_gsplat(g, deformed_positions):
    import torch, kaolin as kal, gsplat
    cam = kal.render.camera.Camera.from_args(
        eye=torch.ones(3) * 2, at=torch.zeros(3), up=torch.tensor([0., 0., 1.]),
        fov=torch.pi * 45 / 180, height=512, width=512).cuda()
    cam_params = kal.render.camera.kaolin_camera_to_gsplat_nerfstudio(cam)
    colors, alphas, info = gsplat.rendering.rasterization(
        deformed_positions, g.orientations, g.scales, g.opacities, g.sh_coeff,
        sh_degree=g.sh_degree, **cam_params)
    return (colors[0].clamp(0, 1) * 255).to(torch.uint8).cpu()


# --- polyscope (desktop; needs a GL display) --------------------------------
def polyscope_loop(scene, obj_idx, mesh, num_steps=100):
    import polyscope as ps
    ps.init()
    m = ps.register_surface_mesh("obj", mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy())
    for _ in range(num_steps):
        scene.run_sim_step()
        m.update_vertex_positions(
            scene.get_object_deformed_pts(obj_idx, "rendered").cpu().numpy())
    ps.show()


# --- dash3d (web; headless-friendly) ----------------------------------------
def dash3d_timelapse(scene, obj_idx, mesh, logdir, num_steps=100):
    """Write checkpoints, then serve:  kaolin-dash3d --logdir=LOGDIR --port=8080"""
    import kaolin as kal
    tl = kal.visualize.Timelapse(logdir)
    for s in range(num_steps):
        scene.run_sim_step()
        tl.add_mesh_batch(
            category="sim", iteration=s,
            faces_list=[mesh.faces],
            vertices_list=[scene.get_object_deformed_pts(obj_idx, "rendered")])
