#!/usr/bin/env python3
"""End-to-end kaolin Simplicits mesh simulation (headless).

Mirrors examples/tutorial/physics/simplicits_mesh.ipynb but runs as a plain script:
load fox.obj -> interior points -> train -> scene + gravity + floor -> step ->
save the simulatable object to USD -> (optional) offscreen GIF.

Usage:
    python sim_mesh.py [--mesh PATH] [--steps 100] [--out fox_sim.usdc] [--gif fox.gif]

Requires a CUDA GPU. Point --mesh at kaolin's sample_data/meshes/fox.obj (or set KAOLIN_ROOT).
"""
import argparse
import os
import sys


def find_fox():
    for root in [os.environ.get("KAOLIN_ROOT", ""), ".", os.path.expanduser("~/kaolin")]:
        if not root:
            continue
        p = os.path.join(root, "sample_data", "meshes", "fox.obj")
        if os.path.isfile(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=find_fox())
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out", default="fox_sim.usdc")
    ap.add_argument("--gif", default=None, help="optional offscreen GIF path")
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("kaolin Simplicits requires a CUDA GPU; none is available (no CPU fallback).")
    if not args.mesh or not os.path.isfile(args.mesh):
        raise SystemExit("Could not find fox.obj. Pass --mesh PATH or set KAOLIN_ROOT to the kaolin repo.")

    import kaolin as kal
    device = "cuda"

    # 1. Load + center/normalize; keep original vertices as the renderable set.
    mesh = kal.io.import_mesh(args.mesh, triangulate=True).cuda()
    mesh.vertices = kal.ops.pointcloud.center_points(mesh.vertices.unsqueeze(0), normalize=True).squeeze(0)
    orig_vertices = mesh.vertices.clone()

    # 2. Interior points via inside-mesh test (volumetric mass, not a surface shell).
    lo = orig_vertices.min(0).values
    hi = orig_vertices.max(0).values
    cand = torch.rand(1_000_000, 3, device=device) * (hi - lo) + lo
    inside = kal.ops.mesh.check_sign(mesh.vertices.unsqueeze(0), mesh.faces,
                                     cand.unsqueeze(0), hash_resolution=512).squeeze()
    pts = cand[inside]
    print(f"interior points: {pts.shape[0]}")

    physics_points = kal.physics.simplicits.PhysicsPoints(
        pts=pts, yms=1e4, prs=0.45, rhos=500.0, appx_vol=0.5)

    # 3. Train + (implicitly) bake the object.
    sim_obj = kal.physics.simplicits.SimplicitsObject.create_with_mlp(
        physics_points=physics_points, num_handles=5, num_samples=1000, model_layers=6,
        training_num_steps=10000, normalize_for_training=True, display_progress=True)

    # 4. Scene + object + forces.
    scene = kal.physics.simplicits.SimplicitsScene()
    scene.max_newton_steps = 5
    scene.timestep = 0.03
    obj_idx = scene.add_object(sim_obj, num_qp=1000, renderable_pts=orig_vertices)
    scene.set_scene_gravity(acc_gravity=torch.tensor([0, 9.8, 0]))
    scene.set_scene_floor(floor_height=-0.8, floor_axis=1, floor_penalty=1000)

    # 5. Save the simulatable object (geometry + material + baked skinned physics) to USD.
    kal.io.usd.export_mesh(args.out, "/World/Mesh/obj", vertices=mesh.vertices, faces=mesh.faces,
                           uvs=mesh.uvs, face_uvs_idx=mesh.face_uvs_idx, face_normals=mesh.face_normals,
                           material_assignments=mesh.material_assignments, materials=mesh.materials,
                           overwrite=True)
    kal.io.usd.add_physics_material(args.out, "/World/Mesh/obj", physics_points=physics_points)
    kal.io.usd.add_skinned_physics(args.out, "/World/Mesh/obj", skinned_physics_points=sim_obj.bake(num_qps=1000, renderable_pts=orig_vertices))
    print(f"saved simulatable object -> {args.out}")

    # 6. Step and track deformation (asserts the object actually moved).
    start = scene.get_object_deformed_pts(obj_idx, "rendered").clone()
    frames = []
    render = _make_renderer(kal, torch, mesh) if args.gif else None
    for s in range(args.steps):
        scene.run_sim_step()
        deformed = scene.get_object_deformed_pts(obj_idx, "rendered")
        if render is not None:
            mesh.vertices = deformed
            frames.append(render())
        if s % 10 == 0:
            print(".", end="", flush=True)
    print()

    max_disp = (scene.get_object_deformed_pts(obj_idx, "rendered") - start).norm(dim=-1).max().item()
    print(f"max per-point displacement over {args.steps} steps: {max_disp:.4f}")
    assert max_disp > 1e-3, "object did not move — check gravity/floor/forces"

    if args.gif and frames:
        try:
            import imageio.v2 as imageio
            imageio.mimsave(args.gif, [f.numpy() for f in frames], fps=24)
            print(f"wrote {args.gif}")
        except ImportError:
            print("imageio not installed; skipping GIF")


def _make_renderer(kal, torch, mesh):
    cam = kal.render.easy_render.default_camera(512).cuda()
    light = kal.render.easy_render.default_lighting().cuda()

    def render():
        out = kal.render.easy_render.render_mesh(cam, mesh, lighting=light)
        img = out[kal.render.easy_render.RenderPass.render]
        return (img[0].clamp(0, 1) * 255).to(torch.uint8).cpu()

    return render


if __name__ == "__main__":
    sys.exit(main())
