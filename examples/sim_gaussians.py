#!/usr/bin/env python3
"""End-to-end kaolin Simplicits gaussian-splat simulation (headless).

Mirrors examples/tutorial/physics/simplicits_gaussians_splatting.ipynb:
download a splat asset -> densify interior -> train -> scene + gravity + floor -> step ->
save the simulatable splat object to USD -> (optional) offscreen gsplat render.

Usage:
    python sim_gaussians.py [--model PATH] [--steps 100] [--out doll_sim.usdc] [--gif doll.gif]

Requires a CUDA GPU. By default downloads BluehairRagdoll.usdc from NVIDIA S3 (needs network);
pass --model to use a local .ply/.usdc splat instead.
"""
import argparse
import os
import sys
import urllib.request

S3_URL = "https://nvidia-kaolin.s3.us-east-2.amazonaws.com/data/BluehairRagdoll.usdc"


def ensure_model(path, cache_dir):
    if path and os.path.isfile(path):
        return path
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, os.path.basename(S3_URL))
    if os.path.isfile(dst):
        return dst
    print(f"downloading {S3_URL} -> {dst}")
    try:
        urllib.request.urlretrieve(S3_URL, dst)
    except Exception as e:
        raise SystemExit(f"could not download sample splat ({e}). Pass --model with a local .ply/.usdc.")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="local .ply/.usdc splat (else downloads from S3)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out", default="doll_sim.usdc")
    ap.add_argument("--gif", default=None, help="optional offscreen gsplat GIF path")
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("kaolin Simplicits requires a CUDA GPU; none is available (no CPU fallback).")

    import kaolin as kal
    device = "cuda"

    model_path = ensure_model(args.model, os.path.join(os.path.dirname(__file__), "cache"))

    # 1. Load splats; densify the interior for volumetric mass.
    g = kal.io.import_gaussiancloud(model_path).cuda()
    densified = kal.ops.gaussians.sample_points_in_volume(
        xyz=g.positions, scale=g.scales, rotation=g.orientations, opacity=g.opacities,
        clip_samples_to_input_bbox=False)
    print(f"splats: {g.positions.shape[0]}, interior samples: {densified.shape[0]}")

    physics_points = kal.physics.simplicits.PhysicsPoints(
        pts=densified, yms=21000, prs=0.45, rhos=100.0, appx_vol=3.0)

    # 2. Train the object (RKPM: fast, FEM-accurate -- kaolin's current preferred method for splats);
    # the splat centers are the renderable set (splats ride along).
    sim_obj = kal.physics.simplicits.SimplicitsObject.create_with_rkpm(
        physics_points=physics_points, num_handles=40, num_nodes=1024, num_points=10000)

    # 3. Scene + object + forces.
    scene = kal.physics.simplicits.SimplicitsScene()
    scene.max_newton_steps = 5
    scene.timestep = 0.03
    lo_y = float(g.positions[:, 1].min())
    obj_idx = scene.add_object(sim_obj, num_qp=1000, renderable_pts=g.positions)
    scene.set_scene_gravity(acc_gravity=torch.tensor([0, 9.8, 0]))
    scene.set_scene_floor(floor_height=lo_y - 0.2, floor_axis=1, floor_penalty=1000)

    # 4. Save the simulatable splat object to USD (geometry + material + baked skinned physics).
    stage = kal.io.usd.create_stage(args.out, up_axis="Y")
    params = g.as_dict()
    params.pop("sh_degree", None)
    prim = kal.io.usd.add_gaussiancloud(stage, "/World/Gaussians/doll", **params)
    kal.io.usd.add_physics_material(stage, prim, physics_points=physics_points)
    kal.io.usd.add_skinned_physics(stage, prim,
                                   skinned_physics_points=sim_obj.bake(num_qps=1000, renderable_pts=g.positions))
    stage.Save()
    print(f"saved simulatable splat object -> {args.out}")

    # 5. Step and track deformation.
    start = scene.get_object_deformed_pts(obj_idx, "rendered").clone()
    frames = []
    for s in range(args.steps):
        scene.run_sim_step()
        deformed = scene.get_object_deformed_pts(obj_idx, "rendered")
        if args.gif:
            frames.append(_render_gsplat(kal, torch, g, deformed))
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


def _render_gsplat(kal, torch, g, deformed_positions):
    import gsplat
    res = 512
    cam = kal.render.camera.Camera.from_args(
        eye=torch.ones(3) * 2, at=torch.zeros(3), up=torch.tensor([0., 0., 1.]),
        fov=torch.pi * 45 / 180, height=res, width=res).cuda()
    cam_params = kal.render.camera.kaolin_camera_to_gsplat_nerfstudio(cam)
    colors, alphas, info = gsplat.rendering.rasterization(
        deformed_positions, g.orientations, g.scales, g.opacities, g.sh_coeff,
        sh_degree=g.sh_degree, **cam_params)
    return (colors[0].clamp(0, 1) * 255).to(torch.uint8).cpu()


if __name__ == "__main__":
    sys.exit(main())
