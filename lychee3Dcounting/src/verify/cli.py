from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np

from .core import (
    DEFAULT_COLORS,
    find_trajectory_file,
    load_camera_model,
    load_image_map,
    load_trajectory,
    load_votes_from_summary,
)
from .projection import ProjectionConfig, generate_best_projections_and_grid, project_sample_frames
from .video import VideoConfig, generate_verify_video


def _load_centers(results_dir: str) -> np.ndarray:
    centers_file = os.path.join(results_dir, "final_centers.txt")
    if not os.path.exists(centers_file):
        raise FileNotFoundError(f"Missing final_centers.txt: {centers_file}")
    centers = np.loadtxt(centers_file)
    if centers.ndim == 1:
        centers = centers.reshape(1, -1)
    return centers


def run_projection_verify(
    *,
    scene_dir: str,
    results_dir: str,
    out_dir: Optional[str] = None,
    project_every_n: int = 30,
    with_votes: bool = True,
) -> None:
    cam = load_camera_model(scene_dir)
    traj_path = find_trajectory_file(scene_dir)
    if not traj_path:
        raise FileNotFoundError("Trajectory file not found in scene dir.")
    traj = load_trajectory(traj_path)
    traj_ts = np.array(sorted(traj.keys()), dtype=np.int64)

    rgb_dir = os.path.join(scene_dir, "rgb", "data")
    rgb_map, rgb_ts = load_image_map(rgb_dir)

    fruit_centers = _load_centers(results_dir)
    votes = None
    if with_votes:
        votes = load_votes_from_summary(os.path.join(results_dir, "summary.txt"), len(fruit_centers))

    out_dir = out_dir or os.path.join(results_dir, "projection_verify")
    cfg = ProjectionConfig(project_every_n=project_every_n)

    project_sample_frames(
        fruit_centers=fruit_centers,
        traj=traj,
        traj_ts=traj_ts,
        rgb_map=rgb_map,
        rgb_ts=rgb_ts,
        T_ir_to_color=cam.T_ir_to_color,
        fx=cam.fx,
        fy=cam.fy,
        cx=cam.cx,
        cy=cam.cy,
        out_dir=out_dir,
        colors=DEFAULT_COLORS,
        cfg=cfg,
        votes=votes,
    )

    generate_best_projections_and_grid(
        fruit_centers=fruit_centers,
        traj=traj,
        traj_ts=traj_ts,
        rgb_map=rgb_map,
        rgb_ts=rgb_ts,
        T_ir_to_color=cam.T_ir_to_color,
        fx=cam.fx,
        fy=cam.fy,
        cx=cam.cx,
        cy=cam.cy,
        out_dir=out_dir,
        colors=DEFAULT_COLORS,
        cfg=ProjectionConfig(),
        votes=votes,
    )


def run_verify_video(
    *,
    scene_dir: str,
    results_dir: str,
    out_dir: Optional[str] = None,
    fps: int = 15,
    with_votes: bool = True,
    info_suffix: Optional[str] = None,
) -> str:
    cam = load_camera_model(scene_dir)
    traj_path = find_trajectory_file(scene_dir)
    if not traj_path:
        raise FileNotFoundError("Trajectory file not found in scene dir.")
    traj = load_trajectory(traj_path)
    traj_ts = np.array(sorted(traj.keys()), dtype=np.int64)

    rgb_dir = os.path.join(scene_dir, "rgb", "data")
    rgb_map, rgb_ts = load_image_map(rgb_dir)

    fruit_centers = _load_centers(results_dir)
    votes = None
    if with_votes:
        votes = load_votes_from_summary(os.path.join(results_dir, "summary.txt"), len(fruit_centers))

    out_dir = out_dir or os.path.join(results_dir, "verify_video")
    method_name = os.path.basename(results_dir)
    video_basename = f"verify_{method_name}_{len(fruit_centers)}fruits"

    return generate_verify_video(
        scene_dir=scene_dir,
        results_dir=results_dir,
        out_dir=out_dir,
        video_basename=video_basename,
        fruit_centers=fruit_centers,
        traj=traj,
        traj_ts=traj_ts,
        rgb_map=rgb_map,
        rgb_ts=rgb_ts,
        T_ir_to_color=cam.T_ir_to_color,
        fx=cam.fx,
        fy=cam.fy,
        cx=cam.cx,
        cy=cam.cy,
        votes=votes,
        colors=DEFAULT_COLORS,
        cfg=VideoConfig(fps=fps),
        info_suffix=info_suffix,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m verify", description="Unified verify tools (projection images & video).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project", help="Project 3D centers onto RGB images (sample frames + best crops + grid).")
    p_proj.add_argument("--scene-dir", required=True)
    p_proj.add_argument("--results-dir", required=True)
    p_proj.add_argument("--out-dir", default=None)
    p_proj.add_argument("--every-n", type=int, default=30)
    p_proj.add_argument("--no-votes", action="store_true")

    p_vid = sub.add_parser("video", help="Generate verify video by projecting 3D centers onto every frame.")
    p_vid.add_argument("--scene-dir", required=True)
    p_vid.add_argument("--results-dir", required=True)
    p_vid.add_argument("--out-dir", default=None)
    p_vid.add_argument("--fps", type=int, default=15)
    p_vid.add_argument("--no-votes", action="store_true")
    p_vid.add_argument("--suffix", default=None, help="Optional info suffix shown in the info bar.")

    p_all = sub.add_parser("all", help="Run both project images and video (useful replacement for 24_verify_hdbscan.py).")
    p_all.add_argument("--scene-dir", required=True)
    p_all.add_argument("--results-dir", required=True)
    p_all.add_argument("--out-dir", default=None, help="Output dir for images/video (defaults under results-dir).")
    p_all.add_argument("--fps", type=int, default=15)
    p_all.add_argument("--every-n", type=int, default=30)
    p_all.add_argument("--no-votes", action="store_true")
    p_all.add_argument("--suffix", default=None)

    return p


def main(argv: Optional[list] = None) -> int:
    p = build_arg_parser()
    args = p.parse_args(argv)

    try:
        if args.cmd == "project":
            run_projection_verify(
                scene_dir=args.scene_dir,
                results_dir=args.results_dir,
                out_dir=args.out_dir,
                project_every_n=args.every_n,
                with_votes=(not args.no_votes),
            )
            return 0

        if args.cmd == "video":
            run_verify_video(
                scene_dir=args.scene_dir,
                results_dir=args.results_dir,
                out_dir=args.out_dir,
                fps=args.fps,
                with_votes=(not args.no_votes),
                info_suffix=args.suffix,
            )
            return 0

        if args.cmd == "all":
            # Images
            img_out = args.out_dir or os.path.join(args.results_dir, "verify")
            run_projection_verify(
                scene_dir=args.scene_dir,
                results_dir=args.results_dir,
                out_dir=img_out,
                project_every_n=args.every_n,
                with_votes=(not args.no_votes),
            )
            # Video
            run_verify_video(
                scene_dir=args.scene_dir,
                results_dir=args.results_dir,
                out_dir=img_out,
                fps=args.fps,
                with_votes=(not args.no_votes),
                info_suffix=args.suffix,
            )
            return 0

        raise RuntimeError("Unknown command.")
    except Exception as e:
        print(f"[ERR] {e}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

