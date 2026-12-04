"""Check whether the SO-101 reach commands are kinematically reachable.

1. Put the arm in many random joint configurations (inside the soft joint limits) and record where
   the ``gripper`` body ends up, expressed in the robot base frame (the same frame the command uses).
2. Draw targets from the task's own ``ee_pose`` command term.
3. For every target, report how close the nearest reachable pose gets, both in position and in
   orientation (among poses whose position is within ``--pos-tol``).

Usage:
    python scripts/check_reachability.py --task Template-Reach-v0 --headless
"""

import argparse

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import quat_error_magnitude, subtract_frame_transforms

from isaaclab_tasks.utils import resolve_task_config

import isaaclab_tutorial.tasks  # noqa: F401
from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import ARM_JOINTS


def sample_workspace(env, batches: int):
    """Teleport the arm to random joint positions; return gripper poses in the base frame."""
    robot = env.scene["robot"]
    joint_ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
    body_id = robot.find_bodies("gripper")[0][0]
    limits = robot.data.soft_joint_pos_limits.torch[:, joint_ids]  # (envs, joints, 2)
    lo, hi = limits[..., 0], limits[..., 1]

    poses, joints = [], []
    for _ in range(batches):
        q = lo + torch.rand_like(lo) * (hi - lo)
        robot.write_joint_position_to_sim_index(position=q, joint_ids=joint_ids)
        robot.set_joint_position_target_index(target=q, joint_ids=joint_ids)
        robot.write_data_to_sim()
        env.sim.step(render=False)  # one physics step so link poses are recomputed
        env.scene.update(env.physics_dt)
        pos_b, quat_b = subtract_frame_transforms(
            robot.data.root_pos_w.torch,
            robot.data.root_quat_w.torch,
            robot.data.body_pos_w.torch[:, body_id],
            robot.data.body_quat_w.torch[:, body_id],
        )
        poses.append(torch.cat([pos_b, quat_b], dim=-1))
        joints.append(robot.data.joint_pos.torch[:, joint_ids].clone())
    return torch.cat(poses), torch.cat(joints), (lo[0], hi[0])


def sample_targets(env, batches: int):
    """Draw targets from the task's command term, so mirroring and ranges match training exactly."""
    term = env.command_manager.get_term("ee_pose")
    ids = torch.arange(env.num_envs, device=env.device)
    out = []
    for _ in range(batches):
        term._resample_command(ids)
        out.append(term.pose_command_b.clone())
    return torch.cat(out)


def match(targets, reach, pos_tol: float, chunk: int = 512):
    """Per target: nearest reachable position gap, and best orientation error within pos_tol."""
    pos_gap, rot_gap = [], []
    for t in targets.split(chunk):
        d = torch.cdist(t[:, :3], reach[:, :3])  # (chunk, samples)
        pos_gap.append(d.min(dim=1).values)
        # orientation error of every reachable pose vs. every target in the chunk
        rot = quat_error_magnitude(
            t[:, None, 3:].expand(-1, reach.shape[0], -1).reshape(-1, 4),
            reach[None, :, 3:].expand(t.shape[0], -1, -1).reshape(-1, 4),
        ).view(t.shape[0], -1)
        rot[d > pos_tol] = float("inf")
        rot_gap.append(rot.min(dim=1).values)
    return torch.cat(pos_gap), torch.cat(rot_gap)


def pct(x, qs=(0.5, 0.9, 1.0)):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return "n/a"
    return "  ".join(f"p{int(q * 100)}={torch.quantile(x, q).item():.3f}" for q in qs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Template-Reach-v0")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--workspace-batches", type=int, default=32, help="x num_envs random joint configurations")
    parser.add_argument("--target-batches", type=int, default=2, help="x num_envs command samples")
    parser.add_argument("--pos-tol", type=float, default=0.015, help="[m] a target counts as reachable within this")
    add_launcher_args(parser)
    args = parser.parse_args()

    cfg, _ = resolve_task_config(args.task, None, overrides=[])
    cfg.scene.num_envs = args.num_envs
    cfg.curriculum = None

    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg).unwrapped
        env.reset()
        with torch.inference_mode():
            reach, joints, (lo, hi) = sample_workspace(env, args.workspace_batches)
            targets = sample_targets(env, args.target_batches)
            pos_gap, rot_gap = match(targets, reach, args.pos_tol)

        r, t = reach[:, :3], targets[:, :3]
        print(f"\n=== Reachability: {reach.shape[0]} random arm poses vs {targets.shape[0]} commanded targets ===")
        print("Joint limits used (soft) [rad]:")
        for name, a, b in zip(ARM_JOINTS, lo.tolist(), hi.tolist()):
            print(f"  {name:14s} [{a:+.2f}, {b:+.2f}]")
        print("Gripper workspace in base frame [m]:  "
              + "  ".join(f"{ax}=[{r[:, i].min():+.3f}, {r[:, i].max():+.3f}]" for i, ax in enumerate("xyz")))
        print("Commanded targets in base frame [m]:  "
              + "  ".join(f"{ax}=[{t[:, i].min():+.3f}, {t[:, i].max():+.3f}]" for i, ax in enumerate("xyz")))
        print(f"Max gripper distance from base: {r.norm(dim=1).max():.3f} m, max target distance: {t.norm(dim=1).max():.3f} m")

        ok = pos_gap <= args.pos_tol
        print(f"\nPosition only: {ok.float().mean() * 100:.1f}% of targets reachable within {args.pos_tol * 100:.1f} cm")
        print(f"  nearest-pose position gap [m]: {pct(pos_gap)}")
        print(f"Position + orientation (among poses within {args.pos_tol * 100:.1f} cm):")
        print(f"  best orientation error [rad]:  {pct(rot_gap)}")
        for thr in (0.1, 0.3, 0.5):
            print(f"  targets reachable with orientation error < {thr} rad: {((rot_gap < thr).float().mean() * 100):.1f}%")

        # Break down by target distance from the base, to see whether the far targets are the problem.
        dist = t.norm(dim=1)
        edges = torch.quantile(dist, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=dist.device))
        print("\nBy target distance from base:")
        for a, b in zip(edges[:-1], edges[1:]):
            m = (dist >= a) & (dist <= b)
            print(f"  {a:.3f}-{b:.3f} m: reachable {ok[m].float().mean() * 100:5.1f}%   "
                  f"pos gap {pct(pos_gap[m], (0.5, 0.9))}   rot err {pct(rot_gap[m], (0.5, 0.9))}")
        for sign, name in ((1, "+x"), (-1, "-x")):
            m = torch.sign(t[:, 0]) == sign
            print(f"  {name} side: reachable {ok[m].float().mean() * 100:5.1f}%   rot err {pct(rot_gap[m], (0.5, 0.9))}")
        env.close()


if __name__ == "__main__":
    main()
