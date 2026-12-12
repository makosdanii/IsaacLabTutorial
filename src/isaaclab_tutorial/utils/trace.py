"""Record a deploy.py-style rollout trace from Isaac Lab's ``play`` entrypoint.

Usage (single environment recommended)::

    SO101_TRACE_OUTPUT=/abs/path/sim_trace.npz uv run isaaclab play --rl_library rsl_rl \
        --task IsaacTutorial-Place-Vial-SO101-Camera --num_envs 1 --checkpoint /abs/model.pt \
        --external_callback isaaclab_tutorial.utils.trace.install_trace_recorder presets=...

Environment variables: ``SO101_TRACE_OUTPUT`` (required, new .npz path), ``SO101_TRACE_ENV`` (env index, default 0),
``SO101_TRACE_STEPS`` (stop after this many policy steps; default: stop when the env's first episode ends).

The NPZ matches :mod:`isaaclab_tutorial.utils.deploy`: ``steps`` [T, 19] (time_s, measured_rad x6, target_rad x6,
action x6), ``columns``, ``rgb`` [T, 48, 64, 3] float32 in [0, 1] and ``frame_time_s``. Simulation rows are one per
30 Hz policy step (deploy logs 120 Hz joint rows), so ``steps`` and ``rgb`` have equal length here.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _torch(value) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


def install_trace_recorder() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    output = Path(os.environ["SO101_TRACE_OUTPUT"])
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    env_id = int(os.environ.get("SO101_TRACE_ENV", 0))
    max_steps = int(os.environ.get("SO101_TRACE_STEPS", 0)) or None

    original_step = RslRlVecEnvWrapper.step
    rows, frames, times = [], [], []
    state = {"obs": None, "saved": False, "joint_ids": None, "t": 0.0}

    def save():
        if state["saved"] or not rows:
            return
        state["saved"] = True
        columns = ["time_s"] + [f"{k}/{j}" for k in ("measured_rad", "target_rad", "action") for j in JOINTS]
        with output.open("xb") as stream:
            np.savez_compressed(
                stream,
                steps=np.asarray(rows).reshape(-1, 19),
                columns=np.asarray(columns),
                rgb=np.asarray(frames, dtype=np.float32),
                frame_time_s=np.asarray(times),
                metadata=json.dumps({"mode": "sim_play", "env_id": env_id, "argv": sys.argv[1:]}),
            )
        print(f"Rollout trace: {output}", flush=True)

    atexit.register(save)

    def traced_step(self, actions):
        env = self.unwrapped
        robot = env.scene["robot"]
        if state["joint_ids"] is None:
            state["joint_ids"] = robot.find_joints(list(JOINTS), preserve_order=True)[0]
        obs = state["obs"] if state["obs"] is not None else self.get_observations()
        # Policy view: newest of the oldest-first RGB history, channel-first -> HWC.
        frame = obs["wrist_rgb"][env_id, -3:].permute(1, 2, 0).float().cpu().numpy().copy()
        measured = _torch(robot.data.joint_pos)[env_id, state["joint_ids"]].cpu().numpy().copy()
        action = actions[env_id].clamp(-1, 1).cpu().numpy().copy()
        time_s = state["t"]

        result = original_step(self, actions)
        state["obs"] = result[0]
        state["t"] += env.step_dt
        done = bool(result[2][env_id])
        if not done:
            # Read the target after the step; it is overwritten by a reset on the terminal step.
            target = _torch(robot.data.joint_pos_target)[env_id, state["joint_ids"]].cpu().numpy().copy()
            rows.append(np.concatenate(([time_s], measured, target, action)))
            frames.append(frame)
            times.append(time_s)
        if done or (max_steps and len(rows) >= max_steps):
            save()
            raise SystemExit(0)
        return result

    RslRlVecEnvWrapper.step = traced_step
    return sys.argv[1:]
