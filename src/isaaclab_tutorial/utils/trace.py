"""Record a deploy.py-style rollout trace from Isaac Lab's ``play`` entrypoint.

Usage (single environment recommended)::

    SO101_TRACE_OUTPUT=/abs/path/sim_trace.npz uv run isaaclab play --rl_library rsl_rl \
        --task IsaacTutorial-Place-Vial-SO101-Camera --num_envs 1 --checkpoint /abs/model.pt \
        --external_callback isaaclab_tutorial.utils.trace.install_trace_recorder presets=...

Environment variables: ``SO101_TRACE_OUTPUT`` (required, new .npz path), ``SO101_TRACE_ENV`` (env index, default 0),
``SO101_TRACE_STEPS`` (stop after this many policy steps; default: stop when the env's first episode ends).

The NPZ matches :mod:`isaaclab_tutorial.utils.deploy`: ``steps`` [T, 19 + 9] (time_s, measured_rad x6, target_rad x6,
action x6, then the sim-only columns in ``EXTRA_COLUMNS``), ``columns``, ``rgb`` [T, 48, 64, 3] float32 in [0, 1] and
``frame_time_s``. Simulation rows are one per 30 Hz policy step (deploy logs 120 Hz joint rows), so ``steps`` and
``rgb`` have equal length here. Read columns by name: the first 19 keep deploy's positions.

The sim-only columns (milestones, jaw contacts, pad-to-cap distance, vial height) are sampled before each step, like
the frame and the measured joints, so each row describes the state the policy saw. Milestones latched on the terminal
step are lost to the reset; ``metadata.episode_end`` records whether the episode terminated (and which terms fired) or
timed out. ``proprioception`` [T, 24] stores the exact (noisy, encoder-biased) proprioceptive observation the policy
received, so offline re-inference can reproduce the logged actions.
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
MILESTONES = ("grasped", "lifted", "released", "success", "missed")
EXTRA_COLUMNS = (
    *(f"milestone/{name}" for name in MILESTONES),
    "contact/fixed_jaw",
    "contact/moving_jaw",
    "pad_cap_dist_m",
    "vial_height_m",
)


def _torch(value) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


def _task_state(env, env_id: int) -> np.ndarray:
    """Milestones, jaw contacts, pad-centre-to-cap distance [m] and vial height [m] of one env."""
    from isaaclab_tutorial.tasks.place_vial.mdp.progress import placement_progress
    from isaaclab_tutorial.tasks.place_vial.mdp.task import (
        grasp_center_w,
        jaw_contacts,
        vial_grasp_point_w,
        vial_height,
    )

    progress = placement_progress(env)
    fixed, moving = jaw_contacts(env)
    distance = torch.linalg.vector_norm(grasp_center_w(env) - vial_grasp_point_w(env), dim=-1)
    values = [getattr(progress, name)[env_id] for name in MILESTONES]
    values += [fixed[env_id], moving[env_id], distance[env_id], vial_height(env)[env_id]]
    return np.asarray([float(value) for value in values])


def _episode_end(env, extras: dict, env_id: int) -> dict:
    """Why the traced episode ended: time-out, or the termination terms that fired."""
    end = {"time_out": bool(_torch(extras.get("time_outs", torch.zeros(env_id + 1)))[env_id])}
    try:
        manager = env.termination_manager
        end["terms"] = [name for name in manager.active_terms if bool(_torch(manager.get_term(name))[env_id])]
    except Exception as error:  # Diagnostic only; never lose the trace over it.
        end["terms_error"] = repr(error)
    return end


def install_trace_recorder() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    output = Path(os.environ["SO101_TRACE_OUTPUT"])
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    env_id = int(os.environ.get("SO101_TRACE_ENV", 0))
    max_steps = int(os.environ.get("SO101_TRACE_STEPS", 0)) or None

    original_step = RslRlVecEnvWrapper.step
    rows, frames, times, proprio = [], [], [], []
    state = {"obs": None, "saved": False, "joint_ids": None, "t": 0.0, "episode_end": None}

    def save():
        if state["saved"] or not rows:
            return
        state["saved"] = True
        columns = ["time_s"] + [f"{k}/{j}" for k in ("measured_rad", "target_rad", "action") for j in JOINTS]
        columns += list(EXTRA_COLUMNS)
        with output.open("xb") as stream:
            np.savez_compressed(
                stream,
                steps=np.asarray(rows).reshape(-1, len(columns)),
                columns=np.asarray(columns),
                rgb=np.asarray(frames, dtype=np.float32),
                frame_time_s=np.asarray(times),
                proprioception=np.asarray(proprio, dtype=np.float32).reshape(-1, 24),
                metadata=json.dumps(
                    {"mode": "sim_play", "env_id": env_id, "argv": sys.argv[1:], "episode_end": state["episode_end"]}
                ),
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
        policy_proprio = obs["proprioception"][env_id].float().cpu().numpy().copy()
        measured = _torch(robot.data.joint_pos)[env_id, state["joint_ids"]].cpu().numpy().copy()
        action = actions[env_id].clamp(-1, 1).cpu().numpy().copy()
        task_state = _task_state(env, env_id)
        time_s = state["t"]

        result = original_step(self, actions)
        state["obs"] = result[0]
        state["t"] += env.step_dt
        done = bool(result[2][env_id])
        if not done:
            # Read the target after the step; it is overwritten by a reset on the terminal step.
            target = _torch(robot.data.joint_pos_target)[env_id, state["joint_ids"]].cpu().numpy().copy()
            rows.append(np.concatenate(([time_s], measured, target, action, task_state)))
            frames.append(frame)
            proprio.append(policy_proprio)
            times.append(time_s)
        if done:
            state["episode_end"] = _episode_end(env, result[3], env_id)
        if done or (max_steps and len(rows) >= max_steps):
            save()
            raise SystemExit(0)
        return result

    RslRlVecEnvWrapper.step = traced_step
    return sys.argv[1:]
