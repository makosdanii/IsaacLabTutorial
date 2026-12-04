"""Termination terms: confirmed basket placement success, and a dropped or missed vial.

Out-of-workspace vials and unstable robots use the lift task's ``out_of_bound`` and ``abnormal_robot_state``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, TerminationTermCfg

from .progress import placement_progress
from .task import (
    BASKET_CLEARANCE_HEIGHT,
    BASKET_INNER_HALF_EXTENT,
    BASKET_RIM_HEIGHT,
    VIAL_REST_HEIGHT,
    contact_force,
    gripper_openness,
    jaw_contacts,
    vial_basket_offset,
    vial_height,
    vial_in_basket,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class placement_success(ManagerTermBase):
    """Update the task milestones every step and terminate once the released vial rests inside the basket.

    The vial is in the basket when its mid-point is over the interior and its lowest point is below the rim, in any
    orientation. A released vial at rest anywhere else latches ``missed``, which :func:`vial_dropped` terminates.

    Milestones a dataset reset starts with (for example a held vial) are restored on reset. The term also records the
    terminal statistics read by :mod:`isaaclab_tutorial.utils.evaluation`.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.progress = placement_progress(env)
        self.max_basket_force = torch.zeros(self.num_envs, device=self.device)
        self.max_support_force = torch.zeros_like(self.max_basket_force)
        self.support_contact_time = torch.zeros_like(self.max_basket_force)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.progress.reset(ids)
        self.max_basket_force[ids] = 0.0
        self.max_support_force[ids] = 0.0
        self.support_contact_time[ids] = 0.0
        if hasattr(self._env, "_so101_reset_grasped"):
            grasped = self._env._so101_reset_grasped[ids]
            self.progress.grasped[ids] = grasped
            self.progress.grasp_count[ids] = torch.where(grasped, self.progress.grasp_steps, 0)
            self.progress.lifted[ids] = self._env._so101_reset_lifted[ids]

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        position, axis, lowest = vial_in_basket(env)
        over_basket = vial_basket_offset(position, axis).abs().amax(dim=-1) < BASKET_INNER_HALF_EXTENT
        fixed, moving = jaw_contacts(env)
        support_height = getattr(env, "_so101_support_height", 0.0)
        holding = fixed & moving & (vial_height(env) > VIAL_REST_HEIGHT + 0.006 + support_height)
        cleared = lowest >= BASKET_CLEARANCE_HEIGHT
        vial = env.scene["vial"]
        still = (torch.linalg.vector_norm(vial.data.root_lin_vel_w.torch, dim=-1) < 0.06) & (
            torch.linalg.vector_norm(vial.data.root_ang_vel_w.torch, dim=-1) < 0.8
        )
        released = ~(fixed | moving) & (gripper_openness(env) > 0.2)
        in_basket = over_basket & (lowest < BASKET_RIM_HEIGHT)
        settled = released & still
        self.max_basket_force = torch.maximum(self.max_basket_force, contact_force(env, "vial_basket_contact"))
        success = self.progress.update(
            holding,
            cleared,
            released & over_basket,
            settled & in_basket,
            settled & ~in_basket,
            env.episode_length_buf,
        )

        log = env.extras.setdefault("log", {})
        log["Metrics/grasp_rate"] = self.progress.grasped.float().mean()
        log["Metrics/lift_rate"] = self.progress.lifted.float().mean()
        log["Metrics/release_rate"] = self.progress.released.float().mean()
        log["Metrics/success_rate"] = success.float().mean()
        log["Metrics/missed_rate"] = self.progress.missed.float().mean()
        if "fixed_jaw_support" in env.scene.sensors:
            support_force = torch.maximum(
                contact_force(env, "fixed_jaw_support"), contact_force(env, "moving_jaw_support")
            )
            self.max_support_force = torch.maximum(self.max_support_force, support_force)
            self.support_contact_time += (support_force > 1.0).float() * env.step_dt
            log["Safety/peak_jaw_support_force_n"] = self.max_support_force.mean()
            env._so101_terminal_max_support_force = self.max_support_force.clone()
            env._so101_terminal_support_contact_time = self.support_contact_time.clone()

        # Terminal statistics survive the reset that follows, so evaluation can read them.
        env._so101_terminal_progress = torch.stack(
            (self.progress.grasped, self.progress.lifted, self.progress.released, self.progress.missed), dim=-1
        )
        env._so101_terminal_max_basket_force = self.max_basket_force.clone()
        env._so101_terminal_time_to_success_s = self.progress.time_to_success.float() * env.step_dt
        return success


def vial_dropped(env: ManagerBasedRLEnv, height_above_robot: float = 0.004) -> torch.Tensor:
    """A vial that was lifted has fallen back to the desk, or was released and came to rest outside the basket."""
    robot_height = env.scene["robot"].data.root_link_pos_w.torch[:, 2]
    fallen = env.scene["vial"].data.root_pos_w.torch[:, 2] - robot_height < height_above_robot
    progress = placement_progress(env)
    return progress.lifted & (fallen | progress.missed)
