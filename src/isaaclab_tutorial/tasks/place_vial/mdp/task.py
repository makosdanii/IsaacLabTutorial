"""Vial, basket and gripper quantities shared by the observation, reward and termination terms."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .geometry import cylinder_lowest_offset, rack_local_position

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Task geometry [m]. Basket quantities use the basket asset's root frame (a corner opening of the authored mesh).
VIAL_REST_HEIGHT = 0.052
"""Root height of a vial lying on the desk."""

VIAL_AXIS_MIN, VIAL_AXIS_MAX, VIAL_RADIUS = -0.017, 0.100, 0.0177
"""Vial extent along its axis relative to the root, and its collision radius."""

VIAL_GRASP_OFFSET = (0.0, 0.0, 0.093145)
"""Cap/shoulder point the jaws close on, in the vial frame."""
FIXED_FINGERTIP_OFFSET = (-0.01289, -0.00022, -0.0986)
MOVING_FINGERTIP_OFFSET = (-0.0068, -0.0766, 0.0189)

BASKET_RIM_HEIGHT = 0.073
BASKET_CLEARANCE_HEIGHT = BASKET_RIM_HEIGHT + 0.008
"""A vial whose lowest point is this high above the basket base has been lifted clear of the rim."""
BASKET_CENTER = (0.0302, 0.0301)
"""Basket-local XY centre of the interior."""
BASKET_INNER_HALF_EXTENT = 0.054
"""Half width of the square interior, inside the 6 mm walls."""


def contact_force(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Largest contact force magnitude [N] of a sensor, filtered if the sensor declares filters."""
    sensor = env.scene.sensors[sensor_name]
    forces = sensor.data.force_matrix_w if sensor.cfg.filter_prim_paths_expr else sensor.data.net_forces_w
    return torch.linalg.vector_norm(forces.torch, dim=-1).reshape(env.num_envs, -1).amax(dim=-1)


def jaw_contacts(env: ManagerBasedRLEnv, threshold: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """Whether the fixed and the moving jaw touch the vial."""
    return contact_force(env, "fixed_jaw_contact") > threshold, contact_force(env, "moving_jaw_contact") > threshold


def fingertip_positions_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed and moving fingertip pad centres in the world frame [m]."""
    robot = env.scene["robot"]
    pads = []
    for body, offset in (("gripper", FIXED_FINGERTIP_OFFSET), ("moving_jaw_so101_v1", MOVING_FINGERTIP_OFFSET)):
        body_id = robot.find_bodies(body)[0][0]
        pos, quat = robot.data.body_pos_w.torch[:, body_id], robot.data.body_quat_w.torch[:, body_id]
        pads.append(pos + quat_apply(quat, pos.new_tensor(offset).expand_as(pos)))
    return pads[0], pads[1]


def grasp_center_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Midpoint between the two fingertip pads in the world frame [m]."""
    fixed, moving = fingertip_positions_w(env)
    return 0.5 * (fixed + moving)


def vial_grasp_point_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The cap/shoulder point of the vial in the world frame [m]."""
    vial = env.scene["vial"]
    pos, quat = vial.data.root_pos_w.torch, vial.data.root_quat_w.torch
    return pos + quat_apply(quat, pos.new_tensor(VIAL_GRASP_OFFSET).expand_as(pos))


def vial_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vial root height above the environment origin [m]."""
    return env.scene["vial"].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]


class VialBasketState(NamedTuple):
    """The vial relative to the basket, in the basket frame, in any vial orientation.

    Indexing keeps the old ``(position, axis, lowest)`` order, so ``vial_in_basket(env)[0]`` is still the position.
    """

    position: torch.Tensor
    """Vial root position [m]: (N, 3)."""
    axis: torch.Tensor
    """Unit vial axis: (N, 3)."""
    lowest: torch.Tensor
    """Height of the vial's lowest point above the basket base [m]: (N,)."""
    offset: torch.Tensor
    """XY offset of the vial's mid-point from the interior centre [m]: (N, 2)."""
    over_interior: torch.Tensor
    """The mid-point is over the interior: (N,) bool. Loose: also true for a vial hooked over the wall."""
    contained: torch.Tensor
    """Both ends of the vial axis are over the interior, so no part of it lies across the wall: (N,) bool."""


def vial_basket_offset(position: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """XY offset [m] of the vial's mid-point from the basket centre, in any vial orientation: (N, 2)."""
    midpoint = position + 0.5 * (VIAL_AXIS_MIN + VIAL_AXIS_MAX) * axis
    return midpoint[:, :2] - midpoint.new_tensor(BASKET_CENTER)


def vial_in_basket(env: ManagerBasedRLEnv) -> VialBasketState:
    """Where the vial is relative to the basket interior; see :class:`VialBasketState`.

    Containment uses the end-face centres of the vial axis, so a vial leaning on an inner wall (its rim, not its axis,
    touching the wall) still counts as inside, while one lying across the wall does not.
    """
    vial, basket = env.scene["vial"], env.scene["basket"]
    vial_pos, vial_quat = vial.data.root_pos_w.torch, vial.data.root_quat_w.torch
    basket_pos, basket_quat = basket.data.root_pos_w.torch, basket.data.root_quat_w.torch
    position = rack_local_position(vial_pos, basket_pos, basket_quat)
    axis = quat_apply_inverse(
        basket_quat, quat_apply(vial_quat, vial_pos.new_tensor((0.0, 0.0, 1.0)).expand_as(vial_pos))
    )
    lowest = position[:, 2] + cylinder_lowest_offset(axis[:, 2], VIAL_AXIS_MIN, VIAL_AXIS_MAX, VIAL_RADIUS)
    offset = vial_basket_offset(position, axis)
    half_axis = 0.5 * (VIAL_AXIS_MAX - VIAL_AXIS_MIN) * axis[:, :2]
    ends = torch.stack((offset - half_axis, offset + half_axis), dim=1)
    return VialBasketState(
        position=position,
        axis=axis,
        lowest=lowest,
        offset=offset,
        over_interior=offset.abs().amax(dim=-1) < BASKET_INNER_HALF_EXTENT,
        contained=ends.abs().amax(dim=(1, 2)) < BASKET_INNER_HALF_EXTENT,
    )


def gripper_openness(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Measured jaw opening normalized to [0, 1] over the soft joint limits."""
    robot = env.scene["robot"]
    joint_id = robot.find_joints("gripper")[0][0]
    position = robot.data.joint_pos.torch[:, joint_id]
    lower, upper = robot.data.soft_joint_pos_limits.torch[:, joint_id].unbind(-1)
    return ((position - lower) / (upper - lower)).clamp(0.0, 1.0)
