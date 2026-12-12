"""Offline checks of real-robot preprocessing and feedback command semantics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")

from isaaclab_tutorial.utils.deploy import JOINTS, JointMap, VisualPolicy, require_start_pose  # noqa: E402


def mapping():
    return JointMap(
        {
            "units": "lerobot_degrees_and_gripper_percent",
            "verified": False,
            "joints": {name: {"scale": -0.02, "offset": 0.1, "limits": [-1, 1]} for name in JOINTS},
        }
    )


def policy(shoulder_scale=0.033):
    runtime = SimpleNamespace()

    def infer(inputs):
        runtime.inputs = inputs
        return {"policy/action": torch.tensor([[2.0, -2.0, 0.5, 0.0, 0.0, 0.0]])}

    runtime.run_policy = infer
    return VisualPolicy(
        runtime,
        {
            "joint_order": list(JOINTS),
            "joint_units": "radians",
            "policy_hz": 30,
            "relative_target_hz": 120,
            "proprioception": ["joint_pos", "joint_vel", "joint_target", "previous_clipped_action"],
            "history_order": "oldest_first_repeat_initial_frame",
            "history_length": 2,
            "image_shape": [1, 6, 48, 64],
            "image_preprocessing": "RGB_uint8_divided_by_255",
            "action_scale": [0.033, shoulder_scale, 0.033, 0.033, 0.033, 0.02],
        },
        mapping(),
    )


@pytest.mark.parametrize("shoulder_scale", [0.033, 0.04])
def test_image_history_proprioception_and_feedback_targets(shoulder_scale):
    p = policy(shoulder_scale)
    q = np.zeros(6)
    p.infer(np.full((480, 640, 3), 255, np.uint8), q, q, q)
    torch.testing.assert_close(p.runtime.inputs["policy/wrist_rgb"], torch.ones(1, 6, 48, 64))
    np.testing.assert_allclose(p.target(q), [0.033, -shoulder_scale, 0.0165, 0, 0, 0])
    np.testing.assert_allclose(p.target(q + 0.1), [0.133, 0.1 - shoulder_scale, 0.1165, 0.1, 0.1, 0.1])
    p.infer(np.zeros((480, 640, 3), np.uint8), q, q + 20, q + 0.2)
    image = p.runtime.inputs["policy/wrist_rgb"]
    assert image[:, :3].eq(1).all() and image[:, 3:].eq(0).all()
    obs = p.runtime.inputs["policy/proprioception"]
    torch.testing.assert_close(obs[0, 6:12], torch.full((6,), 12.0))
    torch.testing.assert_close(obs[0, 12:18], torch.full((6,), 0.2))
    torch.testing.assert_close(obs[0, 18:], torch.tensor([1.0, -1.0, 0.5, 0.0, 0.0, 0.0]))


def test_joint_mapping_roundtrip_negative_direction_and_limits():
    m = mapping()
    native = dict.fromkeys(JOINTS, 4.0)
    commands = m.commands(m.positions(native))
    np.testing.assert_allclose(list(commands.values()), [4] * 6)
    clipped = m.commands(np.full(6, 2.0))
    np.testing.assert_allclose(m.positions({name: clipped[f"{name}.pos"] for name in JOINTS}), [1] * 6)
    with pytest.raises(ValueError, match="finite"):
        m.commands(np.full(6, np.nan))


def test_rejects_wrong_camera_shape_and_nonfinite_actor_output():
    p = policy()
    q = np.zeros(6)
    with pytest.raises(ValueError, match="aspect ratio"):
        p.infer(np.zeros((480, 1280, 3), np.uint8), q, q, q)
    p.runtime.run_policy = lambda inputs: {"policy/action": torch.full((1, 6), float("nan"))}
    with pytest.raises(ValueError, match="invalid actions"):
        p.infer(np.zeros((48, 64, 3), np.uint8), q, q, q)


def test_execution_rejects_pose_outside_common_travel_before_clipping():
    m = mapping()
    m.require_in_limits(np.zeros(6))
    measured = np.zeros(6)
    measured[2] = 1.2
    with pytest.raises(ValueError, match="elbow_flex"):
        m.require_in_limits(measured)
    with pytest.raises(ValueError, match="Measured pose"):
        m.require_in_limits(np.full(6, np.nan))


def test_start_pose_rejects_wrong_home_and_invalid_reference():
    reference = {"position": [0.1] * 6, "tolerance_rad": 0.035}
    require_start_pose(np.full(6, 0.12), reference)
    with pytest.raises(ValueError, match="home pose"):
        require_start_pose(np.zeros(6), reference)
    with pytest.raises(ValueError, match="home pose"):
        require_start_pose(np.full(6, np.nan), reference)
    with pytest.raises(ValueError, match="reference"):
        require_start_pose(np.zeros(6), {"position": [0] * 5, "tolerance_rad": 0.1})


@pytest.mark.parametrize("hold", [False, True])
def test_diagnostic_stop_holds_measured_raw_position_only_when_requested(hold):
    from unittest.mock import Mock

    from isaaclab_tutorial.utils.deploy import finish_motor_control

    robot = SimpleNamespace(bus=Mock())
    position = {name: 2048 for name in JOINTS}
    robot.bus.sync_read.return_value = position
    finish_motor_control(robot, hold=hold)
    if hold:
        robot.bus.sync_read.assert_called_once_with("Present_Position", normalize=False)
        robot.bus.sync_write.assert_called_once_with("Goal_Position", position, normalize=False)
    else:
        robot.bus.sync_read.assert_not_called()
        robot.bus.sync_write.assert_not_called()
    robot.bus.disconnect.assert_called_once_with(disable_torque=not hold)


@pytest.mark.parametrize("operation", ["sync_read", "sync_write"])
def test_diagnostic_hold_failure_releases_torque(operation):
    from unittest.mock import Mock

    from isaaclab_tutorial.utils.deploy import finish_motor_control

    robot = SimpleNamespace(bus=Mock())
    getattr(robot.bus, operation).side_effect = RuntimeError("Bus failed")
    with pytest.raises(RuntimeError, match="Bus failed"):
        finish_motor_control(robot, hold=True)
    robot.bus.disconnect.assert_called_once_with(disable_torque=True)


SCALE = np.array([0.033, 0.12, 0.07, 0.033, 0.033, 0.02])


def run_locked(compensator, action, seconds, start=0.0, moving=()):
    """Feed 120 Hz rows of a frozen arm (except joints in ``moving``) under a constant action."""
    t = start
    for row in range(int(seconds * 120)):
        measured = np.zeros(6)
        for index in moving:
            measured[index] = np.radians(0.5) * row  # clearly moving
        compensator.update(t, measured, action)
        t += 1 / 120
    return t


def test_deadband_engages_raises_to_max_and_logs_failure():
    from isaaclab_tutorial.utils.deploy import DeadbandCompensator

    messages = []
    c = DeadbandCompensator(SCALE, log=messages.append)
    # Policy offsets |scale * action| stay below every step: 0.9, 1.7, 2.0, 0.9, 0.9, 0.8 deg.
    action = np.array([0.5, -0.25, 0.5, -0.5, 0.5, -0.7])
    run_locked(c, action, 0.4)
    assert not c.deadband.any()  # window not yet full
    run_locked(c, action, 0.2, start=0.4)
    # Shoulder/elbow start at 3 deg, wrist_flex and gripper at 2 deg, wrist_roll is never touched.
    np.testing.assert_allclose(c.deadband, [3, 3, 3, 2, 0, 2])
    run_locked(c, action, 6.0, start=0.6)
    np.testing.assert_allclose(c.deadband, [4, 4, 4, 4, 0, 4])
    failed = [e["joint"] for e in c.events if "UNSUCCESSFUL" in e["event"]]
    assert sorted(failed) == sorted(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper"])
    assert len(failed) == 5  # logged once per lock, not every row
    # Each raise waited a full window: 2 -> 2.5 -> 3 -> 3.5 -> 4 for the gripper.
    gripper = [e["deadband_deg"] for e in c.events if e["joint"] == "gripper"]
    assert gripper == [2.0, 2.5, 3.0, 3.5, 4.0, 4.0]
    assert any("UNSUCCESSFUL" in m for m in messages)


def test_deadband_ignores_moving_or_uncommanded_joints():
    from isaaclab_tutorial.utils.deploy import DeadbandCompensator

    c = DeadbandCompensator(SCALE, log=lambda m: None)
    action = np.array([0.1, -0.25, 0.5, 0.0, 0.0, -0.5])  # pan and wrist_flex barely commanded
    run_locked(c, action, 2.0, moving=(1,))  # shoulder_lift moves
    assert c.deadband[0] == 0 and c.deadband[1] == 0 and c.deadband[3] == 0
    assert c.deadband[2] > 0 and c.deadband[5] > 0
    # Alternating commands are not a sustained push.
    c2 = DeadbandCompensator(SCALE, log=lambda m: None)
    t = 0.0
    for row in range(240):
        c2.update(t, np.zeros(6), np.full(6, 0.5 if row % 2 else -0.5))
        t += 1 / 120
    assert not c2.deadband.any()


def test_target_minimum_step_only_raises_clear_commands():
    p = policy()
    p.action = np.array([0.5, -0.5, 0.1, 1.0, 0.5, -0.5])
    step = np.radians([3, 3, 3, 2, 0, 2])
    # An offset already larger than the step is kept.
    np.testing.assert_allclose(p.target(np.zeros(6), np.radians([0.5, 0, 0, 0, 0, 0]))[0], 0.033 * 0.5)
    target = p.target(np.zeros(6), step)
    # pan/lift raised to +/-3 deg; elbow action 0.1 is below the threshold;
    # wrist_flex 0.033 rad (1.89 deg) raised to 2 deg;
    # wrist_roll has no step; gripper raised to -2 deg.
    np.testing.assert_allclose(
        target, [np.radians(3), -np.radians(3), 0.0033, np.radians(2), 0.0165, -np.radians(2)], atol=1e-12
    )
    np.testing.assert_allclose(p.target(np.zeros(6)), p.scale * p.action)


def test_deadband_leaves_a_steady_large_offset_alone():
    """Sim holds the elbow still with a ~3.8 deg offset; that is the trained behaviour, not a deadlock."""
    from isaaclab_tutorial.utils.deploy import DeadbandCompensator

    c = DeadbandCompensator(SCALE, log=lambda m: None)
    action = np.zeros(6)
    action[2] = -0.95  # 0.95 * 0.07 rad = 3.8 deg, above the 3 deg start
    run_locked(c, action, 3.0)
    assert not c.deadband.any() and not c.events
    # A small offset on another joint still engages normally.
    action = np.zeros(6)
    action[5] = -1.0  # gripper 0.02 rad = 1.15 deg < 2 deg start -> engages
    run_locked(c, action, 0.6, start=3.0)
    assert c.deadband[5] == 2.0
