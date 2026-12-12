# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["leapp==0.7.2", "lerobot[feetech]==0.6.1", "torch==2.10.0", "torchvision==0.25.0"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Run an explicit visual LEAPP bundle through LeRobot's SO-101 interface.

The default mode reads sensors and reports actions without motor writes. Supply a
verified joint map and --execute to command the robot. Camera acquisition runs
independently of the 120 Hz joint-feedback loop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# Servo deadband compensation (see DeadbandCompensator). First minimum step per joint [deg]; None leaves it alone.
DEADBAND_START_DEG = {
    "shoulder_pan": 3.0,
    "shoulder_lift": 3.0,
    "elbow_flex": 3.0,
    "wrist_flex": 2.0,
    "wrist_roll": None,
    "gripper": 2.0,
}
DEADBAND_STEP_DEG = 0.5
DEADBAND_MAX_DEG = 4.0
LOCK_WINDOW_S = 0.5
LOCK_RANGE_DEG = 0.1
LOCK_MIN_ACTION = 0.2


class DeadbandCompensator:
    """Break joint deadlocks caused by relative targets smaller than the real servo's deadband.

    A joint counts as locked when, for a full ``LOCK_WINDOW_S`` since its deadband last changed, it moved less than
    ``LOCK_RANGE_DEG`` while the policy kept commanding it with ``|action| > LOCK_MIN_ACTION`` in one direction, and
    the policy's own offset ``|scale * action|`` stayed below the step the compensator would apply next. That last
    condition keeps it to small-target deadlocks: in simulation the trained policy also holds joints still with a
    steady offset of several degrees (the elbow against gravity, about 3.8 deg), and those must not be pushed.

    The first lock engages a minimum target step (``DEADBAND_START_DEG``); each further lock raises it by
    ``DEADBAND_STEP_DEG`` up to ``DEADBAND_MAX_DEG``. A lock at the maximum is logged as a failed attempt (once per
    lock). The step stays engaged after the joint moves again: the deadband is a property of the servo.
    """

    def __init__(
        self,
        scale: np.ndarray,
        start_deg=DEADBAND_START_DEG,
        step_deg=DEADBAND_STEP_DEG,
        max_deg=DEADBAND_MAX_DEG,
        log=None,
    ):
        self.scale_deg = np.degrees(np.asarray(scale, dtype=float))
        self.start = np.array([np.nan if start_deg[name] is None else start_deg[name] for name in JOINTS])
        self.step, self.max = step_deg, max_deg
        self.deadband = np.zeros(6)  # current minimum step [deg]; 0 = not engaged
        self.changed_at = np.full(6, -np.inf)  # time of the last deadband change (restarts the lock window)
        self.failed = np.zeros(6, dtype=bool)
        self.history: deque = deque()
        self.events: list[dict] = []
        self.log = log or (lambda message: print(message, file=sys.stderr, flush=True))

    def _event(self, time_s: float, index: int, kind: str) -> None:
        event = {
            "time_s": round(time_s, 3),
            "joint": JOINTS[index],
            "event": kind,
            "deadband_deg": self.deadband[index],
        }
        self.events.append(event)
        self.log(f"[deadband] t={time_s:.2f}s {JOINTS[index]}: {kind} (minimum step {self.deadband[index]:.1f} deg)")

    def update(self, time_s: float, measured: np.ndarray, action: np.ndarray) -> None:
        self.history.append((time_s, np.degrees(measured), np.asarray(action, dtype=float).copy()))
        while self.history and self.history[0][0] < time_s - LOCK_WINDOW_S:
            self.history.popleft()
        times = np.array([row[0] for row in self.history])
        if times[-1] - times[0] < LOCK_WINDOW_S * 0.95:
            return
        positions = np.stack([row[1] for row in self.history])
        actions = np.stack([row[2] for row in self.history])
        still = positions.max(axis=0) - positions.min(axis=0) < LOCK_RANGE_DEG
        pushed = (actions > LOCK_MIN_ACTION).all(axis=0) | (actions < -LOCK_MIN_ACTION).all(axis=0)
        commanded = (np.abs(actions) * self.scale_deg).max(axis=0)  # policy's own offset [deg]
        settled = times[0] >= self.changed_at  # the whole window ran with the current deadband
        for index in range(6):
            if np.isnan(self.start[index]):
                continue
            if not still[index]:
                if self.failed[index]:
                    self.failed[index] = False
                    self._event(time_s, index, "moving again")
                continue
            if not (pushed[index] and settled[index]) or self.failed[index]:
                continue
            if self.deadband[index] == 0:
                next_step = self.start[index]
            else:
                next_step = min(self.deadband[index] + self.step, self.max)
            if commanded[index] >= next_step:
                continue  # the policy already asks for at least that much: not a small-target deadlock
            if self.deadband[index] == 0:
                self.deadband[index] = self.start[index]
                kind = "lock suspected, deadband engaged"
            elif self.deadband[index] < self.max:
                self.deadband[index] = min(self.deadband[index] + self.step, self.max)
                kind = "still locked, deadband raised"
            else:
                self.failed[index] = True
                self._event(time_s, index, f"UNSUCCESSFUL: still locked at the {self.max:.1f} deg maximum")
                continue
            self.changed_at[index] = time_s
            self._event(time_s, index, kind)

    def minimum_step_rad(self) -> np.ndarray:
        return np.radians(self.deadband)


def finish_motor_control(robot, *, hold: bool) -> None:
    """Hold fresh measured encoder positions only after a normal diagnostic stop."""
    holding = False
    try:
        if hold:
            position = robot.bus.sync_read("Present_Position", normalize=False)
            robot.bus.sync_write("Goal_Position", position, normalize=False)
            holding = True
    finally:
        robot.bus.disconnect(disable_torque=not holding)


def require_start_pose(measured: np.ndarray, reference: dict) -> None:
    expected = np.asarray(reference["position"], dtype=float)
    tolerance = float(reference["tolerance_rad"])
    if expected.shape != (6,) or not np.isfinite(expected).all() or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid starting-pose reference")
    error = np.abs(measured - expected)
    if not np.isfinite(measured).all() or (error > tolerance).any():
        raise ValueError(f"Move to the training home pose before execution; errors in degrees: {np.degrees(error)}")


class JointMap:
    """Explicit affine maps from LeRobot degrees/gripper percent to simulation radians."""

    def __init__(self, data: dict):
        if data.get("units") != "lerobot_degrees_and_gripper_percent":
            raise ValueError("Joint map must declare LeRobot degrees and gripper percent")
        entries = [data["joints"][name] for name in JOINTS]
        self.scale = np.array([entry["scale"] for entry in entries], dtype=np.float64)
        self.offset = np.array([entry["offset"] for entry in entries], dtype=np.float64)
        self.limits = np.array([entry["limits"] for entry in entries], dtype=np.float64)
        if self.limits.shape != (6, 2) or not all(
            np.isfinite(value).all() for value in (self.scale, self.offset, self.limits)
        ):
            raise ValueError("Joint map needs six finite scales, offsets and limit pairs")
        if (self.scale == 0).any() or (self.limits[:, 0] >= self.limits[:, 1]).any():
            raise ValueError("Joint scales must be nonzero and limits increasing")
        self.verified = data.get("verified") is True

    def positions(self, native: dict) -> np.ndarray:
        values = np.array([native[name] for name in JOINTS]) * self.scale + self.offset
        if not np.isfinite(values).all():
            raise ValueError("Non-finite measured joint position")
        return values

    def require_in_limits(self, measured: np.ndarray) -> None:
        """Reject a starting pose that clipping could turn into a large first movement."""
        outside = (measured < self.limits[:, 0]) | (measured > self.limits[:, 1])
        if not np.isfinite(measured).all() or outside.any():
            names = [name for name, invalid in zip(JOINTS, outside, strict=True) if invalid]
            raise ValueError(f"Measured pose is outside the verified simulation/hardware limits: {names}")

    def commands(self, target: np.ndarray) -> dict:
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("Expected six finite joint targets")
        native = (np.clip(target, self.limits[:, 0], self.limits[:, 1]) - self.offset) / self.scale
        return {f"{name}.pos": float(value) for name, value in zip(JOINTS, native, strict=True)}


class VisualPolicy:
    """Match the simulation's image history, proprioception order and action clipping."""

    def __init__(self, runtime, contract: dict, mapping: JointMap):
        if contract["joint_order"] != list(JOINTS) or contract["joint_units"] != "radians":
            raise ValueError("Unsupported exported joint convention")
        if contract["policy_hz"] != 30 or contract["relative_target_hz"] != 120:
            raise ValueError("This controller implements the 30/120 Hz training contract")
        if contract["proprioception"] != ["joint_pos", "joint_vel", "joint_target", "previous_clipped_action"]:
            raise ValueError("Unsupported proprioception contract")
        if contract["history_order"] != "oldest_first_repeat_initial_frame":
            raise ValueError("Unsupported image history convention")
        self.runtime, self.mapping = runtime, mapping
        self.history = deque(maxlen=contract["history_length"])
        if not self.history.maxlen or contract["image_shape"] != [1, 3 * self.history.maxlen, 48, 64]:
            raise ValueError("Unsupported image shape")
        if contract["image_preprocessing"] != "RGB_uint8_divided_by_255":
            raise ValueError("Unsupported RGB preprocessing")
        self.scale = np.asarray(contract["action_scale"], dtype=np.float64)
        if self.scale.shape != (6,) or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Expected six positive finite action scales")
        self.action = np.zeros(6)

    def infer(self, rgb: np.ndarray, position: np.ndarray, velocity: np.ndarray, target: np.ndarray) -> np.ndarray:
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected an RGB uint8 camera frame")
        # The nominal projection is a 4:3 image. Reject accidental widescreen stretching.
        if abs(rgb.shape[1] / rgb.shape[0] - 4 / 3) > 0.01:
            raise ValueError("Camera capture must have 4:3 aspect ratio")
        import cv2

        # Downsample before tensor conversion to keep the 120 Hz feedback budget available for the bus.
        resized = cv2.resize(rgb, (64, 48), interpolation=cv2.INTER_AREA)
        frame = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255
        if not self.history:
            self.history.extend([frame] * self.history.maxlen)
        else:
            self.history.append(frame)
        proprioception = np.concatenate(
            (
                np.clip(position, self.mapping.limits[:, 0], self.mapping.limits[:, 1]),
                np.clip(velocity, -12, 12),
                np.clip(target, -4, 4),
                self.action,
            )
        )
        if proprioception.shape != (24,) or not np.isfinite(proprioception).all():
            raise ValueError("Invalid proprioceptive observation")
        with torch.inference_mode():
            output = (
                self.runtime.run_policy(
                    {
                        "policy/proprioception": torch.from_numpy(proprioception).float().unsqueeze(0),
                        "policy/wrist_rgb": torch.cat(tuple(self.history), dim=1),
                    }
                )["policy/action"]
                .detach()
                .cpu()
                .numpy()
            )
        if output.shape != (1, 6) or not np.isfinite(output).all():
            raise ValueError("Policy returned invalid actions")
        self.action = output[0].clip(-1, 1).copy()
        return self.action

    def target(self, measured: np.ndarray, minimum_step: np.ndarray | None = None) -> np.ndarray:
        """Relative target; with ``minimum_step`` [rad], a clearly commanded offset is raised to at least that size."""
        offset = self.scale * self.action
        if minimum_step is not None:
            raise_step = (np.abs(self.action) > LOCK_MIN_ACTION) & (np.abs(offset) < minimum_step)
            offset = np.where(raise_step, np.sign(self.action) * minimum_step, offset)
        return np.clip(measured + offset, self.mapping.limits[:, 0], self.mapping.limits[:, 1])


class LatestCamera:
    """One latest frame; receipt timestamps do not estimate USB buffering/exposure age."""

    def __init__(self, device: str):
        import cv2

        # OpenCV reads a string such as "0" as a file path, so digit strings become device indices.
        source = int(device) if device.isdigit() else device
        if sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        elif sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        else:
            backend = cv2.CAP_ANY
        self.capture = cv2.VideoCapture(source, backend)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Cannot open camera {device} (backend {backend})")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_FPS, 30)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latest = None
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        import cv2

        while not self.stop.is_set():
            ok, bgr = self.capture.read()
            if not ok:
                self.error = RuntimeError("Camera capture failed")
                return
            self.latest = (time.monotonic(), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def frame(self):
        if self.error:
            raise self.error
        if self.latest is None:
            raise RuntimeError("Camera has not delivered a frame")
        stamp, rgb = self.latest
        if time.monotonic() - stamp > 0.1:
            raise RuntimeError("Camera receipt is stale by more than 100 ms")

        import cv2

        cv2.imshow("Camera", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)
        return rgb

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        self.capture.release()

        import cv2

        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="LEAPP YAML with adjacent contract.json")
    parser.add_argument("--joint-map", type=Path, required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--id", default="my_follower_arm")
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--hold-at-end",
        action="store_true",
        help="After normal duration expiry, hold measured pose with torque ON; errors/Ctrl+C still release torque",
    )
    parser.add_argument(
        "--trace", type=Path, help="Save joint/action trace and policy-resolution RGB frames to a new NPZ file"
    )
    parser.add_argument(
        "--start-pose", type=Path, help="JSON position (six radians) and tolerance_rad; checked before motion"
    )
    parser.add_argument(
        "--no-deadband",
        action="store_true",
        help="Disable servo deadband compensation (on by default with --execute; never active in a dry run)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be positive and finite")
    if args.hold_at_end and not args.execute:
        parser.error("--hold-at-end requires --execute")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        if args.trace.exists():
            parser.error("trace already exists; choose a new filename")
    map_data = json.loads(args.joint_map.read_text())
    mapping = JointMap(map_data)
    start_pose = json.loads(args.start_pose.read_text()) if args.start_pose else None
    if args.execute and not mapping.verified:
        parser.error("--execute requires a physically verified joint map")
    if args.execute and not map_data.get("calibration_sha256"):
        parser.error("--execute requires a joint map bound to the calibration file (calibration_sha256)")
    if args.execute and start_pose is None:
        parser.error("--execute requires --start-pose")
    from leapp import InferenceManager
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    torch.set_num_threads(1)
    contract = json.loads(args.bundle.with_name("contract.json").read_text())
    policy = VisualPolicy(
        InferenceManager(str(args.bundle.resolve())),
        contract,
        mapping,
    )
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, use_degrees=True))
    camera = LatestCamera(args.camera)
    elapsed_steps, missed, inference_ms = [], 0, []
    motors_configured = False
    completed = False
    trace_steps, trace_frames, trace_frame_times = [], [], []
    # A dry run never moves the arm, so lock detection would only escalate on stale targets.
    deadband = DeadbandCompensator(policy.scale) if args.execute and not args.no_deadband else None
    try:
        # Bus-only connect avoids configuring/torquing the arm in the default dry run.
        robot.bus.connect()
        if not robot.is_calibrated:
            raise RuntimeError("Robot calibration must already match its motors")
        if map_data.get("calibration_sha256"):
            actual_hash = hashlib.sha256(robot.calibration_fpath.read_bytes()).hexdigest()
            if actual_hash != map_data["calibration_sha256"]:
                raise RuntimeError("Calibration changed since this joint map was prepared; reverify the map")
        # Intersect authored limits with calibrated motor travel in the same units.
        for index, name in enumerate(JOINTS):
            calibration = robot.calibration[name]
            half_range = (calibration.range_max - calibration.range_min) * 180 / 4095
            native_limits = [0, 100] if name == "gripper" else [-half_range, half_range]
            physical = sorted(np.asarray(native_limits) * mapping.scale[index] + mapping.offset[index])
            mapping.limits[index, 0] = max(mapping.limits[index, 0], physical[0])
            mapping.limits[index, 1] = min(mapping.limits[index, 1], physical[1])
            if mapping.limits[index, 0] >= mapping.limits[index, 1]:
                raise ValueError(f"No common simulation/hardware travel for {name}")
        wait_until = time.monotonic() + 3
        while camera.latest is None and camera.error is None and time.monotonic() < wait_until:
            time.sleep(0.01)
        native = robot.bus.sync_read("Present_Position")
        previous = mapping.positions(native)
        target = previous.copy()
        if args.execute:
            mapping.require_in_limits(previous)
            if start_pose is not None:
                require_start_pose(previous, start_pose)
        policy.infer(camera.frame(), previous, np.zeros(6), target)
        if args.execute:
            motors_configured = True
            robot.bus.disable_torque()
            robot.bus.sync_write("Goal_Position", native)
            robot.configure()
        policy.history.clear()
        policy.action.fill(0)
        previous_time = time.monotonic()
        trace_start = previous_time
        end = previous_time + args.duration
        next_tick, next_policy = previous_time, previous_time
        while time.monotonic() < end:
            tick = time.monotonic()
            measured = mapping.positions(robot.bus.sync_read("Present_Position"))
            if args.execute:
                mapping.require_in_limits(measured)
            velocity = (measured - previous) / max(tick - previous_time, 1e-6)
            if tick >= next_policy:
                start = time.monotonic()
                if not args.execute:
                    target = mapping.positions(robot.bus.sync_read("Goal_Position"))
                policy.infer(camera.frame(), measured, velocity, target)
                if args.trace:
                    trace_frames.append(policy.history[-1].squeeze(0).permute(1, 2, 0).numpy().copy())
                    trace_frame_times.append(tick - trace_start)
                inference_ms.append(1000 * (time.monotonic() - start))
                next_policy += 1 / 30
                if next_policy <= tick:
                    next_policy = tick + 1 / 30
            if time.monotonic() - tick > 0.1:
                raise RuntimeError("Joint-feedback step exceeded 100 ms; refusing a stale command")
            if deadband is not None:
                deadband.update(tick - trace_start, measured, policy.action)
            target = policy.target(measured, None if deadband is None else deadband.minimum_step_rad())
            if args.execute:
                sent = robot.send_action(mapping.commands(target))
                target = mapping.positions({name: sent[f"{name}.pos"] for name in JOINTS})
            previous, previous_time = measured, tick
            if args.trace:
                trace_steps.append(np.concatenate(([tick - trace_start], measured, target, policy.action)))
            elapsed_steps.append(1000 * (time.monotonic() - tick))
            next_tick += 1 / 120
            remaining = next_tick - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            else:
                missed += 1
                next_tick = time.monotonic()
        completed = True
    finally:
        try:
            camera.close()
        finally:
            try:
                if robot.bus.is_connected:
                    if motors_configured:
                        finish_motor_control(robot, hold=completed and args.hold_at_end)
                        if completed and args.hold_at_end:
                            print("Diagnostic stop: motors remain ON, holding measured pose; serial port released.")
                    else:
                        robot.bus.disconnect(disable_torque=False)
            finally:
                if args.trace:
                    # Keep compression and disk writes outside the motor-control loop.
                    with args.trace.open("xb") as trace_file:
                        np.savez_compressed(
                            trace_file,
                            steps=np.asarray(trace_steps).reshape(-1, 19),
                            columns=np.asarray(
                                ["time_s"]
                                + [
                                    f"{kind}/{joint}"
                                    for kind in ("measured_rad", "target_rad", "action")
                                    for joint in JOINTS
                                ]
                            ),
                            rgb=np.asarray(trace_frames, dtype=np.float32),
                            frame_time_s=np.asarray(trace_frame_times),
                            metadata=json.dumps(
                                {
                                    "mode": "execute" if args.execute else "read_only",
                                    "bundle": str(args.bundle.resolve()),
                                    "joint_map": map_data,
                                    "effective_limits": mapping.limits.tolist(),
                                    "action_scale": policy.scale.tolist(),
                                    "deadband_events": [] if deadband is None else deadband.events,
                                }
                            ),
                        )
                    print(f"Rollout trace: {args.trace}")
    print(
        json.dumps(
            {
                "mode": "execute" if args.execute else "read_only",
                "control_steps": len(elapsed_steps),
                "missed_120hz_deadlines": missed,
                "control_work_ms_p50_p95": np.percentile(elapsed_steps, [50, 95]).tolist(),
                "inference_ms_p50_p95": np.percentile(inference_ms, [50, 95]).tolist(),
                "deadband_deg": None
                if deadband is None
                else dict(zip(JOINTS, deadband.deadband.tolist(), strict=True)),
                "deadband_unsuccessful": (
                    None if deadband is None else [e["joint"] for e in deadband.events if "UNSUCCESSFUL" in e["event"]]
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
