"""Check a deploy.py --trace .npz against the step-2 sim2real conditions.

Usage:  uv run --no-project --with numpy python scripts/check_trace.py real.npz

Checks (see the debugging plan, step 2):
  1. Loop rate:  effective rate >= 115 Hz, p99 tick <= 12 ms, no tick > 100 ms.
  2. Gripper:    while the policy commands closing, the target stays at least
                 MIN_GAP_DEG beyond the measured angle once the jaw has stalled
                 (a smaller gap means the relative target is inside the servo
                 deadband and cannot produce grip force).
  3. Velocity:   std of the 120 Hz finite-difference joint velocity at rest is
                 within 2x of the sim observation noise (0.02 rad/s).
Exits non-zero if any check fails. Informational stats are printed either way.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MIN_RATE_HZ = 115.0
MAX_P99_MS = 12.0
ABORT_MS = 100.0
MIN_GAP_DEG = 3.0
SIM_VEL_NOISE = 0.02  # rad/s, camera_env_cfg.py joint_vel noise
CLOSE_ACTION = -0.2  # gripper action below this counts as "closing"
CLOSE_MIN_S = 0.3  # closing must persist this long to count as a grasp attempt
STALL_WINDOW_S = 0.25
STALL_MOVE_RAD = np.deg2rad(0.5)
REST_WINDOW_S = 0.5
REST_RANGE_RAD = 0.01


def load(path: str) -> tuple[dict[str, np.ndarray], dict]:
    data = np.load(path, allow_pickle=False)
    columns = [str(name) for name in data["columns"]]
    steps = data["steps"]
    table = {name: steps[:, i] for i, name in enumerate(columns)}
    return table, json.loads(str(data["metadata"]))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive-start, exclusive-end index pairs of True runs."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def check_rate(t: np.ndarray) -> tuple[bool, dict]:
    dt_ms = np.diff(t) * 1e3
    stats = {
        "steps": int(t.size),
        "duration_s": float(t[-1] - t[0]),
        "effective_hz": float(1e3 / np.median(dt_ms)),
        "median_ms": float(np.median(dt_ms)),
        "p99_ms": float(np.percentile(dt_ms, 99)),
        "max_ms": float(dt_ms.max()),
        "ticks_over_100ms": int((dt_ms > ABORT_MS).sum()),
    }
    ok = stats["effective_hz"] >= MIN_RATE_HZ and stats["p99_ms"] <= MAX_P99_MS and stats["ticks_over_100ms"] == 0
    return ok, stats


def check_gripper(table: dict[str, np.ndarray]) -> tuple[bool, dict]:
    t = table["time_s"]
    rate = (t.size - 1) / (t[-1] - t[0])
    measured = table["measured_rad/gripper"]
    target = table["target_rad/gripper"]
    action = table["action/gripper"]

    min_len = int(CLOSE_MIN_S * rate)
    window = max(1, int(STALL_WINDOW_S * rate))
    attempts = []
    for start, end in runs(action < CLOSE_ACTION):
        if end - start < min_len:
            continue
        # Stalled samples: measured angle moved < 0.5 deg over the next window.
        idx = np.arange(start, end - window)
        stalled = idx[np.abs(measured[idx + window] - measured[idx]) < STALL_MOVE_RAD]
        gap_deg = np.rad2deg(measured - target)  # positive: target is further closed
        attempts.append(
            {
                "t_start_s": float(t[start] - t[0]),
                "duration_s": float(t[end - 1] - t[start]),
                "mean_action": float(action[start:end].mean()),
                "measured_deg_start_end": [float(np.rad2deg(measured[start])), float(np.rad2deg(measured[end - 1]))],
                "stalled_samples": int(stalled.size),
                "median_gap_deg_at_stall": float(np.median(gap_deg[stalled])) if stalled.size else None,
            }
        )
    stalled_attempts = [a for a in attempts if a["median_gap_deg_at_stall"] is not None]
    ok = bool(stalled_attempts) and all(a["median_gap_deg_at_stall"] >= MIN_GAP_DEG for a in stalled_attempts)
    stats = {
        "gripper_measured_deg_range": [float(np.rad2deg(measured.min())), float(np.rad2deg(measured.max()))],
        "closing_attempts": attempts,
        "note": None if stalled_attempts else "no closing attempt with a stalled jaw found; nothing to verify",
    }
    return ok, stats


def check_velocity(table: dict[str, np.ndarray]) -> tuple[bool, dict]:
    t = table["time_s"]
    rate = (t.size - 1) / (t[-1] - t[0])
    block = max(2, int(REST_WINDOW_S * rate))
    q = np.stack([table[f"measured_rad/{j}"] for j in JOINTS], axis=1)
    vel = np.diff(q, axis=0) / np.diff(t)[:, None]

    rest_vel = []
    for start in range(0, vel.shape[0] - block, block):
        seg = q[start : start + block + 1]
        if np.all(seg.max(axis=0) - seg.min(axis=0) < REST_RANGE_RAD):
            rest_vel.append(vel[start : start + block])
    if not rest_vel:
        return False, {"note": "no 0.5 s rest window found (all joints within 0.01 rad); cannot judge velocity noise"}
    std = np.concatenate(rest_vel).std(axis=0)
    limit = 2 * SIM_VEL_NOISE
    stats = {
        "rest_windows": len(rest_vel),
        "rest_vel_std_rad_s": {j: float(s) for j, s in zip(JOINTS, std)},
        "limit_rad_s": limit,
        "encoder_tick_rad_s_at_rate": float(np.deg2rad(360 / 4096) * rate),
    }
    return bool(np.all(std <= limit)), stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", help="npz written by deploy.py --trace")
    args = parser.parse_args()

    table, meta = load(args.trace)
    print(f"mode={meta['mode']}  action_scale={meta['action_scale']}")
    if meta["mode"] != "execute":
        print("WARNING: read-only trace; targets are stale and these checks are not meaningful.")

    failed = False
    for name, check in (
        ("loop rate", lambda: check_rate(table["time_s"])),
        ("gripper closing", lambda: check_gripper(table)),
        ("joint velocity at rest", lambda: check_velocity(table)),
    ):
        ok, stats = check()
        failed |= not ok
        print(f"\n[{'PASS' if ok else 'FAIL'}] {name}")
        print(json.dumps(stats, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
