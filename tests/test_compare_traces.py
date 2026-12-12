"""Offline checks of the sim/real trace comparison (scripts/compare_traces.py) on synthetic traces."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

_SPEC = importlib.util.spec_from_file_location(
    "compare_traces", Path(__file__).resolve().parents[1] / "scripts" / "compare_traces.py"
)
ct = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ct  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(ct)

DEPLOY_COLUMNS = ["time_s"] + [f"{k}/{j}" for k in ("measured_rad", "target_rad", "action") for j in ct.JOINTS]
SCALE = np.array([0.033, 0.12, 0.07, 0.033, 0.033, 0.02])


def write(path, steps, columns, rgb, frame_time, metadata, proprioception=None):
    extra = {} if proprioception is None else {"proprioception": proprioception}
    np.savez_compressed(
        path,
        steps=steps,
        columns=np.asarray(columns),
        rgb=rgb.astype(np.float32),
        frame_time_s=frame_time,
        metadata=json.dumps(metadata),
        **extra,
    )
    return path


def fake_deploy_rollout(rng, ticks=40, rows_per_tick=4):
    """Rows and policy inputs following deploy.py's loop: infer on policy ticks, relative target every row."""
    t, measured, target, action = 0.0, np.zeros(6), np.zeros(6), np.zeros(6)
    previous, previous_t = measured.copy(), -1e-3
    rows, frames, frame_times, inputs = [], [], [], []
    for row in range(ticks * rows_per_tick):
        t += 1 / 120 + rng.uniform(0, 2e-3)
        measured = measured + rng.normal(0, 0.002, 6)
        velocity = (measured - previous) / (t - previous_t)
        if row % rows_per_tick == 0:
            inputs.append(np.concatenate((measured, np.clip(velocity, -12, 12), target, action)))
            action = np.tanh(rng.normal(0, 1, 6))
            frames.append(rng.uniform(0, 1, (48, 64, 3)))
            frame_times.append(t)
        target = measured + SCALE * action
        rows.append(np.concatenate(([t], measured, target, action)))
        previous, previous_t = measured, t
    return np.asarray(rows), np.asarray(frames), np.asarray(frame_times), np.asarray(inputs)


def test_real_ticks_and_proprio_match_deploy_inputs(tmp_path):
    rows, frames, frame_times, inputs = fake_deploy_rollout(np.random.default_rng(0))
    path = write(tmp_path / "real.npz", rows, DEPLOY_COLUMNS, frames, frame_times, {"mode": "execute"})
    trace = ct.load_trace(path, "real")
    assert np.array_equal(trace.ticks, np.arange(0, len(rows), 4))
    proprio, how = ct.reconstruct_proprio(trace)
    assert how == "deploy_reconstruction"
    # Tick 0 depends on deploy's pre-loop read, which the trace does not hold; every later tick must be exact.
    np.testing.assert_allclose(proprio[1:], inputs[1:], atol=1e-9)
    assert np.all(proprio[0, 18:] == 0)


def test_sim_trace_extra_columns_and_logged_proprio(tmp_path):
    rng = np.random.default_rng(1)
    columns = DEPLOY_COLUMNS + ["milestone/grasped", "milestone/lifted", "pad_cap_dist_m"]
    steps = rng.normal(0, 0.1, (30, len(columns)))
    steps[:, 0] = np.arange(30) / 30
    steps[:, 19] = np.arange(30) >= 10  # grasped from tick 10
    steps[:, 20] = np.arange(30) >= 20  # lifted from tick 20
    logged = rng.normal(0, 1, (30, 24)).astype(np.float32)
    path = write(
        tmp_path / "sim.npz",
        steps,
        columns,
        rng.uniform(0, 1, (30, 48, 64, 3)),
        steps[:, 0],
        {"mode": "sim_play"},
        logged,
    )
    trace = ct.load_trace(path, "sim")
    assert np.array_equal(trace.ticks, np.arange(30))
    np.testing.assert_array_equal(trace.block("action"), steps[:, 13:19])
    proprio, how = ct.reconstruct_proprio(trace)
    assert how == "logged" and np.allclose(proprio, logged)
    times = ct.milestone_times(trace)
    assert times == pytest.approx({"grasped": 10 / 30, "lifted": 20 / 30})


def test_column_count_mismatch_is_rejected(tmp_path):
    steps = np.zeros((3, 20))
    path = write(
        tmp_path / "bad.npz", steps, DEPLOY_COLUMNS, np.zeros((3, 48, 64, 3)), np.zeros(3), {"mode": "sim_play"}
    )
    with pytest.raises(ValueError, match="column"):
        ct.load_trace(path, "bad")


def test_stall_detected_only_when_frozen_under_command(tmp_path):
    n = 60
    steps = np.zeros((n, 19))
    steps[:, 0] = np.arange(n) / 30
    moving = np.linspace(0, 0.5, n)
    steps[:30, 1] = moving[:30]  # moves for 1 s, then freezes
    steps[30:, 1] = moving[29]
    steps[:, 13] = 0.6  # constant command
    path = write(tmp_path / "s.npz", steps, DEPLOY_COLUMNS, np.zeros((n, 48, 64, 3)), steps[:, 0], {"mode": "sim_play"})
    trace = ct.load_trace(path, "s")
    stall = ct.stall_mask(trace)
    assert not stall[:29].any() and stall[30:].all()
    # Frozen but not commanded: not a stall.
    trace.table["action/shoulder_pan"] = np.zeros(n)
    assert not ct.stall_mask(trace).any()


def test_image_history_is_oldest_first_and_repeats_first_frame():
    frames = np.stack([np.full((48, 64, 3), value, np.float32) for value in (0.1, 0.2, 0.3)])
    history = ct.image_history(frames)
    assert history.shape == (3, 6, 48, 64)
    assert np.allclose(history[0, :3], 0.1) and np.allclose(history[0, 3:], 0.1)
    assert np.allclose(history[2, :3], 0.2) and np.allclose(history[2, 3:], 0.3)


def test_vial_mask_finds_a_bright_blob_and_ignores_the_jaw_rows():
    pytest.importorskip("matplotlib")
    frames = np.full((2, 48, 64, 3), 0.25, np.float32)
    frames[0, 10:20, 40:50] = 0.9  # vial, upper right
    frames[1, 44:48, 0:10] = 0.9  # fingertip in the excluded bottom rows
    stats = ct.vial_stats(frames)
    assert stats["area"][0] == pytest.approx(100 / (48 * 64))
    assert stats["cx"][0] == pytest.approx(44.5 / 63) and stats["cy"][0] == pytest.approx(14.5 / 47)
    assert stats["area"][1] == 0 and np.isnan(stats["cx"][1])


def test_pose_match_weights_the_gripper_less():
    reference = np.array([[0.0, 0, 0, 0, 0, 0.0], [0.05, 0, 0, 0, 0, 0.0]])
    source = np.array([[0.0, 0, 0, 0, 0, 0.1]])  # 0.1 rad gripper difference vs 0.05 rad arm difference
    index, _ = ct.pose_match(source, reference)
    assert index[0] == 0
