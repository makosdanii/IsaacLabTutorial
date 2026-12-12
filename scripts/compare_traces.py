"""Compare a real (deploy.py --trace) and a sim (utils/trace.py) rollout against milestones and the wrist RGB.

Usage:
    uv run --no-project --with numpy --with matplotlib --with torch==2.10.0 python scripts/compare_traces.py \\
        --real real_trace.npz --sim sim_trace.npz \\
        --bundle /path/to/bundle_dir_with_visual_actor.pt --out outputs/trace_compare

Writes to --out:
  timeline.png       joints (measured solid, target dashed), gripper action, pad-to-cap distance; sim milestone
                     bands and real stall bands
  filmstrip.png      sim and real policy frames at the same times, captioned with milestone/stall and gripper action
  pose_matched.png   real frames next to the sim frame with the nearest joint pose
  image_stats.png    brightness, channel means, vial (bright, unsaturated pixels) area and centroid over time
  swap.png           counterfactual re-inference: the policy on swapped images/proprioception (needs --bundle)
  saliency.png       |d gripper action / d image| at key frames (needs --bundle)
  summary.json       numbers behind the figures

Both traces are compared at the 30 Hz policy ticks. Real 120 Hz rows are reduced to the rows where the policy ran
(the rows whose time equals a frame time). The re-inference runs open loop: it feeds logged observations and does
not simulate how the robot would have moved under the new actions.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MILESTONES = ("grasped", "lifted", "released", "success", "missed")
MILESTONE_COLORS = {
    "grasped": "#9ecae1",
    "lifted": "#a1d99b",
    "released": "#fdd0a2",
    "success": "#bcbddc",
    "missed": "#fcbba1",
}
POLICY_HZ = 30.0
STALL_WINDOW_S = 0.5
STALL_RANGE_DEG = 0.1
STALL_MIN_ACTION = 0.2
POSE_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.3])
# The vial is white/light grey in both renders and on the real desk: bright, unsaturated pixels. The bottom rows hold
# the light-grey fingertips, so they are excluded (the vial is still caught once it fills the view between the jaws).
VIAL_MIN_VAL = 0.55
VIAL_MAX_SAT = 0.25
VIAL_IGNORE_BOTTOM = 0.2


@dataclass
class Trace:
    name: str
    table: dict[str, np.ndarray]
    rgb: np.ndarray  # [F, 48, 64, 3] float in [0, 1], the newest policy frame at each tick
    frame_time: np.ndarray  # [F]
    meta: dict
    proprio: np.ndarray | None = None  # [F, 24] exact policy proprioception (sim recorder only)
    ticks: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # row index of each frame

    @property
    def time(self) -> np.ndarray:
        return self.table["time_s"] - self.table["time_s"][0]

    def block(self, kind: str) -> np.ndarray:
        """[rows, 6] array of measured_rad / target_rad / action columns."""
        return np.stack([self.table[f"{kind}/{joint}"] for joint in JOINTS], axis=1)

    def has(self, column: str) -> bool:
        return column in self.table

    @property
    def tick_time(self) -> np.ndarray:
        return self.time[self.ticks]


def load_trace(path: str | Path, name: str) -> Trace:
    """Load a trace by column name, so recorder versions with extra columns read the same way."""
    data = np.load(path, allow_pickle=False)
    columns = [str(column) for column in data["columns"]]
    steps = data["steps"]
    if steps.shape[1] != len(columns):
        raise ValueError(f"{path}: {steps.shape[1]} step columns but {len(columns)} column names")
    trace = Trace(
        name=name,
        table={column: steps[:, i] for i, column in enumerate(columns)},
        rgb=data["rgb"].astype(np.float32),
        frame_time=data["frame_time_s"].astype(np.float64),
        meta=json.loads(str(data["metadata"])),
        proprio=data["proprioception"].astype(np.float32) if "proprioception" in data.files else None,
    )
    trace.ticks = policy_ticks(trace)
    return trace


def policy_ticks(trace: Trace) -> np.ndarray:
    """Row index at which each frame was used by the policy.

    deploy.py stamps the frame and the row of the same control tick with the same time; the sim recorder writes one
    row per frame. Frames without a row (the deploy trace is cut mid-tick) are dropped by the caller via ``ticks``.
    """
    if trace.meta.get("mode") == "sim_play" and len(trace.frame_time) == len(trace.table["time_s"]):
        return np.arange(len(trace.frame_time))
    raw_time = trace.table["time_s"]
    index = np.clip(np.searchsorted(raw_time, trace.frame_time), 0, len(raw_time) - 1)
    previous = np.clip(index - 1, 0, len(raw_time) - 1)
    pick_previous = np.abs(raw_time[previous] - trace.frame_time) < np.abs(raw_time[index] - trace.frame_time)
    index = np.where(pick_previous, previous, index)
    error = np.abs(raw_time[index] - trace.frame_time)
    if np.any(error > 1e-6):
        raise ValueError(f"{trace.name}: {int((error > 1e-6).sum())} frames have no row at the same time")
    return index


def image_history(frames: np.ndarray) -> np.ndarray:
    """[F, 6, 48, 64] oldest-first 2-frame history, repeating the first frame (deploy contract)."""
    channel_first = np.transpose(frames, (0, 3, 1, 2))
    previous = np.concatenate((channel_first[:1], channel_first[:-1]), axis=0)
    return np.concatenate((previous, channel_first), axis=1).astype(np.float32)


def reconstruct_proprio(trace: Trace, limits: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """[F, 24] proprioception the policy saw at each tick, and how it was obtained.

    Real (deploy.py): joint_pos = measured at the tick, joint_vel = finite difference to the previous 120 Hz row,
    joint_target = target sent on the previous row, previous action = action on the previous row (zeros on the first
    tick, when the loop starts from a cleared policy). Sim: the logged observation when the recorder saved it,
    otherwise an approximation from 30 Hz rows (no noise, no encoder bias, finite-difference velocity).
    """
    if trace.proprio is not None:
        return trace.proprio.astype(np.float64), "logged"
    measured, target, action = trace.block("measured_rad"), trace.block("target_rad"), trace.block("action")
    time = trace.table["time_s"]
    rows = trace.ticks
    previous = np.maximum(rows - 1, 0)
    dt = np.maximum(time[rows] - time[previous], 1e-6)
    velocity = np.where((rows > 0)[:, None], (measured[rows] - measured[previous]) / dt[:, None], 0.0)
    prev_target = np.where((rows > 0)[:, None], target[previous], measured[rows])
    prev_action = np.where((rows > 0)[:, None], action[previous], 0.0)
    position = measured[rows]
    if limits is not None:
        position = np.clip(position, limits[:, 0], limits[:, 1])
    proprio = np.concatenate((position, np.clip(velocity, -12, 12), np.clip(prev_target, -4, 4), prev_action), axis=1)
    how = "deploy_reconstruction" if trace.meta.get("mode") != "sim_play" else "approximate_from_rows"
    return proprio, how


def stall_mask(trace: Trace) -> np.ndarray:
    """Per tick: every joint moved < STALL_RANGE_DEG over the last STALL_WINDOW_S while an |action| > threshold."""
    measured = np.rad2deg(trace.block("measured_rad")[trace.ticks])
    action = trace.block("action")[trace.ticks]
    window = max(2, int(round(STALL_WINDOW_S * POLICY_HZ)))
    stalled = np.zeros(len(trace.ticks), dtype=bool)
    for i in range(window - 1, len(trace.ticks)):
        segment = measured[i - window + 1 : i + 1]
        still = np.all(segment.max(axis=0) - segment.min(axis=0) < STALL_RANGE_DEG)
        stalled[i] = still and np.abs(action[i]).max() > STALL_MIN_ACTION
    # Mark the whole window that proved the stall, not just its end.
    marked = stalled.copy()
    for i in np.flatnonzero(stalled):
        marked[i - window + 1 : i + 1] = True
    return marked


def intervals(mask: np.ndarray, time: np.ndarray) -> list[tuple[float, float]]:
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return [(float(time[s]), float(time[e])) for s, e in zip(starts, ends, strict=True)]


def milestone_times(trace: Trace) -> dict[str, float | None]:
    """First tick time each latched milestone is set (None if never, or if the trace lacks the column)."""
    out = {}
    for name in MILESTONES:
        column = f"milestone/{name}"
        if not trace.has(column):
            continue
        flags = trace.table[column][trace.ticks] > 0.5
        out[name] = float(trace.tick_time[np.argmax(flags)]) if flags.any() else None
    return out


def vial_stats(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Per frame: vial-pixel area fraction and centroid (x, y in [0, 1]; NaN when none)."""
    from matplotlib.colors import rgb_to_hsv

    hsv = rgb_to_hsv(np.clip(frames, 0, 1))
    mask = (hsv[..., 2] >= VIAL_MIN_VAL) & (hsv[..., 1] <= VIAL_MAX_SAT)
    height, width = frames.shape[1:3]
    mask[:, int(round(height * (1 - VIAL_IGNORE_BOTTOM))) :] = False
    ys, xs = np.mgrid[0:height, 0:width]
    area = mask.mean(axis=(1, 2))
    count = mask.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = (mask * xs).sum(axis=(1, 2)) / count / (width - 1)
        cy = (mask * ys).sum(axis=(1, 2)) / count / (height - 1)
    return {"area": area, "cx": np.where(count > 0, cx, np.nan), "cy": np.where(count > 0, cy, np.nan), "mask": mask}


def pose_match(source: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row of ``source`` [N, 6] the index of the nearest ``reference`` row, and the weighted distance [deg]."""
    diff = (source[:, None, :] - reference[None, :, :]) * POSE_WEIGHTS
    distance = np.rad2deg(np.linalg.norm(diff, axis=-1))
    index = distance.argmin(axis=1)
    return index, distance[np.arange(len(source)), index]


def load_policy(bundle: Path):
    import torch

    path = bundle / "visual_actor.pt" if bundle.is_dir() else bundle
    model = torch.jit.load(str(path), map_location="cpu")
    model.eval()
    return model


def run_policy(model, proprio: np.ndarray, history: np.ndarray) -> np.ndarray:
    import torch

    with torch.inference_mode():
        out = model(torch.from_numpy(proprio).float(), torch.from_numpy(history).float())
    return out.numpy().clip(-1, 1)


def phase_stats(action: np.ndarray, time: np.ndarray, phases: dict[str, tuple[float, float]]) -> dict:
    out = {}
    for name, (lo, hi) in phases.items():
        mask = (time >= lo) & (time <= hi)
        if not mask.any():
            continue
        out[name] = {
            "mean": action[mask].mean(axis=0).round(3).tolist(),
            "std": action[mask].std(axis=0).round(3).tolist(),
            "saturated_frac": (np.abs(action[mask]) > 0.95).mean(axis=0).round(3).tolist(),
            "gripper_opening_frac": float((action[mask, 5] > 0).mean().round(3)),
        }
    return out


# ----------------------------------------------------------------------------------------------------------- figures


def _bands(ax, sim: Trace, stall: list[tuple[float, float]]):
    for name in MILESTONES:
        column = f"milestone/{name}"
        if sim.has(column):
            for lo, hi in intervals(sim.table[column][sim.ticks] > 0.5, sim.tick_time):
                ax.axvspan(lo, hi + 1 / POLICY_HZ, color=MILESTONE_COLORS[name], alpha=0.35, lw=0)
    for lo, hi in stall:
        ax.axvspan(lo, hi, facecolor="none", edgecolor="#d62728", hatch="//", alpha=0.5, lw=0)


def plot_timeline(real: Trace, sim: Trace, stall: list[tuple[float, float]], out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    has_dist = sim.has("pad_cap_dist_m")
    rows = len(JOINTS) + 1 + int(has_dist)
    fig, axes = plt.subplots(rows, 1, figsize=(13, 2.0 * rows), sharex=True)
    for i, joint in enumerate(JOINTS):
        ax = axes[i]
        _bands(ax, sim, stall)
        for trace, color in ((sim, "#1f77b4"), (real, "#ff7f0e")):
            ax.plot(trace.time, np.rad2deg(trace.block("measured_rad")[:, i]), color=color, lw=1.4, label=trace.name)
            ax.plot(trace.time, np.rad2deg(trace.block("target_rad")[:, i]), color=color, lw=0.8, ls="--")
        ax.set_ylabel(f"{joint}\n[deg]")
    ax = axes[len(JOINTS)]
    _bands(ax, sim, stall)
    ax.plot(sim.tick_time, sim.block("action")[sim.ticks, 5], color="#1f77b4", lw=1.2)
    ax.plot(real.tick_time, real.block("action")[real.ticks, 5], color="#ff7f0e", lw=1.2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("gripper action\n(+ open)")
    if has_dist:
        ax = axes[-1]
        _bands(ax, sim, stall)
        ax.plot(sim.tick_time, 100 * sim.table["pad_cap_dist_m"][sim.ticks], color="#1f77b4")
        ax.set_ylabel("sim pad–cap\n[cm]")
    axes[-1].set_xlabel("time [s]")
    handles = [
        plt.Line2D([], [], color="#1f77b4", label=sim.name),
        plt.Line2D([], [], color="#ff7f0e", label=real.name),
        plt.Line2D([], [], color="gray", ls="--", label="target"),
        Patch(facecolor="none", edgecolor="#d62728", hatch="//", label="real stall"),
    ] + [
        Patch(color=MILESTONE_COLORS[m], alpha=0.35, label=f"sim {m}") for m in MILESTONES if sim.has(f"milestone/{m}")
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "timeline.png", dpi=110)
    plt.close(fig)


def _milestone_label(trace: Trace, tick: int) -> str:
    latched = [
        m for m in MILESTONES if trace.has(f"milestone/{m}") and trace.table[f"milestone/{m}"][trace.ticks[tick]] > 0.5
    ]
    return latched[-1] if latched else ("approach" if trace.has("milestone/grasped") else "")


def plot_filmstrip(real: Trace, sim: Trace, real_stall: np.ndarray, out: Path, count: int = 12):
    import matplotlib.pyplot as plt

    end = max(real.tick_time[-1], sim.tick_time[-1])
    times = np.linspace(0, end, count)
    fig, axes = plt.subplots(2, count, figsize=(1.6 * count, 3.6))
    for col, t in enumerate(times):
        for row, trace in enumerate((sim, real)):
            ax = axes[row, col]
            ax.axis("off")
            if t > trace.tick_time[-1] + 1 / POLICY_HZ:
                continue
            k = int(np.argmin(np.abs(trace.tick_time - t)))
            ax.imshow(np.clip(trace.rgb[k], 0, 1))
            grip = trace.block("action")[trace.ticks[k], 5]
            tag = _milestone_label(trace, k) if trace is sim else ("STALL" if real_stall[k] else "")
            ax.set_title(
                f"{trace.tick_time[k]:.1f}s {tag}\ngrip {grip:+.2f}",
                fontsize=7,
                color="#d62728" if tag == "STALL" else "k",
            )
        axes[0, 0].text(-0.1, 0.5, sim.name, transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
        axes[1, 0].text(-0.1, 0.5, real.name, transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    fig.savefig(out / "filmstrip.png", dpi=120)
    plt.close(fig)


def plot_pose_matched(real: Trace, sim: Trace, match: np.ndarray, distance: np.ndarray, out: Path, count: int = 10):
    import matplotlib.pyplot as plt

    picks = np.linspace(0, len(real.ticks) - 1, count).astype(int)
    fig, axes = plt.subplots(2, count, figsize=(1.6 * count, 3.8))
    for col, k in enumerate(picks):
        axes[0, col].imshow(np.clip(real.rgb[k], 0, 1))
        axes[0, col].set_title(f"real {real.tick_time[k]:.1f}s", fontsize=7)
        axes[1, col].imshow(np.clip(sim.rgb[match[k]], 0, 1))
        axes[1, col].set_title(f"sim {sim.tick_time[match[k]]:.1f}s\nΔpose {distance[k]:.1f}°", fontsize=7)
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    fig.suptitle("Real frame (top) vs sim frame at the nearest joint pose (bottom)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "pose_matched.png", dpi=120)
    plt.close(fig)


def plot_image_stats(real: Trace, sim: Trace, vial: dict, stall: list, out: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for trace, color in ((sim, "#1f77b4"), (real, "#ff7f0e")):
        frames = trace.rgb
        axes[0].plot(trace.tick_time, frames.mean(axis=(1, 2, 3)), color=color, label=f"{trace.name} brightness")
        for c, style in zip(range(3), (":", "-.", "--"), strict=True):
            axes[0].plot(trace.tick_time, frames[..., c].mean(axis=(1, 2)), color=color, ls=style, lw=0.7)
        axes[1].plot(trace.tick_time, 100 * vial[trace.name]["area"], color=color)
        axes[2].plot(trace.tick_time, vial[trace.name]["cx"], color=color)
        axes[3].plot(trace.tick_time, vial[trace.name]["cy"], color=color)
    for ax in axes:
        _bands(ax, sim, stall)
    axes[0].set_ylabel("mean RGB\n(R : G -. B --)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("vial pixels\narea [%]")
    axes[2].set_ylabel("vial centroid x\n(0 left, 1 right)")
    axes[3].set_ylabel("vial centroid y\n(0 top, 1 bottom)")
    axes[3].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "image_stats.png", dpi=110)
    plt.close(fig)


def plot_swap(runs: dict, real: Trace, sim: Trace, stall: list, out: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="row")
    layout = {
        0: (
            sim,
            [
                ("logged", sim.block("action")[sim.ticks], "k", "-"),
                ("b", None, "#1f77b4", "--"),
                ("c", None, "#d62728", "-"),
            ],
        ),
        1: (
            real,
            [
                ("logged", real.block("action")[real.ticks], "k", "-"),
                ("a", None, "#ff7f0e", "--"),
                ("d", None, "#2ca02c", "-"),
                ("e", None, "#9467bd", ":"),
            ],
        ),
    }
    for row, (trace, lines) in layout.items():
        for col, joint in ((0, 5), (1, 1)):
            ax = axes[row, col]
            _bands(ax, sim, stall if trace is real else [])
            for key, values, color, style in lines:
                if values is None:
                    if key not in runs:
                        continue
                    values, label = runs[key]["actions"], f"({key}) {runs[key]['label']}"
                else:
                    label = f"logged {trace.name}"
                ax.plot(trace.tick_time, values[:, joint], color=color, ls=style, lw=1.2, label=label)
            ax.axhline(0, color="k", lw=0.4)
            ax.set_title(f"{trace.name} states: {JOINTS[joint]} action", fontsize=9)
            ax.legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out / "swap.png", dpi=110)
    plt.close(fig)


def plot_saliency(model, items: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], out: Path):
    """items: (title, proprio[24], history[6,48,64], rgb[48,64,3])."""
    import matplotlib.pyplot as plt
    import torch

    fig, axes = plt.subplots(2, len(items), figsize=(2.6 * len(items), 4.4), squeeze=False)
    for col, (title, proprio, history, rgb) in enumerate(items):
        image = torch.from_numpy(history[None]).float().requires_grad_(True)
        action = model(torch.from_numpy(proprio[None]).float(), image)
        action[0, 5].backward()
        grad = image.grad[0, 3:].abs().sum(0).numpy()  # newest frame only
        axes[0, col].imshow(np.clip(rgb, 0, 1))
        axes[0, col].set_title(f"{title}\ngrip {float(action[0, 5].clamp(-1, 1)):+.2f}", fontsize=8)
        axes[1, col].imshow(np.clip(rgb, 0, 1))
        axes[1, col].imshow(grad / (grad.max() + 1e-12), cmap="inferno", alpha=0.65)
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    fig.suptitle("|d gripper action / d newest frame| (bright = pixels that move the gripper command)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "saliency.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ main


def analyse(real: Trace, sim: Trace, bundle: Path | None, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    limits = np.asarray(real.meta["effective_limits"]) if "effective_limits" in real.meta else None
    stall = stall_mask(real)
    stall_iv = intervals(stall, real.tick_time)
    sim_stall_iv = intervals(stall_mask(sim), sim.tick_time)
    milestones = milestone_times(sim)
    if not milestones:
        print("WARNING: sim trace has no milestone columns; re-record it with utils/trace.py for milestone bands.")

    vial = {trace.name: vial_stats(trace.rgb) for trace in (real, sim)}
    real_q = real.block("measured_rad")[real.ticks]
    sim_q = sim.block("measured_rad")[sim.ticks]
    real_to_sim, real_to_sim_dist = pose_match(real_q, sim_q)
    sim_to_real, sim_to_real_dist = pose_match(sim_q, real_q)

    stall_onset = stall_iv[0][0] if stall_iv else None
    real_phases = {"0-2s": (0.0, 2.0)}
    if stall_onset is not None:
        real_phases["2s-stall"] = (2.0, stall_onset)
        real_phases["stall"] = (stall_onset, float(real.tick_time[-1]))
    else:
        real_phases["2s-end"] = (2.0, float(real.tick_time[-1]))
    sim_phases = {"0-2s": (0.0, 2.0), "2s-end": (2.0, float(sim.tick_time[-1]))}
    done = [(name, t) for name, t in milestones.items() if t is not None]
    if done:
        sim_phases = {"approach": (0.0, done[0][1])}
        for (name, t), following in zip(done, done[1:] + [("end", float(sim.tick_time[-1]))], strict=True):
            sim_phases[name] = (t, following[1])

    summary = {
        "real": {
            "duration_s": float(real.tick_time[-1]),
            "policy_ticks": int(len(real.ticks)),
            "row_rate_hz": float((len(real.time) - 1) / real.time[-1]),
            "stall_intervals_s": stall_iv,
            "stall_onset_s": stall_onset,
            "target_minus_measured_deg_at_stall": (
                np.rad2deg(real.block("target_rad")[real.ticks][stall] - real_q[stall]).mean(axis=0).round(2).tolist()
                if stall.any()
                else None
            ),
            "action_by_phase": phase_stats(real.block("action")[real.ticks], real.tick_time, real_phases),
        },
        "sim": {
            "duration_s": float(sim.tick_time[-1]),
            "policy_ticks": int(len(sim.ticks)),
            "milestone_times_s": milestones,
            "episode_end": sim.meta.get("episode_end"),
            "stall_intervals_s": sim_stall_iv,
            "action_by_phase": phase_stats(sim.block("action")[sim.ticks], sim.tick_time, sim_phases),
        },
        "image": {
            trace.name: {
                "mean_rgb": trace.rgb.mean(axis=(0, 1, 2)).round(3).tolist(),
                "brightness_range": [
                    float(trace.rgb.mean(axis=(1, 2, 3)).min()),
                    float(trace.rgb.mean(axis=(1, 2, 3)).max()),
                ],
                "vial_visible_frac_of_frames": float((vial[trace.name]["area"] > 0.002).mean()),
                "vial_area_pct_mean": float(100 * vial[trace.name]["area"].mean()),
                "vial_centroid_xy_median": [
                    float(np.nanmedian(vial[trace.name]["cx"])),
                    float(np.nanmedian(vial[trace.name]["cy"])),
                ],
            }
            for trace in (real, sim)
        },
        "pose_match": {
            "real_to_sim_distance_deg_median": float(np.median(real_to_sim_dist)),
            "real_to_sim_distance_deg_p90": float(np.percentile(real_to_sim_dist, 90)),
        },
    }

    plot_timeline(real, sim, stall_iv, out)
    plot_filmstrip(real, sim, stall, out)
    plot_pose_matched(real, sim, real_to_sim, real_to_sim_dist, out)
    plot_image_stats(real, sim, vial, stall_iv, out)

    if bundle is not None:
        model = load_policy(bundle)
        real_p, real_how = reconstruct_proprio(real, limits)
        sim_p, sim_how = reconstruct_proprio(sim, limits)
        real_h, sim_h = image_history(real.rgb), image_history(sim.rgb)
        real_logged = real.block("action")[real.ticks]
        sim_logged = sim.block("action")[sim.ticks]
        zero_vel = real_p.copy()
        zero_vel[:, 6:12] = 0.0
        runs = {
            "a": ("real images + real proprio", real_p, real_h, real_logged),
            "b": ("sim images + sim proprio", sim_p, sim_h, sim_logged),
            "c": ("real images (pose-matched) + sim proprio", sim_p, image_history(real.rgb[sim_to_real]), sim_logged),
            "d": ("sim images (pose-matched) + real proprio", real_p, image_history(sim.rgb[real_to_sim]), real_logged),
            "e": ("real images + real proprio, joint_vel = 0", zero_vel, real_h, real_logged),
        }
        results = {}
        for key, (label, proprio, history, logged) in runs.items():
            actions = run_policy(model, proprio, history)
            time = (sim if key in "bc" else real).tick_time
            early = time <= 2.0
            # Real tick 0: deploy's first velocity is measured against a pre-loop read over a ~1 ms dt that the trace
            # does not hold, so it cannot be reconstructed. Compare from tick 1 on.
            compared = slice(1, None) if key in "ade" else slice(None)
            results[key] = {
                "label": label,
                "actions": actions,
                "max_abs_error_vs_logged": float(np.abs(actions - logged)[compared].max()),
                "rmse_vs_logged_per_joint": np.sqrt(((actions - logged)[compared] ** 2).mean(axis=0)).round(3).tolist(),
                "gripper_mean_0_2s": float(actions[early, 5].mean()),
                "gripper_opening_frac": float((actions[:, 5] > 0).mean()),
                "saturated_frac": float((np.abs(actions) > 0.95).mean()),
            }
        plot_swap(results, real, sim, stall_iv, out)
        summary["reinference"] = {
            "proprio_source": {"real": real_how, "sim": sim_how},
            "pose_match_distance_deg_median": {
                "c": float(np.median(sim_to_real_dist)),
                "d": float(np.median(real_to_sim_dist)),
            },
            "runs": {k: {kk: vv for kk, vv in v.items() if kk != "actions"} for k, v in results.items()},
            "real_first_tick_logged_action": real_logged[0].round(3).tolist(),
            "reproduction_ok": {
                "a": results["a"]["max_abs_error_vs_logged"] < 0.02,
                "b": results["b"]["max_abs_error_vs_logged"] < 0.02,
            },
        }

        # Saliency at telling frames: ~1 s in both, sim just before its first grasp, real at stall onset.
        def item(trace, proprio, history, k, title):
            return (f"{trace.name} {trace.tick_time[k]:.1f}s {title}", proprio[k], history[k], trace.rgb[k])

        one_s = lambda trace: int(np.argmin(np.abs(trace.tick_time - 1.0)))  # noqa: E731
        items = [item(sim, sim_p, sim_h, one_s(sim), ""), item(real, real_p, real_h, one_s(real), "")]
        if milestones.get("grasped") is not None:
            k = max(0, int(np.argmin(np.abs(sim.tick_time - milestones["grasped"]))) - 5)
            items.append(item(sim, sim_p, sim_h, k, "pre-grasp"))
        else:
            k = int(np.argmax(sim_logged[:, 5] < -0.5)) if (sim_logged[:, 5] < -0.5).any() else len(sim.ticks) // 2
            items.append(item(sim, sim_p, sim_h, k, "closing"))
        if stall_onset is not None:
            items.append(item(real, real_p, real_h, int(np.argmax(stall)), "stall"))
        plot_saliency(model, items, out)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", required=True)
    parser.add_argument("--sim", required=True)
    parser.add_argument("--bundle", type=Path, help="Bundle dir (or .pt) with visual_actor.pt; enables re-inference")
    parser.add_argument("--out", type=Path, default=Path("outputs/trace_compare"))
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    real, sim = load_trace(args.real, "real"), load_trace(args.sim, "sim")
    summary = analyse(real, sim, args.bundle, args.out)
    print(json.dumps(summary, indent=2))
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
