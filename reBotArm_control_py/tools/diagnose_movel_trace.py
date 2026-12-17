#!/usr/bin/env python3
"""Collect real-hardware timing and feedback for one MoveL diagnostic run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import threading
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DEFAULT_OUTPUT_DIR = ROOT / "diagnostics"

import sys

sys.path.insert(0, str(ROOT))

from motorbridge import Controller, Motor  # noqa: E402
from reBotArm_control_py.controllers import rebotarm_endpose_controller  # noqa: E402
from reBotArm_control_py.actuator.rebotarm import JointGroup, RebotArm  # noqa: E402
from reBotArm_control_py.trajectory.joint_path import (  # noqa: E402
    parameterize_joint_path,
)
from web.hardware import TeachHardware  # noqa: E402
from web.motion_planning import plan_linear_joint_path  # noqa: E402


CSV_FIELDS = {
    "ik_path.csv": [
        "path_index",
        "j1_deg",
        "j2_deg",
        "j3_deg",
        "j4_deg",
        "j5_deg",
        "j6_deg",
        "step_from_previous_deg",
    ],
    "target_timeline.csv": [
        "sample_index",
        "t_s",
        "j1_target_deg",
        "j2_target_deg",
        "j3_target_deg",
        "j4_target_deg",
        "j5_target_deg",
        "j6_target_deg",
    ],
    "feedback_samples.csv": [
        "sample_index",
        "t_s",
        "source",
        "request_feedback",
        "call_duration_s",
        "j1_actual_deg",
        "j2_actual_deg",
        "j3_actual_deg",
        "j4_actual_deg",
        "j5_actual_deg",
        "j6_actual_deg",
    ],
    "control_cycles.csv": [
        "cycle_index",
        "start_t_s",
        "end_t_s",
        "gap_s",
        "callback_duration_s",
        "reported_dt_s",
        "j1_target_deg",
        "j2_target_deg",
        "j3_target_deg",
        "j4_target_deg",
        "j5_target_deg",
        "j6_target_deg",
        "j1_cached_actual_deg",
        "j2_cached_actual_deg",
        "j3_cached_actual_deg",
        "j4_cached_actual_deg",
        "j5_cached_actual_deg",
        "j6_cached_actual_deg",
    ],
    "send_events.csv": [
        "event_index",
        "t_s",
        "event",
        "kind",
        "group",
        "motor",
        "group_call_index",
        "offset_from_group_start_s",
        "value",
    ],
    "group_calls.csv": [
        "call_index",
        "t_s",
        "event",
        "kind",
        "group",
        "duration_s",
        "request_feedback",
    ],
    "feedback_requests.csv": [
        "event_index",
        "t_s",
        "event",
        "vendor",
        "group_call_index",
        "offset_from_group_start_s",
    ],
    "feedback_polls.csv": [
        "event_index",
        "t_s",
        "event",
        "controller",
        "duration_s",
    ],
}


class TraceRecorder:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.enabled = False
        self.started_at = 0.0
        self._files: dict[str, Any] = {}
        self._writers: dict[str, csv.DictWriter] = {}
        self._counts: dict[str, int] = defaultdict(int)
        self._thread_local = threading.local()
        self.target_samples: list[dict[str, float]] = []
        self.feedback_samples: list[dict[str, Any]] = []
        self.control_gaps: list[float] = []
        self.callback_durations: list[float] = []
        self.send_durations: list[float] = []
        self.request_durations: list[float] = []
        self.poll_durations: list[float] = []
        self.send_offsets: dict[str, list[float]] = defaultdict(list)
        self.request_offsets: dict[str, list[float]] = defaultdict(list)
        self.send_failures: list[str] = []
        self.feedback_failures: list[str] = []
        self._active_group_calls: dict[int, dict[str, Any]] = {}
        for filename, fields in CSV_FIELDS.items():
            path = output_dir / filename
            handle = path.open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            self._files[filename] = handle
            self._writers[filename] = writer

    def start(self) -> float:
        with self.lock:
            self.enabled = True
            self.started_at = time.monotonic()
            return self.started_at

    def stop(self) -> None:
        with self.lock:
            self.enabled = False
            for handle in self._files.values():
                handle.flush()

    def close(self) -> None:
        self.stop()
        with self.lock:
            for handle in self._files.values():
                handle.close()

    def _elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def _write(
        self, filename: str, row: dict[str, Any], force: bool = False
    ) -> None:
        if not self.enabled and not force:
            return
        with self.lock:
            self._counts[filename] += 1
            self._writers[filename].writerow(row)

    def record_ik_path(self, path: np.ndarray) -> None:
        previous = None
        with self.lock:
            for index, values in enumerate(np.asarray(path, dtype=float)):
                values_deg = np.degrees(values[:6])
                step = (
                    0.0
                    if previous is None
                    else float(np.max(np.abs(values_deg - previous)))
                )
                self._write(
                    "ik_path.csv",
                    {
                        "path_index": index,
                        **{
                            f"j{joint + 1}_deg": float(values_deg[joint])
                            for joint in range(6)
                        },
                        "step_from_previous_deg": step,
                    },
                    force=True,
                )
                previous = values_deg

    def record_target_trajectory(
        self, trajectory: np.ndarray, timeline: np.ndarray
    ) -> None:
        if not self.enabled:
            return
        with self.lock:
            for index, (values, timestamp) in enumerate(
                zip(np.asarray(trajectory), np.asarray(timeline))
            ):
                values_deg = np.degrees(np.asarray(values)[:6])
                sample = {
                    "sample_index": index,
                    "t_s": float(timestamp),
                    **{
                        f"j{joint + 1}_target_deg": float(values_deg[joint])
                        for joint in range(6)
                    },
                }
                self.target_samples.append(sample)
                self._write("target_timeline.csv", sample)

    def record_feedback(
        self,
        positions: np.ndarray,
        source: str,
        request_feedback: bool,
        duration_s: float,
    ) -> None:
        if not self.enabled:
            return
        values_deg = np.degrees(np.asarray(positions, dtype=float)[:6])
        with self.lock:
            sample = {
                "sample_index": len(self.feedback_samples),
                "t_s": self._elapsed(),
                "source": source,
                "request_feedback": int(bool(request_feedback)),
                "call_duration_s": float(duration_s),
                **{
                    f"j{joint + 1}_actual_deg": float(values_deg[joint])
                    for joint in range(6)
                },
            }
            self.feedback_samples.append(sample)
            self._write("feedback_samples.csv", sample)

    def record_control_cycle(
        self,
        start: float,
        end: float,
        gap_s: float,
        dt: float,
        target: np.ndarray,
        cached_actual: np.ndarray,
    ) -> None:
        if not self.enabled:
            return
        target_deg = np.degrees(np.asarray(target, dtype=float)[:6])
        actual_deg = np.degrees(np.asarray(cached_actual, dtype=float)[:6])
        with self.lock:
            index = self._counts["control_cycles.csv"]
            self.control_gaps.append(float(gap_s))
            self.callback_durations.append(float(end - start))
            self._write(
                "control_cycles.csv",
                {
                    "cycle_index": index,
                    "start_t_s": self._clock(start),
                    "end_t_s": self._clock(end),
                    "gap_s": float(gap_s),
                    "callback_duration_s": float(end - start),
                    "reported_dt_s": float(dt),
                    **{
                        f"j{joint + 1}_target_deg": float(target_deg[joint])
                        for joint in range(6)
                    },
                    **{
                        f"j{joint + 1}_cached_actual_deg": float(actual_deg[joint])
                        for joint in range(6)
                    },
                },
            )

    def _clock(self, timestamp: float) -> float:
        return max(0.0, timestamp - self.started_at)

    def begin_group_call(self, kind: str, group: str) -> int:
        if not self.enabled:
            return -1
        started = time.monotonic()
        with self.lock:
            index = self._counts["group_calls.csv"]
            call = {
                "index": index,
                "kind": kind,
                "group": group,
                "start": started,
                "thread": threading.get_ident(),
            }
            self._active_group_calls[index] = call
            self._thread_local.group_call_index = index
            self._thread_local.group_call_start = started
            return index

    def end_group_call(
        self,
        index: int,
        request_feedback: bool | None = None,
        error: str | None = None,
    ) -> None:
        if index < 0:
            return
        ended = time.monotonic()
        with self.lock:
            call = self._active_group_calls.pop(index, None)
            if call is None:
                return
            duration = ended - call["start"]
            if call["kind"] == "get_positions":
                self.request_durations.append(duration)
            self._write(
                "group_calls.csv",
                {
                    "call_index": index,
                    "t_s": self._clock(call["start"]),
                    "event": "end" if error is None else "error",
                    "kind": call["kind"],
                    "group": call["group"],
                    "duration_s": duration,
                    "request_feedback": (
                        ""
                        if request_feedback is None
                        else int(bool(request_feedback))
                    ),
                },
            )
            if error:
                self.feedback_failures.append(error)

    def record_motor_send(
        self,
        motor: str,
        value: float,
        started: float,
        ended: float,
        error: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        group_index = int(getattr(self._thread_local, "group_call_index", -1))
        group_start = float(getattr(self._thread_local, "group_call_start", started))
        offset = max(0.0, started - group_start)
        with self.lock:
            self.send_durations.append(ended - started)
            self.send_offsets[motor].append(offset)
            self._write(
                "send_events.csv",
                {
                    "event_index": self._counts["send_events.csv"],
                    "t_s": self._clock(started),
                    "event": "end" if error is None else "error",
                    "kind": "mit_send",
                    "group": "",
                    "motor": motor,
                    "group_call_index": group_index,
                    "offset_from_group_start_s": offset,
                    "value": float(value),
                },
            )
            if error:
                self.send_failures.append(error)

    def record_feedback_request(self, vendor: str, started: float) -> None:
        if not self.enabled:
            return
        group_index = int(getattr(self._thread_local, "group_call_index", -1))
        group_start = float(getattr(self._thread_local, "group_call_start", started))
        offset = max(0.0, started - group_start)
        with self.lock:
            self.request_offsets[vendor].append(offset)
            self._write(
                "feedback_requests.csv",
                {
                    "event_index": self._counts["feedback_requests.csv"],
                    "t_s": self._clock(started),
                    "event": "request",
                    "vendor": vendor,
                    "group_call_index": group_index,
                    "offset_from_group_start_s": offset,
                },
            )

    def record_feedback_poll(
        self,
        controller: str,
        started: float,
        ended: float,
        error: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        with self.lock:
            self.poll_durations.append(ended - started)
            self._write(
                "feedback_polls.csv",
                {
                    "event_index": self._counts["feedback_polls.csv"],
                    "t_s": self._clock(started),
                    "event": "end" if error is None else "error",
                    "controller": controller,
                    "duration_s": ended - started,
                },
            )
            if error:
                self.feedback_failures.append(error)


def percentile(values: list[float], value: float) -> float | None:
    return float(np.percentile(np.asarray(values), value)) if values else None


def normalized_cross_correlation_delay(
    timestamps: np.ndarray,
    actual: np.ndarray,
    target_times: np.ndarray,
    target: np.ndarray,
) -> float | None:
    if timestamps.size < 10 or target_times.size < 10:
        return None
    sample_times = np.linspace(
        max(timestamps[0], target_times[0]),
        min(timestamps[-1], target_times[-1]),
        min(2000, max(100, timestamps.size)),
    )
    actual_sample = np.interp(sample_times, timestamps, actual)
    target_sample = np.interp(sample_times, target_times, target)
    actual_sample -= np.mean(actual_sample)
    target_sample -= np.mean(target_sample)
    denominator = np.linalg.norm(actual_sample) * np.linalg.norm(target_sample)
    if denominator <= 1e-12:
        return None
    correlation = np.correlate(actual_sample, target_sample, mode="full") / denominator
    lag_samples = int(np.argmax(correlation) - (target_sample.size - 1))
    dt = float(np.median(np.diff(sample_times)))
    return lag_samples * dt


def build_summary(
    recorder: TraceRecorder,
    path: np.ndarray,
    trajectory: np.ndarray,
    timeline: np.ndarray,
    moved: bool,
    motion_duration_s: float,
) -> dict[str, Any]:
    trajectory_deg = np.degrees(np.asarray(trajectory, dtype=float))
    target_times = np.asarray(timeline, dtype=float)
    target_velocities = np.gradient(trajectory_deg, target_times, axis=0)
    moving = np.abs(target_velocities) > 1e-4
    simultaneous = float(np.mean(moving[:, 0] & moving[:, 4]))
    only_j1 = float(np.mean(moving[:, 0] & ~moving[:, 4]))
    only_j5 = float(np.mean(~moving[:, 0] & moving[:, 4]))
    path_deg = np.degrees(np.asarray(path, dtype=float))
    path_steps = np.max(np.abs(np.diff(path_deg, axis=0)), axis=1)
    feedback = recorder.feedback_samples
    feedback_times = np.asarray([row["t_s"] for row in feedback], dtype=float)
    actual_by_joint = {
        joint: np.asarray(
            [row[f"j{joint + 1}_actual_deg"] for row in feedback], dtype=float
        )
        for joint in range(6)
    }
    target_by_joint = {
        joint: trajectory_deg[:, joint] for joint in range(6)
    }
    delays = {
        f"j{joint + 1}_feedback_lag_s": normalized_cross_correlation_delay(
            feedback_times,
            actual_by_joint[joint],
            target_times,
            target_by_joint[joint],
        )
        for joint in range(6)
    }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "move_completed": bool(moved),
        "motion_duration_s": motion_duration_s,
        "trajectory_duration_s": float(timeline[-1]) if len(timeline) else 0.0,
        "ik_path_points": int(len(path)),
        "target_samples": int(len(trajectory)),
        "feedback_samples": int(len(feedback)),
        "target_motion": {
            "j1_j5_correlation": float(
                np.corrcoef(target_velocities[:, 0], target_velocities[:, 4])[0, 1]
            ),
            "j1_j5_simultaneous_ratio": simultaneous,
            "only_j1_moving_ratio": only_j1,
            "only_j5_moving_ratio": only_j5,
            "max_ik_step_deg": (
                float(np.max(path_steps)) if len(path_steps) else 0.0
            ),
            "j1_max_target_velocity_deg_s": float(
                np.max(np.abs(target_velocities[:, 0]))
            ),
            "j5_max_target_velocity_deg_s": float(
                np.max(np.abs(target_velocities[:, 4]))
            ),
        },
        "timing": {
            "control_gap_p50_s": percentile(recorder.control_gaps, 50),
            "control_gap_p95_s": percentile(recorder.control_gaps, 95),
            "control_gap_p99_s": percentile(recorder.control_gaps, 99),
            "control_gap_max_s": max(recorder.control_gaps, default=None),
            "callback_duration_p50_s": percentile(
                recorder.callback_durations, 50
            ),
            "callback_duration_p95_s": percentile(
                recorder.callback_durations, 95
            ),
            "callback_duration_p99_s": percentile(
                recorder.callback_durations, 99
            ),
            "callback_duration_max_s": max(
                recorder.callback_durations, default=None
            ),
            "arm_send_duration_p50_s": percentile(recorder.send_durations, 50),
            "arm_send_duration_p95_s": percentile(recorder.send_durations, 95),
            "arm_send_duration_p99_s": percentile(recorder.send_durations, 99),
            "arm_send_duration_max_s": max(
                recorder.send_durations, default=None
            ),
            "get_positions_duration_p50_s": percentile(
                recorder.request_durations, 50
            ),
            "get_positions_duration_p95_s": percentile(
                recorder.request_durations, 95
            ),
            "get_positions_duration_p99_s": percentile(
                recorder.request_durations, 99
            ),
            "get_positions_duration_max_s": max(
                recorder.request_durations, default=None
            ),
            "poll_feedback_duration_p50_s": percentile(
                recorder.poll_durations, 50
            ),
            "poll_feedback_duration_p95_s": percentile(
                recorder.poll_durations, 95
            ),
            "poll_feedback_duration_max_s": max(
                recorder.poll_durations, default=None
            ),
        },
        "serial_send_order": {
            motor: {
                "count": len(offsets),
                "offset_p50_s": percentile(offsets, 50),
                "offset_p95_s": percentile(offsets, 95),
                "offset_max_s": max(offsets, default=None),
            }
            for motor, offsets in sorted(recorder.send_offsets.items())
        },
        "feedback_request_order": {
            vendor: {
                "count": len(offsets),
                "offset_p50_s": percentile(offsets, 50),
                "offset_p95_s": percentile(offsets, 95),
                "offset_max_s": max(offsets, default=None),
            }
            for vendor, offsets in sorted(recorder.request_offsets.items())
        },
        "feedback_lag_estimates": delays,
        "send_failures": recorder.send_failures[:50],
        "feedback_failures": recorder.feedback_failures[:50],
    }


def save_plot(
    recorder: TraceRecorder,
    trajectory: np.ndarray,
    timeline: np.ndarray,
    output_path: Path,
) -> None:
    target_deg = np.degrees(np.asarray(trajectory, dtype=float))
    feedback_times = np.asarray(
        [row["t_s"] for row in recorder.feedback_samples], dtype=float
    )
    j1_actual = np.asarray(
        [row["j1_actual_deg"] for row in recorder.feedback_samples], dtype=float
    )
    j5_actual = np.asarray(
        [row["j5_actual_deg"] for row in recorder.feedback_samples], dtype=float
    )
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(timeline, target_deg[:, 0], label="J1 target", linewidth=1.6)
    axes[0].plot(feedback_times, j1_actual, label="J1 actual", linewidth=1.0, alpha=0.8)
    axes[0].set_ylabel("J1 angle (deg)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(timeline, target_deg[:, 4], label="J5 target", linewidth=1.6)
    axes[1].plot(feedback_times, j5_actual, label="J5 actual", linewidth=1.0, alpha=0.8)
    axes[1].set_ylabel("J5 angle (deg)")
    axes[1].set_xlabel("MoveL elapsed time (s)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.25)
    figure.suptitle("g1 P1 to P2 MoveL: J1/J5 target and actual feedback")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def install_recording_hooks(
    recorder: TraceRecorder,
    backend: TeachHardware,
) -> dict[str, Any]:
    originals: dict[str, Any] = {}
    motor_names = {
        id(motor): name for name, motor in backend.robot._motor_map.items()
    }

    original_parameterize = rebotarm_endpose_controller.parameterize_joint_path

    def parameterize_with_trace(points, **kwargs):
        trajectory, timeline = original_parameterize(points, **kwargs)
        recorder.record_target_trajectory(trajectory, timeline)
        return trajectory, timeline

    rebotarm_endpose_controller.parameterize_joint_path = parameterize_with_trace
    originals["parameterize_joint_path"] = original_parameterize

    original_group_send_mit = JointGroup.send_mit

    def group_send_mit_with_trace(self, pos, **kwargs):
        call_index = recorder.begin_group_call("send_mit", self.name)
        try:
            original_group_send_mit(self, pos, **kwargs)
        finally:
            recorder.end_group_call(call_index)

    JointGroup.send_mit = group_send_mit_with_trace
    originals["JointGroup.send_mit"] = original_group_send_mit

    original_group_get_positions = JointGroup.get_positions

    def group_get_positions_with_trace(self, request_feedback=True):
        started = time.monotonic()
        call_index = recorder.begin_group_call("get_positions", self.name)
        error = None
        try:
            positions = original_group_get_positions(
                self, request_feedback=request_feedback
            )
            if self.name == "arm":
                recorder.record_feedback(
                    positions,
                    source="JointGroup.get_positions",
                    request_feedback=request_feedback,
                    duration_s=time.monotonic() - started,
                )
            return positions
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            recorder.end_group_call(
                call_index,
                request_feedback=request_feedback,
                error=error,
            )

    JointGroup.get_positions = group_get_positions_with_trace
    originals["JointGroup.get_positions"] = original_group_get_positions

    original_robot_get_state = RebotArm.get_state

    def robot_get_state_with_trace(self, request_feedback=True):
        started = time.monotonic()
        state = original_robot_get_state(
            self, request_feedback=request_feedback
        )
        if not any(
            motor.get_state() is not None
            for motor in self._motor_map.values()
        ):
            positions = read_sdo_positions(self)
            state = (
                positions,
                np.zeros_like(positions),
                np.zeros_like(positions),
            )
        recorder.record_feedback(
            state[0],
            source="RebotArm.get_state",
            request_feedback=request_feedback,
            duration_s=time.monotonic() - started,
        )
        return state

    RebotArm.get_state = robot_get_state_with_trace
    originals["RebotArm.get_state"] = original_robot_get_state

    original_control_loop = backend.controller._loop_cb
    previous_cycle_start: list[float] = []

    def control_loop_with_trace(robot, dt):
        start = time.monotonic()
        gap = start - previous_cycle_start[-1] if previous_cycle_start else 0.0
        try:
            original_control_loop(robot, dt)
        finally:
            end = time.monotonic()
            cached_actual = []
            for joint_config in backend.controller._arm_group._jcfgs:
                state = backend.controller._arm_group._mm[
                    joint_config.name
                ].get_state()
                cached_actual.append(state.pos if state is not None else 0.0)
            recorder.record_control_cycle(
                start,
                end,
                gap,
                dt,
                backend.controller._q_target.copy(),
                np.asarray(cached_actual, dtype=float),
            )
            previous_cycle_start.append(start)
            if len(previous_cycle_start) > 2:
                del previous_cycle_start[:-2]

    backend.controller._loop_cb = control_loop_with_trace
    originals["RebotArmEndPose._loop_cb"] = original_control_loop

    original_motor_send_mit = Motor.send_mit

    def motor_send_mit_with_trace(self, pos, vel, kp, kd, tau):
        started = time.monotonic()
        error = None
        try:
            return original_motor_send_mit(self, pos, vel, kp, kd, tau)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            recorder.record_motor_send(
                motor_names.get(id(self), f"motor-{id(self):x}"),
                pos,
                started,
                time.monotonic(),
                error=error,
            )

    Motor.send_mit = motor_send_mit_with_trace
    originals["Motor.send_mit"] = original_motor_send_mit

    original_motor_request_feedback = Motor.request_feedback

    def motor_request_feedback_with_trace(self):
        started = time.monotonic()
        try:
            return original_motor_request_feedback(self)
        finally:
            recorder.record_feedback_request("robstride", started)

    Motor.request_feedback = motor_request_feedback_with_trace
    originals["Motor.request_feedback"] = original_motor_request_feedback

    original_poll_feedback_once = Controller.poll_feedback_once

    def poll_feedback_once_with_trace(self):
        started = time.monotonic()
        error = None
        try:
            return original_poll_feedback_once(self)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            recorder.record_feedback_poll(
                f"controller-{id(self):x}",
                started,
                time.monotonic(),
                error=error,
            )

    Controller.poll_feedback_once = poll_feedback_once_with_trace
    originals["Controller.poll_feedback_once"] = original_poll_feedback_once
    return originals


def read_sdo_positions(robot: RebotArm) -> np.ndarray:
    positions = []
    for joint_config in robot._all_joints:
        motor = robot._motor_map[joint_config.name]
        positions.append(float(motor.robstride_get_param_f32(0x7019)))
    return np.asarray(positions, dtype=float)


def load_program_points(program_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(program_path.read_text(encoding="utf-8"))
    rows = data.get("programs", {}).get("g1", [])
    by_name = {str(row.get("name", "")): row for row in rows}
    if "P1" not in by_name or "P2" not in by_name:
        raise ValueError("robot_programs.json 的 g1 必须包含 P1 和 P2")
    p1 = np.deg2rad(np.asarray(by_name["P1"]["joints_deg"], dtype=float))
    p2 = np.deg2rad(np.asarray(by_name["P2"]["joints_deg"], dtype=float))
    if p1.shape != (6,) or p2.shape != (6,):
        raise ValueError("P1/P2 必须各有 J1～J6")
    return p1, p2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="can0")
    parser.add_argument(
        "--hardware-config",
        default=str(CONFIG_DIR / "rebotarm_rs.yaml"),
    )
    parser.add_argument(
        "--program-config",
        default=str(CONFIG_DIR / "robot_programs.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR / time.strftime("movel_%Y%m%d_%H%M%S")),
    )
    parser.add_argument("--speed-deg-s", type=float, default=10.0)
    parser.add_argument("--prepare-speed-deg-s", type=float, default=8.0)
    parser.add_argument(
        "--no-prepare",
        action="store_true",
        help="不先点到点移动到 P1；当前位置必须接近 P1",
    )
    parser.add_argument("--hold-seconds", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    p1, p2 = load_program_points(Path(args.program_config))
    recorder = TraceRecorder(output_dir)
    backend = TeachHardware(
        args.channel,
        hw_yaml=args.hardware_config,
        points_path=CONFIG_DIR / "diagnostic_teach_points.json",
    )
    originals = install_recording_hooks(recorder, backend)
    moved = False
    motion_started = 0.0
    trajectory = np.empty((0, 6))
    timeline = np.empty(0)
    try:
        print(f"[diagnostic] output: {output_dir}", flush=True)
        if not backend.open_port():
            raise RuntimeError(backend.message)
        if not backend.connect():
            raise RuntimeError(backend.message)
        current_q = read_sdo_positions(backend.robot)
        print(
            "[diagnostic] SDO current angles: "
            + " ".join(
                f"J{index + 1}={math.degrees(value):.3f}"
                for index, value in enumerate(current_q[:6])
            ),
            flush=True,
        )
        backend.raw_q[: min(len(current_q), len(backend.raw_q))] = current_q[
            : min(len(current_q), len(backend.raw_q))
        ]
        backend._sync_model_q()
        backend.controller._q_target[:] = current_q[:6]
        backend.controller.start(
            initial_positions=current_q[:6],
            initial_gripper=(
                float(current_q[6]) if len(current_q) > 6 else None
            ),
        )
        backend.connected = True
        backend.control_enabled = True
        backend.estop = False
        backend.feedback_ok = True
        backend.message = "诊断模式已从 SDO 当前角安全上使能"
        backend._log(backend.message)
        start_error_deg = float(
            np.max(np.abs(np.degrees(current_q[:6] - p1)))
        )
        print(f"[diagnostic] current-to-P1 max error: {start_error_deg:.3f} deg", flush=True)
        if start_error_deg > 0.5:
            if args.no_prepare:
                raise RuntimeError("当前位置不在 P1 附近；去掉 --no-prepare 或先手动到 P1")
            print("[diagnostic] preparing at P1 with point-to-point motion", flush=True)
            if not backend.controller.move_joints_safely(
                p1,
                max_vel=np.deg2rad(args.prepare_speed_deg_s),
                wait_for_settle=True,
            ):
                raise RuntimeError("点到点移动到 P1 未确认完成")
        backend.raw_q[:6] = p1
        backend._sync_model_q()

        path = plan_linear_joint_path(
            backend.model,
            backend.data,
            backend.end_frame_id,
            p1,
            p2,
        )
        recorder.record_ik_path(path)
        print(
            f"[diagnostic] starting MoveL: {len(path)} IK points, "
            f"speed={args.speed_deg_s:.2f} deg/s",
            flush=True,
        )
        motion_started = time.monotonic()
        recorder.start()
        moved = backend.controller.move_joint_path_safely(
            path,
            max_vel=np.deg2rad(args.speed_deg_s),
            send_freq=50.0,
            wait_for_settle=False,
            start_from_target=True,
        )
        motion_duration = time.monotonic() - motion_started
        recorder.stop()
        if not moved:
            print("[diagnostic] MoveL returned false", flush=True)

        # Capture parameterized samples even if execution stopped early.
        if not len(timeline):
            trajectory, timeline = parameterize_joint_path(
                np.vstack((p1, path)),
                max_vel=np.deg2rad(args.speed_deg_s),
                max_acc=np.deg2rad(args.speed_deg_s) * 5.0,
                sample_dt=1.0 / 50.0,
            )

        summary = build_summary(
            recorder,
            path,
            trajectory,
            timeline,
            moved,
            motion_duration,
        )
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        save_plot(
            recorder,
            trajectory,
            timeline,
            output_dir / "movel_j1_j5_target_actual.png",
        )
        print(
            "[diagnostic] saved summary.json and movel_j1_j5_target_actual.png",
            flush=True,
        )
        print(
            f"[diagnostic] holding target for {args.hold_seconds:.1f}s before cleanup",
            flush=True,
        )
        time.sleep(max(0.0, args.hold_seconds))
        return 0 if moved else 2
    finally:
        recorder.stop()
        recorder.close()
        for name, original in originals.items():
            if name == "parameterize_joint_path":
                rebotarm_endpose_controller.parameterize_joint_path = original
            elif name == "JointGroup.send_mit":
                JointGroup.send_mit = original
            elif name == "JointGroup.get_positions":
                JointGroup.get_positions = original
            elif name == "RebotArm.get_state":
                RebotArm.get_state = original
            elif name == "RebotArmEndPose._loop_cb":
                backend.controller._loop_cb = original
            elif name == "Motor.send_mit":
                Motor.send_mit = original
            elif name == "Motor.request_feedback":
                Motor.request_feedback = original
            elif name == "Controller.poll_feedback_once":
                Controller.poll_feedback_once = original
        try:
            backend.stop_motion()
            backend.robot.stop_control_loop()
        except Exception as exc:
            print(f"[diagnostic] cleanup warning: {exc}", flush=True)
        print(
            "[diagnostic] cleanup complete: control loop stopped, "
            "motor enable state preserved (disconnect/disable intentionally skipped)",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
