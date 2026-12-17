#!/usr/bin/env python3
"""Safe low-speed live test for Cartesian Z MoveL tracking."""

from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"

import sys

sys.path.insert(0, str(ROOT))

from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
from reBotArm_control_py.kinematics.inverse_kinematics import (
    IKParams,
    pos_rot_to_se3,
    solve_ik,
)
from reBotArm_control_py.kinematics.robot_model import (
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
)
from web.hardware import TeachHardware


CSV_FIELDS = [
    "t_s",
    "phase",
    *[f"j{i}_target_deg" for i in range(1, 7)],
    *[f"j{i}_command_deg" for i in range(1, 7)],
    *[f"j{i}_actual_deg" for i in range(1, 7)],
    "x_mm",
    "y_mm",
    "z_mm",
]


class LiveSampler(threading.Thread):
    def __init__(self, backend: TeachHardware) -> None:
        super().__init__(name="linear-z-live-sampler", daemon=True)
        self.backend = backend
        self.stop_event = threading.Event()
        self.phase = "prepare"
        self.rows: list[dict[str, float | str]] = []
        self.started_at = time.monotonic()

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def run(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self.backend._sync_from_hardware()
                target = self.backend.controller.joint_targets[:6]
                command = self.backend.controller.joint_command[:6]
                actual = self.backend.raw_q[:6]
                position, _, _ = compute_fk(
                    self.backend.model,
                    pad_q_for_model(self.backend.model, actual, 6),
                    frame_name="gripper_end",
                )
                row: dict[str, float | str] = {
                    "t_s": started - self.started_at,
                    "phase": self.phase,
                    "x_mm": float(position[0] * 1000.0),
                    "y_mm": float(position[1] * 1000.0),
                    "z_mm": float(position[2] * 1000.0),
                }
                for index in range(6):
                    row[f"j{index + 1}_target_deg"] = float(
                        np.degrees(target[index])
                    )
                    row[f"j{index + 1}_command_deg"] = float(
                        np.degrees(command[index])
                    )
                    row[f"j{index + 1}_actual_deg"] = float(
                        np.degrees(actual[index])
                    )
                self.rows.append(row)
            except Exception:
                pass
            self.stop_event.wait(max(0.0, 0.02 - (time.monotonic() - started)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="can0")
    parser.add_argument(
        "--hardware-config",
        default=str(CONFIG_DIR / "rebotarm_rs.yaml"),
    )
    parser.add_argument("--z-offset-mm", type=float, default=10.0)
    parser.add_argument("--speed-percent", type=float, default=10.0)
    parser.add_argument("--settle-timeout-s", type=float, default=15.0)
    parser.add_argument(
        "--output-dir",
        default=str(
            ROOT
            / "diagnostics"
            / f"linear_z_live_{time.strftime('%Y%m%d_%H%M%S')}"
        ),
    )
    return parser.parse_args()


def wait_for_target(
    backend: TeachHardware,
    target: np.ndarray,
    timeout_s: float,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        backend._sync_from_hardware()
        command_error = float(
            np.max(np.abs(backend.controller.joint_command[:6] - target))
        )
        actual_error = float(np.max(np.abs(backend.raw_q[:6] - target)))
        if command_error < np.deg2rad(0.15) and actual_error < np.deg2rad(1.0):
            return True
        time.sleep(0.02)
    return False


def save_outputs(
    output_dir: Path,
    rows: list[dict[str, float | str]],
    summary: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not rows:
        return
    times = np.asarray([float(row["t_s"]) for row in rows])
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for joint in (1, 3, 5):
        axes[0].plot(
            times,
            [float(row[f"j{joint}_target_deg"]) for row in rows],
            label=f"J{joint} target",
            linewidth=1.4,
        )
        axes[0].plot(
            times,
            [float(row[f"j{joint}_actual_deg"]) for row in rows],
            label=f"J{joint} actual",
            linewidth=1.0,
            alpha=0.8,
        )
    axes[0].set_ylabel("Joint angle (deg)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(times, [float(row["z_mm"]) for row in rows], label="Z actual")
    axes[1].set_ylabel("Z (mm)")
    axes[1].set_xlabel("Elapsed time (s)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.25)
    figure.suptitle("Low-speed Cartesian Z MoveL tracking")
    figure.tight_layout()
    figure.savefig(output_dir / "linear_z_tracking.png", dpi=160)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    backend = TeachHardware(
        args.channel,
        hw_yaml=args.hardware_config,
        points_path=CONFIG_DIR / "linear_z_test_points.json",
    )
    model = load_robot_model()
    end_frame_id = get_end_effector_frame_id(model)
    sampler = LiveSampler(backend)
    controller_started = False
    up_ok = False
    down_ok = False
    start_q = np.zeros(6)
    target_q = np.zeros(6)
    planning_error = None
    try:
        print(f"[linear-z] output: {output_dir}", flush=True)
        if not backend.open_port():
            raise RuntimeError(backend.message)
        if not backend.connect():
            raise RuntimeError(backend.message)

        current_q = backend._read_positions_for_enable()
        start_q = np.asarray(current_q[:6], dtype=float)
        start_padded = pad_q_for_model(model, start_q, 6)
        start_position, start_rotation, _ = compute_fk(
            model, start_padded, frame_name="gripper_end"
        )
        target_pose = pos_rot_to_se3(
            start_position + np.array([0.0, 0.0, args.z_offset_mm / 1000.0]),
            start_rotation,
        )
        ik_result = solve_ik(
            model,
            model.createData(),
            end_frame_id,
            target_pose,
            start_q.copy(),
            IKParams(max_iter=300, tolerance=1e-5, step_size=0.5),
            controlled_joints=6,
        )
        target_q = np.asarray(ik_result.q[:6], dtype=float)
        target_position, _, _ = compute_fk(
            model,
            pad_q_for_model(model, target_q, 6),
            frame_name="gripper_end",
        )
        position_error_mm = float(
            np.linalg.norm(target_position - target_pose.translation) * 1000.0
        )
        if not ik_result.success or position_error_mm > 0.5:
            planning_error = (
                f"IK success={ik_result.success}, "
                f"position error={position_error_mm:.3f} mm"
            )
            raise RuntimeError(f"Z 目标规划失败：{planning_error}")

        print(
            "[linear-z] current: "
            + " ".join(
                f"J{i + 1}={np.degrees(value):.3f}"
                for i, value in enumerate(start_q)
            ),
            flush=True,
        )
        print(
            "[linear-z] target: "
            + " ".join(
                f"J{i + 1}={np.degrees(value):.3f}"
                for i, value in enumerate(target_q)
            ),
            flush=True,
        )

        backend.set_speed_percent(args.speed_percent)
        if not backend.enable_control():
            raise RuntimeError(backend.message)
        controller_started = True
        sampler.start()

        sampler.set_phase("move_up")
        up_ok = backend._move_linear_to_target(target_q)
        up_settled = wait_for_target(
            backend, target_q, args.settle_timeout_s
        )
        sampler.set_phase("hold_up")
        time.sleep(0.5)

        sampler.set_phase("move_down")
        down_ok = backend._move_linear_to_target(start_q)
        down_settled = wait_for_target(
            backend, start_q, args.settle_timeout_s
        )
        sampler.set_phase("complete")

        summary = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "channel": args.channel,
            "z_offset_mm": args.z_offset_mm,
            "speed_percent": args.speed_percent,
            "speed_deg_s": backend.motion_speed_deg_s,
            "start_joints_deg": np.degrees(start_q).tolist(),
            "target_joints_deg": np.degrees(target_q).tolist(),
            "planning_position_error_mm": position_error_mm,
            "move_up_ok": up_ok,
            "move_up_settled": up_settled,
            "move_down_ok": down_ok,
            "move_down_settled": down_settled,
            "sample_count": len(sampler.rows),
        }
        save_outputs(output_dir, sampler.rows, summary)
        print(
            f"[linear-z] up={up_ok}/{up_settled} "
            f"down={down_ok}/{down_settled}",
            flush=True,
        )
        return 0 if up_ok and up_settled and down_ok and down_settled else 2
    finally:
        sampler.stop_event.set()
        if sampler.is_alive():
            sampler.join(timeout=2.0)
        if controller_started:
            try:
                backend.controller.hold_current_joint_command()
            except Exception:
                pass
        try:
            backend.robot.stop_control_loop()
        except Exception as exc:
            print(f"[linear-z] stop control warning: {exc}", flush=True)
        if not (up_ok and down_ok):
            try:
                save_outputs(
                    output_dir,
                    sampler.rows,
                    {
                        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "error": planning_error or "motion interrupted",
                        "move_up_ok": up_ok,
                        "move_down_ok": down_ok,
                        "sample_count": len(sampler.rows),
                    },
                )
            except Exception:
                pass
        print(
            "[linear-z] cleanup complete: enable state preserved; "
            "disconnect/disable intentionally skipped",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
