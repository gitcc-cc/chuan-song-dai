"""B601-RS 网页示教器的仿真后端。"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin

from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams, solve_ik
from reBotArm_control_py.kinematics.robot_model import (
    HARDWARE_JOINT_LIMITS_DEG,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
)
from web.gripper_settings import (
    ANGLE_REFERENCE_OPENING_MM,
    DEFAULT_MAX_ANGLE_DEG,
    GripperSettingsStore,
)
from web.mit_gain_settings import MitGainSettingsStore
from web.motion_planning import (
    MotionPlanError,
    joint_limit_details,
    normalize_pose_command,
    plan_linear_joint_path,
    solve_pose_target_q,
)
from web.motion_settings import MotionSettingsStore
from web.speed_config import (
    DEFAULT_GRIPPER_SPEED_MM_S,
    DEFAULT_STEP_PERCENT,
    DEFAULT_SPEED_PERCENT,
    derived_motion_steps,
    motion_speed_deg_s,
    normalize_gripper_speed_mm_s,
    normalize_speed_percent,
)


HARDWARE_LIMITS_DEG = HARDWARE_JOINT_LIMITS_DEG
MAX_TEACH_POINTS = 10


class TeachSimulator:
    def __init__(
        self,
        points_path: Path | None = None,
        gripper_settings: GripperSettingsStore | None = None,
        motion_settings: MotionSettingsStore | None = None,
        mit_gain_settings: MitGainSettingsStore | None = None,
    ):
        self.model = load_robot_model()
        self.data = self.model.createData()
        self.end_frame_id = get_end_effector_frame_id(self.model)
        self.q = pin.neutral(self.model).astype(float).copy()
        self.mode = "linear"
        self.selected_joint = 0
        self.view_point_index = -1
        self.speed_percent = DEFAULT_SPEED_PERCENT
        self.step_percent = DEFAULT_STEP_PERCENT
        self.gripper_speed_mm_s = DEFAULT_GRIPPER_SPEED_MM_S
        self.gripper_settings = gripper_settings or GripperSettingsStore()
        self.motion_settings = motion_settings or MotionSettingsStore()
        self.mit_gain_settings = (
            mit_gain_settings or MitGainSettingsStore()
        )
        self._apply_motion_settings()
        self.estop = False
        self.busy = False
        self.limit_warning = None
        self.message = "仿真模式就绪"
        self.points_path = points_path or Path(__file__).with_name("teach_points.json")
        self.points: list[dict[str, Any] | None] = self._load_points()
        self.logs: deque[str] = deque(maxlen=80)
        self._lock = threading.RLock()
        self._reset_requested = threading.Event()
        self._stop_requested = threading.Event()
        self._jog_stop = threading.Event()
        self._jog_thread: threading.Thread | None = None
        self._jog_request: tuple[str, tuple[tuple[str, Any], ...]] | None = None
        self.jog_active = False
        self._log("初始化 B601-RS 仿真示教器")

    def _load_points(self) -> list[dict[str, Any] | None]:
        try:
            data = json.loads(self.points_path.read_text(encoding="utf-8"))
            slots: list[dict[str, Any] | None] = [None] * MAX_TEACH_POINTS
            if isinstance(data, list):
                for index, point in enumerate(data[:MAX_TEACH_POINTS]):
                    if isinstance(point, dict):
                        slots[index] = point
            return slots
        except (OSError, ValueError):
            return [None] * MAX_TEACH_POINTS

    def _save_points(self) -> None:
        self.points_path.parent.mkdir(parents=True, exist_ok=True)
        self.points_path.write_text(
            json.dumps(self.points, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _apply_motion_settings(self) -> None:
        values = derived_motion_steps(self.speed_percent, self.step_percent)
        self.linear_step_m = values["linear_m"]
        self.orientation_step_deg = values["orientation_deg"]
        self.joint_step_deg = values["joint_deg"]
        self.motion_speed_deg_s = values["motion_speed_deg_s"]

    def _log(self, text: str) -> None:
        self.logs.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def _gripper_percent(self) -> float:
        if len(self.q) < 8:
            return 0.0
        lo = float(self.model.lowerPositionLimit[6])
        hi = float(self.model.upperPositionLimit[6])
        if hi <= lo:
            return 0.0
        return float(np.clip((self.q[6] - lo) / (hi - lo), 0.0, 1.0))

    def _set_gripper_percent(self, value: float) -> None:
        value = float(np.clip(value, 0.0, 1.0))
        for index in (6, 7):
            lo = float(self.model.lowerPositionLimit[index])
            hi = float(self.model.upperPositionLimit[index])
            self.q[index] = lo + value * (hi - lo)

    def _move_gripper_percent(self, value: float, cancel_check=None) -> bool:
        target = float(np.clip(value, 0.0, 1.0))
        start = self._gripper_percent()
        delta = abs(target - start)
        if delta < 1e-5:
            return True
        distance_mm = abs(
            self.gripper_settings.opening_mm(target)
            - self.gripper_settings.opening_mm(start)
        )
        total_time = 2.0 * distance_mm / self.gripper_speed_mm_s
        steps = max(2, int(np.ceil(total_time * 20.0)))
        timeline = np.linspace(0.0, total_time, steps)
        scale = timeline / total_time
        smooth = 10.0 * scale**3 - 15.0 * scale**4 + 6.0 * scale**5
        for index, amount in enumerate(smooth):
            if self._reset_requested.is_set() or self._stop_requested.is_set() or (
                cancel_check is not None and cancel_check()
            ):
                return False
            self._set_gripper_percent(start + amount * (target - start))
            if index + 1 < steps:
                time.sleep(total_time / (steps - 1))
        self._set_gripper_percent(target)
        return True

    def _hardware_joints_deg(self) -> list[float]:
        return [float(np.degrees(value)) for value in self.q[:6]]

    def model_q_snapshot(self) -> np.ndarray:
        return np.asarray(self.q, dtype=float).copy()

    def _pose(self) -> dict[str, Any]:
        position, rotation, _ = compute_fk(self.model, self.q)
        rpy = pin.rpy.matrixToRpy(rotation)
        return {
            "x": float(position[0]),
            "y": float(position[1]),
            "z": float(position[2]),
            "roll": float(rpy[0]),
            "pitch": float(rpy[1]),
            "yaw": float(rpy[2]),
        }

    def state(self) -> dict[str, Any]:
        return {
                "backend": "simulation",
                "backend_label": "仿真模式",
                "mode": self.mode,
                "selected_joint": self.selected_joint,
                "joint_limits_deg": [list(v) for v in HARDWARE_LIMITS_DEG],
                "joints_deg": self._hardware_joints_deg(),
                "q_target_deg": self._hardware_joints_deg(),
                "q_actual_deg": self._hardware_joints_deg(),
                "velocity_target_deg_s": [0.0] * 6,
                "velocity_actual_deg_s": [0.0] * 6,
                "velocity_error_deg_s": [0.0] * 6,
                "torque_target_nm": [0.0] * 6,
                "torque_actual_nm": [0.0] * 6,
                "torque_feedforward_nm": [0.0] * 6,
                "torque_target_error_nm": [0.0] * 6,
                "torque_feedforward_error_nm": [0.0] * 6,
                "mit_gains": {
                    **self.mit_gain_settings.snapshot(),
                    "mode": "mit",
                },
                "joint_required_velocity_deg_s": [0.0] * 6,
                "joint_command_velocity_deg_s": [0.0] * 6,
                "joint_actual_velocity_deg_s": [0.0] * 6,
                "gripper_percent": self._gripper_percent(),
                "gripper_mm": self.gripper_settings.opening_mm(
                    self._gripper_percent()
                ),
                "gripper_angle_deg":
                    self._gripper_percent() * min(
                        self.gripper_settings.snapshot()["max_opening_mm"]
                        / ANGLE_REFERENCE_OPENING_MM,
                        1.0,
                    ) * DEFAULT_MAX_ANGLE_DEG,
                "gripper_settings": self.gripper_settings.snapshot(),
                "pose": self._pose(),
                "points": self.points,
                "view_point_index": self.view_point_index,
                "estop": self.estop,
                "busy": self.busy,
                "jog_active": self.jog_active,
                "limit_warning": self.limit_warning,
                "message": self.message,
                "logs": list(self.logs),
                "speed_percent": self.speed_percent,
                "step_percent": self.step_percent,
                "gripper_speed_mm_s": self.gripper_speed_mm_s,
                "motion_acceleration_deg_s2":
                    self.motion_settings.snapshot()["acceleration_deg_s2"],
                "steps": {
                    "linear_m": self.linear_step_m,
                    "orientation_deg": self.orientation_step_deg,
                    "joint_deg": self.joint_step_deg,
                    "motion_speed_deg_s": self.motion_speed_deg_s,
                },
        }

    def set_speed_percent(self, value: float) -> bool:
        with self._lock:
            self.speed_percent = normalize_speed_percent(value)
            self._apply_motion_settings()
            return True

    def set_step_percent(self, value: float) -> bool:
        with self._lock:
            self.step_percent = normalize_speed_percent(value)
            self._apply_motion_settings()
            return True

    def set_joint_mit_gain(self, index: int, kp: float, kd: float) -> bool:
        try:
            settings = self.mit_gain_settings.set_joint(index, kp, kd)
        except ValueError as exc:
            self.message = str(exc)
            return False
        joint_index = int(index)
        gain = settings["applied"]
        self.message = (
            f"J{joint_index + 1} MIT 增益已应用："
            f"KP {gain['kp'][joint_index]:.2f}，"
            f"KD {gain['kd'][joint_index]:.2f}"
        )
        self._log(self.message)
        return True

    def restore_joint_mit_gain(self, index: int) -> bool:
        joint_index = int(index)
        if not 0 <= joint_index < 6:
            self.message = "关节编号必须是 J1～J6"
            return False
        defaults = self.mit_gain_settings.snapshot()["default"]
        return self.set_joint_mit_gain(
            joint_index,
            defaults["kp"][joint_index],
            defaults["kd"][joint_index],
        )

    def set_motion_acceleration(self, value: float) -> bool:
        try:
            self.motion_settings.set_acceleration(value)
        except ValueError as exc:
            self.message = str(exc)
            return False
        self._apply_motion_settings()
        self.message = "六轴加速度已设置"
        return True

    def set_gripper_speed(self, value: float) -> bool:
        with self._lock:
            self.gripper_speed_mm_s = normalize_gripper_speed_mm_s(value)
            return True

    def set_gripper_max_opening(self, opening_mm: float) -> bool:
        with self._lock:
            self.gripper_settings.set_max_opening(opening_mm)
            self.message = f"夹爪最大开度已设置：{float(opening_mm):.1f} mm"
            self._log(self.message)
            return True

    def set_gripper_contact_sensitivity(self, value: float) -> bool:
        with self._lock:
            self.gripper_settings.set_contact_sensitivity(value)
            self.message = (
                "夹物自动停灵敏度已设置："
                f"{self.gripper_settings.snapshot()['contact_sensitivity']}"
            )
            self._log(self.message)
            return True

    def set_gripper_force(self, value: float) -> bool:
        with self._lock:
            self.gripper_settings.set_grip_force(value)
            force = self.gripper_settings.snapshot()["grip_force_percent"]
            self.message = f"夹紧力度已设置：{force}"
            self._log(self.message)
            return True

    def set_motion_speed(self, value: float) -> bool:
        return self.set_speed_percent(
            float(value) / motion_speed_deg_s(100.0) * 100.0
        )

    def _apply_q(self, q: np.ndarray) -> bool:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape[0] < 6 or not np.all(np.isfinite(q)):
            return False
        for index, (lo, hi) in enumerate(HARDWARE_LIMITS_DEG):
            q[index] = np.clip(q[index], np.deg2rad(lo), np.deg2rad(hi))
        self.q[:6] = q[:6]
        return True

    def _move_q_safely(self, target, cancel_check=None) -> bool:
        target = np.asarray(target, dtype=float).reshape(-1)
        if target.shape[0] != 6 or not np.all(np.isfinite(target)):
            return False
        start = self.q[:6].copy()
        max_error = float(np.max(np.abs(target - start)))
        speed = np.deg2rad(self.motion_speed_deg_s)
        if max_error < 0.001:
            self.q[:6] = target
            return True
        total_time = 2.0 * max_error / speed
        steps = max(2, int(np.ceil(total_time / 0.02)))
        timeline = np.linspace(0.0, total_time, steps)
        scale = timeline / total_time
        smooth = 10.0 * scale**3 - 15.0 * scale**4 + 6.0 * scale**5
        for index, amount in enumerate(smooth):
            if self._reset_requested.is_set() or self._stop_requested.is_set() or (
                cancel_check is not None and cancel_check()
            ):
                return False
            self.q[:6] = start + amount * (target - start)
            if index + 1 < steps:
                time.sleep(total_time / (steps - 1))
        self.q[:6] = target
        return True

    def _move_q_path_safely(self, path, cancel_check=None) -> bool:
        waypoints = np.asarray(path, dtype=float)
        if waypoints.ndim != 2 or waypoints.shape[1] != 6:
            return False
        if waypoints.shape[0] == 0 or not np.all(np.isfinite(waypoints)):
            return False

        points = np.vstack((self.q[:6], waypoints))
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        total_length = float(cumulative[-1])
        if total_length < 0.001:
            self.q[:6] = points[-1]
            return True

        speed = np.deg2rad(self.motion_speed_deg_s)
        total_time = 2.0 * total_length / speed
        steps = max(2, int(np.ceil(total_time / 0.02)))
        timeline = np.linspace(0.0, 1.0, steps)
        smooth = 10.0 * timeline**3 - 15.0 * timeline**4 + 6.0 * timeline**5
        progress = smooth * total_length
        for index, distance in enumerate(progress):
            if self._reset_requested.is_set() or self._stop_requested.is_set() or (
                cancel_check is not None and cancel_check()
            ):
                return False
            segment = min(
                max(np.searchsorted(cumulative, distance, side="right") - 1, 0),
                len(segment_lengths) - 1,
            )
            segment_start = cumulative[segment]
            segment_span = float(segment_lengths[segment])
            scale = (
                0.0
                if segment_span <= 1e-12
                else float((distance - segment_start) / segment_span)
            )
            self.q[:6] = points[segment] + scale * (
                points[segment + 1] - points[segment]
            )
            if index + 1 < steps:
                time.sleep(total_time / (steps - 1))
        self.q[:6] = points[-1]
        return True

    def capture_program_point(self) -> dict[str, Any]:
        with self._lock:
            return {
                "joints_deg": self._hardware_joints_deg(),
                "pose": self._pose(),
                "gripper_percent": self._gripper_percent(),
                "motion": "linear" if self.mode == "linear" else "axis",
                "gripper_action": "hold",
            }

    def capture_variable_program_point(self) -> dict[str, Any]:
        point = self.capture_program_point()
        point["position_source"] = "mqtt"
        point["height_source"] = "current"
        point["motion"] = "linear"
        return point

    def execute_program_row(
        self,
        row: dict[str, Any],
        cancel_check=None,
        status_callback=None,
        runtime_position=None,
        wait_for_settle: bool = True,
    ) -> bool:
        with self._lock:
            self.stop_jog()
            if self.estop:
                return False
            if str(row.get("position_source", "fixed")).lower() == "mqtt":
                if runtime_position is None:
                    self.message = "可变位置点缺少 MQTT x、y、z"
                    return False
                try:
                    target = solve_pose_target_q(
                        self.model,
                        self.data,
                        self.end_frame_id,
                        row.get("pose", {}),
                        (
                            runtime_position["x"],
                            runtime_position["y"],
                            runtime_position["z"],
                        ),
                        self.q[:6],
                        rotation_deg=runtime_position.get("rotation_deg"),
                    )
                except (KeyError, MotionPlanError) as exc:
                    if isinstance(exc, MotionPlanError):
                        self.limit_warning = {
                            "title": exc.title,
                            "kind": exc.kind,
                            "reason": exc.reason,
                            "message": str(exc),
                            "details": exc.details,
                        }
                    else:
                        self.limit_warning = {
                            "title": "目标数据错误",
                            "kind": "input_error",
                            "reason": "invalid_pose_input",
                            "message": f"目标点数据无效：{exc}，本次没有移动。",
                            "details": [
                                {"label": "缺少字段", "value": str(exc)},
                            ],
                        }
                    self.message = self.limit_warning["message"]
                    return False
            else:
                try:
                    target = np.deg2rad(
                        np.asarray(row.get("joints_deg", []), dtype=float)
                    )
                except (TypeError, ValueError):
                    return False
                if target.shape[0] != 6 or not np.all(np.isfinite(target)):
                    return False
            if status_callback is not None:
                status_callback("planning")
            self.message = f"正在规划点位 {row.get('name', '')}"
            if str(row.get("motion", "axis")).lower() == "linear":
                try:
                    path = plan_linear_joint_path(
                        self.model,
                        self.data,
                        self.end_frame_id,
                        self.q[:6],
                        target,
                        cancel_check=cancel_check,
                    )
                except MotionPlanError as exc:
                    self.limit_warning = {
                        "title": exc.title,
                        "kind": exc.kind,
                        "reason": exc.reason,
                        "message": str(exc),
                        "details": exc.details,
                    }
                    return False
                if status_callback is not None:
                    status_callback("executing")
                self.message = f"正在执行点位 {row.get('name', '')}"
                if not self._move_q_path_safely(path, cancel_check):
                    return False
            else:
                if status_callback is not None:
                    status_callback("executing")
                self.message = f"正在执行点位 {row.get('name', '')}"
                if not self._move_q_safely(target, cancel_check):
                    return False

            action = str(row.get("gripper_action", "hold")).lower()
            if action == "open":
                if not self._move_gripper_percent(1.0, cancel_check):
                    return False
            elif action == "close":
                if not self._move_gripper_percent(0.0, cancel_check):
                    return False
            self.message = f"点位 {row.get('name', '')} 到达"
            self._log(self.message)
            if status_callback is not None:
                status_callback("completed")
            return True

    def jog(self, key: str) -> bool:
        with self._lock:
            if self.estop:
                self.message = "急停已触发，请先复位"
                return False
            key = str(key).lower()
            return self._jog_pose(key)

    def manual_jog(self, index: int, direction) -> bool:
        with self._lock:
            if self.estop:
                self.message = "急停已触发，请先复位"
                return False
            if self.mode != "manual_axis":
                self.message = "请先进入手动轴模式"
                return False
            if not 0 <= int(index) < 6:
                return False
            if isinstance(direction, str):
                step = {"+": 1.0, "-": -1.0}.get(direction.strip(), 0.0)
            else:
                step = float(direction)
            if step not in (-1.0, 1.0):
                return False
            lo, hi = HARDWARE_LIMITS_DEG[int(index)]
            current = float(self.q[int(index)])
            requested = current + np.deg2rad(self.motion_speed_deg_s * 0.1) * step
            limited = float(np.clip(requested, np.deg2rad(lo), np.deg2rad(hi)))
            if abs(limited - requested) > 1e-9:
                side = "正" if step > 0 else "负"
                self.limit_warning = {
                    "joint": int(index) + 1,
                    "side": side,
                    "title": "关节限位",
                    "kind": "joint_limit",
                    "reason": "joint_limit",
                    "message": "本次目标没有修改，只能向反方向移动。",
                    "details": [
                        {
                            "label": "受影响轴",
                            "value": f"J{int(index) + 1}",
                        },
                        {"label": "限制方向", "value": f"{side}方向"},
                        {
                            "label": "允许范围",
                            "value": f"{lo:.1f}° ～ {hi:.1f}°",
                        },
                    ],
                }
                self.message = self.limit_warning["message"]
                self._log(self.message)
                if abs(limited - current) < 1e-9:
                    return False
            else:
                self.limit_warning = None
            target = self.q[:6].copy()
            target[int(index)] = limited
            if not self._move_q_safely(target):
                return False
            self.message = f"J{int(index) + 1} {np.degrees(self.q[int(index)]):.2f}°"
            self._log(self.message)
            return True

    def start_jog(self, key: str) -> bool:
        return self._start_continuous_jog("pose", key=key)

    def start_axis_jog(self, index: int, direction) -> bool:
        try:
            axis_index = int(index)
        except (TypeError, ValueError):
            return False
        step = str(direction).strip()
        if not 0 <= axis_index < 6 or step not in ("+", "-"):
            return False
        return self._start_continuous_jog(
            "axis",
            index=axis_index,
            direction=1.0 if step == "+" else -1.0,
        )

    def stop_jog(self) -> bool:
        self._jog_stop.set()
        return True

    def _start_continuous_jog(self, kind: str, **params) -> bool:
        request = (kind, tuple(sorted(params.items())))
        previous_thread = None
        with self._lock:
            if self.jog_active:
                if self._jog_request == request:
                    self._jog_stop.clear()
                    self.message = "点动继续"
                    return True
                self.stop_jog()
                previous_thread = self._jog_thread
        if previous_thread is not None:
            previous_thread.join(timeout=0.75)
        with self._lock:
            if self.jog_active:
                self.message = "上一次点动仍在停止，请稍后再试"
                return False
            if self.estop:
                self.message = "急停已触发，请先复位"
                return False
            self.resume_motion()
            self._jog_stop.clear()
            self._jog_request = request
            self.jog_active = True
            self._jog_thread = threading.Thread(
                target=self._run_continuous_jog,
                args=(kind, params),
                name=f"sim-continuous-{kind}",
                daemon=True,
            )
            self._jog_thread.start()
            return True

    def _run_continuous_jog(self, kind: str, params: dict[str, Any]) -> None:
        interval = 0.02
        started = time.monotonic()
        next_tick = started
        stop_started: float | None = None
        try:
            while True:
                now = time.monotonic()
                if self._jog_stop.is_set():
                    if stop_started is None:
                        stop_started = now
                    ramp = max(0.0, 1.0 - (now - stop_started) / 0.12)
                    if ramp <= 0.0:
                        break
                else:
                    ramp = min(1.0, (now - started) / 0.18)
                with self._lock:
                    if (
                        self.estop
                        or self._reset_requested.is_set()
                        or self._stop_requested.is_set()
                    ):
                        break
                    if kind == "axis":
                        target = self.q[:6].copy()
                        target[params["index"]] += np.deg2rad(
                            self.motion_speed_deg_s * interval * ramp
                        ) * params["direction"]
                        lo, hi = HARDWARE_LIMITS_DEG[params["index"]]
                        target[params["index"]] = np.clip(
                            target[params["index"]],
                            np.deg2rad(lo),
                            np.deg2rad(hi),
                        )
                    else:
                        target = self._continuous_pose_target(
                            params["key"],
                            interval * ramp,
                            self.q[:6],
                        )
                        if target is None:
                            if self.limit_warning is None:
                                self.limit_warning = {
                                    "title": "逆解未收敛",
                                    "kind": "ik_unreachable",
                                    "reason": "ik_not_converged",
                                    "message": "该方向逆解求解未收敛，本次运动已停止。",
                                    "details": [],
                                }
                            self.message = self.limit_warning["message"]
                            self._log(self.message)
                            break
                    self.q[:6] = target
                next_tick += interval
                time.sleep(max(0.0, next_tick - time.monotonic()))
        finally:
            with self._lock:
                self.jog_active = False
                self._jog_thread = None

    def _continuous_pose_target(
        self,
        key: str,
        time_scale: float,
        base_q,
    ) -> np.ndarray | None:
        base_q = np.asarray(base_q, dtype=float)[:6]
        model_q = pad_q_for_model(self.model, base_q, 6)
        position, rotation, _ = compute_fk(self.model, model_q)
        if self.mode == "linear":
            deltas = {
                "w": np.array([0.0, 0.0, 1.0]),
                "s": np.array([0.0, 0.0, -1.0]),
                "a": np.array([0.0, 1.0, 0.0]),
                "d": np.array([0.0, -1.0, 0.0]),
                "q": np.array([-1.0, 0.0, 0.0]),
                "e": np.array([1.0, 0.0, 0.0]),
            }
            if key not in deltas:
                return None
            distance = self.motion_speed_deg_s * time_scale / 200.0
            target = pin.SE3(rotation, position + deltas[key] * distance)
        else:
            axes = {
                "w": np.array([0.0, 1.0, 0.0]),
                "s": np.array([0.0, -1.0, 0.0]),
                "a": np.array([1.0, 0.0, 0.0]),
                "d": np.array([-1.0, 0.0, 0.0]),
                "q": np.array([0.0, 0.0, 1.0]),
                "e": np.array([0.0, 0.0, -1.0]),
            }
            if key not in axes:
                return None
            angle = np.deg2rad(self.motion_speed_deg_s * time_scale)
            target = pin.SE3(rotation @ pin.exp3(axes[key] * angle), position)
        result = solve_ik(
            self.model,
            self.data,
            self.end_frame_id,
            target,
            base_q,
            IKParams(max_iter=80, tolerance=1e-5, step_size=0.5, damping=1e-6),
            controlled_joints=6,
        )
        if not result.success:
            self.limit_warning = {
                "title": "逆解未收敛",
                "kind": "ik_unreachable",
                "reason": "ik_not_converged",
                "message": "该方向逆解求解未收敛，本次没有移动。",
                "details": [
                    {"label": "IK 误差", "value": f"{result.error:.5f}"},
                ],
            }
            return None
        candidate = np.asarray(result.q[:6], dtype=float)
        limits = joint_limit_details(self.model, candidate)
        if limits:
            self.limit_warning = {
                "title": "关节限位",
                "kind": "joint_limit",
                "reason": "joint_limit",
                "message": "逆解结果超出关节限位，本次没有移动。",
                "details": limits,
            }
            return None
        self.limit_warning = None
        return candidate

    def set_joint_positions(self, positions_deg) -> bool:
        with self._lock:
            if self.estop:
                self.message = "急停已触发，请先复位"
                return False
            try:
                values = np.asarray(positions_deg, dtype=float).reshape(-1)
                if values.shape[0] == 8 and np.allclose(values[6:], 0.0):
                    values = values[:6]
            except (TypeError, ValueError):
                values = np.array([], dtype=float)
            if values.shape[0] != 6 or not np.all(np.isfinite(values)):
                self.limit_warning = {
                    "title": "轴位置无效",
                    "kind": "joint_input",
                    "reason": "invalid_joint_input",
                    "message": "必须完整输入 J1～J6 六个有限数值角度。",
                    "details": [{"label": "输入格式", "value": "J1～J6"}],
                }
                self.message = self.limit_warning["message"]
                return False
            invalid = [
                index + 1
                for index, (lo, hi) in enumerate(HARDWARE_LIMITS_DEG)
                if values[index] < lo - 1e-9 or values[index] > hi + 1e-9
            ]
            if invalid:
                self.limit_warning = {
                    "title": "轴位置超出限位",
                    "kind": "joint_limit",
                    "reason": "joint_limit",
                    "message": "输入位置未修改。",
                    "details": [
                        {
                            "label": f"J{index}",
                            "value": f"{values[index - 1]:.1f}°",
                            "limit": (
                                f"{HARDWARE_LIMITS_DEG[index - 1][0]:.0f}° ～ "
                                f"{HARDWARE_LIMITS_DEG[index - 1][1]:.0f}°"
                            ),
                        }
                        for index in invalid
                    ],
                }
                self.message = self.limit_warning["message"]
                self._log(self.message)
                return False
            if not self._move_q_safely(np.deg2rad(values)):
                return False
            self.limit_warning = None
            self.message = "J1～J6 轴位置已设置"
            self._log(self.message)
            return True

    def set_pose_position(self, value) -> bool:
        with self._lock:
            if self.estop:
                self.message = "急停已触发，请先复位"
                return False
            try:
                position, pose = normalize_pose_command(value)
                target = solve_pose_target_q(
                    self.model,
                    self.data,
                    self.end_frame_id,
                    pose,
                    position,
                    self.q[:6],
                )
            except MotionPlanError as exc:
                self.limit_warning = {
                    "title": exc.title,
                    "kind": exc.kind,
                    "reason": exc.reason,
                    "message": str(exc),
                    "details": exc.details,
                }
                self.message = str(exc)
                self._log(self.message)
                return False
            if not self._move_q_safely(target):
                self.message = "XYZ/RPY 点到点运动未完成"
                return False
            self.q[:6] = target
            self.limit_warning = None
            self.message = "XYZ/RPY 点到点目标已到达"
            self._log(self.message)
            return True

    def _jog_joint(self, key: str) -> bool:
        direction = {"numpadadd": 1.0, "numpadsubtract": -1.0,
                     "+": 1.0, "-": -1.0, "=": 1.0, "equal": 1.0,
                     "minus": -1.0}.get(key, 0.0)
        if not direction:
            return False
        target = self.q[:6].copy()
        target[self.selected_joint] += np.deg2rad(self.joint_step_deg) * direction
        lo, hi = HARDWARE_LIMITS_DEG[self.selected_joint]
        target[self.selected_joint] = np.clip(
            target[self.selected_joint], np.deg2rad(lo), np.deg2rad(hi))
        if not self._move_q_safely(target):
            return False
        self._log(f"J{self.selected_joint + 1} {np.degrees(self.q[self.selected_joint]):.2f}°")
        return True

    def _jog_pose(self, key: str) -> bool:
        position, rotation, _ = compute_fk(self.model, self.q)
        if self.mode == "linear":
            deltas = {
                "w": np.array([0.0, 0.0, 1.0]),
                "s": np.array([0.0, 0.0, -1.0]),
                "a": np.array([0.0, 1.0, 0.0]),
                "d": np.array([0.0, -1.0, 0.0]),
                "q": np.array([-1.0, 0.0, 0.0]),
                "e": np.array([1.0, 0.0, 0.0]),
            }
            if key not in deltas:
                return False
            target_position = position + deltas[key] * self.linear_step_m
            target = pin.SE3(rotation, target_position)
            result = solve_ik(
                self.model,
                self.data,
                self.end_frame_id,
                target,
                self.q,
                controlled_joints=6,
            )
        else:
            axes = {
                "w": np.array([0.0, 1.0, 0.0]),
                "s": np.array([0.0, -1.0, 0.0]),
                "a": np.array([1.0, 0.0, 0.0]),
                "d": np.array([-1.0, 0.0, 0.0]),
                "q": np.array([0.0, 0.0, 1.0]),
                "e": np.array([0.0, 0.0, -1.0]),
            }
            if key not in axes:
                return False
            angle = np.deg2rad(self.orientation_step_deg)
            target_rotation = rotation @ pin.exp3(axes[key] * angle)
            target = pin.SE3(target_rotation, position)
        result = solve_ik(
                self.model,
                self.data,
                self.end_frame_id,
                target,
                self.q,
            IKParams(max_iter=300, tolerance=1e-5, step_size=0.5, damping=1e-6),
                controlled_joints=6,
            )
        if not result.success:
            self.limit_warning = {
                "title": "逆解未收敛",
                "kind": "ik_unreachable",
                "reason": "ik_not_converged",
                "message": "目标位姿逆解求解未收敛，本次没有移动。",
                "details": [
                    {"label": "IK 误差", "value": f"{result.error:.5f}"},
                ],
            }
            self.message = self.limit_warning["message"]
            self._log(self.message)
            return False
        candidate = np.asarray(result.q[:6], dtype=float)
        limits = joint_limit_details(self.model, candidate)
        if limits:
            self.limit_warning = {
                "title": "关节限位",
                "kind": "joint_limit",
                "reason": "joint_limit",
                "message": "逆解结果超出关节限位，本次没有移动。",
                "details": limits,
            }
            self.message = self.limit_warning["message"]
            self._log(self.message)
            return False
        padded = pad_q_for_model(self.model, candidate, 6)
        actual_position, actual_rotation, _ = compute_fk(self.model, padded)
        position_error = float(np.linalg.norm(actual_position - target.translation))
        orientation_error = float(
            np.linalg.norm(pin.log3(actual_rotation.T @ target.rotation))
        )
        if position_error > 0.0005 or orientation_error > np.deg2rad(0.1):
            self.limit_warning = {
                "title": "位姿误差超限",
                "kind": "pose_accuracy",
                "reason": "pose_accuracy",
                "message": "逆解结果未达到位姿精度，本次没有移动。",
                "details": [
                    {
                        "label": "位置误差",
                        "value": f"{position_error * 1000:.2f} mm",
                    },
                    {
                        "label": "姿态误差",
                        "value": f"{np.degrees(orientation_error):.3f}°",
                    },
                ],
            }
            self.message = self.limit_warning["message"]
            self._log(self.message)
            return False
        if self.mode == "linear":
            try:
                path = plan_linear_joint_path(
                    self.model,
                    self.data,
                    self.end_frame_id,
                    self.q[:6],
                    candidate,
                )
            except MotionPlanError as exc:
                self.limit_warning = {
                    "title": exc.title,
                    "kind": exc.kind,
                    "reason": exc.reason,
                    "message": str(exc),
                    "details": exc.details,
                }
                return False
            if not self._move_q_path_safely(path):
                return False
        elif not self._move_q_safely(candidate):
            return False
        self.q[:6] = candidate
        self.limit_warning = None
        self.message = f"{self.mode} {key.upper()} 目标已更新"
        self._log(self.message)
        return True

    def select_joint(self, index: int) -> bool:
        self._jog_stop.set()
        if not 0 <= int(index) < 6:
            return False
        self.selected_joint = int(index)
        self.mode = "manual_axis"
        self._apply_motion_settings()
        self.message = f"已选择 J{index + 1}"
        return True

    def set_mode(self, mode: str) -> bool:
        self._jog_stop.set()
        if mode not in ("linear", "orientation", "manual_axis"):
            return False
        self.mode = mode
        self._apply_motion_settings()
        self.message = f"模式：{mode}"
        return True

    def set_gripper(self, value: float) -> bool:
        with self._lock:
            if self.estop:
                return False
            if not self._move_gripper_percent(value):
                return False
            self.message = f"夹爪开度 {self._gripper_percent() * 100:.1f}%"
            self._log(self.message)
            return True

    def add_point(self, name: str = "") -> bool:
        return self.save_point(name=name)

    def save_point(self, index: int | None = None, name: str = "") -> bool:
        with self._lock:
            if self.estop:
                return False
            if index is None:
                target_index = next(
                    (i for i, point in enumerate(self.points) if point is None),
                    -1,
                )
            else:
                target_index = int(index)
            if not 0 <= target_index < MAX_TEACH_POINTS:
                self.message = "P1～P10 已全部保存，请先删除或覆盖一个点位"
                self._log(self.message)
                return False
            name = str(name).strip() or f"P{target_index + 1}"
            point = {
                "name": name,
                "joints_deg": self._hardware_joints_deg(),
                "gripper_percent": self._gripper_percent(),
                "pose": self._pose(),
            }
            self.points[target_index] = point
            self._save_points()
            self._log(f"保存示教点 {name} 到 P{target_index + 1}")
            return True

    def view_point(self, index: int) -> bool:
        with self._lock:
            if not 0 <= int(index) < MAX_TEACH_POINTS:
                return False
            self.view_point_index = int(index)
            point = self.points[int(index)]
            label = point.get("name", f"P{index + 1}") if point else f"P{index + 1} 空闲"
            self.message = f"查看示教点 {label}"
            self._log(self.message)
            return True

    def delete_point(self, index: int) -> bool:
        with self._lock:
            if not 0 <= int(index) < MAX_TEACH_POINTS or self.points[int(index)] is None:
                return False
            removed = self.points[int(index)]
            self.points[int(index)] = None
            if self.view_point_index == int(index):
                self.view_point_index = -1
            self._save_points()
            self._log(f"删除示教点 {removed.get('name', index + 1)}")
            return True

    def load_point(self, index: int) -> bool:
        with self._lock:
            if (
                self.estop
                or self.busy
                or not 0 <= int(index) < MAX_TEACH_POINTS
                or self.points[int(index)] is None
            ):
                return False
            point = self.points[int(index)]
            q = np.deg2rad(np.asarray(point["joints_deg"], dtype=float))
            if not self._move_q_safely(q[:6]):
                return False
            if not self._move_gripper_percent(
                float(point.get("gripper_percent", 0.0))
            ):
                return False
            self.message = f"已载入示教点 {point.get('name', index + 1)}"
            self._log(self.message)
            return True

    def clear_points(self) -> bool:
        with self._lock:
            self.points = [None] * MAX_TEACH_POINTS
            self.view_point_index = -1
            self._save_points()
            self._log("清空全部示教点")
            return True

    def emergency_stop(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.set()
        with self._lock:
            self.estop = True
            self.message = "仿真急停已触发"
            self._log(self.message)
            return True

    def stop_motion(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.set()
        self._reset_requested.set()
        self.busy = False
        self.message = "已停止运动，控制保持使能"
        self._log(self.message)
        return True

    def resume_motion(self) -> bool:
        self._stop_requested.clear()
        self._reset_requested.clear()
        return True

    def enable_control(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.clear()
        self._reset_requested.clear()
        with self._lock:
            self.estop = False
            self.message = "已上使能，保持当前位置"
            self._log(self.message)
            return True

    def reset(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.clear()
        self._reset_requested.set()
        with self._lock:
            self._reset_requested.clear()
            self.estop = False
            self.busy = False
            self.q = pin.neutral(self.model).astype(float).copy()
            self.message = "已复位到仿真零位"
            self._log(self.message)
            return True


class RobotWebApp:
    def __init__(self, simulator: TeachSimulator, visualizer):
        motion_settings = getattr(simulator, "motion_settings", None)
        if not isinstance(motion_settings, MotionSettingsStore):
            motion_settings = MotionSettingsStore()
        self.motion_settings = motion_settings
        simulator.motion_settings = motion_settings
        mit_gain_settings = getattr(simulator, "mit_gain_settings", None)
        if not isinstance(mit_gain_settings, MitGainSettingsStore):
            mit_gain_settings = MitGainSettingsStore()
        self.mit_gain_settings = mit_gain_settings
        simulator.mit_gain_settings = mit_gain_settings
        apply_motion_settings = getattr(simulator, "_apply_motion_settings", None)
        if callable(apply_motion_settings):
            apply_motion_settings()
        self.simulator = simulator
        self.home_simulator = simulator
        self.program_store = None
        self.mqtt_program = None
        self.teaching_program = None
        self.program_lock = threading.RLock()
        self.program_move_lock = threading.RLock()
        self.program_move_cancel = threading.Event()
        self.program_move_thread: threading.Thread | None = None
        self.program_move_status: dict[str, Any] = {
            "active": False,
            "phase": "idle",
            "program": None,
            "row_id": None,
            "row_name": None,
            "message": "",
        }
        self.visualizer = visualizer
        self._model_lock = threading.RLock()
        self._backend_lock = threading.RLock()
        self._visualizer_error = ""
        self._model_refresh_stop = threading.Event()
        self._model_refresh_thread: threading.Thread | None = None

    @property
    def backend_lock(self) -> threading.RLock:
        return self._backend_lock

    def swap_simulator(self, simulator):
        with self._backend_lock:
            previous = self.simulator
            self.simulator = simulator
            return previous

    def program_move_snapshot(self) -> dict[str, Any]:
        with self.program_move_lock:
            return dict(self.program_move_status)

    def program_move_active(self) -> bool:
        with self.program_move_lock:
            return bool(self.program_move_status.get("active"))

    def begin_program_move(
        self,
        key: str,
        row: dict[str, Any],
        runtime_position: dict[str, float] | None = None,
    ) -> tuple[bool, str]:
        with self.program_move_lock:
            if self.program_move_status.get("active"):
                return False, "正在移动到其他点位，请等待完成或点击停止"
            self.program_move_cancel.clear()
            row_name = str(row.get("name") or "点位")
            self.program_move_status = {
                "active": True,
                "phase": "planning",
                "program": key,
                "row_id": str(row.get("id") or ""),
                "row_name": row_name,
                "message": f"正在移动到 {key} {row_name}",
            }
            self.program_move_thread = threading.Thread(
                target=self._run_program_move,
                args=(key, dict(row), runtime_position),
                name=f"robot-move-{key}-{row_name}",
                daemon=True,
            )
            self.program_move_thread.start()
        return True, f"开始移动到 {key} {row_name}"

    def _run_program_move(
        self,
        key: str,
        row: dict[str, Any],
        runtime_position: dict[str, float] | None = None,
    ) -> None:
        row_name = str(row.get("name") or "点位")
        ok = False
        message = f"{key} {row_name} 移动失败"
        try:
            row["gripper_action"] = "hold"
            backend = self.simulator

            def report_phase(phase: str):
                labels = {
                    "planning": "正在规划",
                    "executing": "正在执行",
                    "completed": "执行完成",
                }
                label = labels.get(phase, phase)
                with self.program_move_lock:
                    self.program_move_status.update({
                        "phase": phase,
                        "message": f"{label} {key} {row_name}",
                    })

            execute_kwargs = {
                "cancel_check": self.program_move_cancel.is_set,
                "status_callback": report_phase,
                "wait_for_settle": True,
            }
            if runtime_position is not None:
                execute_kwargs["runtime_position"] = runtime_position
            ok = backend.execute_program_row(row, **execute_kwargs)
            backend_message = getattr(backend, "message", "")
            message = (
                f"{key} {row_name} 移动完成"
                if ok
                else (
                    backend_message
                    if isinstance(backend_message, str) and backend_message
                    else f"{key} {row_name} 移动失败"
                )
            )
        except Exception as exc:
            message = f"{key} {row_name} 移动失败：{exc}"
        finally:
            with self.program_move_lock:
                self.program_move_status = {
                    "active": False,
                    "phase": "completed" if ok else "idle",
                    "program": key,
                    "row_id": str(row.get("id") or ""),
                    "row_name": row_name,
                    "message": message,
                }
                self.program_move_thread = None

    def stop_program_move(self) -> bool:
        self.program_move_cancel.set()
        return True

    def refresh_model(self) -> None:
        with self._model_lock:
            model_q = None
            try:
                simulator = self.simulator
                model_q = simulator.model_q_snapshot()
                self.visualizer.update(model_q)
                self._visualizer_error = ""
            except Exception as exc:
                self._visualizer_error = str(exc)
                try:
                    if model_q is None:
                        raise RuntimeError("无法读取模型关节状态")
                    window = self.visualizer.meshcat.window
                    window.zmq_socket.close(0)
                    window.connect_zmq()
                    self.visualizer.update(model_q)
                    self._visualizer_error = ""
                except Exception:
                    pass

    def start_model_refresh_loop(self) -> None:
        with self._model_lock:
            if self._model_refresh_thread is not None and self._model_refresh_thread.is_alive():
                return
            self._model_refresh_stop.clear()
            self._model_refresh_thread = threading.Thread(
                target=self._run_model_refresh_loop,
                name="meshcat-model-refresh",
                daemon=True,
            )
            self._model_refresh_thread.start()

    def stop_model_refresh_loop(self) -> None:
        self._model_refresh_stop.set()
        thread = self._model_refresh_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._model_refresh_thread = None

    def _run_model_refresh_loop(self) -> None:
        while not self._model_refresh_stop.wait(0.05):
            self.refresh_model()

    def meshcat_url(self) -> str:
        try:
            return self.visualizer.meshcat.url()
        except Exception:
            return ""

    @property
    def visualizer_error(self) -> str:
        return self._visualizer_error


def pad_q(model: pin.Model, q: np.ndarray) -> np.ndarray:
    return pad_q_for_model(model, np.asarray(q, dtype=float), 6)

