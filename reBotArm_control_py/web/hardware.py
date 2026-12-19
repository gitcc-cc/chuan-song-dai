"""B601-RS 真实机械臂网页后端。

与 :mod:`web.teach_sim` 使用相同的命令接口，但通过 RebotArmEndPose
驱动真实 RS 电机。启动时只连接并读取反馈，用户点击“复位”后才使能控制。
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin

from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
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
    DEFAULT_GRIP_FORCE_PERCENT,
    GripperSettingsStore,
    normalize_grip_force_percent,
)
from web.motion_planning import (
    MotionPlanError,
    joint_limit_details,
    normalize_pose_command,
    plan_linear_joint_path,
    solve_pose_target_q,
)
from web.motion_settings import (
    DEFAULT_MOTION_ACCELERATION_DEG_S2,
    MotionSettingsStore,
)
from web.mit_gain_settings import MitGainSettingsStore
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


class TeachHardware:
    """真实 B601-RS 控制器，接口与 TeachSimulator 对齐。"""

    def __init__(
        self,
        channel: str,
        hw_yaml: str | None = None,
        points_path: Path | None = None,
        gripper_angle_max_deg: float = 345.0,
        can_bitrate: int | None = None,
        gripper_settings: GripperSettingsStore | None = None,
        motion_settings: MotionSettingsStore | None = None,
        mit_gain_settings: MitGainSettingsStore | None = None,
    ) -> None:
        self.channel = str(channel).strip()
        if not self.channel:
            raise ValueError("必须指定 CAN 或串口设备，例如 can0、can1、/dev/ttyACM0")
        self.robot = RebotArm(hw_yaml=hw_yaml, channel=self.channel)
        self.can_bitrate = int(can_bitrate) if can_bitrate is not None else None
        self.controller = RebotArmEndPose(self.robot)
        self.mit_gain_settings = mit_gain_settings or MitGainSettingsStore()
        self._apply_mit_gain_settings()
        self.model = load_robot_model()
        self.data = self.model.createData()
        self.end_frame_id = get_end_effector_frame_id(self.model)

        self.raw_q = np.zeros(max(7, self.robot.num_joints), dtype=np.float64)
        self._last_feedback_q: np.ndarray | None = None
        self._last_feedback_time: float | None = None
        self._actual_joint_velocities = np.zeros(6, dtype=np.float64)
        self._actual_joint_torques = np.zeros(6, dtype=np.float64)
        self.q = pin.neutral(self.model).astype(float).copy()
        self.mode = "linear"
        self.selected_joint = 0
        self.view_point_index = -1
        self.speed_percent = DEFAULT_SPEED_PERCENT
        self.step_percent = DEFAULT_STEP_PERCENT
        self.gripper_speed_mm_s = DEFAULT_GRIPPER_SPEED_MM_S
        self.gripper_settings = gripper_settings or GripperSettingsStore()
        self.motion_settings = motion_settings or MotionSettingsStore()
        self._apply_motion_settings()
        self.estop = False
        self.busy = False
        self.port_open = False
        self.connected = False
        self.control_enabled = False
        self.feedback_ok = False
        self.limit_warning = None
        self.message = "真实硬件未连接"
        self.points_path = points_path or Path(__file__).with_name("teach_points_hardware.json")
        self.points: list[dict[str, Any] | None] = self._load_points()
        self.logs: deque[str] = deque(maxlen=80)
        self._lock = threading.RLock()
        self._home_requested = threading.Event()
        self._stop_requested = threading.Event()
        self._reset_requested = threading.Event()
        self._jog_stop = threading.Event()
        self._jog_thread: threading.Thread | None = None
        self._jog_request: tuple[str, tuple[tuple[str, Any], ...]] | None = None
        self.jog_active = False
        self._reset_thread: threading.Thread | None = None
        self._gripper_zero_rad = 0.0
        self._gripper_full_angle_rad = float(np.deg2rad(gripper_angle_max_deg))
        self._gripper_max_rad = self._gripper_full_angle_rad
        self._apply_gripper_max_opening()
        self._apply_gripper_force()
        self._log(f"初始化真实硬件后端，端口 {self.channel}")

    def _apply_mit_gain_settings(self) -> None:
        gains = self.mit_gain_settings.snapshot()["applied"]
        kp = np.asarray(gains["kp"][:6], dtype=np.float64)
        kd = np.asarray(gains["kd"][:6], dtype=np.float64)
        for index in range(6):
            self.controller.set_joint_mit_gain(
                index,
                float(kp[index]),
                float(kd[index]),
            )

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
        motion_settings = getattr(self, "motion_settings", None)
        acceleration = (
            motion_settings.snapshot()["acceleration_deg_s2"]
            if motion_settings is not None
            else DEFAULT_MOTION_ACCELERATION_DEG_S2
        )
        self.controller.set_motion_speed_limit(
            np.deg2rad(self.motion_speed_deg_s)
        )
        self.controller.set_motion_acceleration_limit(
            np.deg2rad(acceleration)
        )

    def _log(self, text: str) -> None:
        self.logs.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def _gripper_percent(self) -> float:
        if not self.robot.has_gripper:
            return 0.0
        span = self._gripper_max_rad - self._gripper_zero_rad
        if abs(span) < 1e-9:
            return 0.0
        return float(np.clip((self.raw_q[6] - self._gripper_zero_rad) / span, 0.0, 1.0))

    def _gripper_rad(self, value: float) -> float:
        value = float(np.clip(value, 0.0, 1.0))
        return self._gripper_zero_rad + value * (self._gripper_max_rad - self._gripper_zero_rad)

    def _apply_gripper_max_opening(self) -> None:
        max_opening = float(
            self.gripper_settings.snapshot()["max_opening_mm"]
        )
        ratio = min(max_opening / ANGLE_REFERENCE_OPENING_MM, 1.0)
        self._gripper_max_rad = self._gripper_zero_rad + (
            self._gripper_full_angle_rad - self._gripper_zero_rad
        ) * ratio
        self.raw_q[6] = float(np.clip(
            self.raw_q[6], self._gripper_zero_rad, self._gripper_max_rad
        ))

    def _gripper_force_ratio(self) -> float:
        force = normalize_grip_force_percent(
            self.gripper_settings.snapshot().get(
                "grip_force_percent", DEFAULT_GRIP_FORCE_PERCENT
            )
        )
        return force / 100.0

    def _apply_gripper_force(self) -> None:
        try:
            base_kp = float(getattr(self.controller, "gripper_mit_base_kp", 0.0))
        except (TypeError, ValueError):
            return
        if base_kp <= 0.0:
            return
        self.controller.set_gripper_mit_gains(
            base_kp * self._gripper_force_ratio()
        )

    def _move_gripper_percent(self, value: float, cancel_check=None) -> bool:
        target_percent = float(np.clip(value, 0.0, 1.0))
        start_percent = self._gripper_percent()
        distance_mm = abs(
            self.gripper_settings.opening_mm(target_percent)
            - self.gripper_settings.opening_mm(start_percent)
        )
        if distance_mm < 1e-5:
            return True
        start_rad = float(self.raw_q[6])
        target_rad = self._gripper_rad(target_percent)
        total_time = 2.0 * distance_mm / self.gripper_speed_mm_s
        steps = max(2, int(np.ceil(total_time * 20.0)))
        timeline = np.linspace(0.0, total_time, steps)
        scale = timeline / total_time
        smooth = 10.0 * scale**3 - 15.0 * scale**4 + 6.0 * scale**5
        closing = target_percent < start_percent
        baseline_torque = 0.0
        previous_feedback_rad = start_rad
        contact_count = 0
        if closing:
            try:
                _, _, torques = self.robot.get_state(request_feedback=False)
                if len(torques) > 6:
                    baseline_torque = abs(float(torques[6]))
            except Exception:
                pass
        settings = self.gripper_settings.snapshot()
        sensitivity = int(settings.get("contact_sensitivity", 50))
        force_ratio = self._gripper_force_ratio()
        torque_threshold = max(
            0.02,
            (0.05 + (100 - sensitivity) * 0.0145) * force_ratio,
        )
        for index, amount in enumerate(smooth):
            if cancel_check is not None and cancel_check():
                return False
            current_rad = start_rad + amount * (target_rad - start_rad)
            self.controller.set_gripper_target(float(current_rad))
            if index + 1 < steps:
                time.sleep(total_time / (steps - 1))
            if closing:
                try:
                    feedback_q, _, torques = self.robot.get_state(
                        request_feedback=False
                    )
                    feedback_rad = float(feedback_q[6])
                    torque_rise = abs(float(torques[6]) - baseline_torque)
                    expected_step = abs(current_rad - start_rad) / max(index, 1)
                    actual_step = abs(feedback_rad - previous_feedback_rad)
                    position_lag = abs(current_rad - feedback_rad)
                    stalled = (
                        actual_step < max(1e-5, expected_step * 0.15)
                        or position_lag > max(np.deg2rad(1.0), expected_step * 1.5)
                    )
                    if torque_rise >= torque_threshold and stalled:
                        contact_count += 1
                    else:
                        contact_count = 0
                    previous_feedback_rad = feedback_rad
                    if contact_count >= 2:
                        hold_rad = feedback_rad
                        self.controller.set_gripper_target(hold_rad)
                        self.raw_q[6] = hold_rad
                        self._sync_model_q()
                        self.message = (
                            "夹到物体，自动停止；"
                            f"力度 {round(force_ratio * 100)}，灵敏度 {sensitivity}"
                        )
                        self._log(self.message)
                        return True
                except Exception:
                    pass
            self.raw_q[6] = current_rad
            self._sync_model_q()
        self.controller.set_gripper_target(target_rad)
        self.raw_q[6] = target_rad
        self._sync_model_q()
        return True

    def _sync_model_q(self) -> None:
        self.q = self._model_q_from_arm_q(self.raw_q[:6])

    def _model_q_from_arm_q(self, arm_q) -> np.ndarray:
        model_q = pad_q_for_model(self.model, np.asarray(arm_q, dtype=float)[:6], 6)
        if model_q.shape[0] > 7:
            lo = float(self.model.lowerPositionLimit[6])
            hi = float(self.model.upperPositionLimit[6])
            model_q[6] = lo + self._gripper_percent() * (hi - lo)
            model_q[7] = model_q[6]
        return model_q

    def model_q_snapshot(self) -> np.ndarray:
        arm_q = self.raw_q[:6]
        try:
            if self.connected and self.control_enabled and self.controller._running:
                arm_q = np.asarray(self.controller.joint_command[:6], dtype=float)
        except Exception:
            pass
        return self._model_q_from_arm_q(arm_q)

    def _sync_from_hardware(self) -> None:
        if not self.port_open:
            self._sync_model_q()
            return
        try:
            q, _, torques = self.robot.get_state()
            values = np.asarray(q, dtype=np.float64).reshape(-1)
            torque_values = np.asarray(torques, dtype=np.float64).reshape(-1)
            if values.shape[0] >= 6:
                feedback_q = values[:6].copy()
                now = time.monotonic()
                if (
                    self._last_feedback_q is not None
                    and self._last_feedback_time is not None
                ):
                    sample_dt = now - self._last_feedback_time
                    if 0.0 < sample_dt < 0.5:
                        sampled_velocity = (
                            feedback_q - self._last_feedback_q
                        ) / sample_dt
                        alpha = min(1.0, sample_dt / 0.08)
                        self._actual_joint_velocities += alpha * (
                            sampled_velocity - self._actual_joint_velocities
                        )
                self._last_feedback_q = feedback_q
                self._last_feedback_time = now
            if torque_values.shape[0] >= 6:
                self._actual_joint_torques = torque_values[:6].copy()
            self.raw_q[: min(len(values), len(self.raw_q))] = values[: min(len(values), len(self.raw_q))]
            self.feedback_ok = any(
                motor.get_state() is not None
                for motor in self.robot._motor_map.values()
            )
        except Exception as exc:
            self.feedback_ok = False
            self.message = f"读取反馈失败：{exc}"
            self._log(self.message)
        self._sync_model_q()

    def _read_positions_for_enable(self) -> np.ndarray:
        positions = []
        for joint_config in self.robot._all_joints:
            motor = self.robot._motor_map[joint_config.name]
            value = None
            if joint_config.vendor == "robstride":
                try:
                    value = float(motor.robstride_get_param_f32(0x7019))
                except Exception:
                    value = None
            if value is None:
                try:
                    motor.request_feedback()
                    self.robot._ctrl_map[joint_config.vendor].poll_feedback_once()
                    state = motor.get_state()
                    if state is not None:
                        value = float(state.pos)
                except Exception:
                    value = None
            if value is None or not math.isfinite(value):
                raise RuntimeError(f"无法读取 {joint_config.name} 当前角度")
            positions.append(value)
        return np.asarray(positions, dtype=np.float64)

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

    def _hardware_joints_deg(self) -> list[float]:
        return [float(np.degrees(value)) for value in self.raw_q[:6]]

    def state(self) -> dict[str, Any]:
        lock_acquired = self._lock.acquire(blocking=False)
        if lock_acquired:
            try:
                self._sync_from_hardware()
            finally:
                self._lock.release()
        actual_joints_deg = self._hardware_joints_deg()
        target_joints_deg = np.degrees(
            np.asarray(self.controller.joint_command[:6], dtype=float)
        ).tolist()
        velocity_target_deg_s = np.degrees(
            np.asarray(self.controller.joint_velocity_target[:6], dtype=float)
        )
        velocity_actual_deg_s = np.degrees(self._actual_joint_velocities)
        velocity_error_deg_s = velocity_target_deg_s - velocity_actual_deg_s
        velocity_command = np.asarray(
            self.controller.joint_velocity_target[:6], dtype=float
        )
        velocity_actual = np.asarray(self._actual_joint_velocities, dtype=float)
        position_error = (
            np.asarray(self.controller.joint_command[:6], dtype=float)
            - np.asarray(self.raw_q[:6], dtype=float)
        )
        kp = np.asarray(self.controller._arm_group._mit_kp[:6], dtype=float)
        kd = np.asarray(self.controller._arm_group._mit_kd[:6], dtype=float)
        torque_feedforward = np.asarray(
            self.controller.joint_feedforward_torque[:6], dtype=float
        )
        torque_target = (
            kp * position_error
            + kd * (velocity_command - velocity_actual)
            + torque_feedforward
        )
        torque_actual = np.asarray(self._actual_joint_torques, dtype=float)
        motion_settings = getattr(self, "motion_settings", None)
        acceleration = (
            motion_settings.snapshot()["acceleration_deg_s2"]
            if motion_settings is not None
            else DEFAULT_MOTION_ACCELERATION_DEG_S2
        )
        mit_gain_settings = getattr(self, "mit_gain_settings", None)
        if mit_gain_settings is None:
            mit_gain_settings = MitGainSettingsStore()
        mit_gain_snapshot = mit_gain_settings.snapshot()
        return {
            "backend": "hardware",
            "backend_label": f"真实硬件 · {self.channel}",
            "channel": self.channel,
            "hardware_yaml": self.robot.hardware_yaml,
            "can_bitrate": self.can_bitrate,
            "port_open": self.port_open,
            "connected": self.connected,
            "control_enabled": self.control_enabled,
            "feedback_ok": self.feedback_ok,
            "limit_warning": self.limit_warning,
            "mode": self.mode,
            "selected_joint": self.selected_joint,
            "joint_limits_deg": [list(v) for v in HARDWARE_LIMITS_DEG],
            "joints_deg": actual_joints_deg,
            "q_target_deg": target_joints_deg,
            "q_actual_deg": actual_joints_deg,
            "velocity_target_deg_s": velocity_target_deg_s.tolist(),
            "velocity_actual_deg_s": velocity_actual_deg_s.tolist(),
            "velocity_error_deg_s": velocity_error_deg_s.tolist(),
            "torque_target_nm": torque_target.tolist(),
            "torque_actual_nm": torque_actual.tolist(),
            "torque_feedforward_nm": torque_feedforward.tolist(),
            "torque_target_error_nm": (torque_target - torque_actual).tolist(),
            "torque_feedforward_error_nm": (
                torque_feedforward - torque_actual
            ).tolist(),
            "mit_gains": {
                **mit_gain_snapshot,
                "mode": self.controller._arm_control_mode,
            },
            "joint_required_velocity_deg_s": np.degrees(
                self.controller.joint_required_velocity
            ).tolist(),
            "joint_command_velocity_deg_s": np.degrees(
                self.controller.joint_command_velocity
            ).tolist(),
            "joint_actual_velocity_deg_s": np.degrees(
                self._actual_joint_velocities
            ).tolist(),
            "gripper_percent": self._gripper_percent(),
            "gripper_mm": self.gripper_settings.opening_mm(
                self._gripper_percent()
            ),
            "gripper_angle_deg": float(np.degrees(self.raw_q[6])),
            "gripper_settings": self.gripper_settings.snapshot(),
            "pose": self._pose(),
            "points": self.points,
            "view_point_index": self.view_point_index,
            "estop": self.estop,
            "busy": self.busy,
            "jog_active": self.jog_active,
            "message": self.message,
            "logs": list(self.logs),
            "speed_percent": self.speed_percent,
            "step_percent": self.step_percent,
            "gripper_speed_mm_s": self.gripper_speed_mm_s,
            "motion_acceleration_deg_s2": acceleration,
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
        gain = settings["applied"]
        joint_index = int(index)
        ok = self.controller.set_joint_mit_gain(
            joint_index,
            float(gain["kp"][joint_index]),
            float(gain["kd"][joint_index]),
        )
        if not ok:
            self.message = "MIT 增益写入控制器失败"
            return False
        self.message = (
            f"J{joint_index + 1} MIT 增益已应用："
            f"KP {gain['kp'][joint_index]:.2f}，"
            f"KD {gain['kd'][joint_index]:.2f}"
        )
        self._log(self.message)
        return True

    def restore_joint_mit_gain(self, index: int) -> bool:
        joint_index = int(index)
        snapshot = self.mit_gain_settings.snapshot()
        defaults = snapshot["default"]
        if not 0 <= joint_index < 6:
            self.message = "关节编号必须是 J1～J6"
            return False
        return self.set_joint_mit_gain(
            joint_index,
            defaults["kp"][joint_index],
            defaults["kd"][joint_index],
        )

    def set_motion_acceleration(self, value: float) -> bool:
        try:
            motion_settings = getattr(self, "motion_settings", None)
            if motion_settings is None:
                motion_settings = MotionSettingsStore()
                self.motion_settings = motion_settings
            motion_settings.set_acceleration(value)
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
            previous_rad = float(self.raw_q[6])
            self.gripper_settings.set_max_opening(opening_mm)
            self._apply_gripper_max_opening()
            if previous_rad > self._gripper_max_rad:
                self.controller.set_gripper_target(self._gripper_max_rad)
                self.raw_q[6] = self._gripper_max_rad
                self._sync_model_q()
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
            self._apply_gripper_force()
            force = self.gripper_settings.snapshot()["grip_force_percent"]
            self.message = f"夹紧力度已设置：{force}"
            self._log(self.message)
            return True

    def set_motion_speed(self, value: float) -> bool:
        return self.set_speed_percent(
            float(value) / motion_speed_deg_s(100.0) * 100.0
        )

    def open_port(self) -> bool:
        with self._lock:
            if self.port_open:
                return True
            try:
                self.robot.connect()
                self.port_open = True
                self.connected = False
                self._sync_from_hardware()
                self.message = f"通信端口 {self.channel} 已打开"
                self._log(self.message)
                return True
            except Exception as exc:
                self.port_open = False
                self.connected = False
                self.message = f"打开通信端口失败：{exc}"
                self._log(self.message)
                return False

    def connect(self) -> bool:
        with self._lock:
            if self.connected:
                return True
            if not self.port_open and not self.open_port():
                return False
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                self._sync_from_hardware()
                if self.feedback_ok:
                    break
                time.sleep(0.1)
            self.connected = True
            if not self.feedback_ok:
                self.message = (
                    f"机器人通道 {self.channel} 已连接，但未读到反馈；"
                    "请检查电机电源、电机 ID、CAN 终端和波特率，复位与运动仍被禁止"
                )
            else:
                self.message = f"机器人已连接 {self.channel}，等待回原点后复位"
            self._log(self.message)
            return True

    def _require_control(self) -> bool:
        if not self.connected:
            self.message = "请先连接真实硬件"
            return False
        if self.estop:
            self.message = "急停已触发，请先复位"
            return False
        if self.busy:
            self.message = "回原点中"
            return False
        if not self.control_enabled:
            self.message = "硬件已连接但尚未使能，请点击复位确认"
            return False
        if not self.feedback_ok:
            self.message = "电机反馈丢失，禁止继续运动；请检查总线后重新连接"
            return False
        return True

    def jog(self, key: str) -> bool:
        with self._lock:
            if not self._require_control():
                return False
            key = str(key).lower()
            self._sync_from_hardware()
            return self._jog_pose(key)

    def manual_jog(self, index: int, direction) -> bool:
        with self._lock:
            if not self._require_control():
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
            self._sync_from_hardware()
            target = self.controller.joint_targets.copy()
            lo, hi = HARDWARE_LIMITS_DEG[int(index)]
            current = float(target[int(index)])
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
            target[int(index)] = limited
            if not self.controller.set_joint_targets(target):
                self.message = "手动轴目标未更新"
                return False
            self.raw_q[:6] = target[:6]
            self._sync_model_q()
            self.message = f"J{int(index) + 1} 目标 {np.degrees(target[int(index)]):.2f}°"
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
            if not self._require_control():
                return False
            self.resume_motion()
            self._jog_stop.clear()
            self._jog_request = request
            self.jog_active = True
            self._jog_thread = threading.Thread(
                target=self._run_continuous_jog,
                args=(kind, params),
                name=f"hardware-continuous-{kind}",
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
                        or self._home_requested.is_set()
                        or self._stop_requested.is_set()
                        or not self._require_control()
                    ):
                        break
                    base_q = self.controller.joint_command[:6]
                    if kind == "axis":
                        target = base_q.copy()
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
                            base_q,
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
                    if not self.controller.set_joint_targets(target):
                        break
                    self.raw_q[:6] = target
                    self._sync_model_q()
                next_tick += interval
                time.sleep(max(0.0, next_tick - time.monotonic()))
        finally:
            allow_settle = (
                self._jog_stop.is_set()
                and not self.estop
                and not self._home_requested.is_set()
                and not self._stop_requested.is_set()
            )
            if allow_settle:
                settle_deadline = time.monotonic() + 0.35
                while time.monotonic() < settle_deadline:
                    target = self.controller.joint_targets[:6]
                    command = self.controller.joint_command[:6]
                    if np.max(np.abs(target - command)) < np.deg2rad(0.05):
                        break
                    time.sleep(0.01)
            with self._lock:
                self.controller.hold_current_joint_command()
                self.raw_q[:6] = self.controller.joint_command[:6]
                self._sync_model_q()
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
            if not self._require_control():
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
                    "details": [
                        {"label": "输入格式", "value": "J1～J6"},
                    ],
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

            self._sync_from_hardware()
            target = np.deg2rad(values)
            if not self.controller.move_joints_safely(
                target,
                max_vel=np.deg2rad(self.motion_speed_deg_s),
                cancel_check=self._motion_cancelled,
            ):
                self.message = "轴运动已取消或未在时限内完成，目标保持在最后发送位置"
                self._log(self.message)
                return False
            self.raw_q[:6] = target
            self._sync_model_q()
            self.limit_warning = None
            self.message = "J1～J6 轴位置目标已更新"
            self._log(self.message)
            return True

    def set_pose_position(self, value) -> bool:
        with self._lock:
            if not self._require_control():
                return False
            try:
                position, pose = normalize_pose_command(value)
                target = solve_pose_target_q(
                    self.model,
                    self.data,
                    self.end_frame_id,
                    pose,
                    position,
                    self.raw_q[:6],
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
            self._sync_from_hardware()
            if not self.controller.move_joints_safely(
                target,
                max_vel=np.deg2rad(self.motion_speed_deg_s),
                cancel_check=self._motion_cancelled,
                wait_for_settle=True,
                start_from_target=True,
                settle_thresh=np.deg2rad(1.0),
            ):
                motion_error = str(
                    getattr(self.controller, "last_motion_error", "")
                ).strip()
                self.message = (
                    f"位姿点到点运动未完成："
                    f"{motion_error or '控制器未返回具体原因'}"
                )
                self._log(self.message)
                return False
            self.raw_q[:6] = target
            self._sync_model_q()
            self.limit_warning = None
            self.message = "XYZ/RPY 点到点目标已到达"
            self._log(self.message)
            return True

    def _jog_joint(self, key: str) -> bool:
        direction = {
            "numpadadd": 1.0, "+": 1.0, "=": 1.0, "equal": 1.0,
            "numpadsubtract": -1.0, "-": -1.0, "minus": -1.0,
        }.get(key, 0.0)
        if not direction:
            return False
        target = self.controller.joint_targets.copy()
        target[self.selected_joint] += np.deg2rad(self.joint_step_deg) * direction
        lo, hi = HARDWARE_LIMITS_DEG[self.selected_joint]
        target[self.selected_joint] = np.clip(
            target[self.selected_joint], np.deg2rad(lo), np.deg2rad(hi)
        )
        if not self.controller.set_joint_targets(target):
            self.message = "关节目标未更新"
            return False
        self.raw_q[:6] = target[:6]
        self._sync_model_q()
        self.message = f"J{self.selected_joint + 1} 目标 {np.degrees(target[self.selected_joint]):.2f}°"
        self._log(self.message)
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
            target = pin.SE3(rotation @ pin.exp3(axes[key] * angle), position)

        result = solve_ik(
            self.model,
            self.data,
            self.end_frame_id,
            target,
            self.q[:6],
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
        position_error = float(
            np.linalg.norm(actual_position - target.translation)
        )
        orientation_error = float(
            np.linalg.norm(pin.log3(actual_rotation.T @ target.rotation))
        )
        if position_error > 0.0005 or orientation_error > np.deg2rad(0.1):
            self.limit_warning = {
                "title": "位姿误差超限",
                "kind": "ik_accuracy",
                "message": (
                    "无法同时满足目标位置和保持末端姿态，本次没有移动。"
                    f"位置误差 {position_error * 1000:.2f} mm，"
                    f"姿态误差 {np.degrees(orientation_error):.3f}°"
                ),
            }
            self.message = self.limit_warning["message"]
            self._log(self.message)
            return False

        if not self.controller.set_joint_targets(candidate):
            self.message = "手动运动目标未更新"
            return False
        self.raw_q[:6] = candidate
        self._sync_model_q()
        self.limit_warning = None
        self.message = f"{self.mode} {key.upper()} 目标已更新"
        self._log(self.message)
        return True

    def select_joint(self, index: int) -> bool:
        self._jog_stop.set()
        with self._lock:
            if not 0 <= int(index) < 6:
                return False
            self.selected_joint = int(index)
            self.mode = "manual_axis"
            self._apply_motion_settings()
            self.message = f"已选择 J{index + 1}"
            return True

    def set_mode(self, mode: str) -> bool:
        self._jog_stop.set()
        with self._lock:
            if mode not in ("linear", "orientation", "manual_axis"):
                return False
            self.mode = mode
            self._apply_motion_settings()
            self.message = f"模式：{mode}"
            return True

    def set_gripper(self, value: float) -> bool:
        with self._lock:
            if not self._require_control():
                return False
            value = float(np.clip(value, 0.0, 1.0))
            if not self._move_gripper_percent(
                value,
                cancel_check=self._motion_cancelled,
            ):
                self.message = "夹爪运动已取消或未在时限内完成"
                return False
            self.message = f"夹爪开度 {value * 100:.1f}%"
            self._log(self.message)
            return True

    def add_point(self, name: str = "") -> bool:
        return self.save_point(name=name)

    def save_point(self, index: int | None = None, name: str = "") -> bool:
        with self._lock:
            if not self.connected or self.estop:
                return False
            self._sync_from_hardware()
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
            self._log(f"保存真实硬件示教点 {name} 到 P{target_index + 1}")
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
                not self._require_control()
                or not 0 <= int(index) < MAX_TEACH_POINTS
                or self.points[int(index)] is None
            ):
                return False
            point = self.points[int(index)]
            values = np.deg2rad(np.asarray(point["joints_deg"], dtype=float))
            if values.shape[0] != 6 or not np.all(np.isfinite(values)):
                return False
            for joint_index, (lo, hi) in enumerate(HARDWARE_LIMITS_DEG):
                values[joint_index] = np.clip(
                    values[joint_index], np.deg2rad(lo), np.deg2rad(hi)
                )
            if not self.controller.move_joints_safely(
                values,
                max_vel=np.deg2rad(self.motion_speed_deg_s),
                cancel_check=self._motion_cancelled,
            ):
                return False
            if not self._move_gripper_percent(
                float(point.get("gripper_percent", 0.0)),
                cancel_check=self._motion_cancelled,
            ):
                return False
            self.raw_q[:6] = values
            self._sync_model_q()
            self.message = f"已载入示教点 {point.get('name', index + 1)}"
            self._log(self.message)
            return True

    def clear_points(self) -> bool:
        with self._lock:
            self.points = [None] * MAX_TEACH_POINTS
            self.view_point_index = -1
            self._save_points()
            self._log("清空全部真实硬件示教点")
            return True

    def emergency_stop(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.set()
        try:
            self.robot.estop()
            self.robot.stop_control_loop()
        except Exception as exc:
            self._log(f"急停停止控制循环：{exc}")
        with self._lock:
            self.estop = True
            self.control_enabled = False
            self.controller._running = False
            self.message = "真实硬件急停已触发"
            self._log(self.message)
            return True

    def stop_motion(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.set()
        self._home_requested.set()
        self.message = "已停止运动，控制保持使能"
        self._log(self.message)
        return True

    def resume_motion(self) -> bool:
        self._stop_requested.clear()
        self._home_requested.clear()
        self._reset_requested.clear()
        return True

    def enable_control(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.clear()
        self._home_requested.clear()
        with self._lock:
            if self.busy:
                self.message = "正在回原点，请等待完成或先停止"
                return False
            if not self.port_open and not self.open_port():
                return False
            if not self.connected and not self.connect():
                return False
            try:
                current_q = self._read_positions_for_enable()
            except Exception as exc:
                self.feedback_ok = False
                self.message = f"未读到电机当前角，禁止使能：{exc}"
                self._log(self.message)
                return False
            self.raw_q[: min(len(current_q), len(self.raw_q))] = current_q[
                : min(len(current_q), len(self.raw_q))
            ]
            self._sync_model_q()
            self.feedback_ok = True
            try:
                if self.controller._running:
                    self.controller.sync_joint_command(current_q[:6])
                    if len(current_q) > 6:
                        self.controller.set_gripper_target(float(current_q[6]))
                    self.robot.enable_all()
                else:
                    self.controller.start(
                        initial_positions=current_q[:6],
                        initial_gripper=(
                            float(current_q[6])
                            if len(current_q) > 6
                            else None
                        ),
                    )
            except Exception as exc:
                self.message = f"上使能失败：{exc}"
                self._log(self.message)
                return False
            self.estop = False
            self.control_enabled = True
            self.message = "已上使能，保持当前位置"
            self._log(self.message)
            return True

    def _home_cancelled(self) -> bool:
        return (
            self._stop_requested.is_set()
            or self.estop
            or not self.connected
            or not self.port_open
        )

    def _motion_cancelled(self, cancel_check=None) -> bool:
        return (
            self._home_requested.is_set()
            or self._stop_requested.is_set()
            or self._home_cancelled()
            or bool(cancel_check is not None and cancel_check())
        )

    def capture_program_point(self) -> dict[str, Any]:
        with self._lock:
            self._sync_from_hardware()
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

    def _move_linear_to_target(
        self,
        target_q,
        cancel_check=None,
        status_callback=None,
        wait_for_settle: bool = True,
    ) -> bool:
        target_q = np.asarray(target_q, dtype=float).reshape(-1)
        if status_callback is not None:
            status_callback("planning")
        self.message = "正在规划线性路径"
        self._sync_from_hardware()
        try:
            path = plan_linear_joint_path(
                self.model,
                self.data,
                self.end_frame_id,
                self.raw_q[:6],
                target_q,
                cancel_check=cancel_check,
            )
        except MotionPlanError as exc:
            self.limit_warning = {
                "title": getattr(exc, "title", "逆解未收敛"),
                "kind": getattr(exc, "kind", "ik_unreachable"),
                "reason": getattr(exc, "reason", "ik_not_converged"),
                "message": str(exc),
                "details": getattr(exc, "details", []),
            }
            self.message = self.limit_warning["message"]
            return False
        if status_callback is not None:
            status_callback("executing")
        self.message = "正在执行线性路径"
        return bool(
            self.controller.move_joint_path_safely(
                path,
                max_vel=np.deg2rad(self.motion_speed_deg_s),
                cancel_check=cancel_check,
                wait_for_settle=wait_for_settle,
                start_from_target=True,
                settle_thresh=np.deg2rad(1.0),
            )
        )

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
            self._sync_from_hardware()
            if not self._require_control():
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
                        self.raw_q[:6],
                        rotation_deg=runtime_position.get("rotation_deg"),
                    )
                except (KeyError, MotionPlanError) as exc:
                    if isinstance(exc, MotionPlanError):
                        warning = {
                            "title": exc.title,
                            "kind": exc.kind,
                            "reason": exc.reason,
                            "message": str(exc),
                            "details": exc.details,
                        }
                    else:
                        warning = {
                            "title": "目标数据错误",
                            "kind": "input_error",
                            "reason": "invalid_pose_input",
                            "message": (
                                f"目标点数据无效：{exc}，本次没有移动。"
                            ),
                            "details": [
                                {"label": "缺少字段", "value": str(exc)},
                            ],
                        }
                    self.limit_warning = {
                        **warning,
                    }
                    self.message = self.limit_warning["message"]
                    return False
                target_deg = np.rad2deg(target)
            else:
                try:
                    target_deg = np.asarray(
                        row.get("joints_deg", []), dtype=float
                    )
                except (TypeError, ValueError):
                    return False
                target = np.deg2rad(target_deg)
                if target.shape[0] != 6 or not np.all(np.isfinite(target)):
                    return False

            motion = str(row.get("motion", "axis")).lower()
            combined_cancel = lambda: self._motion_cancelled(cancel_check)
            if status_callback is not None:
                status_callback("planning")
            self.message = f"正在规划点位 {row.get('name', '')}"
            if motion == "linear":
                moved = self._move_linear_to_target(
                    target,
                    combined_cancel,
                    status_callback=status_callback,
                    wait_for_settle=wait_for_settle,
                )
            else:
                if status_callback is not None:
                    status_callback("executing")
                self.message = f"正在执行点位 {row.get('name', '')}"
                moved = self.controller.move_joints_safely(
                    target,
                    max_vel=np.deg2rad(self.motion_speed_deg_s),
                    cancel_check=combined_cancel,
                    wait_for_settle=wait_for_settle,
                    start_from_target=True,
                    settle_thresh=np.deg2rad(1.0),
                )
            if not moved:
                motion_error = str(
                    getattr(self.controller, "last_motion_error", "")
                ).strip()
                self.message = (
                    f"{row.get('name', '')} 无法到达"
                    f"：{motion_error or '控制器未返回具体原因'}"
                )
                return False

            action = str(row.get("gripper_action", "hold")).lower()
            if action == "open":
                self.message = f"点位 {row.get('name', '')} 正在张开夹爪"
                if not self._move_gripper_percent(1.0, combined_cancel):
                    self.message = f"点位 {row.get('name', '')} 张开夹爪未完成"
                    return False
            elif action == "close":
                self.message = f"点位 {row.get('name', '')} 正在闭合夹爪"
                if not self._move_gripper_percent(0.0, combined_cancel):
                    self.message = f"点位 {row.get('name', '')} 闭合夹爪未完成"
                    return False
            self.raw_q[:6] = target
            self._sync_model_q()
            self.message = f"点位 {row.get('name', '')} 到达"
            self._log(self.message)
            if status_callback is not None:
                status_callback("completed")
            return True

    def _run_home(self) -> None:
        try:
            if not self.control_enabled:
                self.controller.start()
            with self._lock:
                self.control_enabled = True
                self.estop = False
                self.message = "回原点中"
                self._log(self.message)

            speed_rad_s = max(np.deg2rad(self.motion_speed_deg_s), np.deg2rad(0.1))
            max_error_rad = float(np.max(np.abs(self.raw_q[:6])))
            timeout = max(15.0, max_error_rad / speed_rad_s * 2.0 + 5.0)
            completed = self.controller.safe_home(
                max_vel=speed_rad_s,
                timeout=timeout,
                cancel_check=self._home_cancelled,
            )
            with self._lock:
                if completed:
                    self.raw_q[:6] = 0.0
                    self._sync_model_q()
                    self.message = "空闲"
                elif self.estop:
                    self.message = "回原点失败：急停已触发"
                elif not self.connected or not self.port_open:
                    self.message = "回原点失败：通信连接已断开"
                else:
                    self.message = "回原点失败：未在时限内确认到位"
                self._log(self.message)
        except Exception as exc:
            with self._lock:
                self.control_enabled = False
                self.message = f"回原点失败：{exc}"
                self._log(self.message)
        finally:
            with self._lock:
                self.busy = False
                self._reset_thread = None

    def reset(self) -> bool:
        self._jog_stop.set()
        self._stop_requested.clear()
        self._home_requested.set()
        with self._lock:
            self._home_requested.clear()
            if self.busy:
                self.message = "回原点中"
                return True
            if not self.port_open and not self.open_port():
                return False
            if not self.connected and not self.connect():
                return False
            self._sync_from_hardware()
            if not self.feedback_ok:
                self.message = "未读到电机反馈，禁止使能；请检查端口和总线"
                self._log(self.message)
                return False

            self.estop = False
            self.busy = True
            self.message = "回原点中"
            self._log(self.message)
            self._reset_thread = threading.Thread(
                target=self._run_home,
                name="hardware-safe-home",
                daemon=True,
            )
            self._reset_thread.start()
            return True

    def disconnect_robot(self) -> bool:
        with self._lock:
            if not self.connected and not self.control_enabled:
                return False
            try:
                self.robot.stop_control_loop()
                self.controller._running = False
                self.robot.disable_all()
            except Exception as exc:
                self._log(f"断开机器人控制：{exc}")
            self.connected = False
            self.control_enabled = False
            self.estop = False
            self.message = f"机器人已断开，通信端口 {self.channel} 保持打开"
            self._log(self.message)
            return True

    def close_port(self) -> bool:
        with self._lock:
            self.disconnect_robot()
            if self.port_open:
                try:
                    self.robot.disconnect()
                except Exception as exc:
                    self._log(f"关闭通信端口：{exc}")
            self.port_open = False
            self.connected = False
            self.control_enabled = False
            self.feedback_ok = False
            self.message = f"通信端口 {self.channel} 已关闭"
            self._log(self.message)
            return True

    def close(self) -> None:
        with self._lock:
            self.close_port()

