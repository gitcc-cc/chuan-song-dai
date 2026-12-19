"""RebotArmEndPose — 末端位姿控制器（IK + 轨迹规划）。

同时支持两种运动模式：

  - ``move_to_ik(...)``   即时 IK 求解，关节角度一步到位。
  - ``move_to_traj(...)`` SE(3) 测地线规划 + CLIK 跟踪，平滑轨迹运动。

arm 部分支持两种控制模式（由 ``arm_control_mode`` 选择）：

  - ``"posvel"``（默认）：位置+速度模式，电机内部 PID 闭环。
  - ``"mit"``           ：MIT 阻抗控制模式，主机下发 pos/vel/kp/kd/tau 五元组。

控制循环中按组发送：rebotarm.arm.send_pos_vel() → rebotarm.gripper.send_mit()
（posvel 模式），或 rebotarm.arm.send_mit() → rebotarm.gripper.send_mit()（mit 模式）。

使用示例::
----
    from reBotArm_control_py.controllers import RebotArmEndPose

    rebotarm = RebotArm()

    # POS_VEL 模式（默认）
    ctrl = RebotArmEndPose(rebotarm, arm_control_mode="posvel")
    ctrl.start()
    ctrl.move_to_ik(x=0.3, y=0.0, z=0.3)
    ctrl.move_to_traj(x=0.3, y=0.0, z=0.3, duration=2.0)
    ctrl.end()
----
    from reBotArm_control_py.controllers import RebotArmEndPose

    rebotarm = RebotArm()

    # MIT 模式
    ctrl_mit = RebotArmEndPose(rebotarm, arm_control_mode="mit")
    ctrl_mit.start()
    ctrl_mit.move_to_ik(x=0.3, y=0.0, z=0.3)
    ctrl_mit.move_to_traj(x=0.3, y=0.0, z=0.3, duration=2.0)
    ctrl_mit.end()

上下文管理器::

    with RebotArmEndPose(rebotarm, arm_control_mode="mit") as ctrl:
        ctrl.move_to_ik(x=0.3, y=0.0, z=0.3)
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import numpy as np

from ..dynamics import compute_generalized_gravity
from ..kinematics import (
    compute_fk,
    pos_rot_to_se3,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
)
from ..kinematics.inverse_kinematics import (
    solve_ik,
    IKParams as TrajIKParams,
)
from ..trajectory import (
    JointPathError,
    TrajProfile,
    TrajPlanParams,
    IKParams as ClikIKParams,
    plan_cartesian_geodesic_trajectory,
    parameterize_joint_path,
    track_trajectory,
)
from ..actuator import RebotArm


class RebotArmEndPose:

    def __init__(
        self,
        rebotarm: RebotArm,
        dt: float = 0.01,
        profile: TrajProfile = TrajProfile.MIN_JERK,
        arm_control_mode: str | None = None,
        use_gravity_ff: bool = True,
    ) -> None:
        if arm_control_mode is None:
            arm_control_mode = rebotarm.arm_control_mode
        if arm_control_mode not in ("mit", "posvel"):
            raise ValueError("arm_control_mode must be 'mit' or 'posvel'")
        self._arm_control_mode = arm_control_mode
        self._use_gravity_ff = use_gravity_ff
        self.rebotarm = rebotarm
        self._arm_group = rebotarm.groups.get("arm", None)
        self._gripper_group = rebotarm.groups.get("gripper", None)
        self._has_gripper = rebotarm.has_gripper
        self._gripper_base_mit_kp = (
            self._gripper_group._mit_kp.copy()
            if self._has_gripper and self._gripper_group is not None
            else None
        )
        self._gripper_base_mit_kd = (
            self._gripper_group._mit_kd.copy()
            if self._has_gripper and self._gripper_group is not None
            else None
        )

        if self._arm_group is None:
            raise ValueError("配置中缺少 arm 组，请检查 groups 配置")
        self._arm_base_mit_kp = self._arm_group._mit_kp.copy()
        self._arm_base_mit_kd = self._arm_group._mit_kd.copy()

        self._n = self._arm_group.num_joints
        self._dt = dt
        self._model = load_robot_model()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._data = self._model.createData()

        self._traj_params = TrajPlanParams(dt=dt, profile=profile)
        self._ik_solver_params = TrajIKParams(
            max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6,
        )
        self._clik_params = ClikIKParams(
            max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8,
        )

        self._q_target: np.ndarray = np.zeros(self._n)
        self._q_command: np.ndarray = np.zeros(self._n)
        self._qd_target: np.ndarray = np.zeros(self._n)
        self._tau_feedforward: np.ndarray = np.zeros(self._n)
        self._q_command_velocity: np.ndarray = np.zeros(self._n)
        self._q_required_velocity: np.ndarray = np.zeros(self._n)
        self._qd_filtered: np.ndarray = np.zeros(self._n)
        self._last_q_target_snapshot: np.ndarray = np.zeros(self._n)
        self._last_q_target_time: float = time.monotonic()
        self._gripper_target: float = 0.0
        self._running = False
        self._motion_speed_limit_rad_s: float = float("inf")
        self._motion_speed_limit_enabled: bool = False
        self._motion_acceleration_limit_rad_s2: float = float(np.deg2rad(300.0))
        self._motion_velocity_feedforward_enabled: bool = True
        self._motion_velocity_feedforward_scale: float = 0.25

        self._traj: list[np.ndarray] = []
        self._moving = False
        self._send_thread: Optional[threading.Thread] = None
        self._stop_send = threading.Event()

        self._home_vel: float = 0.5
        self._vlim_override: Optional[np.ndarray] = None
        self.tracking_error_rad: float = 0.0
        self.last_motion_error: str = ""

    # ── 生命周期 ───────────────────────────────────────────────────────────

    def start(
        self,
        initial_positions=None,
        initial_gripper: float | None = None,
    ) -> None:
        self.rebotarm.connect()
        if initial_positions is None:
            current_q, _, _ = self.rebotarm.get_state()
            initial_positions = current_q[: self._n]
            if initial_gripper is None and current_q.shape[0] > self._n:
                initial_gripper = float(current_q[self._n])
        values = np.asarray(initial_positions, dtype=np.float64).reshape(-1)
        if values.shape[0] != self._n or not np.all(np.isfinite(values)):
            raise ValueError("初始关节位置必须包含全部有限关节角")
        self._q_target = values.copy()
        self._q_command = values.copy()
        self._q_command_velocity.fill(0.0)
        self._q_required_velocity.fill(0.0)
        self._qd_filtered.fill(0.0)
        self._last_q_target_snapshot = values.copy()
        self._last_q_target_time = time.monotonic()
        if self._has_gripper:
            self._gripper_target = (
                float(initial_gripper)
                if initial_gripper is not None
                else self._gripper_target
            )
        if self._arm_group:
            if self._arm_control_mode == "mit":
                self._arm_group.mode_mit(
                    kp=self._arm_group._mit_kp,
                    kd=self._arm_group._mit_kd,
                )
            else:
                self._arm_group.mode_pos_vel()
            self._arm_group.enable()
        if self._has_gripper:
            self._gripper_group.mode_mit()
            self._gripper_group.enable()
        self.rebotarm.start_control_loop(self._loop_cb)
        self._running = True

    def end(self, home: bool = True) -> None:
        if not self._running:
            return
        if home:
            self.safe_home()
        self.rebotarm.disconnect()
        self._running = False

    def __enter__(self) -> "RebotArmEndPose":
        return self

    def __exit__(self, *args) -> None:
        self.end()

    # ── 公共 API ───────────────────────────────────────────────────────────

    def set_gripper_target(self, pos: float) -> None:
        self._gripper_target = float(pos)

    def set_motion_speed_limit(self, max_vel_rad_s: float) -> bool:
        value = float(max_vel_rad_s)
        if not np.isfinite(value) or value <= 0.0:
            return False
        self._motion_speed_limit_rad_s = value
        return True

    def set_motion_speed_limit_enabled(self, enabled: bool) -> None:
        self._motion_speed_limit_enabled = bool(enabled)

    def set_motion_acceleration_limit(self, max_acc_rad_s2: float) -> bool:
        value = float(max_acc_rad_s2)
        if not np.isfinite(value) or value <= 0.0:
            return False
        self._motion_acceleration_limit_rad_s2 = value
        return True

    def set_motion_velocity_feedforward(self, enabled: bool) -> None:
        self._motion_velocity_feedforward_enabled = bool(enabled)
        if not self._motion_velocity_feedforward_enabled:
            self._qd_target.fill(0.0)

    def set_motion_velocity_feedforward_scale(self, scale: float) -> bool:
        value = float(scale)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            return False
        self._motion_velocity_feedforward_scale = value
        return True

    def sync_joint_command(self, positions) -> bool:
        values = self._valid_joint_positions(positions)
        if values is None:
            return False
        self._q_target = values.copy()
        self._q_command = values.copy()
        self._qd_target.fill(0.0)
        self._q_command_velocity.fill(0.0)
        self._q_required_velocity.fill(0.0)
        self._qd_filtered.fill(0.0)
        self._last_q_target_snapshot = values.copy()
        self._last_q_target_time = time.monotonic()
        return True

    def hold_current_joint_command(self) -> None:
        self._q_target = self._q_command.copy()
        self._qd_target.fill(0.0)
        self._q_command_velocity.fill(0.0)
        self._q_required_velocity.fill(0.0)
        self._qd_filtered.fill(0.0)
        self._last_q_target_snapshot = self._q_target.copy()
        self._last_q_target_time = time.monotonic()

    @property
    def gripper_mit_base_kp(self) -> float:
        if self._gripper_base_mit_kp is None or self._gripper_base_mit_kp.size == 0:
            return 0.0
        return float(self._gripper_base_mit_kp[0])

    def set_gripper_mit_gains(self, kp: float, kd: float | None = None) -> bool:
        if not self._has_gripper or self._gripper_group is None:
            return False
        kp_value = float(kp)
        if not np.isfinite(kp_value) or kp_value < 0.0:
            return False
        self._gripper_group._mit_kp.fill(kp_value)
        if kd is not None:
            kd_value = float(kd)
            if not np.isfinite(kd_value) or kd_value < 0.0:
                return False
            self._gripper_group._mit_kd.fill(kd_value)
        return True

    def set_joint_target(self, index: int, pos: float) -> bool:
        if not 0 <= int(index) < self._n:
            return False
        value = float(pos)
        if not np.isfinite(value):
            return False
        lower = float(self._model.lowerPositionLimit[int(index)])
        upper = float(self._model.upperPositionLimit[int(index)])
        self._q_target[int(index)] = float(np.clip(value, lower, upper))
        return True

    def set_joint_targets(self, positions) -> bool:
        values = self._valid_joint_positions(positions)
        if values is None:
            return False
        self._q_target = values.copy()
        return True

    def _valid_joint_positions(self, positions) -> np.ndarray | None:
        values = np.asarray(positions, dtype=np.float64).reshape(-1)
        if values.shape[0] != self._n or not np.all(np.isfinite(values)):
            return None
        lower = self._model.lowerPositionLimit[: self._n]
        upper = self._model.upperPositionLimit[: self._n]
        return np.clip(values, lower, upper)

    @property
    def joint_targets(self) -> np.ndarray:
        return self._q_target.copy()

    @property
    def joint_command(self) -> np.ndarray:
        return self._q_command.copy()

    @property
    def joint_command_velocity(self) -> np.ndarray:
        return self._q_command_velocity.copy()

    @property
    def joint_required_velocity(self) -> np.ndarray:
        return self._q_required_velocity.copy()

    @property
    def joint_velocity_target(self) -> np.ndarray:
        return self._qd_target.copy()

    @property
    def joint_feedforward_torque(self) -> np.ndarray:
        return self._tau_feedforward.copy()

    @property
    def arm_mit_gains(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self._arm_group._mit_kp.copy(),
            self._arm_group._mit_kd.copy(),
        )

    @property
    def arm_mit_default_gains(self) -> tuple[np.ndarray, np.ndarray]:
        return self._arm_base_mit_kp.copy(), self._arm_base_mit_kd.copy()

    def set_joint_mit_gain(self, index: int, kp: float, kd: float) -> bool:
        joint_index = int(index)
        if not 0 <= joint_index < self._n:
            return False
        kp_value = float(kp)
        kd_value = float(kd)
        if (
            not np.isfinite(kp_value)
            or not np.isfinite(kd_value)
            or kp_value < 0.0
            or kd_value < 0.0
        ):
            return False
        self._arm_group._mit_kp[joint_index] = kp_value
        self._arm_group._mit_kd[joint_index] = kd_value
        return True

    def restore_joint_mit_gain(self, index: int) -> bool:
        joint_index = int(index)
        if not 0 <= joint_index < self._n:
            return False
        self._arm_group._mit_kp[joint_index] = self._arm_base_mit_kp[joint_index]
        self._arm_group._mit_kd[joint_index] = self._arm_base_mit_kd[joint_index]
        return True

    def open_gripper(self) -> None:
        if self._has_gripper:
            self._gripper_group._mit_kp.fill(0)
            self._gripper_group._mit_kd.fill(0)
            pv = self._gripper_group._pv_vlim
            self._gripper_target = float(pv[0]) if pv.size > 0 else 0.0

    def close_gripper(self) -> None:
        if self._has_gripper:
            self._gripper_target = 0.0

    def move_joints_safely(
        self,
        positions,
        max_vel: float = 0.5,
        send_freq: float = 50.0,
        settle_thresh: float = 0.01,
        timeout: float | None = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        wait_for_settle: bool = True,
        start_from_target: bool = False,
        max_acc: float | None = None,
        tracking_tolerance: float = np.deg2rad(8.0),
    ) -> bool:
        target = np.asarray(positions, dtype=np.float64).reshape(-1)
        if target.shape[0] != self._n or not np.all(np.isfinite(target)):
            return False
        return self.move_joint_path_safely(
            target.reshape(1, -1),
            max_vel=max_vel,
            send_freq=send_freq,
            settle_thresh=settle_thresh,
            timeout=timeout,
            cancel_check=cancel_check,
            wait_for_settle=wait_for_settle,
            start_from_target=start_from_target,
            max_acc=max_acc,
            tracking_tolerance=tracking_tolerance,
        )

    def move_joint_path_safely(
        self,
        path,
        max_vel: float = 0.5,
        send_freq: float = 50.0,
        settle_thresh: float = 0.01,
        timeout: float | None = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        wait_for_settle: bool = True,
        start_from_target: bool = False,
        max_acc: float | None = None,
        tracking_tolerance: float = np.deg2rad(8.0),
    ) -> bool:
        self.last_motion_error = ""
        if (
            not self._running
            or max_vel <= 0
            or send_freq <= 0
            or settle_thresh <= 0
        ):
            self.last_motion_error = "控制器未运行或运动参数无效"
            return False
        waypoints = np.asarray(path, dtype=np.float64)
        if waypoints.ndim != 2 or waypoints.shape[1] != self._n:
            self.last_motion_error = "路径关节数量无效"
            return False
        if waypoints.shape[0] == 0 or not np.all(np.isfinite(waypoints)):
            self.last_motion_error = "路径为空或包含无效坐标"
            return False

        if start_from_target:
            q_curr = self._q_command[: self._n]
        else:
            q_curr, _, _ = self.rebotarm.get_state()
        points = np.vstack((
            np.asarray(q_curr[: self._n], dtype=np.float64),
            waypoints,
        ))
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        total_length = float(cumulative[-1])
        if total_length <= 1e-9:
            self._q_target[:] = points[-1]
            return True

        acceleration_limit = float(max_acc) if max_acc is not None else float(max_vel) * 5.0
        try:
            trajectory, timeline = parameterize_joint_path(
                points,
                max_vel=max_vel,
                max_acc=acceleration_limit,
                sample_dt=1.0 / send_freq,
            )
        except JointPathError as exc:
            self.last_motion_error = f"轨迹规划失败：{exc}"
            return False
        total_time = float(timeline[-1])
        timeout_value = max(float(timeout or (total_time + 10.0)), total_time + 1.0)
        deadline = time.monotonic() + timeout_value
        self.tracking_error_rad = 0.0
        tracking_error_count = 0
        try:
            for index, q_target in enumerate(trajectory):
                if cancel_check is not None and cancel_check():
                    self.last_motion_error = "运动已取消"
                    return False
                if time.monotonic() > deadline:
                    if not index:
                        self._q_target[:] = points[0]
                    self.last_motion_error = (
                        f"轨迹执行超时，跟踪误差 "
                        f"{np.degrees(self.tracking_error_rad):.1f}°"
                    )
                    return False
                self._q_target[:] = q_target
                if index + 1 < len(timeline):
                    time.sleep(float(timeline[index + 1] - timeline[index]))
                if (index + 1) % 2 == 0:
                    try:
                        q_now, _, _ = self.rebotarm.get_state(
                            request_feedback=False
                        )
                        actual = np.asarray(q_now[: self._n], dtype=float)
                        if actual.shape[0] != self._n or not np.all(
                            np.isfinite(actual)
                        ):
                            continue
                    except (IndexError, TypeError, ValueError):
                        continue
                    self.tracking_error_rad = float(
                        np.max(np.abs(actual - np.asarray(q_target)))
                    )
                    if self.tracking_error_rad > tracking_tolerance:
                        tracking_error_count += 1
                        if tracking_error_count >= 3:
                            self.hold_current_joint_command()
                            self.last_motion_error = (
                                f"连续跟踪误差超限 "
                                f"{np.degrees(self.tracking_error_rad):.1f}°"
                            )
                            return False
                    else:
                        tracking_error_count = 0

            self._q_target[:] = trajectory[-1]
            if not wait_for_settle:
                return True
            settle_deadline = min(deadline, time.monotonic() + 10.0)
            while time.monotonic() < settle_deadline:
                if cancel_check is not None and cancel_check():
                    self.last_motion_error = "到位等待已取消"
                    return False
                q_now, _, _ = self.rebotarm.get_state()
                settle_error = float(
                    np.max(
                        np.abs(np.asarray(q_now[: self._n]) - trajectory[-1])
                    )
                )
                self.tracking_error_rad = settle_error
                if settle_error < settle_thresh:
                    return True
                time.sleep(self._dt)
            self.last_motion_error = (
                f"到位等待超时，剩余误差 "
                f"{np.degrees(self.tracking_error_rad):.1f}°"
            )
            return False
        finally:
            self._vlim_override = None

    def safe_home(
        self,
        max_vel: float = 0.5,
        send_freq: float = 50.0,
        settle_thresh: float = 0.01,
        timeout: float = 15.0,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        if not self._running:
            return False
        if max_vel <= 0 or send_freq <= 0 or settle_thresh <= 0 or timeout <= 0:
            return False
        home_path = np.zeros((1, self._n), dtype=np.float64)
        return self.move_joint_path_safely(
            home_path,
            max_vel=max_vel,
            send_freq=send_freq,
            settle_thresh=settle_thresh,
            timeout=timeout,
            cancel_check=cancel_check,
        )

    def move_to_ik(
        self,
        x: float,
        y: float,
        z: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
    ) -> bool:
        if not self._running:
            return False

        q_curr, _, _ = self.rebotarm.get_state()
        q_curr = pad_q_for_model(self._model, q_curr, self._n)
        T_target = pos_rot_to_se3(
            np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw,
        )

        result = solve_ik(
            self._model, self._data, self._end_frame_id,
            T_target, q_curr, self._ik_solver_params,
            controlled_joints=self._n,
        )
        if not result.success:
            print(f"[RebotArmEndPose/IK] IK 未收敛  err={result.error:.3e}")
            return False

        self._q_target = result.q[:self._n].copy()
        return True

    def move_to_traj(
        self,
        x: float,
        y: float,
        z: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        duration: float = 2.0,
    ) -> bool:
        if not self._running:
            return False

        q_start, _, _ = self.rebotarm.get_state()
        q_start = pad_q_for_model(self._model, q_start, self._n)

        T_target = pos_rot_to_se3(
            np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw,
        )

        ik_result = solve_ik(
            self._model, self._data, self._end_frame_id,
            T_target, q_start, self._ik_solver_params,
            controlled_joints=self._n,
        )
        if not ik_result.success:
            print(f"[RebotArmEndPose/Traj] IK 失败  err={ik_result.error:.4f}")
            return False

        q_end = ik_result.q
        q_end_padded = pad_q_for_model(self._model, q_end, self._n)

        T_start = compute_fk(self._model, q_start)[2]
        T_end = compute_fk(self._model, q_end_padded)[2]

        if duration <= 0:
            dist = float(np.linalg.norm(T_target.translation() - T_start.translation()))
            duration = max(1.0, dist / 0.1)

        cart_traj = plan_cartesian_geodesic_trajectory(
            T_start, T_end, duration, self._traj_params,
        )

        joint_traj = track_trajectory(
            self._model, self._end_frame_id,
            cart_traj.trajectory, q_start, self._clik_params,
            null_gain=0.1,
            controlled_joints=self._n,
        )
        if not joint_traj:
            print("[RebotArmEndPose/Traj] 轨迹为空")
            return False

        pts = [pt.q[: self._n].copy() for pt in joint_traj]

        self._stop_send.set()
        if self._send_thread is not None:
            self._send_thread.join(timeout=5.0)

        self._traj = pts
        self._moving = True
        self._stop_send.clear()
        self._send_thread = threading.Thread(
            target=self._send_loop, args=(duration,), daemon=True,
        )
        self._send_thread.start()
        return True

    # ── 控制循环 ───────────────────────────────────────────────────────────

    def _loop_cb(self, _: RebotArm, dt: float) -> None:
        self._advance_motion_command(dt)
        if self._arm_group:
            if self._arm_control_mode == "mit":
                tau_ff = np.zeros(self._n)
                if self._use_gravity_ff:
                    q_now = self._arm_group.get_positions(request_feedback=False)
                    q_now = pad_q_for_model(self._model, q_now, self._n)
                    tau_ff = compute_generalized_gravity(self._model, q_now, self._data)[: self._n]
                    # tau_ff[1] *= 1.55  # joint2 额外补偿
                    # tau_ff[2] *= 1.55  # joint3 额外补偿
                self._tau_feedforward = np.asarray(tau_ff, dtype=np.float64).copy()
                self._arm_group.send_mit(
                    self._q_command,
                    vel=self._qd_target,
                    kp=self._arm_group._mit_kp,
                    kd=self._arm_group._mit_kd,
                    tau=tau_ff,
                )
            else:
                vlim = (
                    self._vlim_override
                    if self._vlim_override is not None
                    else self._arm_group._pv_vlim
                )
                self._arm_group.send_pos_vel(self._q_command, vlim=vlim)
        if self._has_gripper:
            self._gripper_group.send_mit(
                np.array([self._gripper_target]),
                kp=self._gripper_group._mit_kp,
                kd=self._gripper_group._mit_kd,
            )

    def _advance_motion_command(self, dt: float) -> None:
        elapsed = float(dt)
        if not np.isfinite(elapsed) or elapsed <= 0.0:
            elapsed = self._dt
        now = time.monotonic()
        target_difference = self._q_target - self._last_q_target_snapshot
        if np.any(target_difference):
            target_elapsed = min(
                0.1,
                max(1e-4, now - self._last_q_target_time),
            )
            target_velocity = target_difference / target_elapsed
            self._q_required_velocity += 0.65 * (
                target_velocity - self._q_required_velocity
            )
            self._last_q_target_time = now
        else:
            self._q_required_velocity *= max(
                0.0, 1.0 - elapsed / 0.03
            )
        self._last_q_target_snapshot = self._q_target.copy()

        difference = self._q_target - self._q_command
        desired_velocity = difference / elapsed
        max_velocity_change = self._motion_acceleration_limit_rad_s2 * elapsed
        command_velocity = np.clip(
            desired_velocity,
            self._q_command_velocity - max_velocity_change,
            self._q_command_velocity + max_velocity_change,
        )
        step = command_velocity * elapsed
        toward_target = step * difference > 0.0
        overshoot = toward_target & (np.abs(step) >= np.abs(difference))
        step[overshoot] = difference[overshoot]
        step[difference == 0.0] = 0.0
        if self._motion_speed_limit_enabled:
            max_step = self._motion_speed_limit_rad_s * elapsed
            limited_step = np.clip(step, -max_step, max_step)
            command_velocity = limited_step / elapsed
            step = limited_step
        self._q_command = self._q_command + step
        self._q_command_velocity = command_velocity
        if self._motion_velocity_feedforward_enabled:
            alpha = 1.0 - float(np.exp(-elapsed / 0.06))
            self._qd_filtered += alpha * (
                self._q_command_velocity - self._qd_filtered
            )
            self._qd_target = (
                self._qd_filtered
                * self._motion_velocity_feedforward_scale
            )
        else:
            self._qd_target.fill(0.0)


    # ── 轨迹发送线程 ──────────────────────────────────────────────────────

    def _send_loop(self, duration: float) -> None:
        n = len(self._traj)
        interval = duration / n if n > 0 else self._dt
        for i in range(n):
            if self._stop_send.is_set():
                return
            self._q_target[:] = self._traj[i]
            time.sleep(interval)
        self._moving = False
