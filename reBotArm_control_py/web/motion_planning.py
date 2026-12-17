from __future__ import annotations

import numpy as np
import pinocchio as pin

from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams, solve_ik
from reBotArm_control_py.kinematics.robot_model import pad_q_for_model
class MotionPlanError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        kind: str = "ik_unreachable",
        title: str = "逆解未收敛",
        reason: str = "ik_not_converged",
        details: list[dict[str, str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.title = title
        self.reason = reason
        self.details = details or []


def joint_limit_details(model, values) -> list[dict[str, str]]:
    values = np.asarray(values, dtype=float).reshape(-1)
    details = []
    for index, (lower, upper) in enumerate(
        zip(model.lowerPositionLimit[:6], model.upperPositionLimit[:6])
    ):
        if index >= values.size:
            break
        if values[index] < lower - 1e-8 or values[index] > upper + 1e-8:
            details.append({
                "label": f"J{index + 1}",
                "value": f"{np.degrees(values[index]):.1f}°",
                "limit": (
                    f"{np.degrees(lower):.1f}° ～ "
                    f"{np.degrees(upper):.1f}°"
                ),
            })
    return details


def normalize_pose_command(value) -> tuple[np.ndarray, dict[str, float]]:
    if not isinstance(value, dict):
        raise MotionPlanError(
            "位姿目标必须是对象",
            kind="input_error",
            title="位姿输入错误",
            reason="invalid_pose_command",
        )
    keys = ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg")
    try:
        numbers = {key: float(value[key]) for key in keys}
    except (KeyError, TypeError, ValueError) as exc:
        raise MotionPlanError(
            "位姿目标必须包含有限的 x_mm、y_mm、z_mm、roll_deg、pitch_deg、yaw_deg",
            kind="input_error",
            title="位姿输入错误",
            reason="invalid_pose_command",
            details=[{"label": "输入字段", "value": "XYZ mm + RPY °"}],
        ) from exc
    if not all(np.isfinite(item) for item in numbers.values()):
        raise MotionPlanError(
            "位姿目标包含无效数值",
            kind="input_error",
            title="位姿输入错误",
            reason="invalid_pose_command",
        )
    position = np.array([
        numbers["x_mm"] / 1000.0,
        numbers["y_mm"] / 1000.0,
        numbers["z_mm"] / 1000.0,
    ])
    pose = {
        "roll": np.deg2rad(numbers["roll_deg"]),
        "pitch": np.deg2rad(numbers["pitch_deg"]),
        "yaw": np.deg2rad(numbers["yaw_deg"]),
    }
    return position, pose


def solve_pose_target_q(
    model,
    data,
    end_frame_id: int,
    pose: dict,
    position,
    seed_q,
    rotation_deg: float | None = None,
) -> np.ndarray:
    seed_q = np.asarray(seed_q, dtype=float).reshape(-1)
    position = np.asarray(position, dtype=float).reshape(-1)
    if seed_q.shape[0] < 6 or not np.all(np.isfinite(seed_q[:6])):
        raise MotionPlanError("IK 初始关节角无效")
    if position.shape[0] != 3 or not np.all(np.isfinite(position)):
        raise MotionPlanError("可变点位置必须包含有限的 x、y、z")
    try:
        if rotation_deg is None:
            roll = float(pose["roll"])
        else:
            roll = float(np.deg2rad(float(rotation_deg)))
        pitch = float(pose["pitch"])
        yaw = float(pose["yaw"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MotionPlanError(
            "可变点缺少有限的 pitch、yaw 或 rotation_deg",
            kind="input_error",
            title="目标姿态错误",
            reason="invalid_pose_input",
        ) from exc
    if not np.all(np.isfinite([roll, pitch, yaw])):
        raise MotionPlanError(
            "可变点姿态包含无效数值",
            kind="input_error",
            title="目标姿态错误",
            reason="invalid_pose_input",
        )
    target = pin.SE3(pin.rpy.rpyToMatrix(roll, pitch, yaw), position)
    result = solve_ik(
        model,
        data,
        end_frame_id,
        target,
        seed_q[:6],
        IKParams(
            max_iter=300,
            tolerance=1e-5,
            step_size=0.5,
            damping=1e-6,
        ),
        controlled_joints=6,
    )
    if not result.success:
        raise MotionPlanError(
            "目标位姿逆解求解未收敛，本次没有移动。",
            kind="ik_unreachable",
            title="逆解未收敛",
            reason="ik_not_converged",
            details=[
                {"label": "IK 误差", "value": f"{result.error:.5f}"},
                {
                    "label": "目标位置",
                    "value": (
                        f"{position[0] * 1000:.1f}, "
                        f"{position[1] * 1000:.1f}, "
                        f"{position[2] * 1000:.1f} mm"
                    ),
                },
            ],
        )
    target_q = np.asarray(result.q[:6], dtype=float)
    if not np.all(np.isfinite(target_q)):
        raise MotionPlanError(
            "逆解返回无效关节角",
            kind="ik_invalid_result",
            title="逆解结果无效",
            reason="ik_invalid_result",
        )
    limit_details = joint_limit_details(model, target_q)
    if limit_details:
        raise MotionPlanError(
            "逆解结果超出关节限位，本次没有移动。",
            kind="joint_limit",
            title="关节限位",
            reason="joint_limit",
            details=limit_details,
        )
    actual_position, actual_rotation, _ = compute_fk(
        model, pad_q_for_model(model, target_q, 6)
    )
    position_error = float(np.linalg.norm(actual_position - target.translation))
    orientation_error = float(
        np.linalg.norm(pin.log3(actual_rotation.T @ target.rotation))
    )
    if position_error > 0.001 or orientation_error > np.deg2rad(0.2):
        raise MotionPlanError(
            "逆解结果未达到位姿精度，本次没有移动。",
            kind="pose_accuracy",
            title="位姿误差超限",
            reason="pose_accuracy",
            details=[
                {
                    "label": "位置误差",
                    "value": f"{position_error * 1000:.2f} mm",
                },
                {
                    "label": "姿态误差",
                    "value": f"{np.rad2deg(orientation_error):.2f}°",
                },
            ],
        )
    return target_q


def plan_linear_joint_path(
    model,
    data,
    end_frame_id: int,
    start_q,
    target_q,
    cancel_check=None,
    translation_step_m: float = 0.005,
    rotation_step_deg: float = 4.0,
    max_joint_step_deg: float = 12.0,
) -> np.ndarray:
    start_q = np.asarray(start_q, dtype=float).reshape(-1)
    target_q = np.asarray(target_q, dtype=float).reshape(-1)
    if start_q.shape[0] < 6 or target_q.shape[0] < 6:
        raise MotionPlanError(
            "关节向量必须至少包含 J1～J6",
            kind="input_error",
            title="路径参数错误",
            reason="invalid_path_input",
        )
    if not np.all(np.isfinite(start_q)) or not np.all(np.isfinite(target_q)):
        raise MotionPlanError(
            "关节向量包含无效数值",
            kind="input_error",
            title="路径参数错误",
            reason="invalid_path_input",
        )
    if translation_step_m <= 0 or rotation_step_deg <= 0:
        raise MotionPlanError(
            "线性路径采样步长必须大于 0",
            kind="input_error",
            title="路径参数错误",
            reason="invalid_path_input",
        )

    start_padded = pad_q_for_model(model, start_q[:6], 6)
    target_padded = pad_q_for_model(model, target_q[:6], 6)
    start_position, start_rotation, _ = compute_fk(model, start_padded)
    target_position, target_rotation, _ = compute_fk(model, target_padded)

    translation_distance = float(
        np.linalg.norm(target_position - start_position)
    )
    rotation_vector = pin.log3(start_rotation.T @ target_rotation)
    rotation_angle = float(np.linalg.norm(rotation_vector))
    segment_count = max(
        2,
        int(
            np.ceil(
                max(
                    translation_distance / translation_step_m,
                    rotation_angle / np.deg2rad(rotation_step_deg),
                )
            )
        ),
    )
    segment_count = min(segment_count, 160)

    path: list[np.ndarray] = []
    seed = start_q[:6].copy()
    params = IKParams(
        max_iter=300,
        tolerance=1e-5,
        step_size=0.5,
        damping=1e-6,
    )
    for index in range(1, segment_count + 1):
        if cancel_check is not None and cancel_check():
            raise MotionPlanError(
                "线性路径规划已取消",
                kind="motion_cancelled",
                title="运动已取消",
                reason="motion_cancelled",
            )
        scale = index / segment_count
        position = start_position + scale * (target_position - start_position)
        rotation = start_rotation @ pin.exp3(scale * rotation_vector)
        waypoint_pose = pin.SE3(rotation, position)
        result = solve_ik(
            model,
            data,
            end_frame_id,
            waypoint_pose,
            seed,
            params,
            controlled_joints=6,
        )
        if not result.success:
            raise MotionPlanError(
                "线性路径逆解求解未收敛，本次没有移动。",
                kind="ik_unreachable",
                title="逆解未收敛",
                reason="ik_not_converged",
                details=[
                    {
                        "label": "失败路径段",
                        "value": f"{index}/{segment_count}",
                    },
                    {"label": "IK 误差", "value": f"{result.error:.5f}"},
                ],
            )
        waypoint = np.asarray(result.q[:6], dtype=float)
        limit_details = joint_limit_details(model, waypoint)
        if limit_details:
            raise MotionPlanError(
                "线性路径逆解结果超出关节限位，本次没有移动。",
                kind="joint_limit",
                title="关节限位",
                reason="joint_limit",
                details=[
                    {
                        "label": "失败路径段",
                        "value": f"{index}/{segment_count}",
                    },
                    *limit_details,
                ],
            )
        padded = pad_q_for_model(model, waypoint, 6)
        actual_position, actual_rotation, _ = compute_fk(model, padded)
        position_error = float(
            np.linalg.norm(actual_position - waypoint_pose.translation)
        )
        orientation_error = float(
            np.linalg.norm(
                pin.log3(actual_rotation.T @ waypoint_pose.rotation)
            )
        )
        if position_error > 0.0008 or orientation_error > np.deg2rad(0.15):
            raise MotionPlanError(
                "线性路径位姿误差超限，本次没有移动。",
                kind="pose_accuracy",
                title="位姿误差超限",
                reason="pose_accuracy",
                details=[
                    {
                        "label": "失败路径段",
                        "value": f"{index}/{segment_count}",
                    },
                    {
                        "label": "位置误差",
                        "value": f"{position_error * 1000:.2f} mm",
                    },
                    {
                        "label": "姿态误差",
                        "value": f"{np.degrees(orientation_error):.2f}°",
                    },
                ],
            )
        path.append(waypoint)
        seed = waypoint

    if path:
        path[-1] = target_q[:6].copy()
    result = np.asarray(path, dtype=float)
    return result
