from __future__ import annotations

import numpy as np


class JointPathError(ValueError):
    pass


def _joint_path_array(path) -> np.ndarray:
    points = np.asarray(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] == 0:
        raise JointPathError("关节路径必须是非空二维数组")
    if not np.all(np.isfinite(points)):
        raise JointPathError("关节路径包含无效数值")
    return points


def validate_joint_path_continuity(
    path,
    start_q=None,
    max_joint_step_deg: float = 12.0,
) -> np.ndarray:
    points = _joint_path_array(path)
    if start_q is not None:
        start = np.asarray(start_q, dtype=np.float64).reshape(-1)
        if start.shape[0] != points.shape[1] or not np.all(np.isfinite(start)):
            raise JointPathError("路径起点维度或数值无效")
        points = np.vstack((start, points))
    if points.shape[0] < 2:
        return points
    max_step = float(max_joint_step_deg)
    if not np.isfinite(max_step) or max_step <= 0.0:
        raise JointPathError("最大相邻关节步进必须大于 0")
    deltas = np.abs(np.diff(points, axis=0))
    segment_index, joint_index = np.unravel_index(
        int(np.argmax(deltas)), deltas.shape
    )
    step_deg = float(np.degrees(deltas[segment_index, joint_index]))
    if step_deg > max_step:
        raise JointPathError(
            f"关节路径第 {segment_index + 1} 段 J{joint_index + 1} "
            f"跳变 {step_deg:.2f}°，超过 {max_step:.2f}°"
        )
    return points


def interpolate_joint_path(path, progress) -> np.ndarray:
    points = _joint_path_array(path)
    values = np.asarray(progress, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise JointPathError("路径进度必须是非空有限数值")
    if np.any(np.diff(values) < 0.0):
        raise JointPathError("路径进度必须单调递增")
    values = np.clip(values, 0.0, 1.0)
    keep = np.concatenate(([True], np.any(np.diff(points, axis=0) != 0.0, axis=1)))
    points = points[keep]
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total_length = float(np.sum(segment_lengths))
    if total_length <= 1e-12:
        return np.repeat(points[:1], values.size, axis=0)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths))) / total_length
    if points.shape[0] == 2:
        result = (
            points[0][None, :]
            + values[:, None] * (points[1] - points[0])[None, :]
        )
        return result

    tangents = np.empty_like(points)
    tangents[1:-1] = (points[2:] - points[:-2]) / (
        cumulative[2:] - cumulative[:-2]
    )[:, None]
    tangents[0] = (points[1] - points[0]) / (cumulative[1] - cumulative[0])
    tangents[-1] = (points[-1] - points[-2]) / (cumulative[-1] - cumulative[-2])
    result = np.empty((values.size, points.shape[1]), dtype=np.float64)
    segment_index = np.searchsorted(cumulative, values, side="right") - 1
    segment_index = np.clip(segment_index, 0, points.shape[0] - 2)
    for sample_index, (value, index) in enumerate(zip(values, segment_index)):
        span = float(cumulative[index + 1] - cumulative[index])
        local = 0.0 if span <= 1e-12 else float((value - cumulative[index]) / span)
        h00 = 2.0 * local**3 - 3.0 * local**2 + 1.0
        h10 = local**3 - 2.0 * local**2 + local
        h01 = -2.0 * local**3 + 3.0 * local**2
        h11 = local**3 - local**2
        result[sample_index] = (
            h00 * points[index]
            + h10 * span * tangents[index]
            + h01 * points[index + 1]
            + h11 * span * tangents[index + 1]
        )
    return result


def parameterize_joint_path(
    path,
    max_vel: float,
    max_acc: float,
    sample_dt: float = 0.02,
    min_duration: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    points = _joint_path_array(path)
    max_vel = float(max_vel)
    max_acc = float(max_acc)
    sample_dt = float(sample_dt)
    min_duration = float(min_duration)
    if not np.isfinite(max_vel) or max_vel <= 0.0:
        raise JointPathError("最大关节速度必须大于 0")
    if not np.isfinite(max_acc) or max_acc <= 0.0:
        raise JointPathError("最大关节加速度必须大于 0")
    if not np.isfinite(sample_dt) or sample_dt <= 0.0:
        raise JointPathError("轨迹采样周期必须大于 0")
    if not np.isfinite(min_duration) or min_duration <= 0.0:
        raise JointPathError("轨迹最短时间必须大于 0")

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total_length = float(np.sum(segment_lengths))
    if total_length <= 1e-12:
        times = np.array([0.0, min_duration], dtype=np.float64)
        return np.repeat(points[:1], 2, axis=0), times

    duration = max(min_duration, 2.0 * total_length / max_vel)
    trajectory = np.empty((0, points.shape[1]), dtype=np.float64)
    times = np.empty(0, dtype=np.float64)
    for _ in range(16):
        step_count = max(2, int(np.ceil(duration / sample_dt)) + 1)
        times = np.linspace(0.0, duration, step_count, dtype=np.float64)
        scale = times / duration
        progress = 10.0 * scale**3 - 15.0 * scale**4 + 6.0 * scale**5
        trajectory = interpolate_joint_path(points, progress)

        dt = duration / max(1, step_count - 1)
        velocity = np.diff(trajectory, axis=0) / dt
        acceleration = (
            np.diff(trajectory, n=2, axis=0) / dt**2
            if step_count > 2
            else np.zeros_like(trajectory[:0])
        )
        velocity_ratio = (
            float(np.max(np.abs(velocity))) / max_vel if velocity.size else 0.0
        )
        acceleration_ratio = (
            float(np.sqrt(np.max(np.abs(acceleration)) / max_acc))
            if acceleration.size
            else 0.0
        )
        time_scale = max(1.0, velocity_ratio, acceleration_ratio)
        if time_scale <= 1.0005:
            break
        duration *= min(10.0, time_scale * 1.002)
    return trajectory, times
