from __future__ import annotations


MIN_SPEED_PERCENT = 1.0
MAX_SPEED_PERCENT = 100.0
DEFAULT_SPEED_PERCENT = 20.0
DEFAULT_STEP_PERCENT = 20.0
MAX_MOTION_SPEED_DEG_S = 30.0
DEFAULT_GRIPPER_SPEED_MM_S = 50.0
MIN_GRIPPER_SPEED_MM_S = 1.0
MAX_GRIPPER_SPEED_MM_S = 100.0


def normalize_speed_percent(value: float) -> float:
    try:
        percent = float(value)
    except (TypeError, ValueError):
        return DEFAULT_SPEED_PERCENT
    return max(MIN_SPEED_PERCENT, min(MAX_SPEED_PERCENT, percent))


def motion_speed_deg_s(percent: float) -> float:
    return MAX_MOTION_SPEED_DEG_S * normalize_speed_percent(percent) / 100.0


def normalize_gripper_speed_mm_s(value: float) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return DEFAULT_GRIPPER_SPEED_MM_S
    return max(MIN_GRIPPER_SPEED_MM_S, min(MAX_GRIPPER_SPEED_MM_S, speed))


def derived_motion_steps(
    speed_percent: float,
    step_percent: float = DEFAULT_STEP_PERCENT,
) -> dict[str, float]:
    speed = motion_speed_deg_s(speed_percent)
    step_scale = normalize_speed_percent(step_percent) / 100.0
    return {
        "linear_m": 0.0005 + 0.0495 * step_scale,
        "orientation_deg": 0.1 + 14.9 * step_scale,
        "joint_deg": 0.1 + 1.49 * step_scale,
        "motion_speed_deg_s": speed,
    }
