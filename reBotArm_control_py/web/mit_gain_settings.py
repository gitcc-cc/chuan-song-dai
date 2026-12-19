from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

from reBotArm_control_py.actuator import load_cfg


DEFAULT_MIT_GAIN_JOINT_COUNT = 6
MIN_MIT_KP = 0.0
MAX_MIT_KP = 1000.0
MIN_MIT_KD = 0.0
MAX_MIT_KD = 100.0


def normalize_mit_kp(value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("MIT KP 必须是数字") from exc
    if not math.isfinite(result):
        raise ValueError("MIT KP 必须是有限数字")
    if not MIN_MIT_KP <= result <= MAX_MIT_KP:
        raise ValueError(
            f"MIT KP 必须在 {MIN_MIT_KP:.0f}～{MAX_MIT_KP:.0f}"
        )
    return result


def normalize_mit_kd(value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("MIT KD 必须是数字") from exc
    if not math.isfinite(result):
        raise ValueError("MIT KD 必须是有限数字")
    if not MIN_MIT_KD <= result <= MAX_MIT_KD:
        raise ValueError(
            f"MIT KD 必须在 {MIN_MIT_KD:.0f}～{MAX_MIT_KD:.0f}"
        )
    return result


class MitGainSettingsStore:
    """保存六轴 MIT 增益，并保留硬件 YAML 的默认值。"""

    def __init__(
        self,
        path: Path | None = None,
        hardware_yaml: str | None = None,
    ) -> None:
        self.path = (
            path
            or Path(__file__).resolve().parents[1]
            / "config"
            / "mit_gain_settings.json"
        )
        self._lock = threading.RLock()
        self.hardware_yaml = str(
            hardware_yaml or "config/rebotarm_rs.yaml"
        )
        self._default_kp, self._default_kd = self._load_defaults(
            self.hardware_yaml
        )
        self._applied_kp = self._default_kp.copy()
        self._applied_kd = self._default_kd.copy()
        self._load()

    @staticmethod
    def _load_defaults(hardware_yaml: str) -> tuple[list[float], list[float]]:
        config_path = Path(hardware_yaml)
        if not config_path.is_absolute():
            project_config = Path(__file__).resolve().parents[1] / config_path
            if project_config.is_file():
                config_path = project_config
        config = load_cfg(str(config_path))
        arm_joints = config["groups"].get("arm", {}).get("joints", [])
        by_name = {joint.name: joint for joint in config["joints"]}
        kp: list[float] = []
        kd: list[float] = []
        for name in arm_joints[:DEFAULT_MIT_GAIN_JOINT_COUNT]:
            joint = by_name[name]
            kp.append(normalize_mit_kp(joint.kp))
            kd.append(normalize_mit_kd(joint.kd))
        if len(kp) != DEFAULT_MIT_GAIN_JOINT_COUNT:
            raise ValueError("硬件配置必须包含六个机械臂关节")
        return kp, kd

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        if str(raw.get("hardware_yaml", "")) != self.hardware_yaml:
            return
        values = raw.get("applied")
        if not isinstance(values, dict):
            return
        try:
            kp = [
                normalize_mit_kp(value)
                for value in values["kp"][:DEFAULT_MIT_GAIN_JOINT_COUNT]
            ]
            kd = [
                normalize_mit_kd(value)
                for value in values["kd"][:DEFAULT_MIT_GAIN_JOINT_COUNT]
            ]
        except (KeyError, TypeError, ValueError):
            return
        if (
            len(kp) == DEFAULT_MIT_GAIN_JOINT_COUNT
            and len(kd) == DEFAULT_MIT_GAIN_JOINT_COUNT
        ):
            self._applied_kp = kp
            self._applied_kd = kd

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {
                    "version": 1,
                    "hardware_yaml": self.hardware_yaml,
                    "applied": {
                        "kp": self._applied_kp,
                        "kd": self._applied_kd,
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "joint_count": DEFAULT_MIT_GAIN_JOINT_COUNT,
                "hardware_yaml": self.hardware_yaml,
                "default": {
                    "kp": self._default_kp.copy(),
                    "kd": self._default_kd.copy(),
                },
                "applied": {
                    "kp": self._applied_kp.copy(),
                    "kd": self._applied_kd.copy(),
                },
            }

    def set_joint(
        self,
        index: int,
        kp: float,
        kd: float,
    ) -> dict[str, Any]:
        joint_index = int(index)
        if not 0 <= joint_index < DEFAULT_MIT_GAIN_JOINT_COUNT:
            raise ValueError("关节编号必须是 J1～J6")
        kp_value = normalize_mit_kp(kp)
        kd_value = normalize_mit_kd(kd)
        with self._lock:
            self._applied_kp[joint_index] = kp_value
            self._applied_kd[joint_index] = kd_value
            self._save()
            return self.snapshot()
