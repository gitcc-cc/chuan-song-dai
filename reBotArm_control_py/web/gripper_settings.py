from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any


DEFAULT_MAX_OPENING_MM = 100.0
DEFAULT_MAX_ANGLE_DEG = 345.0
ANGLE_REFERENCE_OPENING_MM = 100.0
DEFAULT_CONTACT_SENSITIVITY = 50
DEFAULT_GRIP_FORCE_PERCENT = 35
MIN_GRIP_FORCE_PERCENT = 1
MAX_GRIP_FORCE_PERCENT = 100


def normalize_grip_force_percent(value) -> int:
    try:
        force = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("夹紧力度必须是整数") from exc
    if not MIN_GRIP_FORCE_PERCENT <= force <= MAX_GRIP_FORCE_PERCENT:
        raise ValueError("夹紧力度必须在 1～100")
    return force


class GripperSettingsStore:
    """夹爪最大总开口配置。最小开口固定为闭合 0 mm。"""

    def __init__(self, path: Path | None = None):
        self.path = path or Path(__file__).resolve().parents[1] / "config" / "gripper_settings.json"
        self._lock = threading.RLock()
        self.data = self._load()

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {
            "version": 1,
            "max_opening_mm": DEFAULT_MAX_OPENING_MM,
            "contact_sensitivity": DEFAULT_CONTACT_SENSITIVITY,
            "grip_force_percent": DEFAULT_GRIP_FORCE_PERCENT,
        }

    @staticmethod
    def _opening(value) -> float:
        try:
            opening = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("最大开度必须是数字") from exc
        if not math.isfinite(opening):
            raise ValueError("最大开度必须是有限数字")
        if not opening > 0.0:
            raise ValueError("最大开度必须大于 0 mm")
        return opening

    def _load(self) -> dict[str, Any]:
        data = self._empty()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return data
        if not isinstance(raw, dict):
            return data
        try:
            data["max_opening_mm"] = self._opening(raw.get("max_opening_mm"))
        except ValueError:
            pass
        try:
            data["contact_sensitivity"] = max(
                1, min(100, int(raw.get("contact_sensitivity", DEFAULT_CONTACT_SENSITIVITY)))
            )
        except (TypeError, ValueError):
            pass
        try:
            data["grip_force_percent"] = normalize_grip_force_percent(
                raw.get("grip_force_percent", DEFAULT_GRIP_FORCE_PERCENT)
            )
        except ValueError:
            pass
        return data

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.data)

    def set_max_opening(self, opening_mm: float) -> dict[str, Any]:
        opening = self._opening(opening_mm)
        with self._lock:
            self.data["max_opening_mm"] = opening
            self._save()
            return dict(self.data)

    def set_contact_sensitivity(self, value) -> dict[str, Any]:
        try:
            sensitivity = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("夹物自动停灵敏度必须是整数") from exc
        if not 1 <= sensitivity <= 100:
            raise ValueError("夹物自动停灵敏度必须在 1～100")
        with self._lock:
            self.data["contact_sensitivity"] = sensitivity
            self._save()
            return dict(self.data)

    def set_grip_force(self, value) -> dict[str, Any]:
        force = normalize_grip_force_percent(value)
        with self._lock:
            self.data["grip_force_percent"] = force
            self._save()
            return dict(self.data)

    def opening_mm(self, percent: float) -> float:
        with self._lock:
            amount = max(0.0, min(1.0, float(percent)))
            return amount * float(self.data["max_opening_mm"])
