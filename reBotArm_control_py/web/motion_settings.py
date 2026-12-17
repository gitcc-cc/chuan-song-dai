from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any


DEFAULT_MOTION_ACCELERATION_DEG_S2 = 300.0
MIN_MOTION_ACCELERATION_DEG_S2 = 50.0
MAX_MOTION_ACCELERATION_DEG_S2 = 1000.0


def normalize_motion_acceleration(value: float) -> float:
    try:
        acceleration = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("六轴加速度必须是数字") from exc
    if not math.isfinite(acceleration):
        raise ValueError("六轴加速度必须是有限数字")
    if not MIN_MOTION_ACCELERATION_DEG_S2 <= acceleration <= MAX_MOTION_ACCELERATION_DEG_S2:
        raise ValueError(
            "六轴加速度必须在 "
            f"{MIN_MOTION_ACCELERATION_DEG_S2:.0f}～"
            f"{MAX_MOTION_ACCELERATION_DEG_S2:.0f} °/s²"
        )
    return acceleration


class MotionSettingsStore:
    def __init__(self, path: Path | None = None):
        self.path = path or Path(__file__).resolve().parents[1] / "config" / "motion_settings.json"
        self._lock = threading.RLock()
        self.data = self._load()

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {
            "version": 1,
            "acceleration_deg_s2": DEFAULT_MOTION_ACCELERATION_DEG_S2,
        }

    def _load(self) -> dict[str, Any]:
        data = self._empty()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return data
        if not isinstance(raw, dict):
            return data
        try:
            data["acceleration_deg_s2"] = normalize_motion_acceleration(
                raw.get("acceleration_deg_s2", DEFAULT_MOTION_ACCELERATION_DEG_S2)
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

    def set_acceleration(self, value: float) -> dict[str, Any]:
        acceleration = normalize_motion_acceleration(value)
        with self._lock:
            self.data["acceleration_deg_s2"] = acceleration
            self._save()
            return dict(self.data)
