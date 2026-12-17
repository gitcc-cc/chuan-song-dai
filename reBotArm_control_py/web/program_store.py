from __future__ import annotations

import copy
import json
import math
import threading
import time
from pathlib import Path
from typing import Any


PROGRAM_KEYS = tuple(f"g{index}" for index in range(1, 11))
MOTION_TYPES = ("axis", "linear")
GRIPPER_ACTIONS = ("hold", "open", "close")
PROGRAM_CONFIG_FORMAT = "rebotarm-program-config"
PROGRAM_CONFIG_VERSION = 2
POSITION_SOURCES = ("fixed", "mqtt")
HEIGHT_SOURCES = ("current", "program")


class ProgramStore:
    def __init__(self, path: Path | None = None):
        self.path = path or Path(__file__).resolve().parents[1] / "config" / "robot_programs.json"
        self._lock = threading.RLock()
        self.data = self._load()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": PROGRAM_CONFIG_VERSION,
            "selected_program": "g1",
            "mqtt": {"host": "127.0.0.1", "port": 1883},
            "programs": {key: [] for key in PROGRAM_KEYS},
        }

    def _load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._empty()
        if not isinstance(raw, dict):
            return self._empty()
        data = self._empty()
        data["selected_program"] = str(
            raw.get("selected_program", "g1")
        ).lower()
        if data["selected_program"] not in PROGRAM_KEYS:
            data["selected_program"] = "g1"
        mqtt = raw.get("mqtt")
        if isinstance(mqtt, dict):
            data["mqtt"]["host"] = str(mqtt.get("host", "127.0.0.1"))
            try:
                data["mqtt"]["port"] = int(mqtt.get("port", 1883))
            except (TypeError, ValueError):
                pass
        programs = raw.get("programs")
        if isinstance(programs, dict):
            for key in PROGRAM_KEYS:
                rows = programs.get(key)
                if isinstance(rows, list):
                    data["programs"][key] = [
                        self._normalize_row(row, index)
                        for index, row in enumerate(rows)
                        if isinstance(row, dict)
                    ]
        return data

    @staticmethod
    def _normalize_row(row: dict[str, Any], index: int) -> dict[str, Any]:
        try:
            joints = [float(value) for value in row.get("joints_deg", [])]
        except (TypeError, ValueError):
            joints = []
        motion = str(row.get("motion", "axis")).lower()
        gripper_action = str(row.get("gripper_action", "hold")).lower()
        try:
            gripper_percent = float(row.get("gripper_percent", 0.0))
        except (TypeError, ValueError):
            gripper_percent = 0.0
        return {
            "id": str(row.get("id") or f"{time.time_ns()}-{index}"),
            "name": str(row.get("name") or f"P{index + 1}"),
            "joints_deg": joints,
            "pose": row.get("pose") if isinstance(row.get("pose"), dict) else {},
            "gripper_percent": max(0.0, min(1.0, gripper_percent)),
            "motion": motion if motion in MOTION_TYPES else "axis",
            "gripper_action": (
                gripper_action if gripper_action in GRIPPER_ACTIONS else "hold"
            ),
            "position_source": (
                str(row.get("position_source", "fixed")).lower()
                if str(row.get("position_source", "fixed")).lower()
                in POSITION_SOURCES
                else "fixed"
            ),
            "height_source": (
                str(row.get("height_source", "program")).lower()
                if str(row.get("height_source", "program")).lower()
                in HEIGHT_SOURCES
                else "program"
            ),
        }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def _program(self, key: str) -> list[dict[str, Any]]:
        key = str(key).lower()
        if key not in PROGRAM_KEYS:
            raise ValueError("程序编号必须是 g1～g10")
        return self.data["programs"][key]

    def select_program(self, key: str) -> dict[str, Any]:
        with self._lock:
            self._program(key)
            self.data["selected_program"] = str(key).lower()
            self._save()
            return self.snapshot()

    def add_point(self, key: str, point: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rows = self._program(key)
            row = self._normalize_row(point, len(rows))
            if row["position_source"] == "mqtt" and key.lower() != "g1":
                raise ValueError("可变位置点只能添加到 g1")
            if row["position_source"] == "mqtt":
                pose = row.get("pose", {})
                try:
                    values = [
                        float(pose[name])
                        for name in ("pitch", "yaw")
                    ]
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("可变位置点必须保存 pitch、yaw") from exc
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("可变位置点姿态必须是有限数值")
                if row["height_source"] == "current":
                    try:
                        current_z = float(pose["z"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError("当前高度模式必须保存 z 高度") from exc
                    if not math.isfinite(current_z):
                        raise ValueError("当前高度模式必须保存有限 z 高度")
            row["name"] = f"P{len(rows) + 1}"
            rows.append(row)
            self._save()
            return self.snapshot()

    def update_row(
        self,
        key: str,
        row_id: str,
        changes: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            rows = self._program(key)
            for row in rows:
                if row["id"] == str(row_id):
                    if "motion" in changes:
                        motion = str(changes["motion"]).lower()
                        if motion not in MOTION_TYPES:
                            raise ValueError("到达方式必须是点到点或线性运动")
                        row["motion"] = motion
                    if "gripper_action" in changes:
                        action = str(changes["gripper_action"]).lower()
                        if action not in GRIPPER_ACTIONS:
                            raise ValueError("夹爪动作必须是 hold、open 或 close")
                        row["gripper_action"] = action
                    if "height_source" in changes:
                        source = str(changes["height_source"]).lower()
                        if source not in HEIGHT_SOURCES:
                            raise ValueError("高度来源必须是 current 或 program")
                        row["height_source"] = source
                    self._save()
                    return self.snapshot()
            raise ValueError("没有找到该示教点")

    @staticmethod
    def _renumber(rows: list[dict[str, Any]]) -> None:
        for index, row in enumerate(rows):
            row["name"] = f"P{index + 1}"

    def move_row(self, key: str, row_id: str, direction: int) -> dict[str, Any]:
        with self._lock:
            rows = self._program(key)
            try:
                direction = int(direction)
            except (TypeError, ValueError) as exc:
                raise ValueError("排序方向无效") from exc
            if direction not in (-1, 1):
                raise ValueError("排序方向只能是上移或下移")
            index = next(
                (i for i, row in enumerate(rows) if row["id"] == str(row_id)),
                None,
            )
            if index is None:
                raise ValueError("没有找到该示教点")
            target = index + direction
            if target < 0 or target >= len(rows):
                raise ValueError("点位已经在边界，无法继续移动")
            rows[index], rows[target] = rows[target], rows[index]
            self._renumber(rows)
            self._save()
            return self.snapshot()

    def duplicate_row(self, key: str, row_id: str) -> dict[str, Any]:
        with self._lock:
            rows = self._program(key)
            index = next(
                (i for i, row in enumerate(rows) if row.get("id") == str(row_id)),
                None,
            )
            if index is None:
                raise ValueError("没有找到该示教点")
            duplicate_source = copy.deepcopy(rows[index])
            duplicate_source.pop("id", None)
            duplicate = self._normalize_row(duplicate_source, len(rows))
            duplicate["id"] = f"{time.time_ns()}-duplicate-{index + 1}"
            rows.insert(index + 1, duplicate)
            self._renumber(rows)
            self._save()
            return self.snapshot()

    def delete_row(self, key: str, row_id: str) -> dict[str, Any]:
        with self._lock:
            rows = self._program(key)
            original_length = len(rows)
            rows[:] = [row for row in rows if row["id"] != str(row_id)]
            if len(rows) == original_length:
                raise ValueError("没有找到该示教点")
            self._renumber(rows)
            self._save()
            return self.snapshot()

    def clear_program(self, key: str) -> dict[str, Any]:
        with self._lock:
            self._program(key).clear()
            self._save()
            return self.snapshot()

    def get_program(self, key: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._program(key)]

    def update_mqtt(self, host: str, port: int) -> dict[str, Any]:
        with self._lock:
            host = str(host).strip()
            port = int(port)
            if not host or not 1 <= port <= 65535:
                raise ValueError("MQTT 地址或端口无效")
            self.data["mqtt"] = {"host": host, "port": port}
            self._save()
            return self.snapshot()

    def export_bundle(self) -> dict[str, Any]:
        with self._lock:
            return {
                "format": PROGRAM_CONFIG_FORMAT,
                "version": PROGRAM_CONFIG_VERSION,
                "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "data": self.snapshot(),
            }

    def import_bundle(self, bundle: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(bundle, dict):
            raise ValueError("程序配置必须是 JSON 对象")
        bundle_format = bundle.get("format")
        if bundle_format not in (None, PROGRAM_CONFIG_FORMAT):
            raise ValueError("不是 B601-RS 程序配置文件")
        try:
            version = int(bundle.get("version", PROGRAM_CONFIG_VERSION))
        except (TypeError, ValueError) as exc:
            raise ValueError("程序配置版本无效") from exc
        if version > PROGRAM_CONFIG_VERSION:
            raise ValueError(f"程序配置版本 {version} 太新，当前仅支持版本 1")
        raw = bundle.get("data", bundle)
        if not isinstance(raw, dict):
            raise ValueError("程序配置 data 必须是对象")

        data = self._empty()
        selected = str(raw.get("selected_program", "g1")).lower()
        if selected not in PROGRAM_KEYS:
            raise ValueError("selected_program 必须是 g1～g10")
        data["selected_program"] = selected

        mqtt = raw.get("mqtt")
        if not isinstance(mqtt, dict):
            raise ValueError("mqtt 设置无效")
        host = str(mqtt.get("host", "")).strip()
        try:
            port = int(mqtt.get("port", 1883))
        except (TypeError, ValueError) as exc:
            raise ValueError("MQTT 端口无效") from exc
        if not host or not 1 <= port <= 65535:
            raise ValueError("MQTT 地址或端口无效")
        data["mqtt"] = {"host": host, "port": port}

        programs = raw.get("programs")
        if not isinstance(programs, dict):
            raise ValueError("programs 必须是对象")
        unknown = sorted(set(programs) - set(PROGRAM_KEYS))
        if unknown:
            raise ValueError(f"包含未知程序编号：{', '.join(unknown)}")
        for key in PROGRAM_KEYS:
            rows = programs.get(key, [])
            if not isinstance(rows, list):
                raise ValueError(f"{key} 点位必须是数组")
            data["programs"][key] = [
                self._import_row(key, index, row)
                for index, row in enumerate(rows)
            ]
        seen_ids: set[str] = set()
        for key in PROGRAM_KEYS:
            for row in data["programs"][key]:
                if row["id"] in seen_ids:
                    raise ValueError("程序配置包含重复点位 ID")
                seen_ids.add(row["id"])

        with self._lock:
            self.data = data
            self._save()
            return self.snapshot()

    @classmethod
    def _import_row(cls, key: str, index: int, row: Any) -> dict[str, Any]:
        if not isinstance(row, dict):
            raise ValueError(f"{key} 第 {index + 1} 个点位必须是对象")
        try:
            joints = [float(value) for value in row.get("joints_deg", [])]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} 第 {index + 1} 个点位关节角度无效") from exc
        if len(joints) != 6 or not all(math.isfinite(value) for value in joints):
            raise ValueError(f"{key} 第 {index + 1} 个点位必须有 6 个有限角度")
        motion = str(row.get("motion", "")).lower()
        if motion not in MOTION_TYPES:
            raise ValueError(f"{key} 第 {index + 1} 个点位到达方式无效")
        action = str(row.get("gripper_action", "")).lower()
        if action not in GRIPPER_ACTIONS:
            raise ValueError(f"{key} 第 {index + 1} 个点位夹爪动作无效")
        try:
            gripper_percent = float(row.get("gripper_percent", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} 第 {index + 1} 个点位夹爪开度无效") from exc
        if not math.isfinite(gripper_percent) or not 0.0 <= gripper_percent <= 1.0:
            raise ValueError(f"{key} 第 {index + 1} 个点位夹爪开度必须在 0～1")
        pose = row.get("pose", {})
        if not isinstance(pose, dict):
            raise ValueError(f"{key} 第 {index + 1} 个点位 pose 无效")
        normalized = cls._normalize_row(row, index)
        normalized["joints_deg"] = joints
        normalized["motion"] = motion
        normalized["gripper_action"] = action
        normalized["gripper_percent"] = gripper_percent
        normalized["position_source"] = str(
            row.get("position_source", "fixed")
        ).lower()
        if normalized["position_source"] not in POSITION_SOURCES:
            raise ValueError(f"{key} 第 {index + 1} 个点位位置来源无效")
        if normalized["position_source"] == "mqtt" and key != "g1":
            raise ValueError("可变位置点只能存在于 g1")
        if normalized["position_source"] == "mqtt":
            try:
                orientation = [
                    float(pose[name])
                    for name in ("pitch", "yaw")
                ]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{key} 第 {index + 1} 个可变位置点姿态无效"
                ) from exc
            if not all(math.isfinite(value) for value in orientation):
                raise ValueError(
                    f"{key} 第 {index + 1} 个可变位置点姿态必须是有限数值"
                )
            if normalized["height_source"] == "current":
                try:
                    current_z = float(pose["z"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{key} 第 {index + 1} 个当前高度点必须保存 z 高度"
                    ) from exc
                if not math.isfinite(current_z):
                    raise ValueError(
                        f"{key} 第 {index + 1} 个当前高度点 z 高度无效"
                    )
        return normalized

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.data, ensure_ascii=False))
