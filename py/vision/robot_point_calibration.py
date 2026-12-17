"""C1 像素坐标到机器人末端平面坐标的标定数据层。

机器人平面标定只保留一套样本和 Homography。颜色标定中的大小规格只用于
选择物块高度，不复制或隔离平面标定矩阵。
"""

from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime
from typing import Any, Dict, Optional

import cv2
import numpy as np


def _wrap_180(value: float) -> float:
    return (float(value) + 90.0) % 180.0 - 90.0


class RobotPointCalibrationStore:
    """保存一套像素→机器人平面标定和各规格的物块高度。"""

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config",
            )
        self._base_dir = base_dir
        self._json_path = os.path.join(
            base_dir, "robot_point_calibration.json"
        )
        self._lock = threading.RLock()
        self._data = {
            "version": 2,
            "samples": [],
            "calibration": None,
            "program_heights_mm": {},
            "settings": {
                "max_error_mm": 15.0,
                "ransac_threshold_mm": 5.0,
            },
        }
        self._load()

    def _load(self) -> None:
        if not os.path.isfile(self._json_path):
            return
        try:
            with open(self._json_path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if not isinstance(loaded, dict):
                return
            self._data["samples"] = [
                item for item in loaded.get("samples", [])
                if isinstance(item, dict)
            ]
            self._data["calibration"] = loaded.get("calibration")
            heights = loaded.get("program_heights_mm")
            if isinstance(heights, dict):
                self._data["program_heights_mm"].update({
                    str(name): float(value)
                    for name, value in heights.items()
                    if self._finite_number(value)
                })
            settings = loaded.get("settings")
            if isinstance(settings, dict):
                self._data["settings"].update(settings)
            legacy_specs = loaded.get("specs")
            if isinstance(legacy_specs, list) and legacy_specs:
                active_id = loaded.get("active_spec_id")
                source = next(
                    (item for item in legacy_specs
                     if isinstance(item, dict) and item.get("id") == active_id),
                    next((item for item in legacy_specs if isinstance(item, dict)), {}),
                )
                self._data["samples"] = list(source.get("samples") or [])
                self._data["calibration"] = source.get("calibration")
                for item in legacy_specs:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or "").strip()
                    if name and self._finite_number(item.get("height_mm")):
                        self._data["program_heights_mm"][name] = float(
                            item["height_mm"]
                        )
                self._save()
        except (OSError, ValueError, TypeError) as exc:
            print(f"[RobotPointCalibration] 读取失败，使用空配置: {exc}")

    def _save(self) -> bool:
        os.makedirs(self._base_dir, exist_ok=True)
        tmp_path = self._json_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._json_path)
            return True
        except OSError as exc:
            print(f"[RobotPointCalibration] 保存失败: {exc}")
            return False

    @property
    def settings(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data["settings"])

    def update_settings(self, **settings: Any) -> None:
        with self._lock:
            self._data["settings"].update(settings)
            self._save()

    def get_samples(self) -> list:
        with self._lock:
            return json.loads(json.dumps(self._data["samples"], ensure_ascii=False))

    def get_calibration(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            calibration = self._data.get("calibration")
            return json.loads(json.dumps(calibration, ensure_ascii=False)) if calibration else None

    def get_program_height(self, spec_name: str) -> Optional[float]:
        name = str(spec_name or "").strip()
        with self._lock:
            value = self._data["program_heights_mm"].get(name)
            return float(value) if self._finite_number(value) else None

    def get_program_heights(self) -> Dict[str, float]:
        with self._lock:
            return {
                str(name): float(value)
                for name, value in self._data["program_heights_mm"].items()
            }

    def set_program_height(self, spec_name: str, height_mm: float) -> bool:
        name = str(spec_name or "").strip()
        if not name or not self._finite_number(height_mm) or float(height_mm) < 0:
            return False
        with self._lock:
            self._data["program_heights_mm"][name] = float(height_mm)
            self._save()
            return True

    def add_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            normalized = self._normalize_sample(
                sample, len(self._data["samples"]) + 1
            )
            self._data["samples"].append(normalized)
            self._data["calibration"] = None
            self._save()
            return self.get_samples()

    def update_sample(self, sample_id: str, sample: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            index = next(
                (
                    i for i, item in enumerate(self._data["samples"])
                    if item.get("id") == str(sample_id)
                ),
                None,
            )
            if index is None:
                raise ValueError("没有找到该标定样本")
            existing = self._data["samples"][index]
            merged = {**existing, **sample}
            normalized = self._normalize_sample(merged, index + 1)
            normalized["id"] = str(sample_id)
            self._data["samples"][index] = normalized
            self._data["calibration"] = None
            self._save()
            return self.get_samples()

    def delete_sample(self, sample_id: str) -> Dict[str, Any]:
        with self._lock:
            before = len(self._data["samples"])
            removed = next(
                (item for item in self._data["samples"]
                 if item.get("id") == str(sample_id)),
                None,
            )
            self._data["samples"] = [
                item for item in self._data["samples"]
                if item.get("id") != str(sample_id)
            ]
            if len(self._data["samples"]) == before:
                raise ValueError("没有找到该标定样本")
            for index, item in enumerate(self._data["samples"], 1):
                item["id"] = f"P{index}"
            self._data["calibration"] = None
            self._save()
            if removed:
                self._delete_sample_image(removed.get("image"))
            return self.get_samples()

    def clear_samples(self) -> Dict[str, Any]:
        with self._lock:
            removed = list(self._data["samples"])
            self._data["samples"].clear()
            self._data["calibration"] = None
            self._save()
            for item in removed:
                self._delete_sample_image(item.get("image"))
            return self.get_samples()

    def calculate(
        self,
        max_error_mm: float = 15.0,
        ransac_threshold_mm: float = 5.0,
    ) -> Dict[str, Any]:
        with self._lock:
            samples = list(self._data["samples"])
            if len(samples) < 4:
                raise ValueError("至少需要 4 组不共线样本")
            source = np.array(
                [[item["pixel_x"], item["pixel_y"]] for item in samples],
                dtype=np.float64,
            )
            target = np.array(
                [[item["robot_x_mm"], item["robot_y_mm"]] for item in samples],
                dtype=np.float64,
            )
            centered = source - np.mean(source, axis=0)
            if np.linalg.matrix_rank(centered, tol=1e-6) < 2:
                raise ValueError("像素标定点不能全部共线")
            try:
                threshold = float(ransac_threshold_mm)
                limit = float(max_error_mm)
            except (TypeError, ValueError) as exc:
                raise ValueError("误差参数无效") from exc
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError("RANSAC 阈值必须大于 0")
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("最大允许误差必须大于 0")
            matrix, mask = cv2.findHomography(
                source.reshape(-1, 1, 2),
                target.reshape(-1, 1, 2),
                cv2.RANSAC,
                threshold,
            )
            if matrix is None or not np.all(np.isfinite(matrix)):
                raise ValueError("Homography 计算失败")
            mapped = cv2.perspectiveTransform(
                source.reshape(-1, 1, 2), matrix
            ).reshape(-1, 2)
            errors = np.linalg.norm(mapped - target, axis=1)
            inliers = (
                mask.reshape(-1).astype(bool)
                if mask is not None
                else np.ones(len(samples), dtype=bool)
            )
            if int(np.count_nonzero(inliers)) < 4:
                raise ValueError("RANSAC 有效样本少于 4 组")
            inlier_errors = errors[inliers]
            rms = float(np.sqrt(np.mean(inlier_errors ** 2)))
            max_error = float(np.max(inlier_errors))
            if rms > limit:
                raise ValueError(
                    f"标定 RMS 误差 {rms:.2f} mm 超过限制 {limit:.2f} mm"
                )

            object_angles = np.array(
                [float(item["object_angle_deg"]) for item in samples]
            )
            robot_angles = np.array(
                [float(item["robot_rotation_deg"]) for item in samples]
            )
            angle_results = []
            for sign in (1.0, -1.0):
                offsets = np.array([
                    _wrap_180(robot - sign * object)
                    for robot, object in zip(robot_angles, object_angles)
                ])
                radians = np.deg2rad(offsets)
                offset = float(np.rad2deg(math.atan2(
                    float(np.mean(np.sin(radians))),
                    float(np.mean(np.cos(radians))),
                )))
                residual = np.array([
                    _wrap_180(value - offset) for value in offsets
                ])
                angle_rms = float(np.sqrt(np.mean(residual ** 2)))
                angle_results.append((angle_rms, sign, offset, residual))
            angle_rms, sign, offset, residual = min(
                angle_results, key=lambda item: item[0]
            )
            calibration = {
                "homography": matrix.tolist(),
                "inverse_homography": np.linalg.inv(matrix).tolist(),
                "rms_error_mm": rms,
                "max_error_mm": max_error,
                "inlier_count": int(np.count_nonzero(inliers)),
                "outlier_count": int(len(samples) - np.count_nonzero(inliers)),
                "angle_sign": int(sign),
                "angle_offset_deg": _wrap_180(offset),
                "angle_rms_error_deg": angle_rms,
                "sample_errors_mm": [round(float(value), 4) for value in errors],
                "sample_angle_errors_deg": [
                    round(float(value), 4) for value in residual
                ],
                "point_validity": [bool(value) for value in inliers],
                "calibrated_at": datetime.now().astimezone().isoformat(),
            }
            self._data["calibration"] = calibration
            self._data["settings"].update({
                "max_error_mm": limit,
                "ransac_threshold_mm": threshold,
            })
            self._save()
            return self.get_calibration()

    def map_target(
        self,
        spec_name: str,
        pixel_x: float,
        pixel_y: float,
        object_angle_deg: float,
    ) -> Optional[Dict[str, float]]:
        calibration = self.get_calibration()
        if not calibration:
            return None
        height = self.get_program_height(spec_name)
        if height is None:
            return None
        try:
            point = np.array(
                [[[float(pixel_x), float(pixel_y)]]], dtype=np.float64
            )
            matrix = np.asarray(calibration["homography"], dtype=np.float64)
            mapped = cv2.perspectiveTransform(point, matrix).reshape(2)
            object_angle = float(object_angle_deg)
            sign = float(calibration.get("angle_sign", 1))
            offset = float(calibration.get("angle_offset_deg", 0.0))
            values = [
                float(mapped[0]),
                float(mapped[1]),
                float(height),
                _wrap_180(sign * object_angle + offset),
            ]
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in values):
            return None
        return {
            "x": values[0],
            "y": values[1],
            "z": values[2],
            "rotation_deg": values[3],
            "height_mm": values[2],
        }

    @staticmethod
    def _normalize_sample(sample: Dict[str, Any], index: int) -> Dict[str, Any]:
        if not isinstance(sample, dict):
            raise ValueError("标定样本必须是对象")
        fields = (
            "pixel_x", "pixel_y", "object_angle_deg",
            "robot_x_mm", "robot_y_mm", "robot_rotation_deg",
        )
        try:
            values = {name: float(sample.get(name)) for name in fields}
        except (TypeError, ValueError) as exc:
            raise ValueError("标定样本包含无效数字") from exc
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("标定样本必须全部是有限数字")
        normalized = {"id": f"P{index}", **values}
        bbox = sample.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                bbox_values = [float(value) for value in bbox]
            except (TypeError, ValueError):
                bbox_values = []
            if all(math.isfinite(value) for value in bbox_values):
                normalized["bbox"] = bbox_values
        box_rot = sample.get("box_rot")
        if isinstance(box_rot, (list, tuple)):
            try:
                points = [
                    [float(point[0]), float(point[1])]
                    for point in box_rot
                ]
            except (TypeError, ValueError, IndexError):
                points = []
            if len(points) == 4 and all(
                math.isfinite(value) for point in points for value in point
            ):
                normalized["box_rot"] = points
        image = sample.get("image")
        if isinstance(image, str) and image.strip():
            normalized["image"] = image.strip()
        frame_size = sample.get("frame_size")
        if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2:
            try:
                width, height = int(frame_size[0]), int(frame_size[1])
            except (TypeError, ValueError):
                width, height = 0, 0
            if width > 0 and height > 0:
                normalized["frame_size"] = [width, height]
        captured_at = sample.get("captured_at")
        if isinstance(captured_at, str) and captured_at.strip():
            normalized["captured_at"] = captured_at.strip()
        return normalized

    def _delete_sample_image(self, relative_path: Optional[str]) -> None:
        if not relative_path:
            return
        base = os.path.abspath(self._base_dir)
        path = os.path.abspath(os.path.join(base, relative_path))
        if os.path.commonpath((base, path)) != base:
            return
        try:
            if os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass

    @staticmethod
    def _finite_number(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False


_store: Optional[RobotPointCalibrationStore] = None


def get_robot_point_calibration_store() -> RobotPointCalibrationStore:
    global _store
    if _store is None:
        _store = RobotPointCalibrationStore()
    return _store
