"""双相机平面标定数据层。

只负责物料规格、对应点、单应性矩阵和持久化，不参与相机采集、
YOLO 推理、扫码解码或 MQTT 通信。
"""

from __future__ import annotations

import json
import math
import os
import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


class DualCalibrationStore:
    """管理 C1 -> C2 的分规格平面单应性标定数据。"""

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config")
        self._base_dir = base_dir
        self._json_path = os.path.join(base_dir, "dual_camera_calibration.json")
        self._lock = threading.RLock()
        self._data = {
            "version": 1,
            "active_spec_id": None,
            "settings": {
                "source_slot": 1,
                "target_slot": 2,
                "ransac_threshold_px": 3.0,
                "max_reprojection_error_px": 5.0,
                "roi_padding_percent": 10.0,
            },
            "specs": [],
        }
        self._load()

    def _load(self) -> None:
        if not os.path.isfile(self._json_path):
            return
        try:
            with open(self._json_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                self._data.update(data)
                self._data.setdefault("specs", [])
                self._data.setdefault("settings", {})
                self._data["settings"].setdefault("source_slot", 1)
                self._data["settings"].setdefault("target_slot", 2)
                self._data["settings"].setdefault("ransac_threshold_px", 3.0)
                self._data["settings"].setdefault("max_reprojection_error_px", 5.0)
                self._data["settings"].setdefault("roi_padding_percent", 10.0)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[DualCalibration] 读取失败，使用空配置: {exc}")

    def _save(self) -> bool:
        os.makedirs(self._base_dir, exist_ok=True)
        tmp_path = self._json_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._json_path)
            return True
        except OSError as exc:
            print(f"[DualCalibration] 保存失败: {exc}")
            return False

    @property
    def settings(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data["settings"])

    def update_settings(self, **settings) -> None:
        with self._lock:
            self._data["settings"].update(settings)
            self._save()

    def list_specs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._data["specs"]]

    def get_spec(self, spec_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for item in self._data["specs"]:
                if item.get("id") == spec_id:
                    return json.loads(json.dumps(item, ensure_ascii=False))
            return None

    def active_spec_id(self) -> Optional[str]:
        with self._lock:
            spec_id = self._data.get("active_spec_id")
            if any(item.get("id") == spec_id for item in self._data["specs"]):
                return spec_id
            return self._data["specs"][0].get("id") if self._data["specs"] else None

    def set_active_spec(self, spec_id: str) -> bool:
        with self._lock:
            if not any(item.get("id") == spec_id for item in self._data["specs"]):
                return False
            self._data["active_spec_id"] = spec_id
            self._save()
            return True

    def add_spec(self, name: str, length_mm: float, width_mm: float,
                 height_mm: float) -> Optional[str]:
        name = (name or "").strip()
        values = self._dimension_tuple(length_mm, width_mm, height_mm)
        if not name or values is None:
            return None
        with self._lock:
            if any(item.get("name") == name for item in self._data["specs"]):
                return None
            spec_id = f"spec_{uuid.uuid4().hex[:10]}"
            self._data["specs"].append({
                "id": spec_id,
                "name": name,
                "length_mm": values[0],
                "width_mm": values[1],
                "height_mm": values[2],
                "source_slot": self._data["settings"]["source_slot"],
                "target_slot": self._data["settings"]["target_slot"],
                "source_resolution": None,
                "target_resolution": None,
                "points": [],
                "point_validity": None,
                "homography": None,
                "inverse_homography": None,
                "reprojection_error_px": None,
                "mean_error_px": None,
                "inlier_count": 0,
                "outlier_count": 0,
                "calibrated_at": None,
                "status": "uncalibrated",
            })
            if not self._data.get("active_spec_id"):
                self._data["active_spec_id"] = spec_id
            self._save()
            return spec_id

    def update_spec(self, spec_id: str, name: str, length_mm: float,
                    width_mm: float, height_mm: float) -> bool:
        name = (name or "").strip()
        values = self._dimension_tuple(length_mm, width_mm, height_mm)
        if not name or values is None:
            return False
        with self._lock:
            for item in self._data["specs"]:
                if item.get("id") == spec_id:
                    item.update({
                        "name": name,
                        "length_mm": values[0],
                        "width_mm": values[1],
                        "height_mm": values[2],
                    })
                    self._save()
                    return True
            return False

    def copy_spec(self, spec_id: str) -> Optional[str]:
        with self._lock:
            source = next((item for item in self._data["specs"]
                           if item.get("id") == spec_id), None)
            if source is None:
                return None
            copy = json.loads(json.dumps(source, ensure_ascii=False))
            copy["id"] = f"spec_{uuid.uuid4().hex[:10]}"
            copy["name"] = self._unique_name(f"{source.get('name', '规格')} 副本")
            self._data["specs"].append(copy)
            self._save()
            return copy["id"]

    def delete_spec(self, spec_id: str) -> bool:
        with self._lock:
            old_len = len(self._data["specs"])
            self._data["specs"] = [
                item for item in self._data["specs"] if item.get("id") != spec_id
            ]
            if len(self._data["specs"]) == old_len:
                return False
            if self._data.get("active_spec_id") == spec_id:
                self._data["active_spec_id"] = (
                    self._data["specs"][0].get("id") if self._data["specs"] else None
                )
            self._save()
            return True

    def set_points(self, spec_id: str, points: Sequence[Dict[str, Any]],
                   source_resolution: Sequence[int],
                   target_resolution: Sequence[int]) -> bool:
        normalized = []
        for index, point in enumerate(points, start=1):
            source = self._point(point.get("source"))
            target = self._point(point.get("target"))
            if source is None or target is None:
                return False
            normalized.append({"id": index, "source": source, "target": target})
        source_res = self._resolution(source_resolution)
        target_res = self._resolution(target_resolution)
        if source_res is None or target_res is None:
            return False
        with self._lock:
            spec = self._find_spec(spec_id)
            if spec is None:
                return False
            spec["points"] = normalized
            spec["point_validity"] = None
            spec["source_resolution"] = list(source_res)
            spec["target_resolution"] = list(target_res)
            spec["homography"] = None
            spec["inverse_homography"] = None
            spec["reprojection_error_px"] = None
            spec["mean_error_px"] = None
            spec["inlier_count"] = 0
            spec["outlier_count"] = 0
            spec["calibrated_at"] = None
            spec["status"] = "uncalibrated"
            self._save()
            return True

    def calibrate(self, spec_id: str, ransac_threshold_px: float = None,
                  max_reprojection_error_px: float = None) -> Dict[str, Any]:
        with self._lock:
            spec = self._find_spec(spec_id)
            if spec is None:
                return {"ok": False, "code": "SPEC_NOT_FOUND", "message": "规格不存在"}
            points = spec.get("points") or []
            settings = self._data["settings"]
            threshold = float(ransac_threshold_px
                              if ransac_threshold_px is not None
                              else settings.get("ransac_threshold_px", 3.0))
            max_error = float(max_reprojection_error_px
                              if max_reprojection_error_px is not None
                              else settings.get("max_reprojection_error_px", 5.0))
            result = self._compute_homography(points, threshold, max_error)
            spec.update({
                "point_validity": result.get("point_validity"),
                "homography": result.get("homography"),
                "inverse_homography": result.get("inverse_homography"),
                "reprojection_error_px": result.get("reprojection_error_px"),
                "mean_error_px": result.get("mean_error_px"),
                "inlier_count": result.get("inlier_count", 0),
                "outlier_count": result.get("outlier_count", 0),
                "calibrated_at": datetime.now().isoformat(timespec="seconds"),
                "status": "calibrated" if result.get("ok") else "invalid",
            })
            self._save()
            return result

    def map_point(self, spec_id: str, point: Sequence[float],
                  source_resolution: Sequence[int] = None,
                  target_resolution: Sequence[int] = None) -> Optional[Tuple[float, float]]:
        spec = self.get_spec(spec_id)
        if not spec or spec.get("status") != "calibrated":
            return None
        source = self._point(point)
        if source is None:
            return None
        source_res = self._resolution(source_resolution or spec.get("source_resolution"))
        target_res = self._resolution(target_resolution or spec.get("target_resolution"))
        if source_res is None or target_res is None:
            return None
        scaled = self._scale_point(
            source, source_res, spec.get("source_resolution"))
        mapped = self._transform_point(scaled, spec.get("homography"))
        return self._scale_point(mapped, spec.get("target_resolution"), target_res)

    def map_point_reverse(self, spec_id: str, point: Sequence[float],
                          source_resolution: Sequence[int] = None,
                          target_resolution: Sequence[int] = None
                          ) -> Optional[Tuple[float, float]]:
        """C2 像素坐标反向映射到 C1，用于反向测试和验证。"""
        spec = self.get_spec(spec_id)
        if not spec or spec.get("status") != "calibrated":
            return None
        target_point = self._point(point)
        if target_point is None:
            return None
        source_res = self._resolution(source_resolution or spec.get("source_resolution"))
        target_res = self._resolution(target_resolution or spec.get("target_resolution"))
        if source_res is None or target_res is None:
            return None
        scaled_target = self._scale_point(
            target_point, target_res, spec.get("target_resolution"))
        mapped = self._transform_point(
            scaled_target, spec.get("inverse_homography"))
        return self._scale_point(mapped, spec.get("source_resolution"), source_res)

    def map_bbox(self, spec_id: str, bbox: Sequence[float],
                 source_resolution: Sequence[int] = None,
                 target_resolution: Sequence[int] = None,
                 padding_percent: float = None) -> Optional[Dict[str, Any]]:
        if not bbox or len(bbox) != 4:
            return None
        x1, y1, x2, y2 = [float(value) for value in bbox]
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        mapped = [
            self.map_point(spec_id, point, source_resolution, target_resolution)
            for point in corners
        ]
        if any(point is None for point in mapped):
            return None
        xs = [point[0] for point in mapped]
        ys = [point[1] for point in mapped]
        padding = float(self.settings.get("roi_padding_percent", 10.0)
                        if padding_percent is None else padding_percent)
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        pad_x = max(0.0, width * padding / 100.0)
        pad_y = max(0.0, height * padding / 100.0)
        return {
            "roi": [min(xs) - pad_x, min(ys) - pad_y,
                    max(xs) + pad_x, max(ys) + pad_y],
            "quad": mapped,
            "source_bbox": [x1, y1, x2, y2],
            "padding_percent": padding,
        }

    @staticmethod
    def _compute_homography(points: Sequence[Dict[str, Any]],
                            threshold: float, max_error: float) -> Dict[str, Any]:
        if len(points) < 4:
            return {"ok": False, "code": "NOT_ENOUGH_POINTS",
                    "message": "至少需要4组不共线对应点",
                    "point_validity": [False] * len(points)}
        source = np.asarray([point["source"] for point in points], dtype=np.float64)
        target = np.asarray([point["target"] for point in points], dtype=np.float64)
        if not DualCalibrationStore._non_collinear(source) \
                or not DualCalibrationStore._non_collinear(target):
            return {"ok": False, "code": "COLLINEAR_POINTS",
                    "message": "标定点不能全部共线",
                    "point_validity": [False] * len(points)}
        try:
            homography, mask = cv2.findHomography(
                source, target, cv2.RANSAC, float(threshold))
        except cv2.error as exc:
            return {"ok": False, "code": "HOMOGRAPHY_FAILED", "message": str(exc),
                    "point_validity": [False] * len(points)}
        if homography is None or mask is None:
            return {"ok": False, "code": "HOMOGRAPHY_FAILED",
                    "message": "RANSAC未找到有效映射矩阵",
                    "point_validity": [False] * len(points)}
        mask_flat = mask.ravel().astype(bool)
        projected = DualCalibrationStore._transform_points(source, homography)
        errors = np.linalg.norm(projected - target, axis=1)
        inlier_errors = errors[mask_flat]
        if inlier_errors.size < 4:
            return {"ok": False, "code": "NOT_ENOUGH_INLIERS",
                    "message": "RANSAC有效点少于4组",
                    "point_validity": [bool(value) for value in mask_flat]}
        rms = float(np.sqrt(np.mean(np.square(inlier_errors))))
        mean = float(np.mean(inlier_errors))
        ok = bool(rms <= max_error and np.count_nonzero(mask_flat) >= 4)
        inverse = None
        if ok:
            try:
                inverse = np.linalg.inv(homography)
            except np.linalg.LinAlgError:
                ok = False
        result = {
            "ok": ok,
            "code": None if ok else "CALIBRATION_NOT_ACCEPTED",
            "message": "标定有效" if ok else "重投影误差或有效点数量不合格",
            "homography": homography.tolist() if homography is not None else None,
            "inverse_homography": inverse.tolist() if inverse is not None else None,
            "reprojection_error_px": rms,
            "mean_error_px": mean,
            "inlier_count": int(np.count_nonzero(mask_flat)),
            "outlier_count": int(len(points) - np.count_nonzero(mask_flat)),
            "max_error_px": float(max_error),
            "point_validity": [bool(value) for value in mask_flat],
        }
        return result

    @staticmethod
    def _transform_points(points: np.ndarray, matrix) -> np.ndarray:
        homogeneous = np.hstack([points, np.ones((len(points), 1), dtype=np.float64)])
        mapped = homogeneous @ np.asarray(matrix, dtype=np.float64).T
        return mapped[:, :2] / mapped[:, 2:3]

    @staticmethod
    def _transform_point(point, matrix) -> Optional[Tuple[float, float]]:
        if matrix is None:
            return None
        mapped = DualCalibrationStore._transform_points(
            np.asarray([point], dtype=np.float64), matrix)[0]
        return float(mapped[0]), float(mapped[1])

    @staticmethod
    def _non_collinear(points: np.ndarray) -> bool:
        if len(points) < 3:
            return False
        return float(cv2.contourArea(points.astype(np.float32))) > 1.0

    @staticmethod
    def _scale_point(point, from_resolution, to_resolution) -> Optional[Tuple[float, float]]:
        if not point:
            return None
        from_res = DualCalibrationStore._resolution(from_resolution)
        to_res = DualCalibrationStore._resolution(to_resolution)
        if from_res is None or to_res is None:
            return None
        return (float(point[0]) * to_res[0] / from_res[0],
                float(point[1]) * to_res[1] / from_res[1])

    @staticmethod
    def _point(value) -> Optional[Tuple[float, float]]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None

    @staticmethod
    def _resolution(value) -> Optional[Tuple[int, int]]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None
        try:
            width, height = int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return None
        return (width, height) if width > 0 and height > 0 else None

    @staticmethod
    def _dimension_tuple(length_mm, width_mm, height_mm):
        try:
            values = tuple(float(value) for value in (length_mm, width_mm, height_mm))
        except (TypeError, ValueError):
            return None
        return values if all(math.isfinite(value) and value > 0 for value in values) else None

    def _find_spec(self, spec_id: str):
        return next((item for item in self._data["specs"]
                     if item.get("id") == spec_id), None)

    def _unique_name(self, base: str) -> str:
        names = {item.get("name") for item in self._data["specs"]}
        if base not in names:
            return base
        index = 2
        while f"{base} {index}" in names:
            index += 1
        return f"{base} {index}"


_stores: Dict[str, DualCalibrationStore] = {}


def get_dual_calibration_store(base_dir: str = None) -> DualCalibrationStore:
    if base_dir is None:
        base_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
    if base_dir not in _stores:
        _stores[base_dir] = DualCalibrationStore(base_dir)
    return _stores[base_dir]
