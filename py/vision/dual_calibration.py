"""C1→C2 平面单应性标定数据层。

双相机只保存一套对应点和 Homography。颜色标定中的大小规格只参与颜色识别
结果分类，不再复制双相机标定数据。
"""

from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


class DualCalibrationStore:
    """管理一套 C1→C2 平面单应性标定数据。"""

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config",
            )
        self._base_dir = base_dir
        self._json_path = os.path.join(base_dir, "dual_camera_calibration.json")
        self._lock = threading.RLock()
        self._data = {
            "version": 2,
            "settings": {
                "source_slot": 1,
                "target_slot": 2,
                "ransac_threshold_px": 3.0,
                "max_reprojection_error_px": 5.0,
                "roi_padding_percent": 10.0,
            },
            "calibration": self._empty_calibration(),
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
            settings = loaded.get("settings")
            if isinstance(settings, dict):
                self._data["settings"].update(settings)
            calibration = loaded.get("calibration")
            if isinstance(calibration, dict):
                self._data["calibration"].update(calibration)
            legacy_specs = loaded.get("specs")
            if isinstance(legacy_specs, list) and legacy_specs:
                active_id = loaded.get("active_spec_id")
                source = next(
                    (item for item in legacy_specs
                     if isinstance(item, dict) and item.get("id") == active_id),
                    next((item for item in legacy_specs if isinstance(item, dict)), {}),
                )
                self._data["calibration"].update(self._normalize_calibration(source))
                self._data["settings"].update({
                    "source_slot": source.get(
                        "source_slot", self._data["settings"]["source_slot"]
                    ),
                    "target_slot": source.get(
                        "target_slot", self._data["settings"]["target_slot"]
                    ),
                })
                self._save()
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

    def update_settings(self, **settings: Any) -> None:
        with self._lock:
            self._data["settings"].update(settings)
            self._save()

    def get_calibration(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(
                self._data["calibration"], ensure_ascii=False
            ))

    def set_points(
        self,
        points: Sequence[Dict[str, Any]],
        source_resolution: Sequence[int],
        target_resolution: Sequence[int],
    ) -> bool:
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
            calibration = self._data["calibration"]
            calibration.update(self._empty_calibration())
            calibration.update({
                "id": "default",
                "points": normalized,
                "source_slot": self._data["settings"]["source_slot"],
                "target_slot": self._data["settings"]["target_slot"],
                "source_resolution": list(source_res),
                "target_resolution": list(target_res),
            })
            self._save()
            return True

    def calibrate(
        self,
        ransac_threshold_px: float = None,
        max_reprojection_error_px: float = None,
    ) -> Dict[str, Any]:
        with self._lock:
            calibration = self._data["calibration"]
            settings = self._data["settings"]
            threshold = float(
                ransac_threshold_px
                if ransac_threshold_px is not None
                else settings.get("ransac_threshold_px", 3.0)
            )
            max_error = float(
                max_reprojection_error_px
                if max_reprojection_error_px is not None
                else settings.get("max_reprojection_error_px", 5.0)
            )
            result = self._compute_homography(
                calibration.get("points") or [], threshold, max_error
            )
            calibration.update({
                "id": "default",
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

    def map_point(
        self,
        point: Sequence[float],
        source_resolution: Sequence[int] = None,
        target_resolution: Sequence[int] = None,
    ) -> Optional[Tuple[float, float]]:
        calibration = self.get_calibration()
        if calibration.get("status") != "calibrated":
            return None
        source = self._point(point)
        if source is None:
            return None
        source_res = self._resolution(
            source_resolution or calibration.get("source_resolution")
        )
        target_res = self._resolution(
            target_resolution or calibration.get("target_resolution")
        )
        if source_res is None or target_res is None:
            return None
        scaled = self._scale_point(
            source, source_res, calibration.get("source_resolution")
        )
        mapped = self._transform_point(scaled, calibration.get("homography"))
        return self._scale_point(
            mapped, calibration.get("target_resolution"), target_res
        )

    def map_point_reverse(
        self,
        point: Sequence[float],
        source_resolution: Sequence[int] = None,
        target_resolution: Sequence[int] = None,
    ) -> Optional[Tuple[float, float]]:
        calibration = self.get_calibration()
        if calibration.get("status") != "calibrated":
            return None
        target_point = self._point(point)
        if target_point is None:
            return None
        source_res = self._resolution(
            source_resolution or calibration.get("source_resolution")
        )
        target_res = self._resolution(
            target_resolution or calibration.get("target_resolution")
        )
        if source_res is None or target_res is None:
            return None
        scaled_target = self._scale_point(
            target_point, target_res, calibration.get("target_resolution")
        )
        mapped = self._transform_point(
            scaled_target, calibration.get("inverse_homography")
        )
        return self._scale_point(
            mapped, calibration.get("source_resolution"), source_res
        )

    def map_bbox(
        self,
        bbox: Sequence[float],
        source_resolution: Sequence[int] = None,
        target_resolution: Sequence[int] = None,
        padding_percent: float = None,
    ) -> Optional[Dict[str, Any]]:
        if not bbox or len(bbox) != 4:
            return None
        x1, y1, x2, y2 = [float(value) for value in bbox]
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        mapped = [
            self.map_point(point, source_resolution, target_resolution)
            for point in corners
        ]
        if any(point is None for point in mapped):
            return None
        xs = [point[0] for point in mapped]
        ys = [point[1] for point in mapped]
        padding = float(
            self.settings.get("roi_padding_percent", 10.0)
            if padding_percent is None
            else padding_percent
        )
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        pad_x = max(0.0, width * padding / 100.0)
        pad_y = max(0.0, height * padding / 100.0)
        return {
            "roi": [
                min(xs) - pad_x,
                min(ys) - pad_y,
                max(xs) + pad_x,
                max(ys) + pad_y,
            ],
            "quad": mapped,
            "source_bbox": [x1, y1, x2, y2],
            "padding_percent": padding,
        }

    @staticmethod
    def _compute_homography(
        points: Sequence[Dict[str, Any]],
        threshold: float,
        max_error: float,
    ) -> Dict[str, Any]:
        if len(points) < 4:
            return {
                "ok": False,
                "code": "NOT_ENOUGH_POINTS",
                "message": "至少需要4组不共线对应点",
                "point_validity": [False] * len(points),
            }
        source = np.asarray([point["source"] for point in points], dtype=np.float64)
        target = np.asarray([point["target"] for point in points], dtype=np.float64)
        if not DualCalibrationStore._non_collinear(source) \
                or not DualCalibrationStore._non_collinear(target):
            return {
                "ok": False,
                "code": "COLLINEAR_POINTS",
                "message": "标定点不能全部共线",
                "point_validity": [False] * len(points),
            }
        try:
            homography, mask = cv2.findHomography(
                source, target, cv2.RANSAC, float(threshold)
            )
        except cv2.error as exc:
            return {
                "ok": False,
                "code": "HOMOGRAPHY_FAILED",
                "message": str(exc),
                "point_validity": [False] * len(points),
            }
        if homography is None or mask is None:
            return {
                "ok": False,
                "code": "HOMOGRAPHY_FAILED",
                "message": "RANSAC未找到有效映射矩阵",
                "point_validity": [False] * len(points),
            }
        mask_flat = mask.ravel().astype(bool)
        projected = DualCalibrationStore._transform_points(source, homography)
        errors = np.linalg.norm(projected - target, axis=1)
        inlier_errors = errors[mask_flat]
        if inlier_errors.size < 4:
            return {
                "ok": False,
                "code": "NOT_ENOUGH_INLIERS",
                "message": "RANSAC有效点少于4组",
                "point_validity": [bool(value) for value in mask_flat],
            }
        rms = float(np.sqrt(np.mean(np.square(inlier_errors))))
        mean = float(np.mean(inlier_errors))
        ok = bool(rms <= max_error and np.count_nonzero(mask_flat) >= 4)
        inverse = None
        if ok:
            try:
                inverse = np.linalg.inv(homography)
            except np.linalg.LinAlgError:
                ok = False
        return {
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

    @staticmethod
    def _transform_points(points: np.ndarray, matrix) -> np.ndarray:
        homogeneous = np.hstack(
            [points, np.ones((len(points), 1), dtype=np.float64)]
        )
        mapped = homogeneous @ np.asarray(matrix, dtype=np.float64).T
        return mapped[:, :2] / mapped[:, 2:3]

    @staticmethod
    def _transform_point(point, matrix) -> Optional[Tuple[float, float]]:
        if matrix is None:
            return None
        mapped = DualCalibrationStore._transform_points(
            np.asarray([point], dtype=np.float64), matrix
        )[0]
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
        return (
            float(point[0]) * to_res[0] / from_res[0],
            float(point[1]) * to_res[1] / from_res[1],
        )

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
    def _empty_calibration() -> Dict[str, Any]:
        return {
            "id": "default",
            "source_slot": 1,
            "target_slot": 2,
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
        }

    @staticmethod
    def _normalize_calibration(source: Dict[str, Any]) -> Dict[str, Any]:
        calibration = DualCalibrationStore._empty_calibration()
        for key in (
            "source_slot", "target_slot", "source_resolution",
            "target_resolution", "points", "point_validity", "homography",
            "inverse_homography", "reprojection_error_px", "mean_error_px",
            "inlier_count", "outlier_count", "calibrated_at", "status",
        ):
            if key in source:
                calibration[key] = source[key]
        if isinstance(calibration.get("points"), list):
            calibration["points"] = [
                {
                    "id": index,
                    "source": point.get("source"),
                    "target": point.get("target"),
                }
                for index, point in enumerate(calibration["points"], 1)
                if isinstance(point, dict)
            ]
        return calibration


_stores: Dict[str, DualCalibrationStore] = {}


def get_dual_calibration_store(base_dir: str = None) -> DualCalibrationStore:
    if base_dir is None:
        base_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config"
        )
    if base_dir not in _stores:
        _stores[base_dir] = DualCalibrationStore(base_dir)
    return _stores[base_dir]
