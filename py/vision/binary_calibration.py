"""HSV 二值化标定数据层与掩膜计算。"""

from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


GROUP_INCLUDE = "include"
GROUP_EXCLUDE = "exclude"
GROUP_IDS = (GROUP_INCLUDE, GROUP_EXCLUDE)


def normalize_hsv_range(data: Any) -> Optional[Dict[str, List[int]]]:
    try:
        h_min = int(data["h"][0]) % 180
        h_max = int(data["h"][1]) % 180
        s_min, s_max = sorted((int(data["s"][0]), int(data["s"][1])))
        v_min, v_max = sorted((int(data["v"][0]), int(data["v"][1])))
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return {
        "h": [h_min, h_max],
        "s": [max(0, s_min), min(255, s_max)],
        "v": [max(0, v_min), min(255, v_max)],
    }


class BinaryCalibrationStore:
    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config")
        self._base_dir = base_dir
        self._json_path = os.path.join(base_dir, "binary_calibration.json")
        self._img_dir = os.path.join(base_dir, "binary_samples", "imgs")
        self._lock = threading.RLock()
        self._data = {
            "version": 2,
            "groups": {
                GROUP_INCLUDE: {"ranges": []},
                GROUP_EXCLUDE: {"ranges": []},
            },
            "settings": {"fallback_otsu": True, "connect_gap_px": 5},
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
            migrated = "groups" not in loaded
            groups = loaded.get("groups") if not migrated else None
            if not isinstance(groups, dict):
                groups = self._migrate_categories(loaded.get("categories", []))
            self._data = {
                "version": 2,
                "groups": self._normalize_groups(groups),
                "settings": loaded.get("settings")
                if isinstance(loaded.get("settings"), dict) else {},
            }
            self._data["settings"].setdefault("fallback_otsu", True)
            self._data["settings"].setdefault("connect_gap_px", 5)
            if migrated:
                self._save()
        except (OSError, ValueError, TypeError) as exc:
            print(f"[BinaryCalibration] 读取失败，使用空配置: {exc}")

    @staticmethod
    def _migrate_categories(categories: Any) -> Dict[str, Dict[str, list]]:
        groups = {
            GROUP_INCLUDE: {"ranges": []},
            GROUP_EXCLUDE: {"ranges": []},
        }
        if not isinstance(categories, list):
            return groups
        for category in categories:
            if not isinstance(category, dict):
                continue
            target = (
                GROUP_EXCLUDE
                if category.get("kind") == "exclude" else GROUP_INCLUDE
            )
            for item in category.get("ranges", []):
                normalized = normalize_hsv_range(item)
                if normalized is None:
                    continue
                groups[target]["ranges"].append({
                    "id": str(item.get("id") or f"range_{uuid.uuid4().hex[:10]}"),
                    **normalized,
                })
        return groups

    def _normalize_groups(self, groups: Any) -> Dict[str, Dict[str, list]]:
        normalized_groups = {
            GROUP_INCLUDE: {"ranges": []},
            GROUP_EXCLUDE: {"ranges": []},
        }
        if not isinstance(groups, dict):
            return normalized_groups
        for group_id in GROUP_IDS:
            group = groups.get(group_id, {})
            items = group.get("ranges", []) if isinstance(group, dict) else []
            for item in items:
                normalized = normalize_hsv_range(item)
                if normalized is None:
                    continue
                normalized_groups[group_id]["ranges"].append({
                    "id": str(item.get("id") or f"range_{uuid.uuid4().hex[:10]}"),
                    "sample_image": str(item.get("sample_image") or ""),
                    **normalized,
                })
        return normalized_groups

    def _save(self) -> bool:
        os.makedirs(self._base_dir, exist_ok=True)
        tmp_path = self._json_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._json_path)
            return True
        except OSError as exc:
            print(f"[BinaryCalibration] 保存失败: {exc}")
            return False

    def list_ranges(self, group_id: str) -> List[Dict[str, Any]]:
        if group_id not in GROUP_IDS:
            return []
        with self._lock:
            return json.loads(json.dumps(
                self._data["groups"][group_id]["ranges"],
                ensure_ascii=False))

    def add_range(self, group_id: str,
                  h_min: int, h_max: int,
                  s_min: int, s_max: int,
                  v_min: int, v_max: int,
                  sample_bgr: Optional[np.ndarray] = None
                  ) -> Optional[str]:
        if group_id not in GROUP_IDS:
            return None
        hsv_range = normalize_hsv_range({
            "h": [h_min, h_max],
            "s": [s_min, s_max],
            "v": [v_min, v_max],
        })
        if hsv_range is None:
            return None
        with self._lock:
            range_id = f"range_{uuid.uuid4().hex[:10]}"
            sample_image = self._save_sample_image(range_id, sample_bgr)
            self._data["groups"][group_id]["ranges"].append({
                "id": range_id,
                "sample_image": sample_image,
                **hsv_range,
            })
            if not self._save():
                self._data["groups"][group_id]["ranges"].pop()
                self._delete_sample_image(sample_image)
                return None
            return range_id

    def remove_range(self, group_id: str, range_id: str) -> bool:
        if group_id not in GROUP_IDS:
            return False
        with self._lock:
            ranges = self._data["groups"][group_id]["ranges"]
            before = len(ranges)
            removed_image = next(
                (item.get("sample_image") for item in ranges
                 if item.get("id") == range_id), None)
            self._data["groups"][group_id]["ranges"] = [
                item for item in ranges if item.get("id") != range_id
            ]
            if len(self._data["groups"][group_id]["ranges"]) == before:
                return False
            self._save()
            self._delete_sample_image(removed_image)
            return True

    def get_connect_gap_px(self) -> int:
        with self._lock:
            try:
                return max(0, min(30, int(
                    self._data.get("settings", {})
                    .get("connect_gap_px", 5))))
            except (TypeError, ValueError):
                return 5

    def set_connect_gap_px(self, value: int) -> bool:
        value = max(0, min(30, int(value)))
        with self._lock:
            settings = self._data.setdefault("settings", {})
            if settings.get("connect_gap_px") == value:
                return True
            settings["connect_gap_px"] = value
            return self._save()

    def _save_sample_image(self, range_id: str,
                           image_bgr: Optional[np.ndarray]) -> str:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return ""
        os.makedirs(self._img_dir, exist_ok=True)
        rel_path = f"binary_samples/imgs/{range_id}.png"
        abs_path = os.path.join(self._base_dir, rel_path)
        return rel_path if cv2.imwrite(abs_path, image_bgr) else ""

    def _delete_sample_image(self, rel_path: Optional[str]) -> None:
        if not rel_path:
            return
        abs_path = os.path.join(self._base_dir, rel_path)
        try:
            if os.path.isfile(abs_path):
                os.remove(abs_path)
        except OSError:
            pass

    def sample_image_path(self, group_id: str, range_id: str) -> Optional[str]:
        with self._lock:
            for item in self._data["groups"].get(group_id, {}).get("ranges", []):
                if item.get("id") != range_id:
                    continue
                rel_path = item.get("sample_image")
                if not rel_path:
                    return None
                abs_path = os.path.join(self._base_dir, rel_path)
                return abs_path if os.path.isfile(abs_path) else None
        return None

    @staticmethod
    def extract_hsv_patch(image_bgr: np.ndarray, x: int, y: int,
                          radius: int = 2) -> Optional[List[int]]:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None
        h, w = image_bgr.shape[:2]
        x1, x2 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
        y1, y2 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
        patch = image_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        return [
            int(np.median(hsv[..., 0])),
            int(np.median(hsv[..., 1])),
            int(np.median(hsv[..., 2])),
        ]

    @staticmethod
    def extract_hsv_point(image_bgr: np.ndarray, x: int, y: int
                          ) -> Optional[List[int]]:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None
        h, w = image_bgr.shape[:2]
        x, y = int(round(x)), int(round(y))
        if not (0 <= x < w and 0 <= y < h):
            return None
        hsv = cv2.cvtColor(
            image_bgr[y:y + 1, x:x + 1], cv2.COLOR_BGR2HSV)
        return [int(value) for value in hsv[0, 0]]

    @staticmethod
    def analyze_sample_patch(image_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """从矩形样本提取过滤黑白后的稳健 HSV 范围。"""
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        h = hsv[..., 0].astype(np.float32)
        s = hsv[..., 1].astype(np.float32)
        v = hsv[..., 2].astype(np.float32)
        black = v <= 50
        white = (s <= 60) & (v >= 205)
        valid = ~(black | white)
        total_pixels = int(h.size)
        valid_pixels = int(np.count_nonzero(valid))
        if valid_pixels < 8 or valid_pixels < total_pixels * 0.01:
            return None

        h_valid = h[valid]
        s_valid = s[valid]
        v_valid = v[valid]
        angles = np.deg2rad(h_valid * 2.0)
        mean_angle = float(np.arctan2(
            np.mean(np.sin(angles)), np.mean(np.cos(angles))))
        mean_hue_deg = float(np.rad2deg(mean_angle) % 360.0)
        deviation_deg = (h_valid * 2.0 - mean_hue_deg + 180.0) % 360.0 - 180.0
        radius_deg = float(np.percentile(np.abs(deviation_deg), 98)) * 1.15 + 2.0
        radius_h = radius_deg / 2.0
        if radius_h >= 89.0:
            h_min, h_max = 0, 179
        else:
            h_min = int(round((mean_hue_deg - radius_deg) / 2.0)) % 180
            h_max = int(round((mean_hue_deg + radius_deg) / 2.0)) % 180

        s_lo, s_hi = np.percentile(s_valid, [3, 97])
        v_lo, v_hi = np.percentile(v_valid, [3, 97])
        return {
            "h": [h_min, h_max],
            "s": [max(0, int(s_lo) - 5), min(255, int(s_hi) + 5)],
            "v": [max(0, int(v_lo) - 5), min(255, int(v_hi) + 5)],
            "valid_pixels": valid_pixels,
            "total_pixels": total_pixels,
            "black_pixels": int(np.count_nonzero(black)),
            "white_pixels": int(np.count_nonzero(white)),
        }

    @staticmethod
    def _range_mask(hsv: np.ndarray,
                    hsv_range: Dict[str, List[int]]) -> np.ndarray:
        h_min, h_max = hsv_range["h"]
        s_min, s_max = hsv_range["s"]
        v_min, v_max = hsv_range["v"]
        if h_min <= h_max:
            h_mask = (hsv[..., 0] >= h_min) & (hsv[..., 0] <= h_max)
        else:
            h_mask = (hsv[..., 0] >= h_min) | (hsv[..., 0] <= h_max)
        return (
            h_mask
            & (hsv[..., 1] >= s_min) & (hsv[..., 1] <= s_max)
            & (hsv[..., 2] >= v_min) & (hsv[..., 2] <= v_max)
        )

    def build_mask(self, image_bgr: np.ndarray
                   ) -> Tuple[Optional[np.ndarray], str]:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None, "none"
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        include_ranges = self.list_ranges(GROUP_INCLUDE)
        exclude_ranges = self.list_ranges(GROUP_EXCLUDE)
        foreground = np.zeros(hsv.shape[:2], dtype=bool)
        excluded = np.zeros(hsv.shape[:2], dtype=bool)
        for hsv_range in include_ranges:
            normalized = normalize_hsv_range(hsv_range)
            if normalized is not None:
                foreground |= self._range_mask(hsv, normalized)
        for hsv_range in exclude_ranges:
            normalized = normalize_hsv_range(hsv_range)
            if normalized is not None:
                excluded |= self._range_mask(hsv, normalized)

        source = "hsv"
        if not include_ranges:
            fallback = bool(self._data.get("settings", {})
                            .get("fallback_otsu", True))
            if not fallback:
                return np.zeros(hsv.shape[:2], dtype=np.uint8), "empty"
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            threshold, binary = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            center = gray[
                gray.shape[0] // 4: gray.shape[0] * 3 // 4,
                gray.shape[1] // 4: gray.shape[1] * 3 // 4,
            ]
            foreground = (
                binary > 0 if float(np.median(center)) > threshold
                else binary == 0
            )
            source = "otsu"

        foreground &= ~excluded
        binary = foreground.astype(np.uint8) * 255
        connect_gap_px = self.get_connect_gap_px()
        if connect_gap_px > 0:
            kernel_size = connect_gap_px + 1
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary[excluded] = 0
        return binary, source


_store: Optional[BinaryCalibrationStore] = None


def get_binary_calibration_store() -> BinaryCalibrationStore:
    global _store
    if _store is None:
        _store = BinaryCalibrationStore()
    return _store
