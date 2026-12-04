"""
颜色样本存储
============
颜色自标定的数据层：类别可自定义，一个颜色可存多个样本。
每个样本 = JSON 元数据 + 原始裁剪图（PNG）+ HSV 中位数特征。

路径约定：
    config/color_samples.json      元数据（类别 + 样本列表）
    config/color_samples/imgs/     裁剪图 PNG

第一期不做复杂统计：HSV 取框内中位数（与 depth_worker det["hsv"] 同口径），
recompute() 读回全部裁剪图重算写回。
"""
import json
import os
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np


class ColorSampleStore:
    """颜色样本库（单例由 get_color_sample_store() 提供）。"""

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config")
        self._base_dir = base_dir
        self._json_path = os.path.join(base_dir, "color_samples.json")
        self._img_dir = os.path.join(base_dir, "color_samples", "imgs")
        self._lock = threading.Lock()
        self._data = {"colors": {}, "samples": [], "specs": [],
                      "settings": {"size_threshold": 8000,
                                   "size_high_spec": "", "size_low_spec": "",
                                   "spec_ranges": {},
                                   "spec_depth_ranges": {},
                                   "spec_metric": "area"}}
        self._load()

    # ============ 持久化 ============
    def _load(self):
        if os.path.isfile(self._json_path):
            try:
                with open(self._json_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                self._data.setdefault("colors", {})
                self._data.setdefault("samples", [])
                self._data.setdefault("specs", [])
                st = self._data.setdefault("settings", {})
                st.setdefault("size_threshold", 8000)
                st.setdefault("size_high_spec", "")
                st.setdefault("size_low_spec", "")
                st.setdefault("spec_ranges", {})
                st.setdefault("spec_depth_ranges", {})
                st.setdefault("spec_metric", "area")
            except Exception as e:
                print(f"[ColorSample] 读取失败，重建空库: {e}")
                self._data = {"colors": {}, "samples": [], "specs": [],
                              "settings": {"size_threshold": 8000,
                                           "size_high_spec": "",
                                           "size_low_spec": "",
                                           "spec_ranges": {},
                                           "spec_depth_ranges": {},
                                           "spec_metric": "area"}}

    def _save(self):
        os.makedirs(self._base_dir, exist_ok=True)
        tmp = self._json_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self._json_path)

    # ============ 类别管理（可自定义） ============
    def list_colors(self) -> List[str]:
        with self._lock:
            return list(self._data["colors"].keys())

    def add_color(self, name: str) -> bool:
        """新增颜色类别；已存在返回 False。"""
        name = (name or "").strip()
        if not name:
            return False
        with self._lock:
            if name in self._data["colors"]:
                return False
            self._data["colors"][name] = {"created": datetime.now().isoformat()}
            self._save()
            return True

    def remove_color(self, name: str) -> int:
        """删除类别及其下全部样本，返回删除的样本数。"""
        with self._lock:
            if name not in self._data["colors"]:
                return 0
            del self._data["colors"][name]
            keep, removed = [], []
            for s in self._data["samples"]:
                (removed if s.get("color") == name else keep).append(s)
            self._data["samples"] = keep
            self._save()
        for s in removed:
            self._delete_image(s.get("image"))
        return len(removed)

    # ============ 规格管理（大小/尺寸，可自定义） ============
    def list_specs(self) -> List[str]:
        with self._lock:
            return list(self._data.get("specs", []))

    def add_spec(self, name: str) -> bool:
        """新增规格；已存在返回 False。"""
        name = (name or "").strip()
        if not name:
            return False
        with self._lock:
            if name in self._data.get("specs", []):
                return False
            self._data.setdefault("specs", []).append(name)
            self._save()
            return True

    def remove_spec(self, name: str) -> int:
        """删除规格（样本上的 spec 字段清空），返回受影响样本数。"""
        name = (name or "").strip()
        n = 0
        with self._lock:
            specs = self._data.get("specs", [])
            if name not in specs:
                return 0
            specs.remove(name)
            for s in self._data["samples"]:
                if s.get("spec") == name:
                    s["spec"] = ""
                    n += 1
            st = self._data.get("settings", {})
            if st.get("size_high_spec") == name:
                st["size_high_spec"] = ""
            if st.get("size_low_spec") == name:
                st["size_low_spec"] = ""
            # 同步清掉所有颜色下该规格的面积/深度区间绑定
            for key in ("spec_ranges", "spec_depth_ranges"):
                for _color, ranges in (st.get(key) or {}).items():
                    ranges.pop(name, None)
            self._save()
        return n

    # ============ 规格判断与区间（面积 px² 或深度 mm） ============
    @staticmethod
    def _normalize_spec_metric(metric: Optional[str]) -> str:
        return "depth" if metric == "depth" else "area"

    def get_spec_metric(self) -> str:
        """返回当前规格判断依据：area=检测框大小，depth=深度值。"""
        with self._lock:
            return self._normalize_spec_metric(
                self._data.get("settings", {}).get("spec_metric"))

    def set_spec_metric(self, metric: str) -> bool:
        """设置规格判断依据；只接受 area/depth。"""
        metric = self._normalize_spec_metric(metric)
        with self._lock:
            st = self._data.setdefault("settings", {})
            if st.get("spec_metric") == metric:
                return True
            st["spec_metric"] = metric
            self._save()
            return True

    def get_spec_range(self, color: str, spec: str,
                       metric: Optional[str] = None) -> Optional[tuple]:
        """返回指定判断依据下的 (min,max)；未配置返回 None。"""
        color, spec = (color or "").strip(), (spec or "").strip()
        metric = self._normalize_spec_metric(metric or self.get_spec_metric())
        key = "spec_ranges" if metric == "area" else "spec_depth_ranges"
        with self._lock:
            r = (self._data.get("settings", {}).get(key) or {}) \
                .get(color, {}).get(spec)
            if r is None:
                return None
            try:
                return int(r[0]), int(r[1])
            except (TypeError, ValueError, IndexError, KeyError):
                return None

    def set_spec_range(self, color: str, spec: str,
                       min_value: int, max_value: int,
                       metric: Optional[str] = None) -> bool:
        """写入 颜色+规格 的面积或深度闭区间。"""
        color, spec = (color or "").strip(), (spec or "").strip()
        if not color or not spec:
            return False
        metric = self._normalize_spec_metric(metric or self.get_spec_metric())
        lo, hi = int(min_value), int(max_value)
        if lo > hi:
            lo, hi = hi, lo
        with self._lock:
            st = self._data.setdefault("settings", {})
            key = "spec_ranges" if metric == "area" else "spec_depth_ranges"
            ranges = st.setdefault(key, {})
            ranges.setdefault(color, {})[spec] = [lo, hi]
            self._save()
            return True

    # ============ 颜色 HSV 区间（颜色绑定，闭区间） ============
    def get_hsv_range(self, color: str) -> Optional[Dict[str, List[int]]]:
        """返回颜色绑定的 H/S/V 区间；未配置返回 None。"""
        color = (color or "").strip()
        with self._lock:
            r = (self._data.get("settings", {}).get("hsv_ranges") or {}) \
                .get(color)
            if not isinstance(r, dict):
                return None
            try:
                return {
                    "h": [int(r["h"][0]), int(r["h"][1])],
                    "s": [int(r["s"][0]), int(r["s"][1])],
                    "v": [int(r["v"][0]), int(r["v"][1])],
                }
            except (KeyError, TypeError, ValueError, IndexError):
                return None

    def list_hsv_ranges(self) -> Dict[str, Dict[str, List[int]]]:
        """返回全部颜色 HSV 区间，供检测时区间分类。"""
        with self._lock:
            source = self._data.get("settings", {}).get("hsv_ranges") or {}
            colors = list(source.keys())
        out = {}
        for color in colors:
            r = self.get_hsv_range(color)
            if r is not None:
                out[color] = r
        return out

    def set_hsv_range(self, color: str,
                      h_min: int, h_max: int,
                      s_min: int, s_max: int,
                      v_min: int, v_max: int) -> bool:
        """写入颜色的 H/S/V 区间。

        H 是 0~179 环形色相：h_min > h_max 表示跨 0 的区间，
        例如 170~10 覆盖红色区。S/V 为普通闭区间。
        """
        color = (color or "").strip()
        if not color:
            return False
        h_min, h_max = int(h_min) % 180, int(h_max) % 180
        s_min, s_max = sorted((int(s_min), int(s_max)))
        v_min, v_max = sorted((int(v_min), int(v_max)))
        s_min, s_max = max(0, s_min), min(255, s_max)
        v_min, v_max = max(0, v_min), min(255, v_max)
        with self._lock:
            st = self._data.setdefault("settings", {})
            ranges = st.setdefault("hsv_ranges", {})
            ranges[color] = {
                "h": [h_min, h_max],
                "s": [s_min, s_max],
                "v": [v_min, v_max],
            }
            self._save()
        return True

    def clear_hsv_range(self, color: str) -> bool:
        """删除颜色 HSV 区间，恢复未配置状态。"""
        color = (color or "").strip()
        with self._lock:
            ranges = self._data.get("settings", {}).get("hsv_ranges") or {}
            if color not in ranges:
                return False
            del ranges[color]
            self._save()
        return True

    def suggested_hsv_range(self, color: str) -> Optional[Dict[str, List[int]]]:
        """按该颜色现有样本生成初始 H/S/V 区间。"""
        samples = self.list_samples(color)
        hsv_values = [s.get("hsv") or [] for s in samples]
        hsv_values = [v for v in hsv_values if len(v) >= 3]
        if not hsv_values:
            return None
        hues = [float(v[0]) for v in hsv_values]
        sats = [float(v[1]) for v in hsv_values]
        vals = [float(v[2]) for v in hsv_values]

        # H 取圆上均值中心和最大偏差，避免红色跨 0 时被 0~179 拉宽。
        import math
        angles = [h * math.pi / 90.0 for h in hues]
        mean_sin = sum(math.sin(a) for a in angles)
        mean_cos = sum(math.cos(a) for a in angles)
        if abs(mean_sin) < 1e-9 and abs(mean_cos) < 1e-9:
            h_lo, h_hi = int(min(hues)), int(max(hues))
        else:
            center = math.degrees(math.atan2(mean_sin, mean_cos)) / 2.0 % 180.0
            deviation = max(
                min(abs(h - center), 180.0 - abs(h - center)) for h in hues)
            h_lo = int(round((center - deviation) % 180.0))
            h_hi = int(round((center + deviation) % 180.0))
            if deviation >= 90.0:
                h_lo, h_hi = 0, 179
        return {
            "h": [h_lo, h_hi],
            "s": [int(min(sats)), int(max(sats))],
            "v": [int(min(vals)), int(max(vals))],
        }

    # ============ 检测时分类（颜色区间优先，旧数据最近邻兼容） ============
    @staticmethod
    def _hsv_dist(a: List[int], b: List[int]) -> float:
        """HSV 距离：色相环形(0-179)，S/V 线性；色相权重高。"""
        try:
            h1, s1, v1 = float(a[0]), float(a[1]), float(a[2])
            h2, s2, v2 = float(b[0]), float(b[1]), float(b[2])
        except (IndexError, TypeError, ValueError):
            return 1e9
        dh = abs(h1 - h2) % 180
        if dh > 90:
            dh = 180 - dh
        return dh * 2.0 + abs(s1 - s2) * 0.5 + abs(v1 - v2) * 0.3

    def classify_color(self, hsv) -> str:
        """HSV → 颜色名。

        每个颜色独立两种模式：
        - 已设置 HSV 区间：只有 H/S/V 同时满足才可识别为该颜色。
        - 已清除 HSV 区间：参与最近样本识别，可被识别成该颜色。

        区间命中优先；没有区间命中时，只在“未设区间”的颜色样本中找最近者。
        全部颜色都设置了区间且无人命中时返回空。
        """
        if isinstance(hsv, str):
            if hsv in ("N/A", "", None):
                return ""
            try:
                hsv = [int(x) for x in hsv.split(",")]
            except ValueError:
                return ""
        if not hsv or len(hsv) < 3:
            return ""
        h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])
        ranges = self.list_hsv_ranges()
        matched = []
        for color, r in ranges.items():
            h_lo, h_hi = r["h"]
            if h_lo <= h_hi:
                h_ok = h_lo <= h <= h_hi
            else:
                h_ok = h >= h_lo or h <= h_hi
            if (h_ok
                    and r["s"][0] <= s <= r["s"][1]
                    and r["v"][0] <= v <= r["v"][1]):
                matched.append(color)
        if matched:
            matched_set = set(matched)
            candidates = [
                sample for sample in self.list_samples()
                if sample.get("color") in matched_set
            ]
            if candidates:
                return min(
                    candidates,
                    key=lambda sample: self._hsv_dist(hsv, sample.get("hsv") or []),
                ).get("color", "")
            return matched[0]

        fallback_colors = {
            color for color in self.list_colors() if color not in ranges
        }
        best_color, best_d = "", 1e9
        for sample in self.list_samples():
            if sample.get("color") not in fallback_colors:
                continue
            d = self._hsv_dist(hsv, sample.get("hsv") or [])
            if d < best_d:
                best_d, best_color = d, sample.get("color", "")
        return best_color if best_d < 1e8 else ""

    def classify_spec(self, color: str, area=None,
                      depth_mm=None, metric: Optional[str] = None) -> str:
        """按当前判断依据和颜色绑定区间分类；两头都满足才命中。

        color 已有区间配置：只查这些区间，未命中返回 ""。
        area 模式下 color 完全未配置时，回退旧的全局单阈值（兼容旧数据）。
        """
        metric = self._normalize_spec_metric(metric or self.get_spec_metric())
        raw_value = area if metric == "area" else depth_mm
        if raw_value is None:
            return ""
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return ""
        if metric == "depth" and (value < 0 or not np.isfinite(value)):
            return ""
        if metric == "area" and not np.isfinite(value):
            return ""
        color = (color or "").strip()
        key = "spec_ranges" if metric == "area" else "spec_depth_ranges"
        with self._lock:
            ranges_all = (self._data.get("settings", {})
                          .get(key) or {})
            has_color = color in ranges_all
            ranges = ranges_all.get(color) or {}
            specs = list(self._data.get("specs", []))
            st = self._data.get("settings", {})
        if has_color:
            # 按规格注册顺序查，第一个两头都满足的区间命中
            for spec in specs:
                r = ranges.get(spec)
                if not r:
                    continue
                try:
                    lo, hi = float(r[0]), float(r[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                if lo <= value <= hi:
                    return spec
            return ""
        if metric == "depth":
            return ""
        # 旧数据回退：全局单阈值一刀切
        thr = int(st.get("size_threshold", 8000))
        high = st.get("size_high_spec", "")
        low = st.get("size_low_spec", "")
        if not (high or low):
            return ""
        return high if value >= thr else low

    # ============ 样本管理 ============
    def add_sample(self, color: str, slot_id: int,
                   crop_bgr: np.ndarray,
                   bbox: List[int], cls_name: str, conf: float,
                   hsv: Optional[List[int]] = None,
                   spec: str = "") -> Optional[str]:
        """存一个样本（裁剪图落盘 + JSON 条目）。失败返回 None。"""
        color = (color or "").strip()
        if not color or crop_bgr is None or crop_bgr.size == 0:
            return None
        if hsv is None:
            hsv = self.extract_hsv(crop_bgr)
        with self._lock:
            if color not in self._data["colors"]:
                self._data["colors"][color] = {
                    "created": datetime.now().isoformat()}
            seq = len(self._data["samples"]) + 1
            sid = f"s_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{seq:03d}"
            rel = f"color_samples/imgs/{sid}.png"
            abs_path = os.path.join(self._base_dir, rel)
            os.makedirs(self._img_dir, exist_ok=True)
            if not cv2.imwrite(abs_path, crop_bgr):
                return None
            self._data["samples"].append({
                "id": sid,
                "color": color,
                "spec": (spec or "").strip(),
                "slot": int(slot_id),
                "hsv": [int(v) for v in hsv],
                "image": rel,
                "bbox": [int(v) for v in (bbox or [])],
                "cls_name": cls_name or "",
                "conf": float(conf or 0.0),
                "created": datetime.now().isoformat(),
            })
            self._save()
            return sid

    def list_samples(self, color: str = None,
                     slot_id: int = None) -> List[dict]:
        with self._lock:
            out = []
            for s in self._data["samples"]:
                if color is not None and s.get("color") != color:
                    continue
                if slot_id is not None and s.get("slot") != slot_id:
                    continue
                out.append(dict(s))
            return out

    def sample_count(self, color: str = None, slot_id: int = None) -> int:
        return len(self.list_samples(color, slot_id))

    def remove_sample(self, sample_id: str) -> bool:
        with self._lock:
            before = len(self._data["samples"])
            hit = [s for s in self._data["samples"] if s.get("id") == sample_id]
            self._data["samples"] = [
                s for s in self._data["samples"] if s.get("id") != sample_id]
            if len(self._data["samples"]) == before:
                return False
            self._save()
        for s in hit:
            self._delete_image(s.get("image"))
        return True

    def get_samples_for_inference(self) -> Dict[str, List[List[int]]]:
        """聚合 {color: [[h,s,v], ...]}（槽位不限；第一期识别侧用）。"""
        out: Dict[str, List[List[int]]] = {}
        for s in self.list_samples():
            out.setdefault(s["color"], []).append(s.get("hsv", []))
        return out

    # ============ HSV 提取（与 depth_worker det["hsv"] 同口径） ============
    @staticmethod
    def extract_hsv(img_bgr: np.ndarray) -> List[int]:
        """BGR 裁剪图 → HSV 中位数 [h,s,v]。

        depth_worker 对其帧用 COLOR_RGB2HSV（其帧实为 RGB 序发射）；
        本存储收到的是 OpenCV BGR 裁剪图，故用 COLOR_BGR2HSV，
        两者对同一像素的 HSV 结果一致（只是输入通道序不同）。
        """
        if img_bgr is None or img_bgr.size == 0:
            return [0, 0, 0]
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hm = np.median(hsv[..., 0])
        sm = np.median(hsv[..., 1])
        vm = np.median(hsv[..., 2])
        return [int(hm), int(sm), int(vm)]

    def _delete_image(self, rel: str):
        if not rel:
            return
        path = os.path.join(self._base_dir, rel)
        try:
            if os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass


_store: Optional[ColorSampleStore] = None


def get_color_sample_store() -> ColorSampleStore:
    global _store
    if _store is None:
        _store = ColorSampleStore()
    return _store
