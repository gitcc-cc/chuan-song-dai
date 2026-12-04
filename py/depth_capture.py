#!/home/chow/桌面/9_15ubuntu/py/.venv/bin/python3
"""
深度相机（HP60C）训练集采图
==========================
ROS2 订阅 RGB → 预览 → 按键存 PNG，给 YOLO 训练采数据。

启动（两个终端，深度相机插电脑）：
    终端1: source /opt/ros/humble/setup.bash
           ros2 launch ascamera hp60c.launch.py
    终端2: source /opt/ros/humble/setup.bash
           ./depth_capture.py

按键：
    s     保存当前帧（带当前曝光调节）
    b     连拍开关（每个新帧自动存，再按停止）
    空格  暂停/继续
    -/=   亮度增益 −/+（0.95 倍步进，压过曝用 <1）
    [/]   伽马 −/+（0.1 步进，>1 压暗中间调）
    r     曝光参数复位（增益=1 伽马=1）
    q/ESC 退出

输出: dataset/images/img_00001.png…（自动续号，不覆盖）
"""
import argparse
import os
import re
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "dataset", "images")
RGB_TOPIC = "/ascamera_hp60c/camera_publisher/rgb0/image"
DEPTH_TOPIC = "/ascamera_hp60c/camera_publisher/depth0/image_raw"


def parse_args():
    p = argparse.ArgumentParser(description="深度相机训练集采图（HP60C）")
    p.add_argument("--out", type=str, default=DEFAULT_OUT,
                   help=f"输出目录，默认 {DEFAULT_OUT}")
    p.add_argument("--show-depth", action="store_true",
                   help="附带深度伪彩窗（仅确认相机，不保存）")
    p.add_argument("--gain", type=float, default=1.0,
                   help="亮度增益初值 0.2-2.0，过曝先试 0.6-0.85")
    p.add_argument("--gamma", type=float, default=1.0,
                   help="伽马初值 0.3-3.0，过曝先试 1.2-1.8（>1 压暗）")
    p.add_argument("--burst-interval", type=float, default=0.1,
                   help="连拍保存间隔（秒），默认 0.1 秒一张")
    return p.parse_args()


def adjust_frame(rgb, gain: float, gamma: float):
    """
    曝光调节：增益（整体缩放）+ 伽马（中间调），预览和保存共用。

    - gain < 1 整体压暗（模拟降曝光）
    - gamma > 1 压暗中间调、保留高光层次（过曝观感改善）
    注意：已饱和到纯白的像素救不回来，这只是软件补偿。
    """
    img = rgb.copy()  # 恒拷贝，调用方拿到的一定是独立数组
    if abs(gain - 1.0) > 1e-6:
        img = cv2.convertScaleAbs(img, alpha=gain, beta=0)
    if abs(gamma - 1.0) > 1e-6:
        # 查表做伽马，比逐像素 np.power 快得多
        lut = np.array([((i / 255.0) ** gamma) * 255.0
                        for i in range(256)]).astype(np.uint8)
        img = cv2.LUT(img, lut)
    return img


def next_seq(out_dir: str, prefix: str = "img_") -> int:
    if not os.path.isdir(out_dir):
        return 1
    seq = 0
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)")
    for name in os.listdir(out_dir):
        m = pat.match(name)
        if m:
            seq = max(seq, int(m.group(1)))
    return seq + 1


class RosCamera:
    """后台线程 spin ROS2，回调只做 cv_bridge 转换 + 帧缓存。"""

    def __init__(self, want_depth=False):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from cv_bridge import CvBridge

        self._rclpy = rclpy
        self._node = None
        self.lock = threading.Lock()
        self.rgb = None
        self.depth = None
        self.seq = 0
        self._want_depth = want_depth
        # 必须 RELIABLE：HP60C 发布者是 RELIABLE，订成 BEST_EFFORT
        # 实测 6s 只收到 1 帧（0.17fps），RELIABLE 则稳定 13.5fps
        self._qos = QoSProfile(depth=10,
                               reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.VOLATILE)
        self._bridge_cls = CvBridge
        self._Node = Node

    def start(self):
        rclpy = self._rclpy
        if not rclpy.ok():
            rclpy.init()
        self._node = self._Node("depth_capture")

        def make_cb(store):
            def cb(msg):
                try:
                    img = (self._bridge_cls().imgmsg_to_cv2(msg, "bgr8")
                           if store == "rgb"
                           else self._bridge_cls().imgmsg_to_cv2(
                               msg, "passthrough"))
                    with self.lock:
                        setattr(self, store, img)
                        if store == "rgb":
                            self.seq += 1
                except Exception:
                    pass
            return cb

        from sensor_msgs.msg import Image
        self._node.create_subscription(
            Image, RGB_TOPIC, make_cb("rgb"), self._qos)
        if self._want_depth:
            self._node.create_subscription(
                Image, DEPTH_TOPIC, make_cb("depth"), self._qos)

        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        while self._node is not None:
            try:
                if not self._rclpy.ok():
                    break
                self._rclpy.spin_once(self._node, timeout_sec=0.005)
            except Exception:
                break

    def get(self):
        with self.lock:
            return self.rgb, self.depth

    def stop(self):
        try:
            self._node.destroy_node()
        except Exception:
            pass
        try:
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass


def save_frame(rgb, out_dir, seq):
    """存原始 RGB（不带 HUD），返回 (路径, 下一个序号)。"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"img_{seq:05d}.png")
    while os.path.exists(path):
        seq += 1
        path = os.path.join(out_dir, f"img_{seq:05d}.png")
    if not cv2.imwrite(path, rgb):
        raise IOError(f"写入失败: {path}")
    return path, seq + 1


def main():
    args = parse_args()
    seq = next_seq(args.out)

    cam = RosCamera(want_depth=args.show_depth)
    cam.start()
    print(f"已订阅 {RGB_TOPIC}")
    print(f"输出目录: {args.out}")
    print("等待相机出图…（若一直无画面，检查 hp60c.launch.py 是否已启动）")
    print("按键: [s] 存一张  [b] 连拍  [空格] 暂停  [q] 退出")

    win = "depth_capture"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    depth_win = "depth" if args.show_depth else None

    saved = 0
    burst = False
    paused = False
    fps = 0.0
    prev_t = time.perf_counter()
    last_seq = 0
    first_frame = True
    t_wait = time.perf_counter()
    warned_wait = False
    flash_until = 0.0
    w = h = 0
    # 曝光调节参数（运行时可调，预览+保存都生效）
    gain = max(0.2, min(2.0, args.gain))
    gamma = max(0.3, min(3.0, args.gamma))
    burst_interval = max(0.1, args.burst_interval)
    last_burst_save = 0.0

    def do_save(rgb_now):
        nonlocal seq, saved, flash_until
        # 保存的是调节后的画面（和预览一致）
        path, seq = save_frame(adjust_frame(rgb_now, gain, gamma),
                               args.out, seq)
        saved += 1
        flash_until = time.perf_counter() + 0.2
        print(f"已保存 {path}  （累计 {saved}）"
              f"  [gain {gain:.2f} gamma {gamma:.2f}]")

    def handle_key(key, rgb_now):
        """统一按键处理；返回 True = 退出。"""
        nonlocal burst, paused, gain, gamma
        if key in (ord("q"), 27):
            return True
        if key == ord(" "):
            paused = not paused
        elif key == ord("b"):
            burst = not burst
            print(f"连拍 {'开' if burst else '关'}")
        elif key == ord("s") and rgb_now is not None:
            do_save(rgb_now)
        # ---- 曝光调节 ----
        elif key in (ord("-"), ord("_")):   # 增益 −（减亮）
            gain = round(max(0.2, gain - 0.05), 2)
            print(f"增益 {gain:.2f}")
        elif key in (ord("="), ord("+")):   # 增益 +（加亮）
            gain = round(min(2.0, gain + 0.05), 2)
            print(f"增益 {gain:.2f}")
        elif key == ord("["):               # 伽马 −（更亮）
            gamma = round(max(0.3, gamma - 0.1), 2)
            print(f"伽马 {gamma:.2f}")
        elif key == ord("]"):               # 伽马 +（压暗，过曝用）
            gamma = round(min(3.0, gamma + 0.1), 2)
            print(f"伽马 {gamma:.2f}")
        elif key == ord("r"):               # 复位
            gain, gamma = 1.0, 1.0
            print("曝光参数已复位 (gain 1.00 gamma 1.00)")
        return False

    while True:
        rgb, depth = cam.get()
        now = time.perf_counter()
        dt = now - prev_t
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, dt))
        prev_t = now

        if rgb is None:
            if now - t_wait > 3 and not warned_wait:
                print("…仍在等待画面")
                warned_wait = True
            if handle_key(cv2.waitKey(30) & 0xFF, None):
                break
            continue
        if first_frame:
            h, w = rgb.shape[:2]
            print(f"相机出图: {w}x{h}")
            first_frame = False

        with cam.lock:
            fresh = cam.seq != last_seq
            last_seq = cam.seq

        # 连拍：限制保存间隔，避免十几帧/秒生成大量近重复图
        if (burst and not paused and fresh
                and now - last_burst_save >= burst_interval):
            do_save(rgb)
            last_burst_save = now

        # 有新帧才重绘（HP60C 低帧率，空转重绘白烧 CPU）
        if fresh:
            # 预览 = 调节后画面（所见即所存）
            show = adjust_frame(rgb, gain, gamma)
            if now < flash_until:
                cv2.rectangle(show, (0, 0), (w - 1, h - 1), (0, 255, 0), 6)
            head_lines = [
                f"fps {fps:4.1f}   saved {saved}   "
                f"next img_{seq:05d}.png",
                f"gain {gain:.2f}  gamma {gamma:.2f}"
                f"   [-/=] gain  [/] gamma  [r] reset",
                "[s] save  [b] burst {} {:g}s  [space] pause  [q] quit".format(
                    "ON" if burst else "off", burst_interval),
            ]
            if paused:
                head_lines.append("PAUSED")
            for i, line in enumerate(head_lines):
                cv2.putText(show, line, (8, 24 + i * 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.imshow(win, show)

            if args.show_depth and depth is not None:
                dv = depth.copy()
                if dv.dtype == np.uint16:
                    dv = np.clip(dv, 0, 1500)
                    dv = (dv / 1500 * 255).astype(np.uint8)
                else:
                    dv = np.clip(dv * 1000, 0, 1500)
                    dv = (dv / 1500 * 255).astype(np.uint8)
                cv2.imshow(depth_win,
                           cv2.applyColorMap(dv, cv2.COLORMAP_JET))

        # 按键：新帧/空转都走这里（低帧率下不能只在新帧分支收键，
        # 否则 s/b 会被空转分支吞掉）
        if handle_key(cv2.waitKey(1 if fresh else 10) & 0xFF, rgb):
            break

    cam.stop()
    cv2.destroyAllWindows()
    print(f"\n采图结束: 共保存 {saved} 张 → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
