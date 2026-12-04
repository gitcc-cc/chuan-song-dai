# -*- coding: utf-8 -*-
"""
stderr 噪音过滤器
==================

问题：OpenCV/libjpeg 解码 USB 相机 MJPG 流时，坏帧会在 C 层直写 stderr
（"Corrupt JPEG data: N extraneous bytes before marker 0xd9"），每帧刷屏，
Python 层 print/redirect_stderr 都拦不住（不走 sys.stderr，直接是 fd 2）。

方案：安装时把 fd 2 重定向到管道，后台线程按行读出，
    匹配丢弃模式的行直接吞掉，其余原样转发到真正的 stderr（dup 副本）。
    Python traceback、ROS2 警告等关键输出照常显示。

注意：
- 必须在启动相机 ROS 节点（子进程）之前安装——节点 cmd 自带
  ">> /tmp/hp60c_camera.log 2>&1"，输出在 bash 层重定向，不受本过滤器影响。
- 过滤线程是 daemon 线程，进程退出自动消失；fd 管道有缓冲，
  退出瞬间未转发的几行会丢——只可能是日志，无功能影响。
"""
import os
import threading

# 要吞掉的行片段（C 层 libjpeg 坏帧警告，无功能影响纯刷屏）
_DROP_PATTERNS = ("Corrupt JPEG data",)

_installed = False


def install_stderr_filter():
    """
    安装 fd 2 过滤（幂等：多次调用只生效一次）。

    调用时机：main.py 最早处（任何可能起子进程/开相机的代码之前）。
    """
    global _installed
    if _installed:
        return
    _installed = True

    try:
        real_fd = os.dup(2)      # 真 stderr 的副本（转发目标）
        r_fd, w_fd = os.pipe()
        os.dup2(w_fd, 2)         # fd2 → 管道写端
        os.close(w_fd)
    except Exception:
        # 环境不支持（如已无 fd2）就放弃过滤，一切照旧
        _installed = False
        return

    def _pump():
        """后台线程：按行读管道，过滤后转发真 stderr。"""
        buf = b""
        patterns = tuple(p.encode() for p in _DROP_PATTERNS)
        while True:
            try:
                chunk = os.read(r_fd, 8192)
            except Exception:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if any(p in line for p in patterns):
                    continue  # 吞掉刷屏警告
                try:
                    os.write(real_fd, line + b"\n")
                except Exception:
                    pass

    t = threading.Thread(target=_pump, daemon=True, name="stderr-filter")
    t.start()
