"""二值化标定预览后台线程。

只负责生成标定预览图，不参与 YOLO、深度值、扫码和精测结果计算。
队列只保留最新帧，避免地瓜派上后台任务堆积导致界面卡顿。
"""

import time
from collections import deque

import numpy as np
from PyQt6.QtCore import QMutex, QThread, pyqtSignal


class BinaryPreviewThread(QThread):
    """在后台计算 HSV 二值化突出图和黑白预览图。"""

    preview_ready = pyqtSignal(object, object, int)

    def __init__(self, min_interval_ms: int = 100, parent=None):
        super().__init__(parent)
        self._queue = deque(maxlen=1)
        self._mutex = QMutex()
        self._running = False
        self._enabled = False
        self._min_interval = max(0.0, min_interval_ms / 1000.0)

    def set_enabled(self, enabled: bool) -> None:
        self._mutex.lock()
        self._enabled = bool(enabled)
        if not self._enabled:
            self._queue.clear()
        self._mutex.unlock()

    def submit(self, frame, store, generation: int) -> None:
        if frame is None or store is None:
            return
        self._mutex.lock()
        if self._enabled:
            self._queue.append((frame, store, generation))
        self._mutex.unlock()

    def clear_pending(self) -> None:
        self._mutex.lock()
        self._queue.clear()
        self._mutex.unlock()

    def stop(self) -> None:
        self._mutex.lock()
        self._running = False
        self._enabled = False
        self._queue.clear()
        self._mutex.unlock()
        self.wait(3000)

    def run(self) -> None:
        self._mutex.lock()
        self._running = True
        self._mutex.unlock()
        last_compute = 0.0

        while True:
            self._mutex.lock()
            alive = self._running
            item = self._queue.popleft() if self._queue else None
            self._mutex.unlock()
            if not alive:
                break
            if item is None:
                time.sleep(0.01)
                continue

            remaining = self._min_interval - (time.monotonic() - last_compute)
            if remaining > 0:
                time.sleep(remaining)

            frame, store, generation = item
            try:
                import cv2
                mask, _source = store.build_mask(frame)
                if mask is None:
                    continue
                binary = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                highlight = frame.copy()
                selected = mask > 0
                overlay = np.full_like(frame, (120, 230, 255))
                highlight[selected] = (
                    frame[selected].astype("float32") * 0.55
                    + overlay[selected].astype("float32") * 0.45
                ).astype("uint8")
                self.preview_ready.emit(binary, highlight, generation)
            except Exception as exc:
                print(f"[BinaryPreviewThread] 预览计算异常: {exc}")
            last_compute = time.monotonic()

