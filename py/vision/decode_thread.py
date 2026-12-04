"""解码独立线程：扫码解码与预览/推理彻底解耦。

背景：此前 decode 与预览在 worker 同一线程串行——解码时间片（600ms）
期间没人读帧，预览帧率被解码时长封顶（动态画面最低 ~1.6fps）。

结构：
- InferenceWorker / DepthWorker 只负责 read 相机 → emit 预览 → submit 帧给本线程
- 本线程从队列取最新帧独立解码，发射 qr_results_ready / decode_stats_ready
- 队列 maxlen=1：永远解码最新帧，旧帧直接丢弃（扫码无意义）
- worker 通过信号中继保持对外的信号名不变，manager/page 连接代码零改动
"""

from collections import deque

from PyQt6.QtCore import QThread, QMutex, pyqtSignal
import time


class DecodeThread(QThread):
    """二维码解码线程：消费最新帧队列，独立烧解码时间片"""

    qr_results_ready = pyqtSignal(list)     # 解码结果（与 worker 信号名一致，便于中继）
    decode_stats_ready = pyqtSignal(int)    # 解码累计次数，每 0.5s 上报
    delivered_ready = pyqtSignal(list)      # 本场景已交付码快照 content->[res]（列表/预览框显示源）

    def __init__(self, decoder, parent=None):
        """
        参数:
            decoder: QRDecoder 实例（由 worker 创建并共享参数配置）
        """
        super().__init__(parent)
        self._decoder = decoder
        self._queue = deque(maxlen=1)   # 只留最新帧：submit 时旧帧自动丢弃
        self._mutex = QMutex()
        self._running = False
        self._enabled = False
        self._decode_count = 0
        self._active_task_id = None

    def submit(self, frame, rois=None, bounds=None, task_id=None):
        """worker 调用：投递最新帧（队列满自动丢旧帧，扫码只关心最新）"""
        self._mutex.lock()
        if self._enabled:
            self._queue.append((frame, rois or [], bounds, task_id))
        self._mutex.unlock()

    def set_enabled(self, enabled: bool):
        """控制扫码消费；关闭时清掉未处理帧，成功后也可立即停止。"""
        self._mutex.lock()
        self._enabled = bool(enabled)
        if not self._enabled:
            self._queue.clear()
        self._mutex.unlock()

    def clear_pending(self):
        """清空尚未解码的帧，不改变当前正在处理的帧。"""
        self._mutex.lock()
        self._queue.clear()
        self._mutex.unlock()

    def stop(self):
        """停线程（幂等；worker.stop 或自身 run 结束都会调）"""
        self._mutex.lock()
        self._running = False
        self._mutex.unlock()
        self.wait(3000)

    def run(self):
        self._mutex.lock()
        self._running = True
        self._mutex.unlock()
        while True:
            self._mutex.lock()
            self._alive = self._running
            item = self._queue.popleft() if self._queue else None
            self._mutex.unlock()
            if not self._alive:
                break
            if item is None:
                time.sleep(0.01)    # 队列空：让 CPU
                continue
            frame, rois, bounds, task_id = item
            if task_id != self._active_task_id:
                reset = getattr(self._decoder, "_reset_search", None)
                if reset:
                    reset()
                self._active_task_id = task_id
            try:
                results = self._decoder.decode(frame, rois=rois, bounds=bounds)
            except Exception as e:   # 解码崩溃不让线程死（丢帧继续）
                print(f"[DecodeThread] 解码异常: {e}")
                results = []
            if task_id:
                results = [dict(result, task_id=task_id) for result in results]
            self.qr_results_ready.emit(results)
            self._decode_count += 1
            if results:
                # 扫出即完成：停止继续消费新帧，保留本次结果给 UI 冻结显示。
                self.set_enabled(False)
            # 交付快照：本场景已扫出的码（画面变会自动清空 → 列表/框跟画面同步）
            delivered = []
            try:
                delivered = [r for res_list in self._decoder._delivered_contents.values()
                             for r in res_list]
            except Exception:
                pass
            self.delivered_ready.emit(delivered)
            # 每次解码完成立即上报计数（decode 周期 ≥600ms，无需再限频；
            # 扫码启动后第一次解码完就涨，不再等 0.5s 窗口）
            self.decode_stats_ready.emit(self._decode_count)
