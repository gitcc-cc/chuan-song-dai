from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from web.teach_sim import RobotWebApp


class RecordingVisualizer:
    def __init__(self):
        self.updates = []
        self.lock = threading.Lock()

    def update(self, q):
        with self.lock:
            self.updates.append(np.asarray(q, dtype=float).copy())

    def meshcat_url(self):
        return "http://127.0.0.1:7000/static/"


class ChangingBackend:
    def __init__(self):
        self.counter = 0
        self._lock = threading.RLock()

    def model_q_snapshot(self):
        self.counter += 1
        q = np.zeros(8)
        q[0] = self.counter
        return q


class ModelRefreshTests(unittest.TestCase):
    def test_model_refresh_runs_while_backend_lock_is_held(self):
        visualizer = RecordingVisualizer()
        app = RobotWebApp(ChangingBackend(), visualizer)

        with app.backend_lock:
            app.start_model_refresh_loop()
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with visualizer.lock:
                    if len(visualizer.updates) >= 2:
                        break
                time.sleep(0.01)

        app.stop_model_refresh_loop()
        self.assertGreaterEqual(len(visualizer.updates), 2)
        self.assertGreater(
            visualizer.updates[-1][0],
            visualizer.updates[0][0],
        )


if __name__ == "__main__":
    unittest.main()
