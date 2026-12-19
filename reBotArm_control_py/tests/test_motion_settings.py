from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from web.motion_settings import MotionSettingsStore
from web.teach_sim import RobotWebApp


class MotionSettingsStoreTests(unittest.TestCase):
    def test_acceleration_is_saved_and_reloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion_settings.json"
            store = MotionSettingsStore(path)

            self.assertTrue(store.set_acceleration(450))
            self.assertEqual(store.snapshot()["acceleration_deg_s2"], 450.0)
            self.assertEqual(
                MotionSettingsStore(path).snapshot()["acceleration_deg_s2"],
                450.0,
            )

            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["acceleration_deg_s2"], 450.0)

    def test_invalid_acceleration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion_settings.json"
            store = MotionSettingsStore(path)

            for value in (0, 49, 1001, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    store.set_acceleration(value)

    def test_web_backends_share_acceleration_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion_settings.json"
            store = MotionSettingsStore(path)
            store.set_acceleration(620)
            home_backend = Mock()
            home_backend.motion_settings = store

            app = RobotWebApp(home_backend, Mock())

            self.assertIs(app.motion_settings, store)
            self.assertIs(app.home_simulator.motion_settings, store)
            store.set_acceleration(730)
            self.assertEqual(
                app.home_simulator.motion_settings.snapshot()[
                    "acceleration_deg_s2"
                ],
                730.0,
            )


if __name__ == "__main__":
    unittest.main()
