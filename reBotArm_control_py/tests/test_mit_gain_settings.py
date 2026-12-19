from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reBotArm_control_py.controllers.rebotarm_endpose_controller import (
    RebotArmEndPose,
)
from web.hardware import TeachHardware
from web.mit_gain_settings import MitGainSettingsStore


class MitGainSettingsStoreTests(unittest.TestCase):
    def test_defaults_come_from_selected_hardware_config(self):
        store = MitGainSettingsStore(
            hardware_yaml="config/rebotarm_rs.yaml"
        )
        defaults = store.snapshot()["default"]

        self.assertEqual(defaults["kp"][0], 50.0)
        self.assertEqual(defaults["kp"][1], 150.0)
        self.assertEqual(defaults["kd"][2], 10.0)

    def test_applied_gain_is_saved_and_reloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mit_gain_settings.json"
            store = MitGainSettingsStore(
                path=path,
                hardware_yaml="config/rebotarm_rs.yaml",
            )

            snapshot = store.set_joint(2, 177.5, 12.25)
            self.assertEqual(snapshot["applied"]["kp"][2], 177.5)
            self.assertEqual(snapshot["applied"]["kd"][2], 12.25)
            self.assertEqual(snapshot["default"]["kp"][2], 150.0)

            reloaded = MitGainSettingsStore(
                path=path,
                hardware_yaml="config/rebotarm_rs.yaml",
            )
            self.assertEqual(reloaded.snapshot()["applied"]["kp"][2], 177.5)
            self.assertEqual(reloaded.snapshot()["applied"]["kd"][2], 12.25)

            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["applied"]["kp"][2], 177.5)

    def test_invalid_gain_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MitGainSettingsStore(
                path=Path(directory) / "mit_gain_settings.json",
                hardware_yaml="config/rebotarm_rs.yaml",
            )
            for index, kp, kd in (
                (-1, 50, 3),
                (6, 50, 3),
                (0, -1, 3),
                (0, 1001, 3),
                (0, 50, -1),
                (0, 50, 101),
                (0, float("nan"), 3),
            ):
                with self.assertRaises(ValueError):
                    store.set_joint(index, kp, kd)


class MitGainRuntimeTests(unittest.TestCase):
    def test_controller_gain_update_is_used_by_next_send(self):
        controller = object.__new__(RebotArmEndPose)
        controller._n = 6
        controller._arm_group = SimpleNamespace(
            _mit_kp=np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0]),
            _mit_kd=np.array([3.0, 10.0, 10.0, 5.0, 4.0, 4.0]),
        )
        controller._arm_base_mit_kp = controller._arm_group._mit_kp.copy()
        controller._arm_base_mit_kd = controller._arm_group._mit_kd.copy()

        self.assertTrue(controller.set_joint_mit_gain(1, 222.0, 18.0))
        kp, kd = controller.arm_mit_gains
        self.assertEqual(kp[1], 222.0)
        self.assertEqual(kd[1], 18.0)

        self.assertTrue(controller.restore_joint_mit_gain(1))
        kp, kd = controller.arm_mit_gains
        self.assertEqual(kp[1], 150.0)
        self.assertEqual(kd[1], 10.0)

    def test_hardware_persists_then_updates_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MitGainSettingsStore(
                path=Path(directory) / "mit_gain_settings.json",
                hardware_yaml="config/rebotarm_rs.yaml",
            )
            hardware = object.__new__(TeachHardware)
            hardware._lock = threading.RLock()
            hardware.mit_gain_settings = store
            hardware.controller = SimpleNamespace()
            hardware.controller.set_joint_mit_gain = lambda index, kp, kd: True
            hardware._log = lambda message: None

            self.assertTrue(hardware.set_joint_mit_gain(3, 88.0, 7.5))
            self.assertEqual(store.snapshot()["applied"]["kp"][3], 88.0)
            self.assertIn("J4", hardware.message)

            self.assertTrue(hardware.restore_joint_mit_gain(3))
            self.assertEqual(store.snapshot()["applied"]["kp"][3], 50.0)
            self.assertEqual(store.snapshot()["applied"]["kd"][3], 5.0)


if __name__ == "__main__":
    unittest.main()
