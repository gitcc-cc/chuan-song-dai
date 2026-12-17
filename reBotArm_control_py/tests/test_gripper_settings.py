from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from web.gripper_settings import (
    DEFAULT_GRIP_FORCE_PERCENT,
    DEFAULT_MAX_OPENING_MM,
    GripperSettingsStore,
    normalize_grip_force_percent,
)
from web.speed_config import DEFAULT_GRIPPER_SPEED_MM_S
from web.hardware import TeachHardware


class GripperSettingsTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tempdir.name) / "gripper.json"

    def tearDown(self):
        self.tempdir.cleanup()

    def test_default_opening_is_100mm_without_artificial_limit(self):
        store = GripperSettingsStore(self.path)
        state = store.snapshot()

        self.assertEqual(state["max_opening_mm"], DEFAULT_MAX_OPENING_MM)
        self.assertEqual(state["contact_sensitivity"], 50)
        self.assertEqual(state["grip_force_percent"], DEFAULT_GRIP_FORCE_PERCENT)
        self.assertEqual(DEFAULT_GRIPPER_SPEED_MM_S, 50.0)

    def test_settings_persist_and_map_total_opening(self):
        store = GripperSettingsStore(self.path)
        store.set_max_opening(40.0)
        store.set_contact_sensitivity(75)
        store.set_grip_force(30)

        reloaded = GripperSettingsStore(self.path).snapshot()
        self.assertEqual(reloaded["max_opening_mm"], 40.0)
        self.assertEqual(reloaded["contact_sensitivity"], 75)
        self.assertEqual(reloaded["grip_force_percent"], 30)
        self.assertEqual(store.opening_mm(0.0), 0.0)
        self.assertEqual(store.opening_mm(0.5), 20.0)
        self.assertEqual(store.opening_mm(1.0), 40.0)

    def test_invalid_settings_are_rejected(self):
        store = GripperSettingsStore(self.path)

        with self.assertRaises(ValueError):
            store.set_max_opening(0.0)
        with self.assertRaises(ValueError):
            store.set_contact_sensitivity(0)
        with self.assertRaises(ValueError):
            store.set_contact_sensitivity(101)
        with self.assertRaises(ValueError):
            store.set_grip_force(0)
        with self.assertRaises(ValueError):
            store.set_grip_force(101)
        self.assertEqual(normalize_grip_force_percent("42"), 42)

    def test_hardware_force_setting_scales_gripper_mit_kp(self):
        store = GripperSettingsStore(self.path)
        hardware = object.__new__(TeachHardware)
        hardware.gripper_settings = store
        hardware.controller = Mock()
        type(hardware.controller).gripper_mit_base_kp = 50.0
        hardware._lock = threading.RLock()
        hardware._log = Mock()

        self.assertTrue(hardware.set_gripper_force(35))
        hardware.controller.set_gripper_mit_gains.assert_called_once_with(17.5)
        self.assertEqual(
            hardware.gripper_settings.snapshot()["grip_force_percent"],
            35,
        )

    @patch("web.hardware.time.sleep", Mock())
    def test_hardware_contact_torque_and_stall_stop_closing(self):
        store = GripperSettingsStore(self.path)
        store.set_max_opening(40.0)
        store.set_contact_sensitivity(90)
        hardware = object.__new__(TeachHardware)
        hardware.gripper_settings = store
        hardware.gripper_speed_mm_s = 1000.0
        hardware._gripper_zero_rad = 0.0
        hardware._gripper_max_rad = np.deg2rad(345.0)
        hardware.raw_q = np.zeros(7)
        hardware.raw_q[6] = hardware._gripper_max_rad
        hardware._sync_model_q = Mock()
        hardware.controller = Mock()

        feedback_q = np.zeros(7)
        feedback_q[6] = np.deg2rad(100.0)
        torque = np.zeros(7)
        torque[6] = 1.0
        hardware.robot = Mock()
        hardware.robot.get_state.side_effect = [
            (np.zeros(7), np.zeros(7), np.zeros(7)),
            (feedback_q, np.zeros(7), torque),
            (feedback_q, np.zeros(7), torque),
        ]

        self.assertTrue(hardware._move_gripper_percent(0.5))
        self.assertIn("夹到物体，自动停止", hardware.message)
        self.assertGreater(hardware.controller.set_gripper_target.call_count, 1)

    def test_hardware_max_opening_maps_to_full_motor_angle(self):
        store = GripperSettingsStore(self.path)
        hardware = object.__new__(TeachHardware)
        hardware.gripper_settings = store
        hardware._gripper_zero_rad = 0.0
        hardware._gripper_full_angle_rad = np.deg2rad(345.0)
        hardware._gripper_max_rad = hardware._gripper_full_angle_rad
        hardware.raw_q = np.zeros(7)
        hardware.raw_q[6] = hardware._gripper_full_angle_rad
        hardware._log = Mock()
        hardware._lock = threading.RLock()
        hardware.controller = Mock()
        hardware._sync_model_q = Mock()

        hardware.set_gripper_max_opening(100.0)

        self.assertAlmostEqual(np.degrees(hardware._gripper_rad(0.0)), 0.0)
        self.assertAlmostEqual(np.degrees(hardware._gripper_rad(1.0)), 345.0)
        hardware.set_gripper_max_opening(35.0)
        self.assertAlmostEqual(
            np.degrees(hardware._gripper_rad(1.0)),
            345.0 * 35.0 / 100.0,
        )


if __name__ == "__main__":
    unittest.main()
