from __future__ import annotations

import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from reBotArm_control_py.controllers.rebotarm_endpose_controller import (
    RebotArmEndPose,
)
from web.hardware import TeachHardware

RealThread = threading.Thread


class InlineThread:
    def __init__(self, target, **_kwargs):
        self.target = target

    def start(self):
        self.target()


class SafeHomeTests(unittest.TestCase):
    @patch("web.hardware.threading.Thread", InlineThread)
    def test_reset_starts_safe_home_without_near_home_requirement(self):
        hardware = object.__new__(TeachHardware)
        hardware._lock = threading.RLock()
        hardware._home_requested = threading.Event()
        hardware._stop_requested = threading.Event()
        hardware._jog_stop = threading.Event()
        hardware.port_open = True
        hardware.connected = True
        hardware.feedback_ok = True
        hardware.control_enabled = False
        hardware.busy = False
        hardware.estop = False
        hardware.raw_q = np.zeros(7)
        hardware.raw_q[0] = np.deg2rad(120.0)
        hardware.motion_speed_deg_s = 2.0
        hardware._sync_from_hardware = Mock()
        hardware._sync_model_q = Mock()
        hardware._log = Mock()
        hardware.controller = Mock()
        hardware.controller.safe_home.return_value = True

        self.assertTrue(hardware.reset())

        hardware.controller.start.assert_called_once()
        hardware.controller.safe_home.assert_called_once()
        call = hardware.controller.safe_home.call_args.kwargs
        self.assertAlmostEqual(call["max_vel"], np.deg2rad(2.0))
        self.assertGreater(call["timeout"], 60.0)
        self.assertEqual("空闲", hardware.message)

    @patch("web.hardware.threading.Thread", InlineThread)
    def test_reset_preempts_motion_and_starts_safe_home(self):
        hardware = object.__new__(TeachHardware)
        hardware._lock = threading.RLock()
        hardware._home_requested = threading.Event()
        hardware._stop_requested = threading.Event()
        hardware._jog_stop = threading.Event()
        hardware._reset_thread = None
        hardware.port_open = True
        hardware.connected = True
        hardware.feedback_ok = True
        hardware.control_enabled = True
        hardware.busy = False
        hardware.estop = False
        hardware.raw_q = np.zeros(7)
        hardware.motion_speed_deg_s = 2.0
        hardware._sync_from_hardware = Mock()
        hardware._sync_model_q = Mock()
        hardware._log = Mock()
        hardware.controller = Mock()
        hardware.controller.safe_home.return_value = True

        motion_started = threading.Event()

        def occupy_motion_lock():
            with hardware._lock:
                motion_started.set()
                hardware._home_requested.wait(1.0)

        motion_thread = RealThread(target=occupy_motion_lock)
        motion_thread.start()
        self.assertTrue(motion_started.wait(1.0))

        self.assertTrue(hardware.reset())
        motion_thread.join(1.0)

        self.assertFalse(motion_thread.is_alive())
        hardware.controller.safe_home.assert_called_once()
        self.assertEqual("空闲", hardware.message)

    def test_cancelled_safe_home_keeps_last_target_without_zero_jump(self):
        controller = object.__new__(RebotArmEndPose)
        controller._running = True
        controller._n = 1
        controller._dt = 0.01
        controller._q_target = np.zeros(1)
        controller._vlim_override = None
        controller.rebotarm = Mock()
        controller.rebotarm.get_state.return_value = (np.array([1.0]), None, None)

        with patch(
            "reBotArm_control_py.controllers.rebotarm_endpose_controller.time.sleep"
        ):
            completed = controller.safe_home(
                max_vel=1.0,
                send_freq=2.0,
                timeout=10.0,
                cancel_check=Mock(side_effect=[False, False, True]),
            )

        self.assertFalse(completed)
        self.assertGreater(float(controller._q_target[0]), 0.0)
        self.assertLess(float(controller._q_target[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
