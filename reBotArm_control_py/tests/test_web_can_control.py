from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from web.app import TeachRequestHandler
from web.hardware import TeachHardware


class CanControlTests(unittest.TestCase):
    def setUp(self):
        self.handler = object.__new__(TeachRequestHandler)

    @patch("web.app._run_ip_command")
    @patch("web.app._can_link_status", return_value=(True, 1_000_000))
    def test_matching_bitrate_reuses_existing_can_interface(self, status, run_ip):
        ok, message = self.handler._can_up(
            {"channel": "can0", "bitrate": 1_000_000}
        )
        self.assertTrue(ok)
        self.assertIn("无需输入密码", message)
        run_ip.assert_not_called()

    @patch("web.app._run_ip_command")
    @patch("web.app._can_link_status")
    def test_bitrate_change_brings_interface_down_then_up(self, status, run_ip):
        status.side_effect = [
            (True, 500_000),
            (True, 500_000),
            (False, None),
            (True, 1_000_000),
        ]
        run_ip.side_effect = [
            (SimpleNamespace(returncode=0, stdout="", stderr=""), [], False),
            (SimpleNamespace(returncode=0, stdout="", stderr=""), [], False),
        ]

        ok, _ = self.handler._can_up(
            {"channel": "can0", "bitrate": 1_000_000}
        )

        self.assertTrue(ok)
        self.assertEqual(run_ip.call_count, 2)
        self.assertEqual(
            run_ip.call_args_list[0].args[0],
            ["link", "set", "can0", "down"],
        )
        self.assertEqual(
            run_ip.call_args_list[1].args[0],
            ["link", "set", "can0", "up", "type", "can", "bitrate", "1000000"],
        )

    @patch("web.app._run_ip_command")
    @patch("web.app._can_link_status")
    def test_close_can_runs_system_down_and_verifies_state(self, status, run_ip):
        status.side_effect = [(True, 1_000_000), (False, None)]
        run_ip.return_value = (
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            [],
            False,
        )

        ok, message = self.handler._can_down({"channel": "can0"})

        self.assertTrue(ok)
        self.assertIn("已关闭", message)
        run_ip.assert_called_once_with(["link", "set", "can0", "down"])

    def test_port_close_also_shuts_down_can_interface(self):
        simulator = object.__new__(TeachHardware)
        simulator.port_open = True
        simulator.channel = "can0"
        simulator.close_port = Mock(return_value=True)
        simulator.message = "通信端口 can0 已关闭"
        self.handler.app = SimpleNamespace(
            backend_lock=threading.Lock(),
            simulator=simulator,
            refresh_model=Mock(),
        )
        self.handler._can_down = Mock(return_value=(True, "can0 已关闭"))

        ok, message = self.handler._port_close()

        self.assertTrue(ok)
        self.assertIn("can0 已关闭", message)
        self.handler._can_down.assert_called_once_with({"channel": "can0"})


class HardwareFeedbackTests(unittest.TestCase):
    def test_robot_channel_connects_without_keeping_feedback_silent(self):
        hardware = object.__new__(TeachHardware)
        hardware._lock = threading.RLock()
        hardware.channel = "can0"
        hardware.port_open = True
        hardware.connected = False
        hardware.feedback_ok = False
        hardware.robot = Mock()
        hardware.message = ""
        hardware._log = Mock()
        hardware._sync_from_hardware = Mock(
            side_effect=lambda: setattr(hardware, "feedback_ok", False)
        )

        self.assertTrue(hardware.connect())
        self.assertTrue(hardware.connected)
        self.assertFalse(hardware.feedback_ok)
        self.assertIn("复位与运动仍被禁止", hardware.message)


if __name__ == "__main__":
    unittest.main()
