from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from web.app import TeachRequestHandler


class FailLock:
    def __enter__(self):
        raise AssertionError("stop_program must not wait for the motion lock")

    def __exit__(self, *_args):
        return False


class StopDispatchTests(unittest.TestCase):
    def test_estop_cancels_single_program_move(self):
        mqtt_program = Mock()
        mqtt_program.stop.return_value = (True, "机器人程序已停止")
        app = SimpleNamespace(
            mqtt_program=mqtt_program,
            simulator=SimpleNamespace(
                _lock=threading.RLock(),
                stop_motion=Mock(return_value=True),
                message="已停止运动，控制保持使能",
            ),
            backend_lock=threading.RLock(),
            stop_program_move=Mock(),
            refresh_model=Mock(),
        )
        handler = object.__new__(TeachRequestHandler)
        handler.app = app

        ok, _ = handler._run_command({"action": "estop"})

        self.assertTrue(ok)
        app.stop_program_move.assert_called_once()
        mqtt_program.stop.assert_called_once_with(force=True)
        app.simulator.stop_motion.assert_called_once()

    def test_failed_motion_command_keeps_backend_message(self):
        simulator = SimpleNamespace(
            _lock=threading.RLock(),
            start_jog=Mock(return_value=False),
            message="上一次点动仍在停止，请稍后再试",
        )
        app = SimpleNamespace(
            simulator=simulator,
            backend_lock=threading.RLock(),
            refresh_model=Mock(),
        )
        handler = object.__new__(TeachRequestHandler)
        handler.app = app

        ok, message = handler._run_command({
            "action": "jog_start",
            "key": "w",
        })

        self.assertFalse(ok)
        self.assertEqual(message, "上一次点动仍在停止，请稍后再试")

    def test_program_stop_reaches_cancel_without_taking_motion_lock(self):
        mqtt_program = Mock()
        mqtt_program.stop.return_value = (True, "机器人程序已停止")
        app = SimpleNamespace(
            mqtt_program=mqtt_program,
            simulator=SimpleNamespace(_lock=FailLock()),
            stop_program_move=Mock(),
            refresh_model=Mock(),
        )
        handler = object.__new__(TeachRequestHandler)
        handler.app = app

        ok, message = handler._run_command({"action": "stop_program"})

        self.assertTrue(ok)
        self.assertEqual(message, "机器人程序已停止")
        app.stop_program_move.assert_called_once_with()
        mqtt_program.stop.assert_called_once_with(force=True)


if __name__ == "__main__":
    unittest.main()
