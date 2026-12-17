from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np

from reBotArm_control_py.actuator.rebotarm import JointGroup


class FeedbackRequestPolicyTests(unittest.TestCase):
    def test_cached_position_read_does_not_send_feedback_requests(self):
        group = object.__new__(JointGroup)
        group._request_feedback = Mock()
        group._poll_feedback = Mock()
        group._jcfgs = []
        group._mm = {}

        positions = group.get_positions(request_feedback=False)

        self.assertEqual(positions.shape, (0,))
        group._request_feedback.assert_not_called()
        group._poll_feedback.assert_called_once()

    def test_explicit_position_read_requests_feedback(self):
        group = object.__new__(JointGroup)
        group._request_feedback = Mock()
        group._poll_feedback = Mock()
        group._jcfgs = []
        group._mm = {}

        positions = group.get_positions(request_feedback=True)

        self.assertEqual(positions.shape, (0,))
        group._request_feedback.assert_called_once()


if __name__ == "__main__":
    unittest.main()
