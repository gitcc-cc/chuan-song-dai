from __future__ import annotations

import unittest

import numpy as np
import pinocchio as pin

from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
from reBotArm_control_py.kinematics.robot_model import (
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
)
from web.motion_planning import solve_pose_target_q


class SolvePoseTargetTests(unittest.TestCase):
    def test_variable_target_keeps_captured_orientation(self):
        model = load_robot_model()
        data = model.createData()
        end_frame_id = get_end_effector_frame_id(model)
        seed_q = np.deg2rad([5.0, 25.0, 20.0, 4.0, -3.0, 8.0])
        position, rotation, _ = compute_fk(
            model,
            pad_q_for_model(model, seed_q, 6),
        )
        roll, pitch, yaw = pin.rpy.matrixToRpy(rotation)

        target_q = solve_pose_target_q(
            model,
            data,
            end_frame_id,
            {"roll": roll, "pitch": pitch, "yaw": yaw},
            position,
            seed_q,
        )

        actual_position, actual_rotation, _ = compute_fk(
            model,
            pad_q_for_model(model, target_q, 6),
        )
        self.assertLess(float(np.linalg.norm(actual_position - position)), 0.001)
        self.assertLess(
            float(np.linalg.norm(pin.log3(actual_rotation.T @ rotation))),
            np.deg2rad(0.2),
        )


if __name__ == "__main__":
    unittest.main()
