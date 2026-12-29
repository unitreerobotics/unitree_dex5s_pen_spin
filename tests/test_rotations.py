import math
import unittest

import torch
from torch.testing import assert_close

from unitree_dex5s_pen_spin.rl import rotations as rot


class RotationTests(unittest.TestCase):
    def test_broadcast_products_and_cross_product(self):
        a = torch.arange(12.0).reshape(2, 1, 2, 3)
        b = torch.arange(36.0).reshape(3, 3, 4)
        x = b[..., 0]
        assert_close(rot.mm(a, b), a @ b)
        assert_close(rot.mv(a, x), (a @ x.unsqueeze(-1)).squeeze(-1))
        assert_close(rot.mv(rot.skew(x), b[..., 1]), torch.linalg.cross(x, b[..., 1]))

    def test_axis_angle_and_scalar_first_quaternion(self):
        axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        angles = torch.tensor([[0.0], [math.pi / 2]])
        rotations = rot.axis_angle_to_mat(axes, angles)
        assert_close(rotations[0], torch.eye(3).expand(2, -1, -1))
        # Positive quarter turns carry x onto y and y onto z, respectively.
        assert_close(rot.mv(rotations[1], torch.eye(3)[:2]), torch.eye(3)[1:])
        q = torch.cat((torch.ones(2, 1), axes), dim=-1)
        assert_close(rot.quat_to_mat(-3 * q), rotations[1])
        assert_close(rot.quat_to_mat(torch.zeros(4)), torch.eye(3))

    def test_quaternion_recovery_across_all_pivots(self):
        q = torch.tensor(
            [
                [4.0, 1.0, 2.0, 3.0],
                [1.0, -4.0, 3.0, 2.0],
                [1.0, 2.0, -4.0, 3.0],
                [1.0, 3.0, 2.0, -4.0],
            ]
        )
        assert_close(rot.mat_to_quat(rot.quat_to_mat(q)), torch.nn.functional.normalize(q, dim=-1))

        # Use an exact half turn to keep x and y tied even in single precision.
        half_turn = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        expected = torch.tensor([0.0, 1.0, -1.0, 0.0]) / math.sqrt(2)
        assert_close(rot.mat_to_quat(half_turn), expected)

    def test_rotation_vector_near_identity_and_half_turn(self):
        v = torch.tensor(
            [[0, 0, 0], [1e-9, -2e-9, 1e-9], [0.1, -0.5, 0.2], [0, math.pi - 1e-8, 0]], dtype=torch.float64
        )
        r = rot.so3_exp(v)
        assert_close(r, torch.linalg.matrix_exp(rot.skew(v)), atol=1e-11, rtol=1e-11)
        assert_close(rot.so3_log(r), v, atol=1e-11, rtol=1e-11)
        goal = rot.so3_exp(v[2])
        assert_close(
            rot.angle_error(rot.mm(r, goal), goal),
            torch.linalg.vector_norm(v, dim=-1),
            atol=1e-11,
            rtol=1e-11,
        )

    def test_half_precision_identity_round_trip_and_gradient(self):
        v = torch.zeros(3, dtype=torch.float16, requires_grad=True)
        assert_close(rot.so3_exp(v), torch.eye(3, dtype=v.dtype))
        jacobian = torch.autograd.functional.jacobian(lambda x: rot.so3_log(rot.so3_exp(x)), v)
        assert_close(jacobian, torch.eye(3, dtype=v.dtype))

    def test_gradients_at_identity_and_half_turn(self):
        v = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        jacobian = torch.autograd.functional.jacobian(lambda x: rot.so3_log(rot.so3_exp(x)), v)
        assert_close(jacobian, torch.eye(3, dtype=v.dtype))

        q = torch.eye(4, requires_grad=True)
        vectors = rot.so3_log(rot.quat_to_mat(q))
        assert_close(vectors[1:], math.pi * torch.eye(3))
        (gradient,) = torch.autograd.grad(vectors.sum(), q)
        self.assertTrue(torch.isfinite(gradient).all())
