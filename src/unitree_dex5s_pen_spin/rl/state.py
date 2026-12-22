"""Joint state and palm-relative pen pose and velocity."""

import torch

from .rotations import mm, so3_exp, so3_log

NUM_J = 22
STATE_DIM = 2 * NUM_J + 18
DELTA_DIM = 2 * NUM_J + 12


def state_dim(num_joints=NUM_J):
    return 2 * num_joints + 18


def delta_dim(num_joints=NUM_J):
    return 2 * num_joints + 12


def num_joints(x):
    """Joint count of a state tensor (width 2J + 18)."""
    return (x.shape[-1] - 18) // 2


def unpack(x):
    j = num_joints(x)
    q, qd, p, r, v, w = x.split((j, j, 3, 9, 3, 3), -1)
    return q, qd, p, r.reshape(*r.shape[:-1], 3, 3), v, w


def pack(q, qd, p, r, v, w):
    return torch.cat((q, qd, p, r.flatten(-2), v, w), -1)


def _layout(x):
    size = 2 * num_joints(x) + 3
    return x.split([size, 9, 6], dim=-1)


def integrate(x, delta):
    before, orientation, speed = _layout(x)
    translation, spin, acceleration = delta.split([before.size(-1), 3, 6], dim=-1)
    result = mm(orientation.unflatten(-1, (3, 3)), so3_exp(spin))
    return torch.cat([before + translation, result.flatten(-2), speed + acceleration], dim=-1)


def difference(x, target):
    origin, frame, speed = _layout(x)
    end, rotation, velocity = _layout(target)
    local = frame.unflatten(-1, (3, 3)).mT
    turn = so3_log(mm(local, rotation.unflatten(-1, (3, 3))))
    return torch.cat([end - origin, turn, velocity - speed], dim=-1)


# Controller / command memory. All fields have a final feature dimension.
# c1/c2 and a1/a2 refer to the previous two control steps.
MEMORY_DIMS = {
    "c1": NUM_J,
    "c2": NUM_J,
    "a1": NUM_J,
    "a2": NUM_J,
    "goal": 9,
    "hold": 1,
    "goal_timer": 1,
    "window": 1,
    "window_timer": 1,
    "reward_window": 1,
    "reward_hold": 1,
    "reward_snapshot": 1,
    "within": 1,
    "cage": 1,
    "age": 1,
    "count": 1,
}
