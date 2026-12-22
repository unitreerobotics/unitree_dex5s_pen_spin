"""Dex5s world model, actor and value networks."""

import torch
from torch import nn

from .common import RunningNorm, mlp
from .state import NUM_J, delta_dim, integrate, state_dim


class WorldModel(nn.Module):
    def __init__(
        self,
        dynamics_dim,
        contact_dim,
        hidden=(2048, 2048, 2048),
        amp=True,
        num_joints=NUM_J,
        *,
        hand_pen_contact_dim,
    ):
        super().__init__()
        self.contact_dim = contact_dim
        self.hand_pen_contact_dim = hand_pen_contact_dim
        self.delta_dim = delta_dim(num_joints)
        self.amp = amp
        # Dynamics context contains physical state, startup simulator parameters
        # and the measured/sampled transition disturbance. Task command state is
        # deliberately absent: it is recursively derived after each WM step.
        # The control input is one position target per joint.
        inp = dynamics_dim + num_joints + hand_pen_contact_dim
        self.norm = RunningNorm(dynamics_dim + num_joints)
        self.net = mlp(
            inp,
            list(hidden),
            self.delta_dim + contact_dim + hand_pen_contact_dim,
            act=nn.SiLU,
            layer_norm=True,
        )
        self.delta_norm = RunningNorm(self.delta_dim, eps=1e-4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[self.delta_dim :] = -3.0
        self.register_buffer(
            "error_floor",
            torch.tensor(
                [0.003] * num_joints
                + [0.05] * num_joints
                + [0.001] * 3
                + [0.005] * 3
                + [0.02] * 3
                + [0.05] * 3
            ),
        )

    def inputs(self, dynamics, u):
        return torch.cat((dynamics, u), -1)

    def forward(self, x, u, dynamics, hand_pen_contact):
        features = self.norm(self.inputs(dynamics, u))
        if hand_pen_contact is None or hand_pen_contact.shape[-1] != self.hand_pen_contact_dim:
            raise ValueError("World model requires the current hand/pen contact vector")
        # Probabilities already have a fixed scale. Running normalization would
        # amplify predicted probabilities on rare/always-zero contact slots.
        features = torch.cat((features, hand_pen_contact), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            y = self.net(features)
        y = y.float()
        d1, c, pen = y.split((self.delta_dim, self.contact_dim, self.hand_pen_contact_dim), -1)
        scale = self.delta_norm.std()
        x1 = integrate(x, d1 * scale + self.delta_norm.mean)
        return x1, c, pen


class FailureHead(nn.Module):
    """Preserve parameter initialization order and the baseline checkpoint layout.

    This module has no loss and does not participate in imagined rollouts.
    """

    def __init__(self, context_dim, num_joints=NUM_J):
        super().__init__()
        dim = state_dim(num_joints) + context_dim
        self.norm = RunningNorm(dim)
        self.net = mlp(dim, [256, 128], 1)


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim=NUM_J):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.net = mlp(obs_dim, [512, 256, 128], action_dim)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return torch.tanh(self.net(self.norm(obs)))


class Critic(nn.Module):
    def __init__(self, dim, amp=True, hidden=(512, 512, 256, 128)):
        super().__init__()
        self.amp = amp
        self.norm = RunningNorm(dim)
        self.net = mlp(dim, list(hidden), 1)

    def forward(self, x):
        features = self.norm(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            return self.net(features).float().squeeze(-1)
