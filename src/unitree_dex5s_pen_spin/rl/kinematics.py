"""Batched spatial velocities and poses in the palm frame."""

from dataclasses import dataclass

import numpy as np
import torch

from .rotations import axis_angle_to_mat, mm, mv, quat_to_mat


@dataclass
class _Layer:
    parent: torch.Tensor
    coordinate: torch.Tensor
    shift: torch.Tensor
    basis: torch.Tensor
    axis: torch.Tensor
    pivot: torch.Tensor

    def propagate(self, poses, angles, rates):
        # Each gather is across the body dimension, including for multiple batch axes.
        position, rotation, velocity, spin = poses
        origin = position.index_select(-2, self.parent)
        frame = rotation.index_select(-3, self.parent)
        parent_spin = spin.index_select(-2, self.parent)
        rest = mm(frame, self.basis)
        hinge = axis_angle_to_mat(self.axis, angles.index_select(-1, self.coordinate))
        arm = mv(frame, self.shift + mv(self.basis, self.pivot - mv(hinge, self.pivot)))
        world_pivot = mv(frame, self.shift + mv(self.basis, self.pivot))
        relative = mv(rest, self.axis) * rates.index_select(-1, self.coordinate).unsqueeze(-1)
        point = origin + arm
        pivot = origin + world_pivot
        speed = velocity.index_select(-2, self.parent) + torch.linalg.cross(parent_spin, point - origin)
        speed = speed + torch.linalg.cross(relative, point - pivot)
        return point, mm(rest, hinge), speed, parent_spin + relative


class HandKinematics:
    """Build a breadth-first plan once. A zero coordinate represents every fixed link."""

    def __init__(self, model, body_ids, joint_ids, device, *, site_bodies, site_offsets):
        import mujoco

        self.body_ids = [int(b) for b in body_ids]
        self.root = self.body_ids[0]
        self.names = [model.body(b).name for b in self.body_ids]
        channel = {int(j): i for i, j in enumerate(joint_ids)}

        def indices(items):
            return torch.tensor(items, device=device, dtype=torch.long)

        def vectors(items):
            return torch.tensor(np.asarray(items), device=device, dtype=torch.float32)

        self.tip_offset = vectors(site_offsets).reshape(-1, 3)
        self.tip_bodies = indices([self.body_ids.index(int(b)) for b in site_bodies])
        self.plan = []
        visited = [self.root]
        pending = dict.fromkeys(self.body_ids[1:])
        while pending:
            children = [b for b in pending if model.body_parentid[b] in visited]
            if not children:
                raise ValueError("Hand bodies must form a tree rooted at the palm")
            coordinates, axes, pivots = [], [], []
            for b in children:
                del pending[b]
                count = int(model.body_jntnum[b])
                j = int(model.body_jntadr[b])
                if count and (
                    count != 1 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or j not in channel
                ):
                    raise ValueError(f"Expected a fixed link or a mapped hinge on body {b}")
                coordinates.append(channel[j] if count else len(channel))
                axes.append(model.jnt_axis[j] if count else (0, 0, 1))
                pivots.append(model.jnt_pos[j] if count else (0, 0, 0))
            self.plan.append(
                _Layer(
                    indices([visited.index(model.body_parentid[b]) for b in children]),
                    indices(coordinates),
                    vectors(model.body_pos[children]),
                    quat_to_mat(vectors(model.body_quat[children])),
                    vectors(axes),
                    vectors(pivots),
                )
            )
            visited.extend(children)
        self.order = indices([visited.index(b) for b in self.body_ids])

    def forward(self, q, qd):
        batch = q.shape[:-1]
        zeros = q.new_zeros((*batch, 1, 3))
        identity = torch.eye(3, dtype=q.dtype, device=q.device).expand(*batch, 1, 3, 3)
        poses = (zeros, identity, zeros, zeros)
        dims = (-2, -3, -2, -2)
        coordinates = [torch.nn.functional.pad(x, (0, 1)) for x in (q, qd)]
        for layer in self.plan:
            children = layer.propagate(poses, *coordinates)
            poses = tuple(
                torch.cat(pair, dim=dim)
                for pair, dim in zip(zip(poses, children, strict=True), dims, strict=True)
            )
        return tuple(x.index_select(dim, self.order) for x, dim in zip(poses, dims, strict=True))

    def tips(self, kin):
        points, bases, velocities, spins = kin

        def at_sites(x):
            return x.index_select(-2, self.tip_bodies)

        radius = mv(bases.index_select(-3, self.tip_bodies), self.tip_offset)
        return at_sites(points) + radius, at_sites(velocities) + torch.linalg.cross(at_sites(spins), radius)

    def features(self, q, qd):
        origin, basis, linear, angular = self.forward(q, qd)
        axes = basis.flatten(-2)[..., :6]
        return torch.cat([origin, axes, linear, angular], dim=-1).flatten(-2)
