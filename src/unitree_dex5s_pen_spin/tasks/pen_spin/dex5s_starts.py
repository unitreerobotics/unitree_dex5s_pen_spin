"""Measured and synthetic first-frame starts for native Dex5s."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import torch
from isaaclab.utils.math import combine_frame_transforms
from scipy.spatial.transform import Rotation

from unitree_dex5s_pen_spin.backend.runtime import shape_field

from .mdp.curriculum import curriculum_progress

LOW = np.array([-0.035, -0.025, -0.005, -180, -8, -6])
HIGH = np.array([0.020, 0.010, 0.020, 180, 4, 4])


def pose_delta(reference, pose):
    """Return local translation in metres, then twist and swing components in degrees."""
    ref = Rotation.from_quat(reference[3:])
    relative = ref.inv() * Rotation.from_quat(pose[3:])
    axis = relative.as_matrix()[:, 0]
    cross = np.cross([1, 0, 0], axis)
    length = np.linalg.norm(cross)
    swing = cross * (np.arctan2(length, axis[0]) / max(length, 1e-12))
    twist = (Rotation.from_rotvec(swing).inv() * relative).as_rotvec(degrees=True)[0]
    return np.r_[ref.inv().apply(pose[:3] - reference[:3]), twist, np.rad2deg(swing[1:])]


def shifted_pose(reference, delta):
    ref = Rotation.from_quat(reference[3:])
    swing = Rotation.from_rotvec(np.r_[0, delta[4:]], degrees=True)
    twist = Rotation.from_rotvec([delta[3], 0, 0], degrees=True)
    return np.r_[reference[:3] + ref.apply(delta[:3]), (ref * swing * twist).as_quat()]


class StartGeometry:
    """Signed hand/pen distances using the canonical MuJoCo collision geometry."""

    def __init__(self, env):
        self.model = model = deepcopy(env.sim.mj_model)
        self.data = mujoco.MjData(model)
        bridge = env._physics_bridge
        self.palm = bridge.palm_id
        self.joints = bridge.hand_qpos
        robot, pen = env.scene["robot"], env.scene["object"]
        self.pen_ids = pen.indexing.geom_ids.cpu().numpy()
        self.pen_shapes = pen.indexing.shape_ids
        self.pen = pen
        hand_ids = robot.indexing.geom_ids.cpu().numpy()
        h, p = np.meshgrid(hand_ids, self.pen_ids, indexing="ij")
        collidable = (model.geom_contype[h] & model.geom_conaffinity[p]) | (
            model.geom_contype[p] & model.geom_conaffinity[h]
        )
        self.h, self.p = h[collidable != 0], p[collidable != 0]
        if not len(self.h):
            raise ValueError("Native Dex5s model has no hand/pen collision pairs")
        self.local_rotations = Rotation.from_quat(model.geom_quat[self.pen_ids][:, [1, 2, 3, 0]]).as_matrix()
        self.radius = model.geom_rbound.copy()
        self.hand_poses = {}
        bank = getattr(env, "dex5s_pad_mesh_bank", None)
        self.hand_geoms_by_bucket = self.h[None, :]
        if bank is not None:
            pads, variants = bank
            remap = np.broadcast_to(np.arange(model.ngeom), (len(variants), model.ngeom)).copy()
            remap[:, pads] = variants
            self.hand_geoms_by_bucket = remap[:, self.h]
        self.active_hand_geoms = self.h

    def dimensions(self, env, ids):
        size = shape_field(env, self.pen, "shape_scale")[ids[:, None], self.pen_shapes]
        pos = shape_field(env, self.pen, "shape_transform")[ids[:, None], self.pen_shapes][..., :3]
        return size.cpu().numpy(), pos.cpu().numpy()

    def set_hand(self, key, q, mesh_bucket=0):
        model, data = self.model, self.data
        self.active_hand_geoms = self.hand_geoms_by_bucket[mesh_bucket]
        if key not in self.hand_poses:
            data.qpos[self.joints] = q
            mujoco.mj_kinematics(model, data)
            self.hand_poses[key] = (
                data.geom_xpos.copy(),
                data.geom_xmat.copy(),
                data.xpos[self.palm].copy(),
                data.xmat[self.palm].reshape(3, 3).copy(),
            )
        positions, matrices, self.palm_pos, self.palm_rot = self.hand_poses[key]
        data.geom_xpos[:] = positions
        data.geom_xmat[:] = matrices

    def set_pen(self, size, positions):
        self.model.geom_size[self.pen_ids] = size
        # Bounding sphere radius of the cylindrical shaft geom.
        self.radius[self.pen_ids] = np.linalg.norm(size, axis=1)
        self.pen_positions = positions

    def penetration(self, pose):
        rotation = self.palm_rot @ Rotation.from_quat(pose[3:]).as_matrix()
        pos = self.palm_pos + self.palm_rot @ pose[:3]
        data = self.data
        data.geom_xpos[self.pen_ids] = pos + self.pen_positions @ rotation.T
        data.geom_xmat[self.pen_ids] = (rotation @ self.local_rotations).reshape(-1, 9)
        hand_geoms = self.active_hand_geoms
        delta = data.geom_xpos[hand_geoms] - data.geom_xpos[self.p]
        close = (delta * delta).sum(1) <= (self.radius[hand_geoms] + self.radius[self.p]) ** 2
        return -min(
            (
                mujoco.mj_geomDistance(self.model, data, int(h), int(p), 0.01, None)
                for h, p in zip(hand_geoms[close], self.p[close], strict=True)
            ),
            default=0.0,
        )


class Dex5sStarts:
    def __init__(
        self,
        env,
        motion,
        manifest,
        measured_fraction=0.5,
        synthetic_limits=None,
        *,
        curriculum_term=None,
        initial_measured_fraction=None,
    ):
        if not 0 <= measured_fraction <= 1:
            raise ValueError("measured_fraction must be in [0, 1]")
        if initial_measured_fraction is not None and not 0 <= initial_measured_fraction <= 1:
            raise ValueError("initial_measured_fraction must be in [0, 1]")
        self.measured_fraction = measured_fraction
        self.curriculum_term = curriculum_term
        self.initial_measured_fraction = initial_measured_fraction
        payload = json.loads(Path(manifest).read_text())
        if payload["joint_names"] != list(motion.joint_names):
            raise ValueError("Start manifest joint order differs from the reference")
        digest = hashlib.sha256()
        for field in ("joint_pos", "object_pose", "link_pos"):
            digest.update(motion._frames[field].cpu().numpy().tobytes())
        digest.update(motion.group.trajectory_end.cpu().numpy().tobytes())
        if payload["reference_signature"] != digest.hexdigest():
            raise ValueError("Start manifest reference signature differs from loaded motion")
        if payload["bounds"] != [LOW.tolist(), HIGH.tolist()]:
            raise ValueError("Start manifest bounds differ from the original manifest specification")
        self.bound_synthetic = synthetic_limits is not None
        self.high = np.asarray(synthetic_limits, dtype=float) if self.bound_synthetic else HIGH
        self.low = -self.high if self.bound_synthetic else LOW
        samples = payload["train"]
        self.clip_indices = [np.flatnonzero([s["clip"] == c for s in samples]) for c in motion.clip_ids]
        if any(not len(indices) for indices in self.clip_indices):
            raise ValueError("Each reference clip requires a training start")
        self.q = np.array([s["joint_pos"] for s in samples], dtype=np.float32)
        self.pose = np.array([s["pen_pose_xyzw"] for s in samples], dtype=np.float32)
        if self.q.shape != (len(samples), len(motion.joint_names)) or self.pose.shape != (len(samples), 7):
            raise ValueError("Invalid start pose dimensions")
        if not np.isfinite(self.q).all() or not np.isfinite(self.pose).all():
            raise ValueError("Non-finite measured start")
        np.testing.assert_allclose(np.linalg.norm(self.pose[:, 3:], axis=1), 1, atol=1e-4)
        self.refs = motion._frames["object_pose"][motion._trajectory_starts].cpu().numpy()
        self.delta = np.array(
            [
                pose_delta(self.refs[motion.clip_ids.index(s["clip"])], p)
                for s, p in zip(samples, self.pose, strict=True)
            ]
        )
        self.rng = np.random.default_rng(int(env.cfg.seed) + 502)
        self.geometry = StartGeometry(env)
        self.mode = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.started = torch.zeros((3, len(self.refs)), device=env.device, dtype=torch.long)
        self.dropped = torch.zeros((3, 2, len(self.refs)), device=env.device, dtype=torch.long)
        self.attempts = self.retries = self.fallbacks = 0
        self.count = np.zeros(6, dtype=np.int64)
        self.minimum = np.full(6, np.inf)
        self.maximum = np.full(6, -np.inf)
        self.histogram = np.zeros((6, 16), dtype=np.int64)
        env.pre_reset_callbacks.append(lambda ids: self.record_drops(env, motion, ids))

    def record_drops(self, env, motion, ids):
        if not len(ids):
            return
        dropped = ids[env.termination_manager.get_term("dropped")[ids]]
        clip_count = len(self.refs)
        keys = (self.mode[dropped] * 2 + (~motion.holding_first_frame[dropped]).long()) * clip_count
        keys += motion.trajectory_ids[dropped]
        self.dropped.view(-1).scatter_add_(0, keys, torch.ones_like(keys))

    def record_distribution(self, delta):
        self.count += 1
        self.minimum = np.minimum(self.minimum, delta)
        self.maximum = np.maximum(self.maximum, delta)
        width = self.high - self.low
        fraction = np.divide(delta - self.low, width, out=np.zeros_like(delta), where=width > 0)
        bins = np.clip(np.floor(16 * fraction).astype(int), 0, 15)
        self.histogram[np.arange(6), bins] += 1

    def schedule(self, env):
        """Effective (extended_start_prob, measured_fraction, synthetic_scale) for the current step."""
        if self.curriculum_term is None:
            return 1.0, self.measured_fraction, 1.0
        progress = max(0.0, min(1.0, float(curriculum_progress(env, self.curriculum_term, 0.0))))
        extended_prob = 0.0 if progress <= 0.0 else min(1.0, progress / 0.25)
        initial = (
            self.measured_fraction if self.initial_measured_fraction is None else self.initial_measured_fraction
        )
        measured_fraction = initial + (self.measured_fraction - initial) * progress
        return extended_prob, measured_fraction, progress

    def synthetic(self, anchor, clip, size, positions, mesh_bucket=0, scale=1.0):
        geom = self.geometry
        geom.set_hand(anchor, self.q[anchor], mesh_bucket)
        geom.set_pen(size, positions)
        allowed = max(0, geom.penetration(self.pose[anchor])) + 0.002
        indices = self.clip_indices[clip]
        indices = indices[indices != anchor]
        if not len(indices):
            indices = np.flatnonzero(np.arange(len(self.q)) != anchor)
            if not len(indices):
                indices = np.array([anchor])
        low, high = self.low * scale, self.high * scale
        self.attempts += 1
        for _ in range(8):
            other = self.rng.choice(indices)
            difference = self.delta[other] - self.delta[anchor]
            difference[3] = (difference[3] + 180) % 360 - 180
            delta = self.delta[anchor] + self.rng.random() * difference
            delta[3] = (delta[3] + 180) % 360 - 180
            axis = self.rng.integers(6)
            delta[axis] = self.rng.uniform(low[axis], high[axis])
            if self.bound_synthetic:
                # Measured anchors can lie outside the new synthetic envelope.
                delta = np.clip(delta, low, high)
            candidate = shifted_pose(self.refs[clip], delta)
            if geom.penetration(candidate) <= allowed:
                self.record_distribution(delta)
                return candidate
            self.retries += 1
        self.fallbacks += 1
        return self.pose[anchor]

    def apply(self, env, motion, ids):
        self.mode[ids] = 0
        held = motion.holding_first_frame[ids]
        extended_prob, measured_fraction, synthetic_scale = self.schedule(env)
        if extended_prob <= 0.0:
            activate = torch.zeros_like(held)
        elif extended_prob >= 1.0:
            activate = held
        else:
            draw = torch.as_tensor(self.rng.random(len(ids)) < extended_prob, device=env.device, dtype=torch.bool)
            activate = held & draw
        rest = ids[~activate]
        keys = motion.trajectory_ids[rest]
        self.started[0].scatter_add_(0, keys, torch.ones_like(keys))
        measured_ids = ids[activate]
        if not len(measured_ids):
            return ids
        clips = motion.trajectory_ids[measured_ids].cpu().numpy()
        anchors = np.array([self.rng.choice(self.clip_indices[clip]) for clip in clips])
        apply_synthetic = self.rng.random(len(clips)) >= measured_fraction
        self.mode[measured_ids] = torch.as_tensor(1 + apply_synthetic, device=env.device)
        keys = self.mode[measured_ids] * len(self.refs) + motion.trajectory_ids[measured_ids]
        self.started.view(-1).scatter_add_(0, keys, torch.ones_like(keys))
        poses = self.pose[anchors].copy()
        indices = np.flatnonzero(apply_synthetic)
        if len(indices):
            synthetic_ids = measured_ids[indices.tolist()]
            dimensions, positions = self.geometry.dimensions(env, synthetic_ids)
            buckets = getattr(env, "dex5s_pad_buckets", None)
            buckets = (
                np.zeros(len(indices), dtype=int) if buckets is None else buckets[synthetic_ids].cpu().numpy()
            )
            for index, size, pos, bucket in zip(indices, dimensions, positions, buckets, strict=True):
                poses[index] = self.synthetic(
                    anchors[index], clips[index], size, pos, bucket, scale=synthetic_scale
                )
        q = torch.as_tensor(self.q[anchors], device=env.device)
        pen = torch.as_tensor(poses, device=env.device)
        wrist = motion.wrist_pose_w[measured_ids]
        pos, quat = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], pen[:, :3], pen[:, 3:])
        robot, obj = env.scene["robot"], env.scene["object"]
        qd = torch.zeros_like(q)
        velocity = q.new_zeros((len(measured_ids), 6))
        robot.write_joint_state_to_sim_index(position=q, velocity=qd, env_ids=measured_ids)
        obj.write_root_link_pose_to_sim_index(root_pose=torch.cat((pos, quat), -1), env_ids=measured_ids)
        obj.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=measured_ids)
        return rest

    def summary(self):
        return dict(
            starts=self.started.cpu().tolist(),
            drops=self.dropped.cpu().tolist(),
            start_modes=["reference", "measured", "synthetic"],
            measured_fraction=self.measured_fraction,
            drop_phases=["hold", "motion"],
            synthetic_attempts=self.attempts,
            rejected_draws=self.retries,
            fallbacks=self.fallbacks,
            axes=["x_m", "y_m", "z_m", "twist_deg", "swing_y_deg", "swing_z_deg"],
            accepted_minimum=np.where(self.count, self.minimum, np.nan).tolist() if self.count.any() else None,
            accepted_maximum=np.where(self.count, self.maximum, np.nan).tolist() if self.count.any() else None,
            histogram_bounds=[self.low.tolist(), self.high.tolist()],
            accepted_histogram=self.histogram.tolist(),
        )
