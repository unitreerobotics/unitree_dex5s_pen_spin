"""Offline reference contact annotations and shared real/imagined positive reward."""

import hashlib
import json

import numpy as np
import torch


def frame_signature(group, clip_ids):
    digest = hashlib.sha256()
    digest.update(json.dumps([list(clip_ids), float(group.frame_dt)]).encode())
    for array in (group.joint_pos, group.object_pose, group.trajectory_end):
        value = array.detach().cpu().contiguous().numpy()
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def contact_score(contact, weights):
    """Bounded positive-only reward; low confidence is not normalized to full credit."""
    return (contact * weights).sum(-1) / weights.sum(-1).clamp_min(1.0)


def axial_contact_score(
    contact,
    weights,
    hand_local,
    object_local,
    anchor_valid,
    link_pos,
    link_rot,
    object_pos,
    object_axis,
    tolerance=0.005,
    sigma=0.01,
    min_confidence=0.5,
):
    """Axial anchor alignment, gated by contact and trustworthy reference labels.

    All poses are in the same frame (world in simulation, palm in imagination).
    Rotation around the pen's +X axis and radial anchor offset are unconstrained.
    """
    anchor = link_pos + torch.matmul(link_rot, hand_local.unsqueeze(-1)).squeeze(-1)
    axial = ((anchor - object_pos.unsqueeze(-2)) * object_axis.unsqueeze(-2)).sum(-1)
    excess = ((axial - object_local[..., 0]).abs() - tolerance).clamp_min(0)
    alignment = torch.exp(-(excess / sigma).square())
    trusted = weights * anchor_valid * (weights >= min_confidence)
    return contact_score(contact * alignment, trusted)


def surface_contact_score(
    contact,
    weights,
    hand_local,
    hand_normal,
    surface_valid,
    link_pos,
    link_rot,
    object_pos,
    object_axis,
    geometry,
    tolerance=0.002,
    sigma=0.005,
    normal_sigma=0.5,
    min_confidence=0.5,
):
    """Reference hand patch near the finite shaft barrel, facing the pen axis.

    geometry is per-sample (radius, half shaft length), including startup DR.
    Only annotated barrel contacts contribute; pen roll remains unconstrained.
    """
    anchor = link_pos + (link_rot @ hand_local.unsqueeze(-1)).squeeze(-1)
    normal = (link_rot @ hand_normal.unsqueeze(-1)).squeeze(-1)
    delta = anchor - object_pos.unsqueeze(-2)
    axial = (delta * object_axis.unsqueeze(-2)).sum(-1)
    radial = delta - axial.unsqueeze(-1) * object_axis.unsqueeze(-2)
    rho = radial.norm(dim=-1).clamp_min(1e-8)
    radial_error = (rho - geometry[..., 0:1]).abs()
    end_error = (axial.abs() - geometry[..., 1:2]).clamp_min(0)
    distance = torch.stack((radial_error, end_error), -1).norm(dim=-1)
    proximity = torch.exp(-((distance - tolerance).clamp_min(0) / sigma).square())
    cosine = -(normal * radial).sum(-1) / rho
    facing = torch.exp(-((1 - cosine.clamp(-1, 1)) / normal_sigma).square())
    trusted = weights * surface_valid * (weights >= min_confidence)
    return contact_score(contact * proximity * facing, trusted)


def confidence_from_distance(distance, active, ends, threshold=0.003, penetration_limit=0.003, median_window=3):
    if not np.isfinite([threshold, penetration_limit]).all() or min(threshold, penetration_limit) <= 0:
        raise ValueError("Contact distance limits must be finite and positive")
    if median_window < 1 or median_window % 2 != 1:
        raise ValueError("median_window must be positive and odd")
    valid = (distance > -penetration_limit) & (distance < threshold) & active[None, :]
    confidence = np.clip(
        1 - np.maximum(distance, 0) / threshold - np.maximum(-distance, 0) / penetration_limit, 0, 1
    )
    confidence *= valid
    if median_window > 1:
        start = 0
        for end in ends:
            chunk = confidence[start:end].copy()
            padded = np.pad(chunk, ((median_window // 2, median_window // 2), (0, 0)), mode="edge")
            confidence[start:end] = np.median(
                np.lib.stride_tricks.sliding_window_view(padded, median_window, axis=0), axis=-1
            )
            start = end
    return (confidence * valid).astype(np.float32)


def estimate_model_distances(model, group, ids, objects, joints, palm, free, bodies, object_body, with_anchors):
    import mujoco

    pairs = [
        [
            (a, b)
            for a in slot
            for b in objects
            if (model.geom_contype[a] & model.geom_conaffinity[b])
            or (model.geom_contype[b] & model.geom_conaffinity[a])
        ]
        for slot in ids
    ]
    active = np.asarray([bool(slot) for slot in pairs])
    data = mujoco.MjData(model)
    q = group.joint_pos.cpu().numpy()
    poses = group.object_pose.cpu().numpy()
    distances = np.full((len(q), len(bodies)), 0.05, dtype=np.float32)
    endpoints = np.empty(6)
    hand_local = np.zeros((*distances.shape, 3), dtype=np.float32)
    object_local = np.zeros_like(hand_local)
    anchor_valid = np.zeros_like(distances, dtype=bool)
    hand_normal = np.zeros_like(hand_local)
    surface_valid = np.zeros_like(anchor_valid)
    for t in range(len(q)):
        data.qpos[joints] = q[t]
        mujoco.mj_kinematics(model, data)
        rotation = data.xmat[palm].reshape(3, 3)
        data.qpos[free : free + 3] = data.xpos[palm] + rotation @ poses[t, :3]
        quat = np.empty(4)
        # Reference poses are xyzw; MuJoCo quaternions are wxyz.
        mujoco.mju_mulQuat(quat, data.xquat[palm], np.roll(np.asarray(poses[t, 3:], dtype=np.float64), 1))
        data.qpos[free + 3 : free + 7] = quat
        mujoco.mj_kinematics(model, data)
        for i, slot in enumerate(pairs):
            for a, b in slot:
                endpoints.fill(np.nan)
                distance = mujoco.mj_geomDistance(model, data, a, b, 0.05, endpoints)
                if distance < distances[t, i]:
                    distances[t, i] = distance
                    valid = (
                        np.isfinite(endpoints).all()
                        and abs(np.linalg.norm(endpoints[3:] - endpoints[:3]) - abs(distance)) < 5e-4
                    )
                    anchor_valid[t, i] = valid
                    surface_valid[t, i] = False
                    hand_normal[t, i] = 0
                    if valid:
                        bid = bodies[i]
                        hand_local[t, i] = data.xmat[bid].reshape(3, 3).T @ (endpoints[:3] - data.xpos[bid])
                        object_local[t, i] = data.xmat[object_body].reshape(3, 3).T @ (
                            endpoints[3:] - data.xpos[object_body]
                        )
                        # Signed witness separation gives the outward hand contact normal,
                        # including shallow penetration. Zero-distance normals are ambiguous.
                        local = object_local[t, i]
                        barrel = (
                            b == objects[0]
                            and abs(local[0]) < model.geom_size[b, 1] - 1e-4
                            and abs(np.linalg.norm(local[1:]) - model.geom_size[b, 0]) < 5e-4
                        )
                        if barrel and abs(distance) > 1e-6:
                            normal = (endpoints[3:] - endpoints[:3]) / distance
                            norm = np.linalg.norm(normal)
                            if norm > 1e-6:
                                hand_normal[t, i] = data.xmat[bid].reshape(3, 3).T @ (normal / norm)
                                surface_valid[t, i] = True
    if with_anchors:
        return (
            distances,
            active,
            dict(
                hand_anchor=hand_local,
                object_anchor=object_local,
                anchor_valid=anchor_valid,
                hand_normal=hand_normal,
                surface_valid=surface_valid,
            ),
        )
    return distances, active
