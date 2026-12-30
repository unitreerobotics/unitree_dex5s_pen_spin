"""Standalone CPU-only Viser viewer for Dex5s pen-spin kinematic trajectories."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/pen_spin"
DEFAULT_USD = ROOT / "src/unitree_dex5s_pen_spin/assets/resources/dex5s_right/dex5s_right_hand.usd"

# Geometry and mount constants matching the Dex5s pen-spin task.
PEN_DIAMETER_M = 0.016
PEN_LENGTH_M = 0.230
PALM_BODY_NAME = "right_palm_link"
FIXED_WRIST_POS = np.array([0.0, 0.0, 0.09455411270433244], dtype=np.float64)
FIXED_WRIST_QUAT_XYZW = np.array(
    [-0.06162841443029779, -0.06162841443029779, 0.7044160165996668, 0.704416036605835],
    dtype=np.float64,
)
CLIP_WRIST_TO_PALM_QUAT_XYZW = np.array([0.5, -0.5, 0.5, 0.5], dtype=np.float64)
PALM_WORLD_ROT = Rotation.from_quat(FIXED_WRIST_QUAT_XYZW)
# Rotates the cylinder's local +Z axis onto the pen's local +X shaft axis.
PEN_X_TO_Z_QUAT_WXYZ = (2**-0.5, 0.0, 2**-0.5, 0.0)
JOINT_COUNT = 22
BROADCAST_IDLE_S = 0.5
DEFAULT_LIVE_HZ = 30.0
HUD_UPDATE_PERIOD_S = 0.25
LIVE_PEN_DIAMETER_M = 0.018
LIVE_PEN_LENGTH_M = 0.250
FLIPPED_JOINTS = frozenset()
AXIS_VECTORS = {
    "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}
# Align raw human wrist axes (+X fingers, +Y thumb, -Z palm) to Dex5s palm (+Y fingers, +X thumb, +Z palm).
RAW_WRIST_TO_PALM_ROT = Rotation.from_matrix(
    np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
)
RAW_HAND_EDGES = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm arch
    (5, 9), (9, 13), (13, 17),
)


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    axis: np.ndarray
    pos0: np.ndarray
    rot0: Rotation
    pos1: np.ndarray
    rot1_inv: Rotation
    sign: float


@dataclass(frozen=True)
class ClipData:
    name: str
    dt: float
    joint_names: tuple[str, ...]
    qpos: np.ndarray  # (T, J)
    palm_pos: np.ndarray  # (T, 3)
    palm_rot: Rotation  # length T
    pen_pos: np.ndarray  # (T, 3)
    pen_rot: Rotation  # length T
    keypoints: np.ndarray | None  # (T, K, 3)
    raw_keypoints: np.ndarray | None  # (T, 21, 3) in display world frame
    raw_pen_pos: np.ndarray | None  # (T, 3) in display world frame
    raw_pen_rot: Rotation | None  # length T in display world frame

    @property
    def num_frames(self) -> int:
        return int(self.qpos.shape[0])


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return Rotation.from_quat(np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1))


def _rot_to_wxyz(rot: Rotation) -> np.ndarray:
    xyzw = rot.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _usd_quat_to_rot(quat) -> Rotation:
    imag = quat.GetImaginary()
    return Rotation.from_quat([imag[0], imag[1], imag[2], quat.GetReal()])


def load_usd_kinematics(usd_path: Path) -> tuple[dict[str, list[JointSpec]], list[tuple[str, str, np.ndarray, np.ndarray, tuple[int, int, int]]]]:
    """Parse revolute joints and visual link meshes from the Dex5s USD asset."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise FileNotFoundError(f"Failed to open USD asset: {usd_path}")

    children: dict[str, list[JointSpec]] = {}
    meshes: list[tuple[str, str, np.ndarray, np.ndarray, tuple[int, int, int]]] = []
    xform_cache = UsdGeom.XformCache()

    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            body0_targets = joint.GetBody0Rel().GetTargets()
            body1_targets = joint.GetBody1Rel().GetTargets()
            if not body0_targets or not body1_targets:
                continue
            parent = body0_targets[0].name
            child = body1_targets[0].name
            axis_name = joint.GetAxisAttr().Get()
            name = prim.GetName()
            spec = JointSpec(
                name=name,
                parent=parent,
                child=child,
                axis=AXIS_VECTORS[axis_name],
                pos0=np.array(joint.GetLocalPos0Attr().Get(), dtype=np.float64),
                rot0=_usd_quat_to_rot(joint.GetLocalRot0Attr().Get()),
                pos1=np.array(joint.GetLocalPos1Attr().Get(), dtype=np.float64),
                rot1_inv=_usd_quat_to_rot(joint.GetLocalRot1Attr().Get()).inv(),
                sign=-1.0 if name in FLIPPED_JOINTS else 1.0,
            )
            children.setdefault(parent, []).append(spec)
        elif prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() == "Visuals":
            link_prim = prim.GetParent().GetParent()
            link_name = link_prim.GetName()
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            rel_tf = np.asarray(xform_cache.ComputeRelativeTransform(prim, link_prim)[0], dtype=np.float64)
            vertices = vertices @ rel_tf[:3, :3] + rel_tf[3, :3]
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
            color = (38, 42, 48) if "silicone" in prim.GetName().lower() else (175, 182, 192)
            meshes.append((link_name, prim.GetName(), vertices, faces, color))

    return children, meshes


def discover_clips(data_path: Path) -> tuple[list[tuple[str, Path]], float]:
    """Discover clip `.npz` files from a single file or a directory."""
    if data_path.is_file():
        return [(data_path.stem, data_path)], 0.02

    if not data_path.is_dir():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    index_path = data_path / "index.json"
    if index_path.is_file():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        dt = float(doc.get("frame_dt", 0.02))
        clips = [(row["clip_id"], data_path / row["file"]) for row in doc["clips"]]
        return clips, dt

    npz_files = sorted(data_path.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz clips found in {data_path}")
    return [(p.stem, p) for p in npz_files], 0.02


def load_clip(name: str, path: Path, dt: float, *, raw_world: bool = False) -> ClipData:
    """Load one `.npz` clip and transform it into either the upright mount frame or raw world frame."""
    with np.load(path, allow_pickle=False) as archive:
        qpos = np.asarray(archive["reference_qpos"], dtype=np.float64)
        wrist = np.asarray(archive["wrist_pose_w"], dtype=np.float64)
        pen = np.asarray(archive["object_pose_w"], dtype=np.float64)
        joint_names = tuple(str(x) for x in archive["joint_names"])
        link_pos_w = np.asarray(archive["link_pos_w"], dtype=np.float64) if "link_pos_w" in archive else None
        raw_kp_local = (
            np.asarray(archive["raw_hand_keypoints"], dtype=np.float64)
            if "raw_hand_keypoints" in archive
            else None
        )
        raw_obj_local = (
            np.asarray(archive["raw_object_pose"], dtype=np.float64)
            if "raw_object_pose" in archive
            else None
        )

    clip_palm_pos = wrist[:, :3]
    clip_palm_rot = _quat_wxyz_to_rot(wrist[:, 3:]) * Rotation.from_quat(CLIP_WRIST_TO_PALM_QUAT_XYZW)
    clip_pen_pos = pen[:, :3]
    clip_pen_rot = _quat_wxyz_to_rot(pen[:, 3:])

    def _transform_raw(target_palm_pos: np.ndarray, target_palm_rot: Rotation):
        raw_kp_w = None
        raw_pen_pos_w = None
        raw_pen_rot_w = None
        # Map raw wrist frame -> Dex5s palm frame -> display world frame.
        raw_to_world = target_palm_rot * RAW_WRIST_TO_PALM_ROT
        if raw_kp_local is not None:
            r_mat = raw_to_world.as_matrix()  # (T, 3, 3)
            raw_kp_w = target_palm_pos[:, None, :] + np.einsum("tij,tkj->tki", r_mat, raw_kp_local)
        if raw_obj_local is not None:
            raw_pen_pos_w = target_palm_pos + raw_to_world.apply(raw_obj_local[:, :3])
            raw_pen_rot_w = raw_to_world * _quat_wxyz_to_rot(raw_obj_local[:, 3:])
        return raw_kp_w, raw_pen_pos_w, raw_pen_rot_w

    if raw_world:
        raw_kp_w, raw_pen_pos_w, raw_pen_rot_w = _transform_raw(clip_palm_pos, clip_palm_rot)
        return ClipData(
            name=name,
            dt=dt,
            joint_names=joint_names,
            qpos=qpos,
            palm_pos=clip_palm_pos,
            palm_rot=clip_palm_rot,
            pen_pos=clip_pen_pos,
            pen_rot=clip_pen_rot,
            keypoints=link_pos_w,
            raw_keypoints=raw_kp_w,
            raw_pen_pos=raw_pen_pos_w,
            raw_pen_rot=raw_pen_rot_w,
        )

    # Express pen and keypoints in palm frame, then mount palm at FIXED_WRIST_POSE_W.
    clip_palm_rot_inv = clip_palm_rot.inv()
    pen_pos_palm = clip_palm_rot_inv.apply(clip_pen_pos - clip_palm_pos)
    pen_rot_palm = clip_palm_rot_inv * clip_pen_rot

    mount_rot = Rotation.from_quat(FIXED_WRIST_QUAT_XYZW)
    mount_pos = np.broadcast_to(FIXED_WRIST_POS, (len(qpos), 3)).copy()
    mount_rot_seq = Rotation.from_quat(np.tile(mount_rot.as_quat(), (len(qpos), 1)))

    pen_pos_w = FIXED_WRIST_POS + mount_rot.apply(pen_pos_palm)
    pen_rot_w = mount_rot * pen_rot_palm

    keypoints_w = None
    if link_pos_w is not None:
        # link_pos_w has shape (T, K, 3)
        delta = link_pos_w - clip_palm_pos[:, None, :]
        # Apply per-frame inverse palm rotation then fixed mount rotation.
        r_total = (mount_rot * clip_palm_rot_inv).as_matrix()  # (T, 3, 3)
        keypoints_w = FIXED_WRIST_POS[None, None, :] + np.einsum("tij,tkj->tki", r_total, delta)

    raw_kp_w, raw_pen_pos_w, raw_pen_rot_w = _transform_raw(mount_pos, mount_rot_seq)

    return ClipData(
        name=name,
        dt=dt,
        joint_names=joint_names,
        qpos=qpos,
        palm_pos=mount_pos,
        palm_rot=mount_rot_seq,
        pen_pos=pen_pos_w,
        pen_rot=pen_rot_w,
        keypoints=keypoints_w,
        raw_keypoints=raw_kp_w,
        raw_pen_pos=raw_pen_pos_w,
        raw_pen_rot=raw_pen_rot_w,
    )


def forward_kinematics(
    children: dict[str, list[JointSpec]],
    qpos: np.ndarray,
    joint_index: dict[str, int],
    palm_pos: np.ndarray,
    palm_rot: Rotation,
) -> dict[str, tuple[np.ndarray, Rotation]]:
    """Compute world-frame poses for every hand link via BFS from the palm."""
    poses: dict[str, tuple[np.ndarray, Rotation]] = {PALM_BODY_NAME: (palm_pos, palm_rot)}
    queue = [PALM_BODY_NAME]
    while queue:
        parent = queue.pop(0)
        parent_pos, parent_rot = poses[parent]
        for spec in children.get(parent, ()):
            angle = spec.sign * float(qpos[joint_index[spec.name]])
            rot_q = Rotation.from_rotvec(spec.axis * angle)
            rot_rel = spec.rot0 * rot_q * spec.rot1_inv
            pos_rel = spec.pos0 - rot_rel.apply(spec.pos1)
            poses[spec.child] = (parent_pos + parent_rot.apply(pos_rel), parent_rot * rot_rel)
            queue.append(spec.child)
    return poses


def resolve_clip_name(clip_names, requested):
    """Resolve a clip ID by exact name or by basename (e.g. ``clip_002``)."""
    names = [str(name) for name in clip_names]
    if not names:
        raise ValueError("No clips available")
    if requested is None:
        return names[0]
    if not isinstance(requested, str) or not requested.strip():
        raise ValueError("Clip name must be a non-empty string")
    if requested in names:
        return requested
    wanted = requested.rstrip("/").split("/")[-1]
    matches = [name for name in names if name.rstrip("/").split("/")[-1] == wanted]
    if not matches:
        raise ValueError(f"Unknown clip {requested!r}. Available: {', '.join(names)}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous clip {requested!r}. Matches: {', '.join(matches)}")
    return matches[0]


def _finite_vector(values, length, name):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric vector of length {length}") from exc
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {length}")
    return array.copy()


def _finite_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite number")
    return scalar


def _normalized_quaternion_wxyz(values, name="quaternion"):
    quat = _finite_vector(values, 4, name)
    norm = float(np.linalg.norm(quat))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError(f"{name} must be nonzero")
    return quat / norm


def palm_pose_wxyz_to_world(pen_pose_palm_wxyz, palm_pos_w, palm_rot_w):
    """Transform a palm-frame pen pose ``[x,y,z,qw,qx,qy,qz]`` into world coordinates.

    The pen frame uses local +X as the shaft axis; the returned rotation maps
    the pen frame directly onto world coordinates.
    """
    pose = _finite_vector(pen_pose_palm_wxyz, 7, "pen_pose_palm_wxyz")
    palm_pos = _finite_vector(palm_pos_w, 3, "palm_pos_w")
    if not isinstance(palm_rot_w, Rotation):
        raise ValueError("palm_rot_w must be a scipy Rotation")
    quat = _normalized_quaternion_wxyz(pose[3:], "pen_pose_palm_wxyz quaternion")
    position_w = palm_pos + palm_rot_w.apply(pose[:3])
    rotation_w = palm_rot_w * _quat_wxyz_to_rot(quat)
    return position_w, rotation_w


def pen_shaft_axis_world(rotation_w):
    """Return the world-frame pen shaft axis (pen local +X)."""
    return np.asarray(rotation_w.apply(np.array([1.0, 0.0, 0.0])), dtype=np.float64)


@dataclass(frozen=True)
class PosePacket:
    position: np.ndarray
    quaternion_wxyz: np.ndarray
    timestamp: float

    @property
    def pose_wxyz(self) -> np.ndarray:
        return np.concatenate((self.position, self.quaternion_wxyz))


@dataclass(frozen=True)
class FrameBroadcast:
    clip: str
    phase: str
    frame: int
    timestamp: float
    q: np.ndarray | None = None


def _decode_json_message(raw_msg):
    if isinstance(raw_msg, dict):
        return raw_msg
    if isinstance(raw_msg, (bytes, bytearray, memoryview)):
        try:
            text = bytes(raw_msg).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 message: {exc}") from exc
    elif isinstance(raw_msg, str):
        text = raw_msg
    else:
        raise ValueError("Message must be JSON text or a mapping")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON message: {exc}") from exc


def is_inactive_pose_packet(raw_msg) -> bool:
    """Return True only for a valid palm_link packet explicitly marked invalid."""
    try:
        msg = _decode_json_message(raw_msg)
    except ValueError:
        return False
    return (
        isinstance(msg, dict)
        and msg.get("frame") == "palm_link"
        and msg.get("valid") is False
    )


def parse_pose_packet(raw_msg):
    """Validate a palm-frame FP5D pen pose packet.

    Accepts the native ``pose=[x,y,z,qw,qx,qy,qz]`` packet with
    ``quat_order="wxyz"`` as well as the legacy ``quaternion_order`` and
    ``pen={"position", "quaternion"}`` layout.
    """
    msg = _decode_json_message(raw_msg)
    if not isinstance(msg, dict):
        raise ValueError("Pose packet must be a JSON object")
    if msg.get("frame") != "palm_link":
        raise ValueError("Expected pose frame 'palm_link'")
    quat_order = msg.get("quat_order", msg.get("quaternion_order"))
    if quat_order != "wxyz":
        raise ValueError("Expected quaternion order 'wxyz'")
    if "valid" in msg and msg.get("valid") is not True:
        raise ValueError("Pose packet is marked invalid")
    if "pose" in msg:
        pose = _finite_vector(msg["pose"], 7, "pose")
        position = pose[:3]
        quaternion_wxyz = _normalized_quaternion_wxyz(pose[3:], "pose quaternion")
    elif isinstance(msg.get("pen"), dict):
        pen = msg["pen"]
        position = _finite_vector(pen.get("position"), 3, "pen.position")
        quaternion_wxyz = _normalized_quaternion_wxyz(
            pen.get("quaternion"), "pen.quaternion"
        )
    else:
        raise ValueError("Pose packet requires 'pose' or 'pen'")
    if "timestamp" not in msg:
        raise ValueError("Pose packet requires 'timestamp'")
    timestamp = _finite_scalar(msg["timestamp"], "timestamp")
    return PosePacket(
        position=position,
        quaternion_wxyz=quaternion_wxyz,
        timestamp=timestamp,
    )


def parse_frame_broadcast(raw_msg, clip_names):
    """Validate a deploy frame broadcast and resolve its clip ID."""
    msg = _decode_json_message(raw_msg)
    if not isinstance(msg, dict):
        raise ValueError("Frame broadcast must be a JSON object")
    clip_raw = msg.get("clip")
    if not isinstance(clip_raw, str) or not clip_raw:
        raise ValueError("Frame broadcast requires a non-empty 'clip'")
    clip = resolve_clip_name(clip_names, clip_raw)
    phase = msg.get("phase", "")
    if phase is None:
        phase = ""
    if not isinstance(phase, str):
        raise ValueError("Frame broadcast 'phase' must be a string")
    frame_raw = msg.get("frame")
    if (
        isinstance(frame_raw, bool)
        or not isinstance(frame_raw, (int, float, np.integer, np.floating))
        or not math.isfinite(float(frame_raw))
        or int(frame_raw) != float(frame_raw)
        or int(frame_raw) < 0
    ):
        raise ValueError("Frame broadcast 'frame' must be a non-negative integer")
    frame = int(frame_raw)
    if "timestamp" not in msg:
        raise ValueError("Frame broadcast requires 'timestamp'")
    timestamp = _finite_scalar(msg["timestamp"], "timestamp")
    q = None
    if msg.get("q") is not None:
        try:
            q = np.asarray(msg["q"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Frame broadcast 'q' must be numeric") from exc
        if q.shape != (JOINT_COUNT,) or not np.isfinite(q).all():
            raise ValueError(
                f"Frame broadcast 'q' must contain {JOINT_COUNT} finite joint angles"
            )
        q = q.copy()
    return FrameBroadcast(clip=clip, phase=phase, frame=frame, timestamp=timestamp, q=q)


def reorder_joint_q(q_live, source_names, target_names):
    """Reorder joint angles from ``source_names`` into ``target_names`` order."""
    values = np.asarray(q_live, dtype=np.float64)
    source = tuple(str(name) for name in source_names)
    target = tuple(str(name) for name in target_names)
    if values.shape != (len(source),) or not np.isfinite(values).all():
        raise ValueError(f"Expected {len(source)} finite joint angles")
    if set(source) != set(target) or len(source) != len(target):
        raise ValueError("Joint name sets do not match")
    if source == target:
        return values.copy()
    index = {name: i for i, name in enumerate(source)}
    return np.asarray([values[index[name]] for name in target], dtype=np.float64)


class LiveMirrorState:
    """Protocol state for the real-time mirror: clip following, pose age, hand priority."""

    def __init__(
        self,
        clip_names,
        *,
        pose_max_age=0.50,
        hand_timeout_s=0.50,
        broadcast_idle_s=BROADCAST_IDLE_S,
        initial_clip=None,
    ):
        names = [str(name) for name in clip_names]
        if not names:
            raise ValueError("No clips available")
        if not math.isfinite(pose_max_age) or pose_max_age <= 0.0:
            raise ValueError("pose_max_age must be finite and positive")
        if not math.isfinite(hand_timeout_s) or hand_timeout_s <= 0.0:
            raise ValueError("hand_timeout_s must be finite and positive")
        if not math.isfinite(broadcast_idle_s) or broadcast_idle_s <= 0.0:
            raise ValueError("broadcast_idle_s must be finite and positive")
        self.clip_names = tuple(names)
        self.pose_max_age = float(pose_max_age)
        self.hand_timeout_s = float(hand_timeout_s)
        self.broadcast_idle_s = float(broadcast_idle_s)
        self.active_clip = resolve_clip_name(self.clip_names, initial_clip)
        self.frame = 0
        self.phase = ""
        self._broadcast_received = -math.inf
        self._broadcast_timestamp = None
        self._broadcast_q = None
        self._broadcast_q_received = -math.inf
        self._dds_q = None
        self._dds_received = -math.inf
        self._pose_position = None
        self._pose_quaternion_wxyz = None
        self._pose_received = -math.inf
        self._pose_timestamp = None

    def apply_broadcast(self, broadcast: FrameBroadcast, now_mono: float) -> None:
        if not isinstance(broadcast, FrameBroadcast):
            raise ValueError("broadcast must be a FrameBroadcast")
        if broadcast.clip not in self.clip_names:
            raise ValueError(f"Unknown clip {broadcast.clip!r}")
        now = _finite_scalar(now_mono, "now_mono")
        self.active_clip = broadcast.clip
        self.frame = int(broadcast.frame)
        self.phase = broadcast.phase
        self._broadcast_received = now
        self._broadcast_timestamp = float(broadcast.timestamp)
        if broadcast.q is not None:
            q = np.asarray(broadcast.q, dtype=np.float64)
            if q.shape != (JOINT_COUNT,) or not np.isfinite(q).all():
                raise ValueError(
                    f"Broadcast q must contain {JOINT_COUNT} finite joint angles"
                )
            self._broadcast_q = q.copy()
            self._broadcast_q_received = now
        else:
            self._broadcast_q = None
            self._broadcast_q_received = -math.inf

    def apply_pose(self, packet: PosePacket, now_mono: float) -> None:
        if not isinstance(packet, PosePacket):
            raise ValueError("packet must be a PosePacket")
        now = _finite_scalar(now_mono, "now_mono")
        position = _finite_vector(packet.position, 3, "packet.position")
        quaternion = _normalized_quaternion_wxyz(
            packet.quaternion_wxyz, "packet.quaternion_wxyz"
        )
        self._pose_position = position
        self._pose_quaternion_wxyz = quaternion
        self._pose_received = now
        self._pose_timestamp = float(packet.timestamp)

    def apply_dds_q(self, q, now_mono: float) -> None:
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (JOINT_COUNT,) or not np.isfinite(values).all():
            raise ValueError(
                f"DDS q must contain {JOINT_COUNT} finite joint angles"
            )
        self._dds_q = values.copy()
        self._dds_received = _finite_scalar(now_mono, "now_mono")

    def pose_age_s(self, now_mono: float) -> float:
        if self._pose_position is None:
            return math.inf
        now = _finite_scalar(now_mono, "now_mono")
        return max(0.0, now - self._pose_received)

    def pose_fresh(self, now_mono: float) -> bool:
        return self._pose_position is not None and self.pose_age_s(now_mono) <= self.pose_max_age

    def pose_wxyz(self, now_mono: float):
        if not self.pose_fresh(now_mono):
            return None
        return np.concatenate((self._pose_position, self._pose_quaternion_wxyz))

    @property
    def pose_timestamp(self):
        return self._pose_timestamp

    def hand_q(self, now_mono: float):
        now = _finite_scalar(now_mono, "now_mono")
        if (
            self._dds_q is not None
            and now - self._dds_received <= self.hand_timeout_s
        ):
            return "DDS", self._dds_q.copy()
        if (
            self._broadcast_q is not None
            and now - self._broadcast_q_received <= self.hand_timeout_s
        ):
            return "broadcast", self._broadcast_q.copy()
        return "idle", None

    def hand_source(self, now_mono: float) -> str:
        return self.hand_q(now_mono)[0]

    def broadcast_idle(self, now_mono: float) -> bool:
        now = _finite_scalar(now_mono, "now_mono")
        return now - self._broadcast_received > self.broadcast_idle_s

    def manual_select_clip(self, name, now_mono: float) -> bool:
        resolved = resolve_clip_name(self.clip_names, name)
        if not self.broadcast_idle(now_mono):
            return False
        self.active_clip = resolved
        self.frame = 0
        return True

    def ghost_clip_frame(self):
        return self.active_clip, self.frame

    def hud_text(self, now_mono: float) -> str:
        if self._pose_position is None:
            age_text = "n/a"
        else:
            age = self.pose_age_s(now_mono)
            stale = " (stale)" if age > self.pose_max_age else ""
            age_text = f"{age * 1000.0:.0f} ms{stale}"
        source = self.hand_source(now_mono)
        return "\n".join(
            (
                f"clip: {self.active_clip}",
                f"phase: {self.phase or '-'}",
                f"frame: {self.frame}",
                f"pose age: {age_text}",
                f"hand source: {source}",
            )
        )


@dataclass(frozen=True)
class LiveRenderDiff:
    update_ghost_hand_pose: bool = False
    update_ghost_hand_visible: bool = False
    update_ghost_pen_pose: bool = False
    update_ghost_pen_visible: bool = False
    update_hand_pose: bool = False
    update_live_pen_pose: bool = False
    update_live_pen_visible: bool = False
    update_hud: bool = False

    @property
    def needs_scene_update(self) -> bool:
        return (
            self.update_ghost_hand_pose
            or self.update_ghost_hand_visible
            or self.update_ghost_pen_pose
            or self.update_ghost_pen_visible
            or self.update_hand_pose
            or self.update_live_pen_pose
            or self.update_live_pen_visible
        )


class LiveRenderTracker:
    """Track live render inputs and report only the layers that changed."""

    def __init__(self, hud_update_period_s: float = HUD_UPDATE_PERIOD_S):
        self.hud_update_period_s = float(hud_update_period_s)
        self._first = True
        self._ghost_hand_key = None
        self._ghost_hand_visible = None
        self._ghost_pen_key = None
        self._ghost_pen_visible = None
        self._hand_key = None
        self._live_pen_pose = None
        self._live_pen_present = None
        self._hud_structural = None
        self._last_hud_update = -math.inf
        self._last_hud_text = None

    def update(
        self,
        now_mono: float,
        *,
        show_ghost_hand: bool,
        show_ghost_pen: bool,
        active_clip: str,
        frame: int,
        q_hand: np.ndarray,
        pose_wxyz: np.ndarray | None,
        phase: str,
        hand_source: str,
        pose_presence_state: str,
        hud_text: str,
    ) -> LiveRenderDiff:
        ghost_key = (active_clip, frame)
        update_ghost_hand_pose = show_ghost_hand and ghost_key != self._ghost_hand_key
        update_ghost_hand_visible = (
            self._first or show_ghost_hand != self._ghost_hand_visible
        )
        update_ghost_pen_pose = show_ghost_pen and ghost_key != self._ghost_pen_key
        update_ghost_pen_visible = (
            self._first or show_ghost_pen != self._ghost_pen_visible
        )

        hand_key = (active_clip, q_hand.tobytes())
        update_hand_pose = self._first or hand_key != self._hand_key

        pose_present = pose_wxyz is not None
        update_live_pen_visible = self._first or pose_present != self._live_pen_present
        update_live_pen_pose = pose_present and (
            self._live_pen_pose is None
            or not np.array_equal(pose_wxyz, self._live_pen_pose)
        )

        hud_structural = (
            active_clip,
            phase,
            frame,
            hand_source,
            pose_presence_state,
        )
        update_hud = (
            self._first
            or hud_structural != self._hud_structural
            or (
                now_mono - self._last_hud_update >= self.hud_update_period_s
                and hud_text != self._last_hud_text
            )
        )

        if update_ghost_hand_pose:
            self._ghost_hand_key = ghost_key
        self._ghost_hand_visible = show_ghost_hand
        if update_ghost_pen_pose:
            self._ghost_pen_key = ghost_key
        self._ghost_pen_visible = show_ghost_pen
        if update_hand_pose:
            self._hand_key = hand_key
        if update_live_pen_pose:
            self._live_pen_pose = np.array(pose_wxyz, copy=True)
        self._live_pen_present = pose_present
        if update_hud:
            self._hud_structural = hud_structural
            self._last_hud_update = now_mono
            self._last_hud_text = hud_text
        self._first = False

        return LiveRenderDiff(
            update_ghost_hand_pose=update_ghost_hand_pose,
            update_ghost_hand_visible=update_ghost_hand_visible,
            update_ghost_pen_pose=update_ghost_pen_pose,
            update_ghost_pen_visible=update_ghost_pen_visible,
            update_hand_pose=update_hand_pose,
            update_live_pen_pose=update_live_pen_pose,
            update_live_pen_visible=update_live_pen_visible,
            update_hud=update_hud,
        )


def create_pen_mesh(
    scene: viser.SceneApi,
    path: str,
    *,
    diameter_m: float = PEN_DIAMETER_M,
    length_m: float = PEN_LENGTH_M,
    shaft_color: tuple[int, int, int] = (242, 240, 211),
    opacity: float = 1.0,
    bands: bool = True,
    band_colors=((-1, (27, 116, 235)), (1, (255, 108, 35))),
):
    """Create the cylindrical pen geometry aligned with local X, matching viewer.py.

    Returns the pen frame handle and the geometry handles so callers can toggle
    visibility.
    """
    frame = scene.add_frame(path, show_axes=False)
    radius = diameter_m / 2
    handles = [
        scene.add_cylinder(
            f"{path}/shaft",
            radius=radius,
            height=length_m,
            color=shaft_color,
            opacity=opacity,
            wxyz=PEN_X_TO_Z_QUAT_WXYZ,
        )
    ]
    if bands:
        band = min(0.012, length_m / 4.0)
        for sign, color in band_colors:
            handles.append(
                scene.add_cylinder(
                    f"{path}/band_{sign}",
                    radius=radius + 0.0003,
                    height=band,
                    color=color,
                    opacity=opacity,
                    position=(sign * (length_m / 2 - band / 2), 0.0, 0.0),
                    wxyz=PEN_X_TO_Z_QUAT_WXYZ,
                )
            )
    return frame, tuple(handles)


def add_pen_mesh(
    scene: viser.SceneApi,
    path: str,
    *,
    diameter_m: float = PEN_DIAMETER_M,
    length_m: float = PEN_LENGTH_M,
    shaft_color: tuple[int, int, int] = (242, 240, 211),
    opacity: float = 1.0,
    bands: bool = True,
) -> viser.FrameHandle:
    """Create the cylindrical pen geometry and return its frame handle."""
    frame, _ = create_pen_mesh(
        scene,
        path,
        diameter_m=diameter_m,
        length_m=length_m,
        shaft_color=shaft_color,
        opacity=opacity,
        bands=bands,
    )
    return frame


def run_live(args, parser, clip_names, clips, children, meshes) -> None:
    """Run the real-time Viser mirror driven by live pose and frame streams."""
    try:
        import zmq
    except ImportError:
        parser.error("--live requires the pyzmq package")
    try:
        import viser
    except ImportError:
        parser.error("--live requires the viser package")

    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

    dex_order = tuple(DEX5S_JOINT_ORDER)
    hand_timeout_s = 0.5
    try:
        state = LiveMirrorState(
            clip_names,
            pose_max_age=args.pose_max_age,
            hand_timeout_s=hand_timeout_s,
            broadcast_idle_s=BROADCAST_IDLE_S,
            initial_clip=args.clip,
        )
    except ValueError as exc:
        parser.error(str(exc))

    pen_diameter_m = float(args.pen_diameter_mm) / 1000.0
    pen_length_m = float(args.pen_length_mm) / 1000.0
    joint_indices = {
        name: {joint: i for i, joint in enumerate(clip.joint_names)}
        for name, clip in clips.items()
    }

    context = zmq.Context.instance()

    def _open_subscriber(endpoint):
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.setsockopt(zmq.LINGER, 0)
        socket.subscribe(b"")
        try:
            socket.connect(endpoint)
        except zmq.ZMQError:
            socket.close(linger=0)
            raise
        return socket

    pose_socket = None
    frame_socket = None
    try:
        if not args.no_pen:
            pose_socket = _open_subscriber(args.pose_endpoint)
        frame_socket = _open_subscriber(args.frame_endpoint)
    except BaseException:
        for socket in (pose_socket, frame_socket):
            if socket is not None:
                socket.close(linger=0)
        raise

    hand = None
    if args.dds_interface and not args.no_hand:
        try:
            from unitree_dex5s_pen_spin.deploy.hand import Dex5sDdsHand, HandFault

            hand = Dex5sDdsHand(
                interface=args.dds_interface,
                domain_id=args.domain_id,
                sdk_path=args.sdk_path,
                state_timeout_s=max(0.5, float(args.pose_max_age)),
                read_only=True,
            )
            hand.connect(startup_timeout=2.0)
            print(
                f"Passive DDS state: interface={args.dds_interface} domain={args.domain_id}",
                flush=True,
            )
        except Exception as exc:
            if hand is not None:
                try:
                    hand.close()
                except Exception:
                    pass
            parser.error(
                f"Failed to connect passive DDS on {args.dds_interface}: {exc}"
            )

    server = viser.ViserServer(
        host=args.host, port=args.port, label="Dex5s Live Mirror"
    )
    try:
        server.scene.set_up_direction("+z")
        server.scene.add_grid(
            "/grid", width=0.8, height=0.8, cell_size=0.05, position=(0.0, 0.0, 0.0)
        )

        hand_frames = {}
        for link_name, mesh_name, vertices, faces, color in meshes:
            if link_name not in hand_frames:
                hand_frames[link_name] = server.scene.add_frame(
                    f"/live/hand/{link_name}", show_axes=False
                )
            server.scene.add_mesh_simple(
                f"/live/hand/{link_name}/{mesh_name}",
                vertices=vertices,
                faces=faces,
                color=color,
            )

        ghost_frames = {}
        ghost_mesh_handles = {}
        for link_name, mesh_name, vertices, faces, _ in meshes:
            if link_name not in ghost_frames:
                ghost_frames[link_name] = server.scene.add_frame(
                    f"/live/ghost_hand/{link_name}", show_axes=False
                )
                ghost_mesh_handles[link_name] = []
            ghost_mesh_handles[link_name].append(
                server.scene.add_mesh_simple(
                    f"/live/ghost_hand/{link_name}/{mesh_name}",
                    vertices=vertices,
                    faces=faces,
                    color=(64, 214, 128),
                    opacity=0.28,
                )
            )

        live_pen_frame, live_pen_handles = create_pen_mesh(
            server.scene,
            "/live/pen",
            diameter_m=pen_diameter_m,
            length_m=pen_length_m,
            shaft_color=(242, 240, 211),
            opacity=1.0,
            band_colors=((1, (27, 116, 235)), (-1, (255, 108, 35))),
        )
        live_pen_frame.visible = False
        for handle in live_pen_handles:
            handle.visible = False

        ghost_pen_frame, ghost_pen_handles = create_pen_mesh(
            server.scene,
            "/live/ghost_pen",
            diameter_m=pen_diameter_m,
            length_m=pen_length_m,
            shaft_color=(56, 189, 248),
            opacity=0.35,
            bands=False,
        )

        clip_dropdown = server.gui.add_dropdown(
            "Reference clip", options=clip_names, initial_value=state.active_clip
        )
        show_ghost_hand_cb = server.gui.add_checkbox(
            "Show ghost hand", initial_value=True
        )
        show_ghost_pen_cb = server.gui.add_checkbox(
            "Show ghost pen", initial_value=True
        )
        status_text = server.gui.add_text(
            "Live status", initial_value="", multiline=True, disabled=True
        )

        state_lock = Lock()
        updating_ui = False
        warned = set()

        def _warn_once(key, message):
            if key not in warned:
                warned.add(key)
                print(message, flush=True)

        @clip_dropdown.on_update
        def _on_clip_change(_) -> None:
            nonlocal updating_ui
            if updating_ui:
                return
            with state_lock:
                accepted = state.manual_select_clip(
                    clip_dropdown.value, time.monotonic()
                )
                active = state.active_clip
            if not accepted:
                updating_ui = True
                try:
                    clip_dropdown.value = active
                finally:
                    updating_ui = False

        tracker = LiveRenderTracker()

        def render(now_mono: float) -> None:
            nonlocal updating_ui
            active_name = state.active_clip
            clip = clips[active_name]
            clip_index = joint_indices[active_name]
            frame_idx = min(max(int(state.frame), 0), clip.num_frames - 1)
            show_ghost_hand = bool(show_ghost_hand_cb.value)
            show_ghost_pen = bool(show_ghost_pen_cb.value)

            hand_source, q_live = state.hand_q(now_mono)
            if q_live is not None:
                q_hand = reorder_joint_q(q_live, dex_order, clip.joint_names)
            else:
                q_hand = clip.qpos[0]

            pose_wxyz = state.pose_wxyz(now_mono)
            pose_age = state.pose_age_s(now_mono)
            if math.isinf(pose_age):
                pose_presence_state = "none"
            elif pose_wxyz is not None:
                pose_presence_state = "fresh"
            else:
                pose_presence_state = "stale"

            hud_text = state.hud_text(now_mono)
            diff = tracker.update(
                now_mono,
                show_ghost_hand=show_ghost_hand,
                show_ghost_pen=show_ghost_pen,
                active_clip=active_name,
                frame=frame_idx,
                q_hand=q_hand,
                pose_wxyz=pose_wxyz,
                phase=state.phase,
                hand_source=hand_source,
                pose_presence_state=pose_presence_state,
                hud_text=hud_text,
            )

            if diff.needs_scene_update:
                with server.atomic():
                    if diff.update_ghost_hand_pose:
                        ghost_poses = forward_kinematics(
                            children,
                            clip.qpos[frame_idx],
                            clip_index,
                            clip.palm_pos[frame_idx],
                            clip.palm_rot[frame_idx],
                        )
                        for name, handle in ghost_frames.items():
                            if name in ghost_poses:
                                pos, rot = ghost_poses[name]
                                handle.position = pos
                                handle.wxyz = _rot_to_wxyz(rot)
                    if diff.update_ghost_hand_visible:
                        for handles in ghost_mesh_handles.values():
                            for handle in handles:
                                handle.visible = show_ghost_hand

                    if diff.update_ghost_pen_pose:
                        ghost_pen_frame.position = clip.pen_pos[frame_idx]
                        ghost_pen_frame.wxyz = _rot_to_wxyz(clip.pen_rot[frame_idx])
                    if diff.update_ghost_pen_visible:
                        ghost_pen_frame.visible = show_ghost_pen
                        for handle in ghost_pen_handles:
                            handle.visible = show_ghost_pen

                    if diff.update_hand_pose:
                        hand_poses = forward_kinematics(
                            children,
                            q_hand,
                            clip_index,
                            FIXED_WRIST_POS,
                            PALM_WORLD_ROT,
                        )
                        for name, handle in hand_frames.items():
                            if name in hand_poses:
                                pos, rot = hand_poses[name]
                                handle.position = pos
                                handle.wxyz = _rot_to_wxyz(rot)

                    if diff.update_live_pen_pose:
                        pen_pos, pen_rot = palm_pose_wxyz_to_world(
                            pose_wxyz, FIXED_WRIST_POS, PALM_WORLD_ROT
                        )
                        live_pen_frame.position = pen_pos
                        live_pen_frame.wxyz = _rot_to_wxyz(pen_rot)
                    if diff.update_live_pen_visible:
                        live_pen_frame.visible = pose_wxyz is not None
                        for handle in live_pen_handles:
                            handle.visible = pose_wxyz is not None

            if diff.update_hud:
                status_text.value = hud_text
            if clip_dropdown.value != active_name:
                updating_ui = True
                try:
                    clip_dropdown.value = active_name
                finally:
                    updating_ui = False

        center = FIXED_WRIST_POS + np.array([0.0, 0.0, 0.08])

        @server.on_client_connect
        def _orient_camera(client: viser.ClientHandle) -> None:
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = tuple(center + np.array([0.35, -0.32, 0.32]))
            client.camera.look_at = tuple(center)

        with state_lock:
            render(time.monotonic())
        print(f"Live mirror ready with {len(clips)} clip(s) from {args.data}.", flush=True)
        print(f"Open http://{args.host}:{server.get_port()} in a browser.", flush=True)

        period = 1.0 / float(args.hz)
        try:
            while True:
                cycle_start = time.monotonic()
                now = cycle_start
                hand_failed = False
                with state_lock:
                    if pose_socket is not None:
                        while True:
                            try:
                                raw = pose_socket.recv(flags=zmq.NOBLOCK)
                            except zmq.Again:
                                break
                            if is_inactive_pose_packet(raw):
                                continue
                            try:
                                packet = parse_pose_packet(raw)
                            except ValueError as exc:
                                _warn_once(
                                    "pose", f"Ignoring invalid pose packet: {exc}"
                                )
                                continue
                            state.apply_pose(packet, now)

                    while True:
                        try:
                            raw = frame_socket.recv(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        try:
                            broadcast = parse_frame_broadcast(raw, clip_names)
                        except ValueError as exc:
                            _warn_once(
                                "frame", f"Ignoring invalid frame broadcast: {exc}"
                            )
                            continue
                        state.apply_broadcast(broadcast, now)

                    if hand is not None:
                        try:
                            hand_state = hand.read_fresh(timeout=0.0)
                            state.apply_dds_q(hand_state.q, now)
                        except (HandFault, RuntimeError) as exc:
                            print(f"Passive DDS read stopped: {exc}", flush=True)
                            hand_failed = True

                    render(now)

                if hand_failed:
                    break
                elapsed = time.monotonic() - cycle_start
                time.sleep(max(0.001, period - elapsed))
        finally:
            if hand is not None:
                try:
                    hand.close()
                except Exception:
                    pass
            for socket in (pose_socket, frame_socket):
                if socket is not None:
                    socket.close(linger=0)
    finally:
        server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to a clip directory (default: data/pen_spin) or a single .npz file.",
    )
    parser.add_argument("--clip", type=str, default=None, help="Initial clip name (e.g. clip_001).")
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD, help="Path to Dex5s USD model.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Viser bind host.")
    parser.add_argument("--port", type=int, default=8080, help="Viser port (default: 8080).")
    parser.add_argument(
        "--raw-world",
        action="store_true",
        help="Display in raw clip world coordinates instead of the upright fixed wrist mount.",
    )
    parser.add_argument(
        "--keypoints",
        action="store_true",
        help="Show the 21 link_pos_w reference keypoints on startup.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Show raw human hand skeleton (raw_hand_keypoints) and raw pen (raw_object_pose) on startup.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable real-time mirror mode using live pose/frame streams.",
    )
    parser.add_argument(
        "--pose-endpoint",
        type=str,
        default="tcp://127.0.0.1:5565",
        help="FP5D palm-frame pen pose ZMQ endpoint (default: tcp://127.0.0.1:5565).",
    )
    parser.add_argument(
        "--pose-max-age",
        type=float,
        default=0.50,
        help="Hide the live pen when its pose is older than this many seconds (default: 0.50).",
    )
    parser.add_argument(
        "--frame-endpoint",
        type=str,
        default="tcp://127.0.0.1:5566",
        help="deploy.py frame broadcast ZMQ endpoint (default: tcp://127.0.0.1:5566).",
    )
    parser.add_argument(
        "--dds-interface",
        type=str,
        default=None,
        help="Optional passive read-only DDS interface (e.g. lo) for live hand state.",
    )
    parser.add_argument(
        "--domain-id",
        type=int,
        default=0,
        help="DDS domain ID for passive hand state (default: 0).",
    )
    parser.add_argument(
        "--sdk-path",
        type=str,
        default=None,
        help="Optional SDK path added for passive DDS hand state.",
    )
    parser.add_argument(
        "--no-pen",
        action="store_true",
        help="Skip subscribing to the live pen pose stream.",
    )
    parser.add_argument(
        "--no-hand",
        action="store_true",
        help="Skip passive DDS; show the frame-0 reference hand when no live q arrives.",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=DEFAULT_LIVE_HZ,
        help=f"Live Viser render update rate in Hz (default: {DEFAULT_LIVE_HZ:.1f}).",
    )
    parser.add_argument(
        "--pen-diameter-mm",
        type=float,
        default=LIVE_PEN_DIAMETER_M * 1000.0,
        help="Live pen diameter in millimetres (default: 18.0).",
    )
    parser.add_argument(
        "--pen-length-mm",
        type=float,
        default=LIVE_PEN_LENGTH_M * 1000.0,
        help="Live pen length in millimetres (default: 250.0).",
    )
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")

    required = ("pxr", "viser", "zmq") if args.live else ("pxr", "viser")
    missing = []
    for module_name in required:
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            missing.append(module_name)
    if missing:
        parser.error(
            "Missing optional viewer dependencies: "
            + ", ".join(missing)
            + ". 3D visualization is optional and does not affect "
            "scripts/fp5d.sh or scripts/deploy.sh deployment."
        )

    if args.live:
        if not math.isfinite(args.pose_max_age) or args.pose_max_age <= 0.0:
            parser.error("--pose-max-age must be finite and positive.")
        if not math.isfinite(args.hz) or args.hz <= 0.0:
            parser.error("--hz must be finite and positive.")
        if not math.isfinite(args.pen_diameter_mm) or args.pen_diameter_mm <= 0.0:
            parser.error("--pen-diameter-mm must be finite and positive.")
        if not math.isfinite(args.pen_length_mm) or args.pen_length_mm <= 0.0:
            parser.error("--pen-length-mm must be finite and positive.")
        if args.domain_id < 0:
            parser.error("--domain-id must be non-negative.")

    clip_entries, dt = discover_clips(args.data)
    clip_names = [name for name, _ in clip_entries]
    if args.live:
        clips = {
            name: load_clip(name, path, dt, raw_world=False)
            for name, path in clip_entries
        }
        children, meshes = load_usd_kinematics(args.usd)
        run_live(args, parser, clip_names, clips, children, meshes)
        return

    initial_clip = args.clip or clip_names[0]
    if initial_clip not in clip_names:
        parser.error(f"Unknown clip {initial_clip!r}. Available: {', '.join(clip_names)}")

    clips = {name: load_clip(name, path, dt, raw_world=args.raw_world) for name, path in clip_entries}
    children, meshes = load_usd_kinematics(args.usd)

    import viser

    server = viser.ViserServer(host=args.host, port=args.port, label="Dex5s Kinematic Viewer")
    try:
        server.scene.set_up_direction("+z")
        server.scene.add_grid("/grid", width=0.8, height=0.8, cell_size=0.05, position=(0.0, 0.0, 0.0))

        link_frames: dict[str, viser.FrameHandle] = {}
        for link_name, mesh_name, vertices, faces, color in meshes:
            if link_name not in link_frames:
                link_frames[link_name] = server.scene.add_frame(f"/hand/{link_name}", show_axes=False)
            server.scene.add_mesh_simple(
                f"/hand/{link_name}/{mesh_name}",
                vertices=vertices,
                faces=faces,
                color=color,
            )

        pen_frame = add_pen_mesh(server.scene, "/pen")
        keypoint_cloud = server.scene.add_point_cloud(
            "/keypoints",
            points=np.zeros((1, 3), dtype=np.float32),
            colors=np.array([[48, 220, 128]], dtype=np.uint8),
            point_size=0.006,
            point_shape="circle",
            visible=args.keypoints,
        )
        raw_kp_cloud = server.scene.add_point_cloud(
            "/raw_human/keypoints",
            points=np.zeros((21, 3), dtype=np.float32),
            colors=np.tile(np.array([[56, 189, 248]], dtype=np.uint8), (21, 1)),
            point_size=0.009,
            point_shape="circle",
            visible=args.raw,
        )
        raw_bones = server.scene.add_line_segments(
            "/raw_human/skeleton",
            points=np.zeros((len(RAW_HAND_EDGES), 2, 3), dtype=np.float32),
            colors=np.array([250, 204, 21], dtype=np.uint8),
            line_width=3.0,
            visible=args.raw,
        )
        raw_pen_frame = add_pen_mesh(
            server.scene, "/raw_human/pen", shaft_color=(180, 235, 255), opacity=0.85
        )
        raw_pen_frame.visible = args.raw

        state_lock = Lock()
        current_clip = clips[initial_clip]
        current_index = {name: i for i, name in enumerate(current_clip.joint_names)}
        frame_idx = 0
        updating_slider = False

        clip_dropdown = server.gui.add_dropdown("Motion", options=clip_names, initial_value=initial_clip)
        frame_slider = server.gui.add_slider(
            "Frame", min=0, max=max(0, current_clip.num_frames - 1), step=1, initial_value=0
        )
        info_text = server.gui.add_text("Time", initial_value="0.00 s / 0.00 s", disabled=True)
        paused = server.gui.add_checkbox("Pause", initial_value=False)
        loop_cb = server.gui.add_checkbox("Loop", initial_value=True)
        speed_slider = server.gui.add_slider("Speed", min=0.1, max=2.0, step=0.1, initial_value=1.0)
        show_kp_cb = server.gui.add_checkbox("Show keypoints", initial_value=args.keypoints)
        show_raw_cb = server.gui.add_checkbox("Show raw human", initial_value=args.raw)
        raw_offset_slider = server.gui.add_slider(
            "Raw X offset (m)", min=-0.4, max=0.4, step=0.02, initial_value=0.26
        )
        prev_btn = server.gui.add_button("Step -1")
        next_btn = server.gui.add_button("Step +1")
        restart_btn = server.gui.add_button("Restart")

        def render_frame(clip: ClipData, joint_index: dict[str, int], idx: int) -> None:
            poses = forward_kinematics(
                children,
                clip.qpos[idx],
                joint_index,
                clip.palm_pos[idx],
                clip.palm_rot[idx],
            )
            with server.atomic():
                for name, handle in link_frames.items():
                    if name in poses:
                        pos, rot = poses[name]
                        handle.position = pos
                        handle.wxyz = _rot_to_wxyz(rot)
                pen_frame.position = clip.pen_pos[idx]
                pen_frame.wxyz = _rot_to_wxyz(clip.pen_rot[idx])
                if clip.keypoints is not None and show_kp_cb.value:
                    kp = clip.keypoints[idx].astype(np.float32)
                    keypoint_cloud.points = kp
                    keypoint_cloud.colors = np.tile(np.array([[48, 220, 128]], dtype=np.uint8), (len(kp), 1))
                    keypoint_cloud.visible = True
                else:
                    keypoint_cloud.visible = False

                show_raw = show_raw_cb.value and clip.raw_keypoints is not None
                offset = np.array([float(raw_offset_slider.value), 0.0, 0.0], dtype=np.float64)
                if show_raw:
                    rkp = (clip.raw_keypoints[idx] + offset).astype(np.float32)
                    raw_kp_cloud.points = rkp
                    raw_kp_cloud.visible = True
                    raw_bones.points = np.stack(
                        [[rkp[a], rkp[b]] for a, b in RAW_HAND_EDGES], axis=0
                    ).astype(np.float32)
                    raw_bones.visible = True
                    if clip.raw_pen_pos is not None and clip.raw_pen_rot is not None:
                        raw_pen_frame.position = clip.raw_pen_pos[idx] + offset
                        raw_pen_frame.wxyz = _rot_to_wxyz(clip.raw_pen_rot[idx])
                        raw_pen_frame.visible = True
                    else:
                        raw_pen_frame.visible = False
                else:
                    raw_kp_cloud.visible = False
                    raw_bones.visible = False
                    raw_pen_frame.visible = False

                total_t = (clip.num_frames - 1) * clip.dt
                info_text.value = f"{idx * clip.dt:.2f} s / {total_t:.2f} s ({idx}/{clip.num_frames - 1})"

        @clip_dropdown.on_update
        def _on_clip_change(_) -> None:
            nonlocal current_clip, current_index, frame_idx, updating_slider
            with state_lock:
                current_clip = clips[clip_dropdown.value]
                current_index = {name: i for i, name in enumerate(current_clip.joint_names)}
                frame_idx = 0
                updating_slider = True
                frame_slider.max = max(0, current_clip.num_frames - 1)
                frame_slider.value = 0
                updating_slider = False
                render_frame(current_clip, current_index, frame_idx)

        @frame_slider.on_update
        def _on_frame_scrub(_) -> None:
            nonlocal frame_idx
            if updating_slider:
                return
            with state_lock:
                frame_idx = int(frame_slider.value)
                render_frame(current_clip, current_index, frame_idx)

        @show_kp_cb.on_update
        def _on_kp_toggle(_) -> None:
            with state_lock:
                render_frame(current_clip, current_index, frame_idx)

        @show_raw_cb.on_update
        def _on_raw_toggle(_) -> None:
            with state_lock:
                render_frame(current_clip, current_index, frame_idx)

        @raw_offset_slider.on_update
        def _on_raw_offset(_) -> None:
            with state_lock:
                render_frame(current_clip, current_index, frame_idx)

        @prev_btn.on_click
        def _on_prev(_) -> None:
            nonlocal frame_idx, updating_slider
            paused.value = True
            with state_lock:
                frame_idx = (frame_idx - 1) % current_clip.num_frames
                updating_slider = True
                frame_slider.value = frame_idx
                updating_slider = False
                render_frame(current_clip, current_index, frame_idx)

        @next_btn.on_click
        def _on_next(_) -> None:
            nonlocal frame_idx, updating_slider
            paused.value = True
            with state_lock:
                frame_idx = (frame_idx + 1) % current_clip.num_frames
                updating_slider = True
                frame_slider.value = frame_idx
                updating_slider = False
                render_frame(current_clip, current_index, frame_idx)

        @restart_btn.on_click
        def _on_restart(_) -> None:
            nonlocal frame_idx, updating_slider
            with state_lock:
                frame_idx = 0
                updating_slider = True
                frame_slider.value = 0
                updating_slider = False
                render_frame(current_clip, current_index, frame_idx)

        center = (current_clip.palm_pos[0] if args.raw_world else FIXED_WRIST_POS) + np.array([0.0, 0.0, 0.08])

        @server.on_client_connect
        def _orient_camera(client: viser.ClientHandle) -> None:
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = tuple(center + np.array([0.35, -0.32, 0.32]))
            client.camera.look_at = tuple(center)

        render_frame(current_clip, current_index, frame_idx)
        print(f"Loaded {len(clips)} clip(s) from {args.data}.", flush=True)
        print(f"Open http://{args.host}:{server.get_port()} in a browser.", flush=True)

        while True:
            t0 = time.monotonic()
            with state_lock:
                clip = current_clip
                if not paused.value:
                    if frame_idx + 1 < clip.num_frames:
                        frame_idx += 1
                    elif loop_cb.value:
                        frame_idx = 0
                    updating_slider = True
                    frame_slider.value = frame_idx
                    updating_slider = False
                    render_frame(clip, current_index, frame_idx)
                step_dt = clip.dt
            sleep_s = step_dt / max(speed_slider.value, 1e-3) - (time.monotonic() - t0)
            time.sleep(max(0.005, sleep_s))
    finally:
        server.stop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
