"""Standalone CPU-only Viser viewer for Dex5s pen-spin kinematic trajectories."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
import viser
from pxr import Usd, UsdGeom, UsdPhysics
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


def add_pen_mesh(
    scene: viser.SceneApi,
    path: str,
    *,
    shaft_color: tuple[int, int, int] = (242, 240, 211),
    opacity: float = 1.0,
) -> viser.FrameHandle:
    """Create the cylindrical pen geometry aligned with local X, matching viewer.py."""
    frame = scene.add_frame(path, show_axes=False)
    radius = PEN_DIAMETER_M / 2
    scene.add_cylinder(
        f"{path}/shaft",
        radius=radius,
        height=PEN_LENGTH_M,
        color=shaft_color,
        opacity=opacity,
        wxyz=(2**-0.5, 0.0, 2**-0.5, 0.0),
    )
    band = 0.012
    for sign, color in ((-1, (27, 116, 235)), (1, (255, 108, 35))):
        scene.add_cylinder(
            f"{path}/band_{sign}",
            radius=radius + 0.0003,
            height=band,
            color=color,
            opacity=opacity,
            position=(sign * (PEN_LENGTH_M / 2 - band / 2), 0.0, 0.0),
            wxyz=(2**-0.5, 0.0, 2**-0.5, 0.0),
        )
    return frame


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
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")

    clip_entries, dt = discover_clips(args.data)
    clip_names = [name for name, _ in clip_entries]
    initial_clip = args.clip or clip_names[0]
    if initial_clip not in clip_names:
        parser.error(f"Unknown clip {initial_clip!r}. Available: {', '.join(clip_names)}")

    clips = {name: load_clip(name, path, dt, raw_world=args.raw_world) for name, path in clip_entries}
    children, meshes = load_usd_kinematics(args.usd)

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
