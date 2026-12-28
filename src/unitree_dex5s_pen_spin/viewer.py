"""Browser playback of Newton link poses and the target pen trajectory."""

import time
from threading import Event

import numpy as np
import torch
import viser
from isaaclab.utils.math import combine_frame_transforms
from pxr import Usd, UsdGeom

from .assets.pen import PEN_DIAMETER_M, PEN_LENGTH_M
from .hand.profiles import PRODUCTION_DEX5S


def add_hand(scene, hand):
    stage = Usd.Stage.Open(str(PRODUCTION_DEX5S.usd_path))
    transforms = UsdGeom.XformCache()
    frames = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetParent().GetName() != "Visuals":
            continue
        link = prim.GetParent().GetParent()
        name = link.GetName()
        index = hand.body_names.index(name)
        if index not in frames:
            frames[index] = scene.add_frame(f"/hand/{name}", show_axes=False)
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        transform = np.asarray(transforms.ComputeRelativeTransform(prim, link)[0])
        vertices = vertices @ transform[:3, :3] + transform[3, :3]
        scene.add_mesh_simple(
            f"/hand/{name}/{prim.GetName()}",
            vertices,
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
            color=(38, 42, 48) if "silicone" in prim.GetName().lower() else (175, 182, 192),
        )
    return frames


def add_pen(scene, path, reference=False):
    frame = scene.add_frame(path, show_axes=False)
    opacity = 0.4 if reference else 1.0
    green = (48, 220, 128)
    radius = PEN_DIAMETER_M / 2
    # The pen's long axis is local X.
    scene.add_cylinder(
        path + "/shaft",
        radius=radius,
        height=PEN_LENGTH_M,
        color=green if reference else (242, 240, 211),
        opacity=opacity,
        wxyz=(2**-0.5, 0, 2**-0.5, 0),
    )
    if not reference:
        band = 0.012
        for sign, color in ((-1, (27, 116, 235)), (1, (255, 108, 35))):
            scene.add_cylinder(
                f"{path}/band_{sign}",
                radius=radius + 0.0003,
                height=band,
                color=color,
                opacity=opacity,
                position=(sign * (PEN_LENGTH_M / 2 - band / 2), 0, 0),
                wxyz=(2**-0.5, 0, 2**-0.5, 0),
            )
    return frame


def set_pose(frame, pose):
    frame.position = pose[:3]
    frame.wxyz = pose[[6, 3, 4, 5]]


def set_palm_pose(frame, wrist, obj):
    pos, quat = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], obj[:, :3], obj[:, 3:])
    set_pose(frame, torch.cat((pos, quat), -1)[0].cpu().numpy())


def live_observation(policy, manager, pose, pos_bound_m):
    """Replace only the measured pen, preserving the pen target in the motion command."""
    from .tasks.pen_spin.mdp.observations import encode_pen_pose

    index = manager.active_terms["policy"].index("object_pose")
    dims = manager.group_obs_term_dim["policy"]
    start = sum(shape[0] for shape in dims[:index])
    if tuple(dims[index]) != (6,) or policy.shape[0] != 1:
        raise ValueError("FP5D playback requires one environment with a six-value object_pose")
    result = policy.clone()
    result[:, start : start + 6] = encode_pen_pose(pose, pos_bound_m=pos_bound_m)
    return result


@torch.no_grad()
def show_policy(env, actor, clip, port, steps, reference, receiver=None):
    motion = env.command_manager.get_term("motion")
    clips = [key.split("/")[-1] for key in motion.clip_ids]
    hand, pen = env.scene["robot"], env.scene["object"]
    server = viser.ViserServer(host="127.0.0.1", port=port, label="Unitree Dex5s")
    try:
        server.scene.set_up_direction("+z")
        frames = add_hand(server.scene, hand)
        actual = add_pen(server.scene, "/pen")
        target = add_pen(server.scene, "/reference", reference=True)
        selection = server.gui.add_dropdown(
            "Motion", options=clips, initial_value=clip, disabled=receiver is not None
        )
        if receiver is not None:
            status = server.gui.add_text("FP5D", initial_value="Waiting for FP5D", disabled=True)
        paused = server.gui.add_checkbox("Pause", initial_value=False)
        overlay = server.gui.add_checkbox("Reference pen", initial_value=reference)
        speed = server.gui.add_slider("Speed", min=0.25, max=2.0, step=0.25, initial_value=1.0)
        restart = Event()
        restart.set()
        server.gui.add_button("Restart").on_click(lambda _: restart.set())
        selection.on_update(lambda _: restart.set())
        center = np.asarray(motion.cfg.fixed_wrist_pose_w[:3]) + (0, 0, 0.08)

        @server.on_client_connect
        def orient(client):
            client.camera.up_direction = (0, 0, 1)
            client.camera.position = center + (0.35, -0.32, 0.32)
            client.camera.look_at = center

        print(f"Open http://127.0.0.1:{server.get_port()} in a browser.", flush=True)
        count = 0
        while not steps or count < steps:
            start = time.monotonic()
            if restart.is_set():
                restart.clear()
                motion.playback_clip = clips.index(selection.value)
                obs, _ = env.reset()
                print(f"Playing {selection.value}", flush=True)
            policy = obs["policy"]
            measured = None
            if receiver is not None:
                pose = receiver.latest()
                text = receiver.error if pose is None else "Live pen / simulated hand"
                if text != status.value:
                    status.value = text
                    print(text, flush=True)
                if pose is not None:
                    measured = policy.new_tensor(pose).unsqueeze(0)
                    policy = live_observation(
                        policy, env.observation_manager, measured, motion.cfg.pos_bound_m
                    )
            if not paused.value and (receiver is None or measured is not None):
                obs, _, terminated, timeout, _ = env.step(actor(policy))
                count += 1
                if terminated.item() or timeout.item():
                    print("Reset after termination" if terminated.item() else "End of episode", flush=True)
            poses = hand.data.body_link_pose_w.torch[0].cpu().numpy()
            with server.atomic():
                for index, frame in frames.items():
                    set_pose(frame, poses[index])
                if receiver is None:
                    set_pose(actual, pen.data.root_link_pose_w.torch[0].cpu().numpy())
                else:
                    actual.visible = measured is not None
                    if measured is not None:
                        set_palm_pose(actual, motion.wrist_pose_w, measured)
                target.visible = overlay.value
                if target.visible:
                    set_palm_pose(target, motion.wrist_pose_w, motion.object_pose)
            time.sleep(max(0, env.step_dt / speed.value - (time.monotonic() - start)))
    finally:
        server.stop()
