"""Read-only MJCF task model, its map onto the native solver, and state readers."""

import re
from types import MethodType, SimpleNamespace

import mujoco
import torch
import warp as wp
from isaaclab.utils.math import convert_quat, quat_apply, quat_apply_inverse, quat_mul
from isaaclab.utils.string import resolve_matching_names


def tensor(value):
    return value.torch if hasattr(value, "torch") else value


def nominal(env, field, ids):
    """Compiled MJCF value of a model field at canonical ids, before domain randomization."""
    values = getattr(env.sim.mj_model, field)[ids.cpu().numpy()].copy()
    return torch.as_tensor(values, device=env.device, dtype=torch.float32)


def shape_field(env, asset, name):
    """Writable per-world view (num_envs, num_shapes, ...) of an asset's Newton shape attribute."""
    model = env.sim.backend_manager.get_model()
    return wp.to_torch(asset.root_view.get_attribute(name, model)[:, 0])


def geom_size(env, asset, geom_ids):
    """Current size of MJCF geoms, indexed in ``asset.geom_names``; shapes keep MuJoCo's convention."""
    return shape_field(env, asset, "shape_scale")[:, asset.indexing.shape_ids[geom_ids]]


def site_pose_w(asset, site_ids=slice(None)):
    """World poses (xyzw) of MJCF sites, which are rigidly attached to their parent bodies."""
    sites = asset.indexing
    pose = asset.data.body_link_pose_w.torch[:, sites.site_body_ids[site_ids]]
    offset = sites.site_pos[site_ids].expand(pose.shape[0], -1, -1)
    rotation = sites.site_quat[site_ids].expand(pose.shape[0], -1, -1)
    return torch.cat(
        (pose[..., :3] + quat_apply(pose[..., 3:], offset), quat_mul(pose[..., 3:], rotation)), -1
    )


def external_wrench_w(asset):
    """World-frame wrench at each body's COM, as held by the permanent wrench composer."""
    composer = asset.permanent_wrench_composer
    force = wp.to_torch(composer.global_force_at_com_w) + wp.to_torch(composer.global_force_w)
    return torch.cat((force, wp.to_torch(composer.global_torque_w)), -1)


def actuator_force(env):
    """Robot actuator forces in canonical actuator order, clamped to the randomized force range."""
    return env._physics_bridge.actuator_force()


class CanonicalData:
    def __init__(self, env, bridge):
        self.env = env
        self.bridge = bridge

    @property
    def qpos(self):
        env = self.env
        out = (
            torch.as_tensor(self.bridge.canonical.qpos0.copy(), device=env.device, dtype=torch.float32)
            .expand(env.num_envs, -1)
            .clone()
        )
        robot, obj = env.scene["robot"], env.scene["object"]
        out[:, robot.indexing.joint_q_adr] = tensor(robot.data.joint_pos)
        pose = tensor(obj.data.root_link_pose_w)
        out[:, obj.indexing.free_joint_q_adr] = torch.cat(
            (pose[:, :3], convert_quat(pose[:, 3:], to="wxyz")), -1
        )
        return out

    @property
    def qvel(self):
        env = self.env
        out = torch.zeros(env.num_envs, self.bridge.canonical.nv, device=env.device)
        robot, obj = env.scene["robot"], env.scene["object"]
        out[:, robot.indexing.joint_v_adr] = tensor(robot.data.joint_vel)
        velocity = tensor(obj.data.root_link_vel_w).clone()
        velocity[:, 3:] = quat_apply_inverse(tensor(obj.data.root_link_quat_w), velocity[:, 3:])
        out[:, obj.indexing.free_joint_v_adr] = velocity
        return out

    @property
    def qacc(self):
        return wp.to_torch(self.bridge.solver.mjw_data.qacc)

    @property
    def qacc_warmstart(self):
        return wp.to_torch(self.bridge.solver.mjw_data.qacc_warmstart)

    @property
    def sensordata(self):
        values = [wp.to_torch(self.bridge.solver.mjw_data.sensordata)]
        for sensor in self.env.scene.sensors.values():
            values.append(sensor.data.found.flatten(1))
        return torch.cat(values, dim=-1)

    @property
    def xpos(self):
        out = torch.zeros(self.env.num_envs, self.bridge.canonical.nbody, 3, device=self.env.device)
        for name in ("robot", "object"):
            a = self.env.scene[name]
            out[:, a.indexing.body_ids] = tensor(a.data.body_link_pos_w)
        return out


class PhysicsBridge:
    def __init__(self, env):
        self.env = env
        self.solver = env.sim.backend_manager._solver
        self.solver.mj_model.opt.timestep = env.physics_dt
        self.solver.mjw_model.opt.timestep.fill_(env.physics_dt)
        # Newton refreshes WORLD-frequency options from model.mujoco during
        # model notifications. Set that source as well as the live solver;
        # constructor overrides alone are overwritten by asset/reset updates.
        options = env.cfg.sim.physics.solver_cfg
        newton_options = env.sim.backend_manager.get_model().mujoco
        newton_options.tolerance.fill_(options.tolerance)
        newton_options.impratio.fill_(options.impratio)
        self.solver.mj_model.opt.tolerance = options.tolerance
        self.solver.mj_model.opt.impratio = options.impratio
        self.solver.mjw_model.opt.tolerance.fill_(options.tolerance)
        self.solver.mjw_model.opt.impratio_invsqrt.fill_(options.impratio**-0.5)
        self.canonical = mujoco.MjModel.from_binary_path(env.cfg.canonical_model_path)
        env.sim.mj_model = self.canonical
        env.sim.data = CanonicalData(env, self)
        self.body_map = {0: 0}
        self.wrench_body_ids = {}
        native_ground = [
            g
            for g in range(self.solver.mj_model.ngeom)
            if self.solver.mj_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
        ]
        if len(native_ground) != 1:
            raise ValueError(f"Expected one native ground plane, found {native_ground}")
        self.geom_map = {self.canonical.geom("ground").id: native_ground[0]}
        self.joint_map = {}
        self.actuator_map = {}
        native = self.solver.mj_model
        for name, meta in env.cfg.source_assets.items():
            asset = env.scene[name]
            # Native Articulation ordering is explicitly pinned at conversion.
            for kind in ("body", "geom", "site", "joint", "actuator"):
                if kind == "actuator":
                    continue
                names = meta[kind + "_names"]
                if kind in ("body", "joint"):
                    actual = list(getattr(asset, kind + "_names", []))
                    if kind == "body" and actual != names:
                        raise ValueError(f"{name}: body order {actual} != {names}")
                    if kind == "joint" and actual != names:
                        raise ValueError(f"{name}: joint order differs")
                else:
                    setattr(asset, kind + "_names", names)
            asset.actuator_names = meta["actuator_names"]
            indexing = {}
            for kind in ("body", "geom", "site", "joint"):
                indexing[kind + "_ids"] = torch.tensor(
                    [getattr(self.canonical, kind)(name + "/" + n).id for n in meta[kind + "_names"]],
                    device=env.device,
                    dtype=torch.long,
                )
            aids = [self.canonical.actuator(name + "/" + n + "_actuator").id for n in meta["actuator_names"]]
            indexing["ctrl_ids"] = torch.tensor(aids, device=env.device, dtype=torch.long)
            jids = indexing["joint_ids"].cpu().numpy()
            indexing["joint_q_adr"] = torch.tensor(
                self.canonical.jnt_qposadr[jids], device=env.device, dtype=torch.long
            )
            indexing["joint_v_adr"] = torch.tensor(
                self.canonical.jnt_dofadr[jids], device=env.device, dtype=torch.long
            )
            free = [
                j
                for j in range(self.canonical.njnt)
                if self.canonical.joint(j).name.startswith(name + "/")
                and self.canonical.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            ]
            indexing["free_joint_q_adr"] = torch.tensor(
                [
                    i
                    for j in free
                    for i in range(self.canonical.jnt_qposadr[j], self.canonical.jnt_qposadr[j] + 7)
                ],
                device=env.device,
                dtype=torch.long,
            )
            indexing["free_joint_v_adr"] = torch.tensor(
                [
                    i
                    for j in free
                    for i in range(self.canonical.jnt_dofadr[j], self.canonical.jnt_dofadr[j] + 6)
                ],
                device=env.device,
                dtype=torch.long,
            )
            indexing["mocap_id"] = int(self.canonical.body_mocapid[indexing["body_ids"][0]])
            # Sites are fixed body frames: asset-local parent body and body-frame offset (xyzw).
            site_ids = indexing["site_ids"].cpu().numpy()
            local_body = {int(b): i for i, b in enumerate(indexing["body_ids"].tolist())}
            indexing["site_body_ids"] = torch.tensor(
                [local_body[int(self.canonical.site_bodyid[s])] for s in site_ids],
                device=env.device,
                dtype=torch.long,
            )
            indexing["site_pos"] = torch.as_tensor(
                self.canonical.site_pos[site_ids].copy(), device=env.device, dtype=torch.float32
            )
            indexing["site_quat"] = convert_quat(
                torch.as_tensor(
                    self.canonical.site_quat[site_ids].copy(), device=env.device, dtype=torch.float32
                ),
                to="xyzw",
            )
            # Column of each geom in the asset's Newton shape arrays, -1 for geoms without a shape.
            shapes = {shape: i for i, shape in enumerate(asset.root_view.shape_names)}
            indexing["shape_ids"] = torch.tensor(
                [shapes.get(n, -1) for n in meta["geom_names"]], device=env.device, dtype=torch.long
            )
            asset.indexing = SimpleNamespace(**indexing)
            for kind in ("geom", "site"):

                def find(self, patterns, preserve_order=False, _kind=kind):
                    return resolve_matching_names(patterns, getattr(self, _kind + "_names"), preserve_order)

                setattr(asset, "find_" + kind + "s", MethodType(find, asset))
            for cb in indexing["body_ids"].tolist():
                short = self.canonical.body(cb).name.split("/", 1)[1]
                matches = [
                    b
                    for b in range(native.nbody)
                    if f"_{name}_" in native.body(b).name and native.body(b).name.endswith("_" + short)
                ]
                if len(matches) != 1:
                    raise ValueError(f"Native body mapping {name}/{short}: {matches}")
                self.body_map[cb] = matches[0]
            self.wrench_body_ids[name] = [self.body_map[b] for b in indexing["body_ids"].tolist()]
            for cg in indexing["geom_ids"].tolist():
                short = self.canonical.geom(cg).name.split("/", 1)[1]
                matches = [
                    g
                    for g in range(native.ngeom)
                    if f"/{name}/" in native.geom(g).name
                    and re.fullmatch(re.escape(short) + r"(?:_\d+)?", native.geom(g).name.rsplit("/", 1)[-1])
                ]
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous geom mapping {name}/{short}")
                if matches:
                    self.geom_map[cg] = matches[0]
                elif self.canonical.geom_contype[cg] or self.canonical.geom_conaffinity[cg]:
                    raise ValueError(f"Missing collision geom {name}/{short}")
            for cj in indexing["joint_ids"].tolist():
                short = self.canonical.joint(cj).name.split("/", 1)[1]
                matches = [j for j in range(native.njnt) if native.joint(j).name.endswith(short)]
                if len(matches) != 1:
                    raise ValueError(f"Native joint mapping {short}: {matches}")
                self.joint_map[cj] = matches[0]
                ca = next(a for a in aids if self.canonical.actuator_trnid[a, 0] == cj)
                self.actuator_map[ca] = [
                    a for a in range(native.nu) if native.actuator_trnid[a, 0] == matches[0]
                ]

    def actuator_force(self):
        native_force = wp.to_torch(self.solver.mjw_data.actuator_force)
        ids = self.env.scene["robot"].indexing.ctrl_ids
        force = torch.stack([native_force[:, self.actuator_map[int(a)]].sum(-1) for a in ids], -1)
        return force.clamp(-self.env.actuator_force_limit, self.env.actuator_force_limit)

    def apply_model_changes(self):
        """Publish pending Newton model edits now; Newton otherwise waits for the next physics step."""
        manager = self.env.sim.backend_manager
        if manager._model_changes:
            flags = 0
            for change in manager._model_changes:
                flags |= change
            self.solver.notify_model_changed(flags)
            manager._model_changes = set()

    def write_geom_bounds(self, env_ids, geoms, rbound, half_extents):
        """Write per-world broadphase bounds, which no Newton notification refreshes."""
        target = self.solver.mjw_model
        aabb = wp.to_torch(target.geom_aabb)
        if aabb.shape[0] != self.env.num_envs:
            # MJWarp shares geom_aabb between worlds unless the model carries a batched copy.
            aabb = aabb.expand(self.env.num_envs, *aabb.shape[1:]).clone()
            self._batched_aabb = aabb
            target.geom_aabb = wp.from_torch(aabb, dtype=target.geom_aabb.dtype)
            self.solver._invalidate_contact_fast_path()
            self.env.sim.backend_manager._invalidate_graph()
        native = torch.tensor(
            [self.geom_map[int(g)] for g in geoms], device=self.env.device, dtype=torch.long
        )
        wp.to_torch(target.geom_rbound)[env_ids[:, None], native] = rbound
        aabb[env_ids[:, None], native, 0] = 0.0
        aabb[env_ids[:, None], native, 1] = half_extents

    def forward(self):
        """Refresh post-reset/post-event contacts without advancing Newton time."""
        import mujoco_warp as mjw

        manager = self.env.sim.backend_manager
        self.solver._update_mjc_data(self.solver.mjw_data, manager.get_model(), manager.get_state_0())
        wrench = wp.to_torch(self.solver.mjw_data.xfrc_applied)
        for name, bids in self.wrench_body_ids.items():
            wrench[:, bids] = external_wrench_w(self.env.scene[name])
        mjw.forward(self.solver.mjw_model, self.solver.mjw_data)
        # Newton's own contact sensors otherwise keep the last step's contacts until the next one.
        if manager._newton_contact_sensors:
            manager._update_sensors(None)
