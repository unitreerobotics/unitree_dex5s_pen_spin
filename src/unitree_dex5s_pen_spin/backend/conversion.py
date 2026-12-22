"""Compile calibrated MJCF, then use Isaac Lab's maintained USD importer."""

import hashlib
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, UsdFileCfg
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import NewtonMeshCollisionCfg

from .contacts import contact_sensor_cfg

CACHE_ROOT = Path(__file__).resolve().parents[3] / "generated"


def _save_model_atomic(model, model_path):
    """Publish a complete MJB while other play/record processes read the cache."""
    with tempfile.TemporaryDirectory(prefix=".canonical-", dir=model_path.parent) as temporary:
        temporary_model = Path(temporary) / "canonical.mjb"
        mujoco.mj_saveModel(model, str(temporary_model))
        temporary_model.replace(model_path)


class ConfigMap(dict):
    """A native manager dictionary that also supports Isaac's debug_vis flag."""


@configclass
class DexEnvCfg(ManagerBasedRLEnvCfg):
    class_type: str = "unitree_dex5s_pen_spin.backend.env:DexManagerBasedRLEnv"
    task_cfg: object = None
    canonical_model_path: str = ""
    source_assets: dict = {}
    metrics: dict = {}
    pen_context_layout: str = "full"
    dex5s_wm_contact_context: bool = False


def _prepared(source):
    spec = source.spec_fn()
    for override in source.geoms:
        for geom in spec.geoms:
            if any(re.fullmatch(p, geom.name) for p in override.geom_names_expr):
                for field in ("condim", "priority", "friction", "solref", "solimp"):
                    setattr(geom, field, getattr(override, field))
    for i, geom in enumerate(spec.geoms):
        if not geom.name:
            geom.name = f"visual_{i:03d}"
    return spec


def _export(spec, folder):
    folder.mkdir(parents=True, exist_ok=True)
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    for element in root.iter():
        for attr in ("class", "childclass"):
            if element.get(attr) == "":
                element.attrib.pop(attr)
    for parent in root.iter("default"):
        for child in list(parent):
            if child.tag == "default" and child.get("class") == parent.get("class"):
                parent.remove(child)
                for grandchild in child:
                    parent.append(grandchild)
    compiler.set("meshdir", "assets")
    compiler.set("texturedir", "assets")
    assets = folder / "assets"
    assets.mkdir(exist_ok=True)
    for element in root.findall("./asset/*"):
        for attr, value in list(element.attrib.items()):
            if attr == "file" or attr.startswith("file"):
                candidates = [
                    (k, v) for k, v in spec.assets.items() if k == value or Path(k).name == Path(value).name
                ]
                if candidates:
                    data = candidates[0][1]
                else:
                    directory = spec.meshdir if element.tag == "mesh" else spec.texturedir
                    path = Path(spec.modelfiledir) / directory / value
                    if not path.exists():
                        path = Path(spec.modelfiledir) / value
                    data = path.read_bytes()
                filename = Path(value).name
                (assets / filename).write_bytes(data)
                element.set(attr, filename)
    path = folder / "asset.xml"
    content = ET.tostring(root, encoding="unicode")
    if not path.exists() or path.read_text() != content:
        path.write_text(content)
    return path


def build_env_cfg(
    task,
    *,
    contact_sensor="geometric",
    native_robot,
    physics,
):
    """Convert the pen MJCF and attach the fitted hand to the Newton scene."""
    solver_cfg = physics.solver_cfg
    source_specs = {name: _prepared(asset) for name, asset in task.scene.assets.items()}
    signature = hashlib.sha256()
    for name, spec in source_specs.items():
        spec.compile()
        signature.update(spec.to_xml().encode())
        for key, value in sorted(spec.assets.items()):
            signature.update(key.encode())
            signature.update(value)
    folder = CACHE_ROOT / signature.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    combined = mujoco.MjSpec()
    combined.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0.0, 0.0, 0.01))
    source_meta = {}
    scene = InteractiveSceneCfg(
        num_envs=task.scene.num_envs, env_spacing=task.scene.env_spacing, replicate_physics=True
    )
    scene.ground = AssetBaseCfg(prim_path="/World/Ground", spawn=GroundPlaneCfg())
    scene.robot = native_robot
    for sensor in task.scene.sensors:
        setattr(scene, sensor.name, contact_sensor_cfg(sensor, contact_sensor))
    for name, spec in source_specs.items():
        source = task.scene.assets[name]
        xml = _export(spec, folder / name)
        native = MjcfConverter(
            MjcfConverterCfg(
                asset_path=str(xml),
                usd_dir=str(folder / name / "usd"),
                self_collision=True,
                fix_base=source.articulated,
                run_asset_transformer=False,
            )
        )
        from pxr import Sdf, Usd

        stage = Usd.Stage.Open(native.usd_path)
        for prim in stage.Traverse():
            schemas = prim.GetMetadata("apiSchemas")
            if schemas:
                keep = [s for s in schemas.GetAddedOrExplicitItems() if not s.endswith("ArticulationRootAPI")]
                prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(keep))
        stage.GetRootLayer().Save()
        state = source.init_state
        asset = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=UsdFileCfg(
                usd_path=native.usd_path,
                mesh_collision_props=NewtonMeshCollisionCfg(max_hull_vertices=-1),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=state.pos, rot=state.rot[1:] + state.rot[:1], lin_vel=state.lin_vel, ang_vel=state.ang_vel
            ),
        )
        setattr(scene, name, asset)
        canonical = spec.copy()
        canonical.bodies[1].pos = state.pos
        canonical.bodies[1].quat = state.rot
        combined.attach(canonical, prefix=name + "/", frame=combined.worldbody.add_frame())
        source_meta[name] = dict(
            body_names=[b.name for b in spec.bodies if b.name != "world"],
            geom_names=[g.name for g in spec.geoms],
            site_names=[s.name for s in spec.sites],
            joint_names=[j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE],
            actuator_names=[a.target for a in spec.actuators],
        )
    option = task.sim
    combined.option.timestep = option.timestep
    combined.option.integrator = (
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if option.integrator == "implicitfast"
        else mujoco.mjtIntegrator.mjINT_EULER
    )
    combined.option.iterations = solver_cfg.iterations
    combined.option.ls_iterations = solver_cfg.ls_iterations
    combined.option.tolerance = solver_cfg.tolerance
    combined.option.impratio = solver_cfg.impratio
    model = combined.compile()
    model_path = folder / "canonical.mjb"
    _save_model_atomic(model, model_path)
    # These native manager configurations preserve the source term ordering.
    simulation_kwargs = dict(
        dt=option.timestep,
        render_interval=task.decimation,
        physics=physics,
    )
    cfg = DexEnvCfg(
        scene=scene,
        sim=SimulationCfg(**simulation_kwargs),
        decimation=task.decimation,
        episode_length_s=task.episode_length_s,
        observations=ConfigMap(task.observations),
        actions=ConfigMap(task.actions),
        commands=ConfigMap(task.commands),
        rewards=ConfigMap(task.rewards),
        events=ConfigMap(task.events),
        terminations=ConfigMap(task.terminations),
        curriculum=ConfigMap(task.curriculum),
        metrics=task.metrics,
        task_cfg=task,
        source_assets=source_meta,
        canonical_model_path=str(model_path),
        seed=task.seed,
    )
    return cfg
