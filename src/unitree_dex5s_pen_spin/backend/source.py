"""Inputs to the Dex5s task converter, before allocating simulation resources."""

from collections.abc import Callable
from dataclasses import MISSING, field

from isaaclab.utils import configclass

_Vector = tuple[float, float, float]


@configclass
class MjcfInitialStateCfg:
    """MJCF conventions, including scalar-first orientation."""

    pos: _Vector = (0.0, 0.0, 0.0)
    rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    lin_vel: _Vector = (0.0, 0.0, 0.0)
    ang_vel: _Vector = (0.0, 0.0, 0.0)
    joint_pos: dict = field(default_factory=dict)
    joint_vel: dict = field(default_factory=dict)


@configclass
class MjcfAssetCfg:
    spec_fn: Callable = MISSING
    init_state: MjcfInitialStateCfg = MjcfInitialStateCfg()
    articulated: bool = False
    soft_joint_pos_limit_factor: float = 0.9
    geoms: tuple = ()


@configclass
class TaskSceneCfg:
    assets: dict = field(default_factory=dict)
    sensors: tuple = ()
    num_envs: int = 1024
    env_spacing: float = 0.75


@configclass
class TaskSimCfg:
    timestep: float = 0.01
    integrator: str = "implicitfast"
    impratio: float = 1.0
    enable_multiccd: bool = False
    nconmax: int = 180
    njmax: int = 1500


@configclass
class TaskCameraCfg:
    track_robot: bool = False
    lookat: _Vector = (0.0, 0.0, 0.5)
    distance: float = 0.5
    elevation: float = -18.0
    azimuth: float = 90.0


@configclass
class TaskCfg:
    """Ordered term dictionaries define the manager and observation layouts."""

    scene: TaskSceneCfg = MISSING
    observations: dict = MISSING
    actions: dict = MISSING
    commands: dict = MISSING
    events: dict = MISSING
    rewards: dict = MISSING
    terminations: dict = MISSING
    curriculum: dict = MISSING
    metrics: dict = MISSING
    camera: TaskCameraCfg = TaskCameraCfg()
    sim: TaskSimCfg = TaskSimCfg()
    decimation: int = 2
    episode_length_s: float = 50.0
    seed: int = 42
