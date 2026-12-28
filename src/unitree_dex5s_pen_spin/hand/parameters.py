"""Dex5s drive and contact parameters."""

from dataclasses import dataclass

from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S

try:
    from isaaclab.utils import configclass
except ImportError:

    def configclass(cls=None, **kwargs):
        def wrap(item):
            return dataclass(item)

        return wrap if cls is None else wrap(cls)


@configclass
class ControlCfg:
    torque_pd_p_scale_range: tuple = (0.9, 1.1)
    torque_pd_d_scale_range: tuple = (0.9, 1.1)


@configclass
class HandDynamicsCfg:
    friction_model: str = "stribeck"
    friction_transition_speed: float = 0.05
    parameters_path: str = str(PRODUCTION_DEX5S.parameters_path)


@configclass
class RandomizationContactCfg:
    randomization_buckets: int = 64
    elastomer_nominal: float = 0.8
    metal_nominal: float = 0.3
    elastomer_range: tuple = (0.5, 1.1)
    metal_range: tuple = (0.15, 0.45)


@configclass
class RandomizationJointFrictionCfg:
    enabled: bool = True
    dry_scale_range: tuple = (0.8, 1.2)
    viscous_scale_range: tuple = (0.7, 1.3)
