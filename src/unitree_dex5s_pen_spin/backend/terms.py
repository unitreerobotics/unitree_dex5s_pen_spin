"""Manager-term configuration extensions: MJCF geom/site selectors and metric terms."""

import torch
from isaaclab.managers import (
    ManagerTermBaseCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
)
from isaaclab.managers import SceneEntityCfg as IsaacSceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.string import resolve_matching_names


@configclass
class SceneEntityCfg(IsaacSceneEntityCfg):
    geom_names: str | tuple | None = None
    geom_ids: object = slice(None)
    site_names: str | tuple | None = None
    site_ids: object = slice(None)
    actuator_names: str | tuple | None = None
    actuator_ids: object = slice(None)

    def resolve(self, scene):
        super().resolve(scene)
        asset = scene[self.name]
        for kind in ("geom", "site", "actuator"):
            names = getattr(self, kind + "_names")
            if names is not None:
                ids, _ = resolve_matching_names(
                    names, getattr(asset, kind + "_names"), preserve_order=self.preserve_order
                )
                setattr(self, kind + "_ids", ids)

    def finalize(self, device):
        super().finalize(device)
        for kind in ("geom", "site", "actuator"):
            ids = getattr(self, kind + "_ids")
            if not isinstance(ids, (slice, torch.Tensor)):
                setattr(self, kind + "_ids", torch.tensor(ids, device=device, dtype=torch.long))


def observation_group(terms, **settings):
    """An observation group whose terms are chosen at build time rather than declared on a class."""
    group = ObservationGroupCfg(**settings)
    for name, term in terms.items():
        setattr(group, name, term)
    return group


def group_terms(group):
    return {name: value for name, value in vars(group).items() if isinstance(value, ObservationTermCfg)}


@configclass
class MetricsTermCfg(ManagerTermBaseCfg):
    """Diagnostic term consumed by the supplemental metrics manager."""

    per_substep: bool = False
    reduce: str = "mean"
