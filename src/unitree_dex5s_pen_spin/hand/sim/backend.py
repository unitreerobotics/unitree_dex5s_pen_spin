"""Isaac Lab 3 / Newton data, material and runtime boundaries.

The task uses wxyz pose tensors; Isaac Lab exposes xyzw quaternions and
ProxyArray buffers. This module converts conventions and writes native Newton
properties without starting a simulator at import time.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


class ShapeMaterials:
    """Per-shape friction and restitution of a Newton asset.

    Newton stores one friction coefficient per shape and MuJoCo combines two touching shapes
    with ``max``, not PhysX's ``multiply``. :attr:`mu` and :attr:`restitution` are live
    ``(num_envs, num_shapes)`` views into the model; call :meth:`commit` after writing them.
    """

    def __init__(self, asset, sim):
        from newton import ModelFlags, ShapeFlags

        self._flags = ModelFlags.SHAPE_PROPERTIES
        self._manager = sim.backend_manager
        model = self._manager.get_model()
        view = asset.root_view
        self.mu = wp_to_torch(view.get_attribute("shape_material_mu", model)[:, 0])
        self.restitution = wp_to_torch(view.get_attribute("shape_material_restitution", model)[:, 0])
        shape_flags = wp_to_torch(view.get_attribute("shape_flags", model)[:, 0])
        self.collision_mask = (shape_flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        self.body_shapes = [list(shapes) for shapes in getattr(view, "body_shapes", ())]

    @property
    def num_shapes(self) -> int:
        return self.mu.shape[1]

    def commit(self) -> None:
        self._manager.add_model_change(self._flags)


def wp_to_torch(array) -> torch.Tensor:
    import warp as wp

    return wp.to_torch(array)


class JointFrictionWriter:
    """Publish per-step dry friction without refreshing inertia or reference poses.

    Isaac Lab's generic property writer marks ``JOINT_DOF_PROPERTIES``, which
    recomputes MuJoCo constants on every call. Use the same ordering-aware
    scatter with Newton's narrower force-properties notification. Keep any
    other pending model changes, including armature/mass updates on reset.

    The private Isaac Lab buffer access is isolated here, alongside the other
    backend adapters. Older Newton builds without the narrow flag retain the
    generic notification and its original performance.
    """

    def __init__(self, hand):
        from isaaclab.assets.articulation import ordering_kernels
        from newton import ModelFlags

        self._scatter = ordering_kernels.write_float_user_to_backend_with_indices
        self._manager = hand._backend_manager
        self._flag = getattr(ModelFlags, "JOINT_DOF_FORCE_PROPERTIES", ModelFlags.JOINT_DOF_PROPERTIES)
        self._env_ids = hand._resolve_env_ids(None)
        self._joint_ids = hand._resolve_joint_ids(None)
        self._has_ordering = hand.data.has_joint_ordering
        self._map = hand._joint_user_to_backend_map()
        self._backend = hand.data._sim_bind_joint_friction_coeff
        self._user = hand.data._joint_friction_coeff_user if self._has_ordering else self._backend
        self._device = hand.device

    def write(self, limits: torch.Tensor) -> None:
        if limits.shape != self._user.shape or limits.dtype != torch.float32:
            raise ValueError(f"Expected float32 joint friction with shape {self._user.shape}")
        self._scatter(
            limits,
            self._env_ids,
            self._joint_ids,
            self._map,
            self._has_ordering,
            False,
            self._user,
            self._backend,
            device=self._device,
        )
        self._manager.add_model_change(self._flag)


# ---------------------------------------------------------------------------
# Contact sensors
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# USD schemas without Kit
# ---------------------------------------------------------------------------


def ensure_physx_usd_schemas() -> bool:
    """Register the codeless PhysX USD schemas when no Kit runtime provides them.

    The Dex5s assets are authored with PhysX schemas (``PhysxJointAPI``,
    ``PhysxArticulationAPI``, ...). Newton reads some of those attributes through its
    USD importer, and spawners apply them to the stage. Kit registers the schema plugins
    when it starts; without Kit nothing does, and ``ApplyAPI`` fails with
    "Cannot find a valid schema". ``ovphysx`` ships the same plugins, so register them.

    The schemas are codeless: use ``prim.ApplyAPI("PhysxJointAPI")`` and attribute names,
    not ``pxr.PhysxSchema``. This must run before the first USD stage is created, because
    OpenUSD builds its schema registry once.

    Returns:
        True if the schemas are available when this returns.
    """
    try:
        from pxr import PhysxSchema  # noqa: F401  (present when Kit registered them)

        return True
    except ImportError:
        pass
    try:
        import ovphysx
        from pxr import Plug
    except ImportError:
        logger.warning("PhysX USD schemas are unavailable: neither Kit nor ovphysx is installed.")
        return False
    registry = Plug.Registry()
    registered = {plugin.name.casefold() for plugin in registry.GetAllPlugins()}
    paths = [
        str(path) for path in ovphysx.codeless_schema_paths() if path.parent.name.casefold() not in registered
    ]
    if paths:
        registry.RegisterPlugins(paths)
    return True


# ---------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Newton physics
# ---------------------------------------------------------------------------

NEWTON_SOLVER_DEFAULTS: dict[str, Any] = {
    # MuJoCo Warp, tuned for dexterous in-hand manipulation.
    "integrator": "implicitfast",
    "cone": "elliptic",
    "impratio": 10.0,
    "solver": "newton",
    "iterations": 100,
    "ls_iterations": 50,
    "tolerance": 1.0e-6,
    "njmax": 250,
    "nconmax": 150,
    "ccd_iterations": 35,
    "enable_multiccd": False,
    "update_data_interval": 1,
    "use_mujoco_contacts": True,
}
"""MJWarp solver fields applied by :func:`newton_physics_cfg` unless a recipe overrides them."""


def newton_physics_cfg(overrides: dict[str, Any] | None = None, *, num_substeps: int = 1):
    """Build the Newton / MuJoCo Warp physics configuration.

    Args:
        overrides: ``MJWarpSolverCfg`` fields replacing :data:`NEWTON_SOLVER_DEFAULTS`
            (the ``newton.solver`` section of a recipe).
        num_substeps: Solver substeps per ``sim.dt``.
    """
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    values = dict(NEWTON_SOLVER_DEFAULTS)
    values.update(overrides or {})
    unknown = sorted(set(values) - set(MJWarpSolverCfg.__dataclass_fields__))
    if unknown:
        raise KeyError(f"Unsupported MJWarpSolverCfg fields: {unknown}")
    return NewtonCfg(solver_cfg=MJWarpSolverCfg(**values), num_substeps=int(num_substeps))


def isaac_quat(quat_wxyz) -> tuple[float, float, float, float]:
    """Convert a task ``(w, x, y, z)`` quaternion tuple to the Isaac Lab 3 ``(x, y, z, w)`` order."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return (x, y, z, w)
