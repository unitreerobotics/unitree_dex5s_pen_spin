"""Geometric contact flags from the solver, including zero-force contacts."""

import re
from dataclasses import MISSING

import torch
import warp as wp
from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass
from mujoco_warp._src.types import ContactType

CONTACT_SENSORS = ("geometric",)


@configclass
class ContactMatch:
    """Collision shapes under one scene entity, selected by full-matching name patterns.

    ``geom`` gives one group per collision shape, ``body`` per body and ``subtree`` per
    body with all its descendants.
    """

    mode: str = MISSING
    pattern: str | tuple[str, ...] = MISSING
    entity: str = "robot"


def shape_groups(match, model):
    """Shape index groups and their names in the first environment, which indexes the solver's geoms."""
    prefix = f"/World/envs/env_0/{match.entity}/"
    patterns = (match.pattern,) if isinstance(match.pattern, str) else match.pattern

    def selected(name):
        return any(re.fullmatch(pattern, name) for pattern in patterns)

    shapes = [(i, label) for i, label in enumerate(model.shape_label) if label.startswith(prefix)]
    if match.mode == "geom":
        found = [([i], label.rsplit("/", 1)[-1]) for i, label in shapes if selected(label.rsplit("/", 1)[-1])]
    else:
        shape_body = model.shape_body.numpy()
        found = []
        for body, label in enumerate(model.body_label):
            name = label.rsplit("/", 1)[-1]
            if not label.startswith(prefix) or not selected(name):
                continue
            if match.mode == "body":
                group = [i for i, _ in shapes if shape_body[i] == body]
            else:
                subtree = {label} | {other for other in model.body_label if other.startswith(label + "/")}
                group = [i for i, _ in shapes if model.body_label[shape_body[i]] in subtree]
            found.append((group, name))
    return [group for group, _ in found], [name for _, name in found]


class _ContactData:
    def __init__(self, found):
        self.found = found
        """Contacts per environment and primary group."""


class GeomContactSensor(SensorBase):
    cfg: "GeomContactSensorCfg"

    @property
    def num_instances(self):
        return self._num_envs

    @property
    def data(self):
        self._update_outdated_buffers()
        return self._data

    def reset(self, env_ids=None, env_mask=None):
        super().reset(env_ids, env_mask)
        self._data.found[slice(None) if env_ids is None else env_ids] = 0

    def _initialize_impl(self):
        super()._initialize_impl()
        model = self._backend_manager.get_model()
        primary, self.primary_names = shape_groups(self.cfg.primary, model)
        secondary, _ = shape_groups(self.cfg.secondary, model)
        self._slot_of_shape = torch.full((model.shape_count,), -1, device=self._device, dtype=torch.long)
        self._is_secondary = torch.zeros(model.shape_count, device=self._device, dtype=torch.bool)
        for slot, shapes in enumerate(primary):
            self._slot_of_shape[shapes] = slot
        for shapes in secondary:
            self._is_secondary[shapes] = True
        self._primary_of_geom = None
        self._data = _ContactData(torch.zeros(self._num_envs, len(primary), device=self._device))

    def _bind_solver_geoms(self):
        self._solver = self._backend_manager._solver
        shape_of_geom = wp.to_torch(self._solver.mjc_geom_to_newton_shape)[0].long()
        mapped = shape_of_geom >= 0
        self._primary_of_geom = torch.where(mapped, self._slot_of_shape[shape_of_geom.clamp_min(0)], -1)
        self._secondary_of_geom = mapped & self._is_secondary[shape_of_geom.clamp_min(0)]

    def _update_buffers_impl(self, env_mask):
        if self._primary_of_geom is None:
            self._bind_solver_geoms()
        data = self._solver.mjw_data
        contact = data.contact
        geoms = wp.to_torch(contact.geom).long()
        world = wp.to_torch(contact.worldid).long()
        valid = torch.arange(geoms.shape[0], device=self._device) < wp.to_torch(data.nacon)[0]
        valid &= (geoms >= 0).all(-1) & (world >= 0) & (world < self._num_envs)
        valid &= (wp.to_torch(contact.type) & int(ContactType.CONSTRAINT)) != 0
        a, b = geoms.clamp(0, self._primary_of_geom.numel() - 1).unbind(-1)
        slot_a, slot_b = self._primary_of_geom[a], self._primary_of_geom[b]
        regular = valid & (slot_a >= 0) & self._secondary_of_geom[b]
        reverse = valid & (slot_b >= 0) & self._secondary_of_geom[a]
        # A pair inside one primary group counts once.
        reverse &= ~(regular & (slot_a == slot_b))
        slots = self._data.found.shape[1]
        rows = world.clamp(0, self._num_envs - 1) * slots
        flat = torch.cat((rows + slot_a.clamp_min(0), rows + slot_b.clamp_min(0)))
        counts = torch.zeros(self._num_envs * slots, device=self._device)
        counts.scatter_add_(0, flat, torch.cat((regular, reverse)).float())
        self._data.found[:] = counts.view(self._num_envs, slots)


@configclass
class GeomContactSensorCfg(SensorBaseCfg):
    class_type: type = GeomContactSensor
    prim_path: str = "{ENV_REGEX_NS}/robot"
    name: str = MISSING
    """Scene key of the sensor."""
    primary: ContactMatch = MISSING
    """Each match is one output column."""
    secondary: ContactMatch = MISSING
    """Contacts count when their other shape is in this selection."""


def contact_sensor_cfg(sensor, kind):
    """The task's sensor configuration for the chosen contact sensor."""
    if kind == "geometric":
        return sensor
    raise ValueError(f"contact_sensor must be one of {CONTACT_SENSORS}, got {kind!r}")
