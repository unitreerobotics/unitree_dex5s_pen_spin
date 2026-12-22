"""Project solver contact slots onto the link order used in the replay buffer."""

import torch

from unitree_dex5s_pen_spin.backend.contacts import ContactMatch, GeomContactSensorCfg

from .config.constants import DEX5S_LINKS


def hand_pen_sensor_cfg():
    return GeomContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/robot",
        name="hand_pen_contact",
        primary=ContactMatch(mode="body", pattern=DEX5S_LINKS),
        secondary=ContactMatch(entity="object", mode="geom", pattern=".*"),
    )


class HandPenContactBinding:
    def __init__(self, sensor, device):
        self.sensor = sensor
        self.names = DEX5S_LINKS
        slots = [sensor.primary_names.index(name) for name in self.names]
        self.indices = torch.tensor(slots, device=device, dtype=torch.long)

    def read(self):
        ordered = self.sensor.data.found.index_select(1, self.indices)
        return (ordered > 0).float()
