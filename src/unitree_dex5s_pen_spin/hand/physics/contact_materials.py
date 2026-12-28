"""Direct contact-pair materials and logical hand surface slots."""

import re

import torch

from unitree_dex5s_pen_spin.hand.sim.backend import ShapeMaterials

HAND_SURFACE_SLOT_COUNT = 44
_PAD_GEOM_NAME = re.compile(
    r"right_(?:(?:index|middle|ring|little)_finger_silicone_roll[23]|thumb_silicone_yaw[23])_link(?:_[0-9]+)?"
)


def canonical_hand_shape_groups(hand):
    """Group geometry shape IDs by logical outer-surface collider name.

    Ignores internal IMU geometry and collapses multi-part convex decomposition
    suffixes (e.g. ``.../part_0``, ``..._part_1``). Groups are sorted by canonical
    name and each group's shape IDs by original geom name so ``part_0`` is primary.
    """
    names = list(hand.geom_names)
    ids = hand.indexing.shape_ids.tolist()
    if len(ids) != len(names):
        raise ValueError("Mismatched Dex5s collision geometry names and shape IDs")
    grouped: dict[str, list[tuple[str, int]]] = {}
    for name, shape_id in zip(names, ids):
        if "right_imu_link" in name.lower():
            continue
        canonical = re.sub(r"(?:/part_[0-9]+|_part_[0-9]+)$", "", name)
        grouped.setdefault(canonical, []).append((name, shape_id))
    return [
        (canonical, [shape_id for _, shape_id in sorted(grouped[canonical])])
        for canonical in sorted(grouped)
    ]


def ordered_hand_shapes(hand):
    """Preserve the 44 logical outer-surface torsional friction slots in checkpoint order.

    The production USD splits the palm and palm-silicone colliders into two convex
    parts each and adds an internal ``right_imu_link`` collider (47 total). Ignore
    internal IMU geometry and keep the primary representative slot for multi-part
    palm hulls so the 44 outer-surface slots stay aligned.
    """
    groups = canonical_hand_shape_groups(hand)
    if len(groups) != HAND_SURFACE_SLOT_COUNT:
        raise ValueError(
            f"Expected {HAND_SURFACE_SLOT_COUNT} Dex5s outer collision slots, "
            f"got {len(groups)} from {len(hand.geom_names)} geometries"
        )
    return [shape_ids[0] for _, shape_ids in groups]


def sync_split_hand_shape_values(hand, values):
    """Copy each multi-part collider's primary value onto its sibling shapes in place."""
    for _, shape_ids in canonical_hand_shape_groups(hand):
        if len(shape_ids) > 1:
            values[..., shape_ids[1:]] = values[..., shape_ids[:1]]
    return values


def is_dex5s_pad_geom(name: str) -> bool:
    """True for the ten Dex5s finger-pad colliders, ignoring numeric MJWarp suffixes."""
    leaf = str(name).rsplit("/", 1)[-1]
    return _PAD_GEOM_NAME.fullmatch(leaf) is not None


def pair_coefficients(cfg, count, device, *, randomize=False, generator=None):
    buckets = cfg.randomization_buckets
    if isinstance(buckets, bool) or buckets < 1:
        raise ValueError("Invalid contact coefficient bucket count")
    values = []
    for nominal, bounds in (
        (cfg.elastomer_nominal, cfg.elastomer_range),
        (cfg.metal_nominal, cfg.metal_range),
    ):
        if not 0 <= bounds[0] <= nominal <= bounds[1]:
            raise ValueError("Invalid contact coefficient range")
        if not randomize:
            mu = torch.full((count,), float(nominal), device=device)
        elif buckets == 1 or bounds[0] == bounds[1]:
            mu = torch.full((count,), float(sum(bounds) / 2), device=device)
        else:
            grid = torch.linspace(*bounds, buckets, device=device)
            ids = torch.randint(buckets, (count,), device=device, generator=generator)
            mu = grid[ids]
        values.append(mu)
    return tuple(values)


def apply_pair_materials(hand, objects, sim, cfg, *, randomize=False, generator=None):
    materials = ShapeMaterials(hand, sim)
    tagged = materials.mu
    silicone = torch.isclose(tagged, torch.full_like(tagged, 0.8))
    skeleton = torch.isclose(tagged, torch.full_like(tagged, 0.1))
    collision = getattr(materials, "collision_mask", torch.ones_like(tagged, dtype=torch.bool))
    if not bool((silicone | skeleton | ~collision).all()):
        raise ValueError("Missing Dex5s material tags")
    elastomer, metal = pair_coefficients(
        cfg, tagged.shape[0], tagged.device, randomize=randomize, generator=generator
    )
    pair = torch.where(silicone, elastomer[:, None], metal[:, None])
    materials.mu[:] = torch.where(collision, pair, tagged)
    materials.restitution[:] = 0.0
    materials.commit()
    for obj in objects:
        props = ShapeMaterials(obj, sim)
        props.mu[:] = 0.0
        props.restitution[:] = 0.0
        props.commit()
    return silicone[0].clone(), elastomer, metal
