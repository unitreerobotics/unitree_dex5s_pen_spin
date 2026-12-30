# SPDX-License-Identifier: BSD-3-Clause
"""Pen-specific seeds and shared SAM 2.1 video propagation."""

from pathlib import Path

import cv2 as cv
import numpy as np

PROFILES = {"orange": 0.107, "cylinder": 0.105}
MODELS = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}


def orange_seed(rgb, depth_mm):
    mask = cv.inRange(cv.cvtColor(rgb, cv.COLOR_RGB2HSV), (4, 140, 110), (24, 255, 255))
    mask[(depth_mm < 150) | (depth_mm > 850)] = 0
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = stats[:, cv.CC_STAT_AREA] >= 100
    keep[0] = False
    return keep[labels]


def registration_mask(pen, rgb, depth_mm, mask):
    """Keep the full SAM object for propagation even when FP uses the shaft."""
    if pen == "orange":
        shaft = mask & orange_seed(rgb, depth_mm)
        if shaft.sum() > 450:
            return shaft, "Shaft"
    return mask & (depth_mm > 150) & (depth_mm < 1250), "Whole pen"


def build_predictor(root: Path, size: str):
    from sam2.build_sam import build_sam2_camera_predictor

    name = f"sam2.1_hiera_{size}.pt"
    candidates = (
        root / "checkpoints" / name,
        root / "checkpoints" / "sam2.1" / name,
    )
    ckpt = next((p for p in candidates if p.is_file()), candidates[0])
    return build_sam2_camera_predictor(
        f"configs/sam2.1/sam2.1_hiera_{MODELS[size]}.yaml",
        str(ckpt.resolve(strict=True)),
    )


def orange_caps(pose, K, shape):
    """Project the two 36 x 18 x 18 mm end blocks, including their uncolored faces."""
    cap = np.zeros(shape, np.uint8)
    corners = np.array([[x, y, z] for x in (-0.009, 0.009) for y in (-0.009, 0.009) for z in (0.089, 0.125)])
    complete = True
    for sign in (-1, 1):
        xyz = sign * corners @ pose[:3, :3].T + pose[:3, 3]
        if np.any(xyz[:, 2] <= 0):
            return cap.astype(bool), False
        pixels = xyz @ K.T
        uv = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
        if np.any(uv < 0) or np.any(uv >= shape[::-1]):
            complete = False
        cv.fillConvexPoly(cap, cv.convexHull(uv), 1)
    return cap.astype(bool), complete


class OrangePen:
    def __init__(self, predictor, locate):
        self.locate = locate
        self.partial = False
        self.predictor = predictor
        self.active = False

    def update(self, rgb, depth_mm, K):
        propagated = None
        if self.active:
            ids, logits = self.predictor.track(rgb)
            if list(ids) != [1]:
                raise RuntimeError("Unexpected SAM object ID")
            mask = (logits[0, 0] > 0).detach().cpu().numpy()
            if 150 < mask.sum() < 22000:
                if not self.partial:
                    return mask, "SAM"
                propagated = mask
            else:
                self.active = False
        mask = orange_seed(rgb, depth_mm)
        pose = self.locate(rgb, depth_mm, K, mask) if mask.sum() > 450 else None
        if pose is None:
            return (propagated, "SAM") if propagated is not None else (None, "No seed")
        caps, complete = orange_caps(pose, K, mask.shape)
        if not complete and propagated is not None:
            return propagated, "SAM"
        self.partial = not complete
        mask |= caps
        self.predictor.frame_idx = 0
        self.predictor.load_first_frame(rgb)
        self.predictor.add_new_mask(frame_idx=0, obj_id=1, mask=mask)
        self.active = True
        return mask, "Init"
