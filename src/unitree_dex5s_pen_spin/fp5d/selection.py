# SPDX-License-Identifier: BSD-3-Clause
"""Click-selected cylinder. Recover using only the confirmed SAM prompt."""

from pathlib import Path

import cv2 as cv
import numpy as np

from .preview import preview

CYLINDER_TYPES = {
    "black-ring": (18, "cylinder_tip_18mm.ply"),
    "pink-ends": (16, "cylinder_barrel_16mm.ply"),
}


def cylinder_mesh(profile):
    return Path(__file__).with_name(CYLINDER_TYPES[profile][1])


def geometry(depth, K, mask, initial):
    """Estimate projected length and center from the clicked SAM mask."""
    y, x = np.nonzero(mask)
    if not 150 < x.size < 22000:
        return None
    z = depth[y, x]
    good = (z > 150) & (z < 1250)
    if not good.any():
        return None
    z = np.median(z[good])
    xy = np.column_stack((x, y)).astype(np.float32)
    mean, axes = cv.PCACompute(xy, mean=None)
    u, v = ((xy - mean) @ axes.T).T
    lo, hi = np.percentile(u, [1, 99])
    scale = z / K[0, 0]
    length = (hi - lo) * scale
    width = np.ptp(np.percentile(v, [5, 95])) * scale
    if not (100 if initial else 32) < length < 330 or width > 46:
        return None
    center = mean[0] + (lo + hi) * 0.5 * axes[0]
    return length, center, scale


class SelectedCylinder:
    def __init__(self, predictor):
        self.predictor = predictor
        self.reset()

    def reset(self, status="Click held pen on RGB"):
        self.status = status
        self.target = None
        self.misses = 0

    def start(self, rgb, depth, K, mask):
        self.reset("Click shaft again")
        sig = geometry(depth, K, mask, True)
        if sig is None:
            return False
        self.predictor.frame_idx = 0
        self.predictor.load_first_frame(rgb)
        self.predictor.add_new_mask(frame_idx=0, obj_id=1, mask=mask)
        self.target = sig
        return True

    def choose(self, title, rgb, depth, K, clicks):
        """Edit prompts on the exact displayed RGB frame; never publish a frozen pose."""
        self.reset()
        points, labels = [], []
        valid = False
        self.predictor.frame_idx = 0
        self.predictor.load_first_frame(rgb)
        while True:
            while clicks:
                point, positive = clicks.pop(0)
                points.append(point)
                labels.append(positive)
                _, _, logits = self.predictor.add_new_prompt(
                    frame_idx=0, obj_id=1, points=np.float32(points), labels=np.int32(labels)
                )
                mask = (logits[0, 0] > 0).detach().cpu().numpy()
                valid = geometry(depth, K, mask, True) is not None
                status = "Ready to confirm" if valid else "Check both ends and depth"
                panel = preview(
                    rgb,
                    depth,
                    K,
                    mask,
                    None,
                    "cylinder",
                    status,
                    prompts=list(zip(points, labels, strict=True)),
                )
                cv.imshow(title, panel)
            key = cv.waitKey(20)
            if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                return False
            if key == ord("r"):
                return True
            if key in (10, 13, 32) and valid:
                self.start(rgb, depth, K, mask)
                return True

    def _candidate(self, rgb, depth, K):
        ids, logits = self.predictor.track(rgb)
        if list(ids) != [1]:
            return None
        mask = (logits[0, 0] > 0).detach().cpu().numpy()
        sig = geometry(depth, K, mask, False)
        if sig is None:
            return None
        _, center, scale = self.target
        length, xy, ratio = sig
        if length < 100:
            if self.misses or np.linalg.norm(xy - center) * scale > 100:
                return None
            if abs(ratio - scale) * K[0, 0] > 150:
                return None
        self.target = sig
        return mask

    def _forget_drift(self):
        # SAM2 camera predictor keeps the selected frame separately from propagated masks.
        self.predictor.condition_state["output_dict"]["non_cond_frame_outputs"].clear()
        self.predictor.frame_idx = 0
        self.predictor.condition_state["num_frames"] = 1

    def update(self, rgb, depth, K):
        if self.target is None:
            return None, self.status
        mask = self._candidate(rgb, depth, K)
        if mask is None:
            self.misses += 1
            self._forget_drift()
            if self.misses == 1:
                mask = self._candidate(rgb, depth, K)
                if mask is None:
                    self._forget_drift()
            if mask is None:
                return None, "Searching selected pen"
        status = "Recovered" if self.misses else "SAM"
        self.misses = 0
        return mask, status
