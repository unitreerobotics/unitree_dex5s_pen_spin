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

# Optional per-profile (length_mm, ((max_abs_z_mm, diameter_mm), ...)) for non-250mm / stepped pens.
CYLINDER_GEOMETRY = {}


def validate_cylinder_sections(sections):
    """Validate ((max_abs_z_mm, diameter_mm), ...) as strictly ascending positive bands."""
    if sections is None:
        return None
    previous = None
    validated = []
    for item in sections:
        try:
            limit, diameter = item
        except (TypeError, ValueError) as exc:
            raise ValueError("Cylinder sections must be (max_abs_z_mm, diameter_mm) pairs.") from exc
        limit = float(limit)
        diameter = float(diameter)
        if not (np.isfinite(limit) and limit > 0.0):
            raise ValueError(f"Cylinder section max_abs_z_mm must be positive and finite: {item!r}")
        if not (np.isfinite(diameter) and diameter > 0.0):
            raise ValueError(f"Cylinder section diameter_mm must be positive and finite: {item!r}")
        if previous is not None and limit <= previous:
            raise ValueError("Cylinder section max_abs_z_mm values must be strictly ascending.")
        previous = limit
        validated.append((limit, diameter))
    if not validated:
        raise ValueError("Cylinder sections must not be empty.")
    return tuple(validated)


def cylinder_geometry(profile):
    length, sections = CYLINDER_GEOMETRY.get(profile, (250.0, None))
    if sections is not None:
        sections = validate_cylinder_sections(sections)
    return float(length), sections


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


DEFAULT_COLOR_ALIGN_OFFSET_M = 0.105
DEFAULT_COLOR_ALIGN_RADIUS_M = 0.008
DEFAULT_COLOR_ALIGN_MARGIN = 18.0
DEFAULT_COLOR_ALIGN_MIN_BLUE = 10.0
DEFAULT_COLOR_ALIGN_DEPTH_TOL_M = 0.025
DEFAULT_COLOR_ALIGN_MIN_PIXELS = 6
DEFAULT_COLOR_ALIGN_DARK = 40.0
DEFAULT_COLOR_ALIGN_SATURATED = 250.0
_FLIP_Z = np.diag([1.0, -1.0, -1.0])


class CylinderColorAligner:
    """Orient a bicolor cylinder so +Z points toward the cooler (blue) end.

    Samples symmetric bands near both shaft ends and scores each end by mean
    chromaticity (B - R) in RGB. Each visible frame resolves the sign directly,
    so random 180-degree pose flips from per-frame registration are removed.
    When an end is occluded or contrast is ambiguous, the last aligned axis is
    held for geometric continuity and ``has_lock`` is cleared.
    """

    def __init__(
        self,
        *,
        offset_m=DEFAULT_COLOR_ALIGN_OFFSET_M,
        radius_m=DEFAULT_COLOR_ALIGN_RADIUS_M,
        margin=DEFAULT_COLOR_ALIGN_MARGIN,
        min_blue=DEFAULT_COLOR_ALIGN_MIN_BLUE,
        depth_tol_m=DEFAULT_COLOR_ALIGN_DEPTH_TOL_M,
        min_pixels=DEFAULT_COLOR_ALIGN_MIN_PIXELS,
        dark_level=DEFAULT_COLOR_ALIGN_DARK,
        saturated_level=DEFAULT_COLOR_ALIGN_SATURATED,
    ):
        if offset_m <= 0.0:
            raise ValueError("offset_m must be positive.")
        if radius_m <= 0.0:
            raise ValueError("radius_m must be positive.")
        if margin <= 0.0:
            raise ValueError("margin must be positive.")
        if not np.isfinite(min_blue):
            raise ValueError("min_blue must be finite.")
        if not np.isfinite(depth_tol_m) or depth_tol_m <= 0.0:
            raise ValueError("depth_tol_m must be finite and positive.")
        if min_pixels < 1:
            raise ValueError("min_pixels must be at least 1.")
        self.offset_m = float(offset_m)
        self.radius_m = float(radius_m)
        self.margin = float(margin)
        self.min_blue = float(min_blue)
        self.depth_tol_m = float(depth_tol_m)
        self.min_pixels = int(min_pixels)
        self.dark_level = float(dark_level)
        self.saturated_level = float(saturated_level)
        self._last_axis = None
        self._has_lock = False

    @property
    def has_lock(self):
        return self._has_lock

    def reset(self):
        self._last_axis = None
        self._has_lock = False

    def _end_score(self, rgb, K, point_cam, *, mask=None, depth_mm=None):
        if point_cam[2] <= 1e-6:
            return None
        projected = K @ point_cam
        u = float(projected[0] / projected[2])
        v = float(projected[1] / projected[2])
        height, width = rgb.shape[:2]
        if not (0.0 <= u < width and 0.0 <= v < height):
            return None
        radius_px = self.radius_m * max(float(K[0, 0]), float(K[1, 1])) / float(point_cam[2])
        radius_px = float(np.clip(radius_px, 1.5, 12.0))
        x0 = max(int(np.floor(u - radius_px)), 0)
        x1 = min(int(np.ceil(u + radius_px)) + 1, width)
        y0 = max(int(np.floor(v - radius_px)), 0)
        y1 = min(int(np.ceil(v + radius_px)) + 1, height)
        if x1 <= x0 or y1 <= y0:
            return None
        ys, xs = np.mgrid[y0:y1, x0:x1]
        disk = (xs - u) ** 2 + (ys - v) ** 2 <= radius_px ** 2
        if mask is not None:
            disk = disk & np.asarray(mask[y0:y1, x0:x1], dtype=bool)
        if depth_mm is not None:
            roi_d = np.asarray(depth_mm[y0:y1, x0:x1], dtype=np.float64) * 0.001
            disk = disk & (roi_d > 0.0) & (
                np.abs(roi_d - float(point_cam[2])) <= self.depth_tol_m
            )
        if int(disk.sum()) < self.min_pixels:
            return None
        pixels = rgb[y0:y1, x0:x1][disk].astype(np.float64)
        brightness = pixels.max(axis=1)
        usable = (brightness > self.dark_level) & (brightness < self.saturated_level)
        if int(usable.sum()) < self.min_pixels:
            return None
        usable_pixels = pixels[usable]
        return float(np.mean(usable_pixels[:, 2] - usable_pixels[:, 0]))

    def _end_scores(self, rgb, pose, K, *, mask=None, depth_mm=None):
        axis = pose[:3, 2]
        center = pose[:3, 3]
        plus = self._end_score(
            rgb, K, center + self.offset_m * axis, mask=mask, depth_mm=depth_mm
        )
        minus = self._end_score(
            rgb, K, center - self.offset_m * axis, mask=mask, depth_mm=depth_mm
        )
        if plus is None or minus is None:
            return None
        return plus, minus

    def contrast(self, rgb, pose, K, *, mask=None, depth_mm=None):
        """Return (B - R) contrast between +Z and -Z ends, or None if occluded."""
        scores = self._end_scores(rgb, pose, K, mask=mask, depth_mm=depth_mm)
        if scores is None:
            return None
        plus, minus = scores
        return plus - minus

    def align(self, pose, rgb, K, *, mask=None, depth_mm=None):
        """Return pose with +Z oriented toward the blue end, holding on ambiguity."""
        if pose is None:
            self._has_lock = False
            return None
        scores = self._end_scores(rgb, pose, K, mask=mask, depth_mm=depth_mm)
        if scores is not None:
            plus, minus = scores
            value = plus - minus
            blue_score = max(plus, minus)
        else:
            value = None
            blue_score = None
        if (
            value is not None
            and abs(value) >= self.margin
            and blue_score >= self.min_blue
        ):
            flip = value < 0.0
            self._has_lock = True
        else:
            self._has_lock = False
            flip = self._last_axis is not None and float(
                np.dot(pose[:3, 2], self._last_axis)
            ) < 0.0
        if flip:
            aligned = np.array(pose, dtype=np.float64, copy=True)
            aligned[:3, :3] = pose[:3, :3] @ _FLIP_Z
        else:
            aligned = pose
        axis = np.asarray(aligned[:3, 2], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm > 1e-8:
            self._last_axis = axis / norm
        return aligned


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
