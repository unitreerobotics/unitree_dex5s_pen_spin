# SPDX-License-Identifier: BSD-3-Clause
"""Single-image SAM 3 text-prompt auto-detector for palm-workspace pen seeding."""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .selection import SelectedCylinder, geometry

DEFAULT_SAM3_PROMPTS = ("pen", "marker", "stick")
DEFAULT_SAM3_CKPT = Path.home() / ".cache/sam3/sam3.pt"
DEFAULT_PALM_RADIUS_M = 0.25
# Target center of the palm workspace in the palm_link frame, metres.
PALM_WORKSPACE_CENTER_M = np.array([0.0, 0.09, 0.06], dtype=np.float64)
MIN_VALID_DEPTH_PIXELS = 150
HIGH_CONFIDENCE_EARLY_EXIT = 0.65
# Early exit requires the high-confidence candidate to be near the workspace center.
WORKSPACE_EARLY_EXIT_RADIUS_M = 0.08
DEFAULT_DETECT_INTERVAL_S = 0.25
DEFAULT_REACQUIRE_MISSES = 15
DEFAULT_REJECT_REACQUIRE = 15


@dataclass(frozen=True)
class Detection:
    """One binary mask candidate produced by SAM 3 for a text prompt."""

    mask: np.ndarray
    score: float
    prompt: str
    box: tuple[float, float, float, float] | None = None


def clean_seed_mask(mask: np.ndarray, depth_mm: np.ndarray, *, erode: bool = True) -> np.ndarray:
    """Keep the main shaft component(s), merging collinear occluded segments, and strip a 1 px halo."""
    binary = np.asarray(mask, dtype=bool)
    if binary.shape != depth_mm.shape[:2]:
        raise ValueError(
            f"Mask shape {binary.shape} does not match depth shape {depth_mm.shape[:2]}."
        )
    if not binary.any():
        return binary
    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(binary.astype(np.uint8))
    if num_labels <= 1:
        return np.zeros_like(binary, dtype=bool)
    largest_id = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    largest = labels == largest_id
    kept = largest.copy()
    valid_depth = (depth_mm > 150) & (depth_mm < 1250)

    if num_labels > 2:
        largest_z = depth_mm[largest & valid_depth]
        if largest_z.size >= 30:
            z0 = float(np.median(largest_z))
            y0, x0 = np.nonzero(largest)
            pts0 = np.column_stack((x0, y0)).astype(np.float32)
            mean0, axes0 = cv.PCACompute(pts0, mean=None)
            _, v0 = ((pts0 - mean0) @ axes0.T).T
            w0 = max(float(np.ptp(np.percentile(v0, [5, 95]))), 8.0)

            other_ids = sorted(
                (cid for cid in range(1, num_labels) if cid != largest_id),
                key=lambda cid: int(stats[cid, cv.CC_STAT_AREA]),
                reverse=True,
            )
            for cid in other_ids:
                if int(stats[cid, cv.CC_STAT_AREA]) < 120:
                    continue
                comp = labels == cid
                comp_z = depth_mm[comp & valid_depth]
                if comp_z.size < 30 or abs(float(np.median(comp_z)) - z0) > 100.0:
                    continue
                trial = kept | comp
                yt, xt = np.nonzero(trial)
                pts_trial = np.column_stack((xt, yt)).astype(np.float32)
                mean_t, axes_t = cv.PCACompute(pts_trial, mean=None)
                _, v_trial = ((pts_trial - mean_t) @ axes_t.T).T
                if float(np.ptp(np.percentile(v_trial, [5, 95]))) > max(2.0 * w0, 36.0):
                    continue
                yk, xk = np.nonzero(kept)
                yc, xc = np.nonzero(comp)
                pts_kept = np.column_stack((xk, yk)).astype(np.float32)
                pts_comp = np.column_stack((xc, yc)).astype(np.float32)
                u_kept, _ = ((pts_kept - mean_t) @ axes_t.T).T
                u_comp, v_comp = ((pts_comp - mean_t) @ axes_t.T).T
                if float(np.percentile(np.abs(v_comp), 90)) > max(1.8 * w0, 28.0):
                    continue
                gap = max(0.0, float(max(u_comp.min() - u_kept.max(), u_kept.min() - u_comp.max())))
                if gap > 160.0:
                    continue
                kept = trial

    if not erode:
        return kept
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    eroded = cv.erode(kept.astype(np.uint8), kernel, iterations=1).astype(bool)
    if (eroded & valid_depth).sum() >= 200:
        return eroded
    return kept


def mask_median_3d_cam(
    depth_mm: np.ndarray, K: np.ndarray, mask: np.ndarray
) -> np.ndarray | None:
    """Back-project valid depth pixels in mask to camera-frame metres (median XYZ)."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    z_mm = depth_mm[ys, xs].astype(np.float64)
    good = (z_mm > 150.0) & (z_mm < 1250.0)
    if not good.any():
        return None
    z_m = z_mm[good] * 1e-3
    x_m = (xs[good].astype(np.float64) - float(K[0, 2])) * z_m / float(K[0, 0])
    y_m = (ys[good].astype(np.float64) - float(K[1, 2])) * z_m / float(K[1, 1])
    pts_m = np.column_stack((x_m, y_m, z_m))
    return np.median(pts_m, axis=0)


def _select_pen_candidate_ranked(
    detections: Sequence[Detection],
    depth_mm: np.ndarray,
    K: np.ndarray,
    *,
    T_palm_color: np.ndarray | None = None,
    palm_radius_m: float = DEFAULT_PALM_RADIUS_M,
) -> tuple[Detection | None, float]:
    """Pick the best geometry-valid pen candidate and return it alongside its rank score."""
    height, width = depth_mm.shape[:2]
    center_img = np.array([width * 0.5, height * 0.5], dtype=np.float64)
    diag_half = float(np.hypot(width * 0.5, height * 0.5)) or 1.0

    best_rank = -np.inf
    best: Detection | None = None
    for det in detections:
        mask = clean_seed_mask(det.mask, depth_mm)
        valid_depth_px = int((mask & (depth_mm > 150) & (depth_mm < 1250)).sum())
        if valid_depth_px <= MIN_VALID_DEPTH_PIXELS:
            continue
        sig = geometry(depth_mm, K, mask, True)
        if sig is None:
            continue
        p_cam = mask_median_3d_cam(depth_mm, K, mask)
        if p_cam is None:
            continue
        if T_palm_color is not None:
            p_palm = T_palm_color[:3, :3] @ p_cam + T_palm_color[:3, 3]
            if float(np.linalg.norm(p_palm)) > palm_radius_m:
                continue
            rank = float(det.score) - 2.0 * float(np.linalg.norm(p_palm - PALM_WORKSPACE_CENTER_M))
        else:
            center_xy = np.asarray(sig[1], dtype=np.float64)
            center_dist_norm = float(np.linalg.norm(center_xy - center_img)) / diag_half
            rank = float(det.score) - 0.35 * float(p_cam[2]) - 0.20 * center_dist_norm
        if rank > best_rank:
            best_rank = rank
            best = Detection(mask=mask, score=float(det.score), prompt=det.prompt, box=det.box)
    return best, best_rank


def select_pen_candidate(
    detections: Sequence[Detection],
    depth_mm: np.ndarray,
    K: np.ndarray,
    *,
    T_palm_color: np.ndarray | None = None,
    palm_radius_m: float = DEFAULT_PALM_RADIUS_M,
) -> Detection | None:
    """Pick the best geometry-valid pen candidate in the palm workspace or foreground."""
    best, _ = _select_pen_candidate_ranked(
        detections,
        depth_mm,
        K,
        T_palm_color=T_palm_color,
        palm_radius_m=palm_radius_m,
    )
    return best


class Sam3Detector:
    """Single-image SAM 3 text-prompt detector (no video memory bank)."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_SAM3_CKPT,
        prompts: Sequence[str] = DEFAULT_SAM3_PROMPTS,
        *,
        threshold: float = 0.35,
        device: str = "cuda",
        resolution: int = 1008,
    ):
        ckpt = Path(checkpoint_path).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"SAM 3 checkpoint not found: {ckpt}. Set SAM3_CKPT or pass --sam3-ckpt."
            )
        cleaned = tuple(p.strip() for p in prompts if p and p.strip())
        if not cleaned:
            raise ValueError("SAM 3 prompts must contain at least one non-empty string.")
        if not (0.0 < threshold < 1.0):
            raise ValueError("SAM 3 confidence threshold must be in (0, 1).")

        self.checkpoint_path = ckpt.resolve(strict=True)
        self.prompts = cleaned
        self.threshold = float(threshold)
        self.device = device
        self.resolution = int(resolution)

        import sam3
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        bpe_path = Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if not bpe_path.is_file():
            raise FileNotFoundError(f"SAM 3 BPE vocabulary not found: {bpe_path}")

        autocast_off = (
            torch.autocast("cuda", enabled=False)
            if self.device.startswith("cuda") and torch.cuda.is_available()
            else nullcontext()
        )
        with torch.inference_mode(False), autocast_off:
            self.model = build_sam3_image_model(
                bpe_path=str(bpe_path),
                device=self.device,
                eval_mode=True,
                checkpoint_path=str(self.checkpoint_path),
                load_from_HF=False,
                enable_segmentation=True,
                enable_inst_interactivity=False,
                compile=False,
            )
            self.processor = Sam3Processor(
                self.model,
                resolution=self.resolution,
                device=self.device,
                confidence_threshold=self.threshold,
            )
        if self.device.startswith("cuda") and torch.cuda.is_available():
            from PIL import Image

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                warm_state = self.processor.set_image(Image.new("RGB", (640, 480)))
                self.processor.set_text_prompt(self.prompts[0], warm_state)
            del warm_state
            torch.cuda.empty_cache()

    def detect_for_prompt(self, state: dict, prompt: str) -> list[Detection]:
        """Run one text prompt against a cached image state and return sorted candidates."""
        out = self.processor.set_text_prompt(prompt, state)
        masks = out.get("masks")
        scores = out.get("scores")
        boxes = out.get("boxes")
        if masks is None or scores is None:
            return []

        masks_np = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
        scores_np = (
            scores.detach().float().cpu().numpy()
            if hasattr(scores, "detach")
            else np.asarray(scores, dtype=np.float32)
        )
        boxes_np = None
        if boxes is not None:
            boxes_np = (
                boxes.detach().float().cpu().numpy()
                if hasattr(boxes, "detach")
                else np.asarray(boxes, dtype=np.float32)
            )

        if masks_np.ndim == 4 and masks_np.shape[1] == 1:
            masks_np = masks_np[:, 0]
        scores_np = np.atleast_1d(scores_np)
        if masks_np.ndim != 3 or scores_np.size == 0:
            return []

        count = min(int(masks_np.shape[0]), int(scores_np.shape[0]))
        detections: list[Detection] = []
        for idx in range(count):
            box = None
            if boxes_np is not None and boxes_np.ndim == 2 and idx < boxes_np.shape[0] and boxes_np.shape[1] >= 4:
                row = boxes_np[idx]
                box = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            raw_mask = masks_np[idx]
            if raw_mask.dtype == np.bool_:
                mask_bool = raw_mask
            elif np.issubdtype(raw_mask.dtype, np.floating):
                finite = np.isfinite(raw_mask)
                values = raw_mask[finite]
                # Probability tensors live in [0, 1]; signed or >1 values are logits.
                if values.size and float(values.min()) >= 0.0 and float(values.max()) <= 1.0:
                    mask_bool = finite & (raw_mask > 0.5)
                else:
                    mask_bool = finite & (raw_mask > 0.0)
            else:
                mask_bool = raw_mask > 0
            detections.append(
                Detection(
                    mask=mask_bool,
                    score=float(scores_np[idx]),
                    prompt=prompt,
                    box=box,
                )
            )
        detections.sort(key=lambda det: det.score, reverse=True)
        return detections

    def detect_best(
        self,
        rgb: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        *,
        T_palm_color: np.ndarray | None = None,
        palm_radius_m: float = DEFAULT_PALM_RADIUS_M,
    ) -> Detection | None:
        """Encode rgb once and return the best valid pen candidate across prompts.

        Every prompt is evaluated unless a high-confidence candidate also sits
        near the palm workspace center, so a later prompt can outrank an early one.
        """
        import torch
        from PIL import Image

        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.startswith("cuda")
            else nullcontext()
        )
        best: Detection | None = None
        best_rank = -np.inf
        with torch.inference_mode(), autocast_ctx:
            state = self.processor.set_image(Image.fromarray(rgb))
            for prompt in self.prompts:
                dets = self.detect_for_prompt(state, prompt)
                if not dets:
                    continue
                chosen, rank = _select_pen_candidate_ranked(
                    dets,
                    depth_mm,
                    K,
                    T_palm_color=T_palm_color,
                    palm_radius_m=palm_radius_m,
                )
                if chosen is None:
                    continue
                if rank > best_rank:
                    best_rank = rank
                    best = chosen
                if chosen.score >= HIGH_CONFIDENCE_EARLY_EXIT and _near_workspace_center(
                    chosen, depth_mm, K, T_palm_color
                ):
                    return chosen
        return best


def _near_workspace_center(detection, depth_mm, K, T_palm_color):
    if T_palm_color is None:
        return False
    p_cam = mask_median_3d_cam(depth_mm, K, detection.mask)
    if p_cam is None:
        return False
    p_palm = T_palm_color[:3, :3] @ p_cam + T_palm_color[:3, 3]
    return bool(np.linalg.norm(p_palm - PALM_WORKSPACE_CENTER_M) <= WORKSPACE_EARLY_EXIT_RADIUS_M)


class AutoCylinder(SelectedCylinder):
    """Click-free cylinder tracker seeded by SAM 3 and tracked by SAM 2.1."""

    def __init__(
        self,
        predictor,
        detector: Sam3Detector,
        *,
        T_palm_color: np.ndarray | None = None,
        palm_radius_m: float = DEFAULT_PALM_RADIUS_M,
        detect_interval_s: float = DEFAULT_DETECT_INTERVAL_S,
        reacquire_misses: int = DEFAULT_REACQUIRE_MISSES,
    ):
        if palm_radius_m <= 0:
            raise ValueError("palm_radius_m must be positive.")
        if detect_interval_s < 0:
            raise ValueError("detect_interval_s must be non-negative.")
        if reacquire_misses < 1:
            raise ValueError("reacquire_misses must be at least 1.")
        self.detector = detector
        self.T_palm_color = T_palm_color
        self.palm_radius_m = float(palm_radius_m)
        self.detect_interval_s = float(detect_interval_s)
        self.reacquire_misses = int(reacquire_misses)
        self.last_detect_t = -np.inf
        self.last_prompt = ""
        self.last_score = 0.0
        super().__init__(predictor)

    def reset(self, status: str = "SAM3: searching pen"):
        super().reset(status)
        self.last_detect_t = -np.inf
        self.last_prompt = ""
        self.last_score = 0.0

    def start(self, rgb, depth, K, mask):
        last_detect_t = self.last_detect_t
        ok = super().start(rgb, depth, K, mask)
        self.last_detect_t = last_detect_t
        if not ok:
            self.status = "SAM3: searching pen"
        return ok

    def _try_auto_seed(self, rgb, depth, K):
        now = time.monotonic()
        if now - self.last_detect_t < self.detect_interval_s:
            return None, self.status
        det = self.detector.detect_best(
            rgb,
            depth,
            K,
            T_palm_color=self.T_palm_color,
            palm_radius_m=self.palm_radius_m,
        )
        self.last_detect_t = time.monotonic()
        if det is None:
            return None, self.status
        if not self.start(rgb, depth, K, det.mask):
            return None, self.status
        self.last_prompt = det.prompt
        self.last_score = float(det.score)
        self.status = f"SAM3({det.prompt} {det.score:.2f})"
        return det.mask, self.status

    def update(self, rgb, depth, K):
        if self.target is None:
            return self._try_auto_seed(rgb, depth, K)
        mask, status = super().update(rgb, depth, K)
        if mask is None and self.misses >= self.reacquire_misses:
            self.reset("SAM3: re-acquiring")
            return self._try_auto_seed(rgb, depth, K)
        return mask, status
