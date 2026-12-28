# SPDX-License-Identifier: BSD-3-Clause
"""RGB and aligned depth preview in camera coordinates."""

import cv2 as cv
import numpy as np

from .segmentation import PROFILES

# Keep the camera image at native resolution so prompt coordinates are exact.
RGB_TOP = 32


def rgb_point(x, y):
    if 0 <= x < 640 and RGB_TOP <= y < RGB_TOP + 480:
        return x, y - RGB_TOP
    return None


def preview(rgb, depth, K, mask, pose, pen, status, *, prompts=()):
    image = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    if mask is not None:
        image[mask] = image[mask] * 0.55 + np.array([50, 235, 90]) * 0.45
        contours, _ = cv.findContours(mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(image, contours, -1, (0, 255, 255), 1)
    scale = np.clip((1250 - depth.astype(float)) * 0.255, 0, 255).astype("uint8")
    aligned = cv.applyColorMap(scale, cv.COLORMAP_TURBO)
    aligned[depth == 0] = 0
    if pose is not None:
        axis = pose[:3, 2] * PROFILES[pen]
        pts = (pose[:3, 3] + np.array([[-1], [0], [1]]) * axis) @ K.T
        if np.all(pts[:, 2] > 0):
            a, c, b = np.rint(pts[:, :2] / pts[:, 2:]).astype(int)
            for panel in (image, aligned):
                cv.line(panel, a, b, (0, 0, 0), 4)
                cv.line(panel, a, b, (0, 255, 255), 2)
                cv.drawMarker(panel, c, (255, 0, 255), cv.MARKER_CROSS, 20, 3)
        status += f" | Z {pose[2, 3] * 1000:.0f} mm"
    elif not prompts:
        status += " | No pose"
    if pen == "cylinder":
        return cylinder_panel(image, aligned, mask, status, prompts)
    for panel, label in [(image, status), (aligned, "Depth 250-1250 mm | black = invalid")]:
        cv.rectangle(panel, (0, 0), (639, 32), (28, 28, 28), -1)
        cv.putText(panel, label, (10, 23), 0, 0.6, (240, 240, 240), 1, cv.LINE_AA)
    return np.hstack((image, aligned))


def cylinder_panel(image, aligned, mask, status, prompts):
    canvas = np.full((576, 968, 3), (34, 26, 19), np.uint8)
    binary = np.zeros_like(image)
    if mask is not None and mask.any():
        binary[mask] = 255
        x, y, w, h = cv.boundingRect(mask.astype("uint8"))
        cv.rectangle(image, (x, y), (x + w - 1, y + h - 1), (59, 235, 92), 2)
    for xy, positive in prompts:
        cv.circle(image, xy, 6, (0, 0, 0), 2)
        cv.circle(image, xy, 5, (50, 250, 100) if positive else (55, 55, 255), -1)
    canvas[RGB_TOP : RGB_TOP + 480, :640] = image
    canvas[32:272, 648:] = cv.resize(aligned, (320, 240), interpolation=cv.INTER_NEAREST)
    canvas[304:544, 648:] = cv.resize(binary, (320, 240), interpolation=cv.INTER_NEAREST)

    def label(x, y, text, color=(226, 231, 233)):
        cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv.LINE_AA)

    accent = (74, 192, 255) if prompts or "No pose" in status else (165, 237, 109)
    label(12, 22, "RGB", accent)
    label(72, 22, status, accent)
    label(656, 22, "ALIGNED DEPTH     250 - 1250 mm")
    label(656, 294, "SAM MASK")
    if mask is not None:
        label(858, 294, f"{mask.sum()} px")
    label(
        12,
        535,
        "Left: add    Right: exclude    Enter: confirm"
        if prompts
        else "Left click the shaft to select or change the pen",
    )
    label(12, 564, "R   Clear selection       Q / Esc   Quit", (191, 168, 142))
    label(656, 565, "Black depth pixels = missing")
    return canvas
