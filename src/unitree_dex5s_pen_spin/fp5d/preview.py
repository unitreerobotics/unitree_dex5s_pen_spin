# SPDX-License-Identifier: BSD-3-Clause
"""RGB and aligned depth preview in camera coordinates."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import cv2 as cv
import numpy as np

from .segmentation import PROFILES

# Keep the camera image at native resolution so prompt coordinates are exact.
RGB_TOP = 32


def _encode_jpeg(image, *, rgb=False):
    if image is None:
        return None
    bgr = cv.cvtColor(image, cv.COLOR_RGB2BGR) if rgb else image
    ok, buffer = cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()


class PreviewServer:
    """Lazy HTTP JPEG preview server bound to loopback with zero idle encoding."""

    def __init__(self, port, host="127.0.0.1"):
        self._lock = threading.Lock()
        self._frame = None
        self._raw = None
        self._counter = 0
        self._cache = {}
        self._server = ThreadingHTTPServer((host, int(port)), _PreviewHandler)
        self._server.preview_state = self
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self):
        return int(self._server.server_address[1])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)

    def update(self, frame_bgr=None, raw_rgb=None):
        with self._lock:
            if frame_bgr is not None:
                self._frame = frame_bgr
            if raw_rgb is not None:
                self._raw = raw_rgb
            self._counter += 1
            self._cache = {}

    def has_frame(self):
        with self._lock:
            return self._frame is not None or self._raw is not None

    def jpeg(self, kind):
        """Encode on demand and cache the result for the current frame counter."""
        with self._lock:
            counter = self._counter
            cached = self._cache.get(kind)
            if cached is not None and cached[0] == counter:
                return cached[1]
            if kind == "frame":
                image, is_rgb = self._frame, False
            elif kind == "raw":
                image, is_rgb = self._raw, True
            else:
                raise ValueError(f"Unknown preview stream kind: {kind}")
            image = None if image is None else image.copy()
        data = _encode_jpeg(image, rgb=is_rgb)
        if data is not None:
            with self._lock:
                if self._counter == counter:
                    self._cache[kind] = (counter, data)
        return data


class _PreviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        state = self.server.preview_state
        path = urlsplit(self.path).path
        if path == "/health":
            payload = json.dumps({"ok": True, "has_frame": state.has_frame()}).encode()
            self._send(200, "application/json", payload)
        elif path in ("/frame.jpg", "/raw.jpg"):
            data = state.jpeg("frame" if path == "/frame.jpg" else "raw")
            if data is None:
                self._send(503, "text/plain", b"No frame available yet")
                return
            self._send(200, "image/jpeg", data)
        else:
            self._send(404, "text/plain", b"Not found")


def rgb_point(x, y):
    if 0 <= x < 640 and RGB_TOP <= y < RGB_TOP + 480:
        return x, y - RGB_TOP
    return None


def preview(rgb, depth, K, mask, pose, pen, status, *, prompts=(), auto_seed=False, profile=None):
    image = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    if mask is not None:
        image[mask] = image[mask] * 0.55 + np.array([50, 235, 90]) * 0.45
        contours, _ = cv.findContours(mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(image, contours, -1, (0, 255, 255), 1)
    scale = np.clip((1250 - depth.astype(float)) * 0.255, 0, 255).astype("uint8")
    aligned = cv.applyColorMap(scale, cv.COLORMAP_TURBO)
    aligned[depth == 0] = 0
    if pose is not None:
        if pen == "cylinder":
            from .selection import cylinder_geometry

            length_mm, _ = cylinder_geometry(profile or pen)
            half_length = length_mm * 0.0005
        else:
            half_length = PROFILES[pen]
        axis = pose[:3, 2] * half_length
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
        return cylinder_panel(image, aligned, mask, status, prompts, auto_seed=auto_seed)
    for panel, label in [(image, status), (aligned, "Depth 250-1250 mm | black = invalid")]:
        cv.rectangle(panel, (0, 0), (639, 32), (28, 28, 28), -1)
        cv.putText(panel, label, (10, 23), 0, 0.6, (240, 240, 240), 1, cv.LINE_AA)
    return np.hstack((image, aligned))


def cylinder_panel(image, aligned, mask, status, prompts, *, auto_seed=False):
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
    hint = (
        "Left: add    Right: exclude    Enter: confirm"
        if prompts
        else (
            "Auto SAM 3 seeding    Left click: manual override"
            if auto_seed
            else "Left click the shaft to select or change the pen"
        )
    )
    reset_hint = (
        "R   Re-acquire            Q / Esc   Quit"
        if auto_seed and not prompts
        else "R   Clear selection       Q / Esc   Quit"
    )
    label(12, 535, hint)
    label(12, 564, reset_hint, (191, 168, 142))
    label(656, 565, "Black depth pixels = missing")
    return canvas
