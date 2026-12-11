"""Camera-to-ground planar homography & Inverse Perspective Mapping (IPM) calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass
class GroundCalibration:
    """Stores 3x3 planar homography mapping ground (x_cm, y_cm) <-> image (u, v)."""

    mode: str  # "onboard" or "overhead"
    frame_width: int
    frame_height: int
    h_ground_to_img: np.ndarray  # (3, 3) float64
    h_img_to_ground: np.ndarray  # (3, 3) float64
    method: str = "extrinsics"
    image_points: list[list[float]] | None = None
    ground_points_cm: list[list[float]] | None = None
    # Camera parameters (used for near-plane clipping in angled onboard view)
    mount_height_cm: float = 48.0
    pitch_deg: float = 42.0
    cam_offset_y_cm: float = -30.0

    @classmethod
    def from_onboard_extrinsics(
        cls,
        frame_width: int = 960,
        frame_height: int = 540,
        mount_height_cm: float = 48.0,
        pitch_deg: float = 42.0,
        cam_offset_y_cm: float = -30.0,
        hfov_deg: float = 68.0,
    ) -> GroundCalibration:
        """Compute exact ground-plane homography from physical camera mount geometry.

        Robot-local ground frame (Z = 0):
            x_cm: lateral right (+) / left (-) of nozzle centerline
            y_cm: forward (+) / backward (-) relative to dispensing nozzle
        Camera is located at (0, cam_offset_y_cm, mount_height_cm) tilted down by pitch_deg.
        """
        pitch_rad = math.radians(max(5.0, min(89.5, pitch_deg)))
        hfov_rad = math.radians(max(20.0, min(140.0, hfov_deg)))
        fx = (frame_width * 0.5) / math.tan(hfov_rad * 0.5)
        fy = fx
        cx = frame_width * 0.5
        cy = frame_height * 0.5

        k_mat = np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        sp = math.sin(pitch_rad)
        cp = math.cos(pitch_rad)
        # Ground point (x, y, 0) in camera axes (Xc right, Yc down, Zc forward):
        # Xc = x
        # Yc = -(y - cam_offset_y_cm)*sin(p) + mount_height_cm*cos(p)
        # Zc =  (y - cam_offset_y_cm)*cos(p) + mount_height_cm*sin(p)
        m_cam = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, -sp, cam_offset_y_cm * sp + mount_height_cm * cp],
                [0.0, cp, -cam_offset_y_cm * cp + mount_height_cm * sp],
            ],
            dtype=np.float64,
        )
        h_g2i = k_mat @ m_cam
        h_i2g = np.linalg.inv(h_g2i)
        return cls(
            mode="onboard",
            frame_width=frame_width,
            frame_height=frame_height,
            h_ground_to_img=h_g2i,
            h_img_to_ground=h_i2g,
            method="extrinsics",
            mount_height_cm=mount_height_cm,
            pitch_deg=pitch_deg,
            cam_offset_y_cm=cam_offset_y_cm,
        )

    @classmethod
    def from_overhead_bounds(
        cls,
        frame_width: int = 960,
        frame_height: int = 540,
        x_min_cm: float = -66.0,
        x_max_cm: float = 66.0,
        y_min_cm: float = -20.0,
        y_max_cm: float = 240.0,
        margin_px: int = 36,
    ) -> GroundCalibration:
        """Create a top-down orthographic calibration mapping ground area into the frame."""
        ground_pts = np.array(
            [
                [x_min_cm, y_max_cm],  # top-left in image (far end of row)
                [x_max_cm, y_max_cm],  # top-right
                [x_max_cm, y_min_cm],  # bottom-right (start of row)
                [x_min_cm, y_min_cm],  # bottom-left
            ],
            dtype=np.float32,
        )
        usable_w = max(100, frame_width - 2 * margin_px)
        usable_h = max(100, frame_height - 2 * margin_px)
        span_x = max(1.0, x_max_cm - x_min_cm)
        span_y = max(1.0, y_max_cm - y_min_cm)
        scale = min(usable_w / span_x, usable_h / span_y)
        draw_w = span_x * scale
        draw_h = span_y * scale
        left = (frame_width - draw_w) * 0.5
        top = (frame_height - draw_h) * 0.5
        img_pts = np.array(
            [
                [left, top],
                [left + draw_w, top],
                [left + draw_w, top + draw_h],
                [left, top + draw_h],
            ],
            dtype=np.float32,
        )
        return cls.from_correspondences(
            mode="overhead",
            frame_width=frame_width,
            frame_height=frame_height,
            image_points=img_pts,
            ground_points_cm=ground_pts,
            method="overhead_bounds",
        )

    @classmethod
    def from_correspondences(
        cls,
        mode: str,
        frame_width: int,
        frame_height: int,
        image_points: Sequence[Sequence[float]] | np.ndarray,
        ground_points_cm: Sequence[Sequence[float]] | np.ndarray,
        method: str = "4point",
    ) -> GroundCalibration:
        """Compute homography from 4+ (u, v) <-> (x_cm, y_cm) point pairs."""
        img_arr = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        gnd_arr = np.asarray(ground_points_cm, dtype=np.float64).reshape(-1, 2)
        if len(img_arr) < 4 or len(gnd_arr) != len(img_arr):
            raise ValueError("Need at least 4 matching (image, ground) point pairs.")

        if len(img_arr) == 4:
            h_g2i = cv2.getPerspectiveTransform(
                gnd_arr.astype(np.float32), img_arr.astype(np.float32)
            ).astype(np.float64)
        else:
            h_g2i, _ = cv2.findHomography(gnd_arr, img_arr, method=cv2.RANSAC)
            if h_g2i is None:
                raise ValueError("Failed to compute homography from correspondences.")

        h_i2g = np.linalg.inv(h_g2i)
        return cls(
            mode=mode,
            frame_width=frame_width,
            frame_height=frame_height,
            h_ground_to_img=h_g2i,
            h_img_to_ground=h_i2g,
            method=method,
            image_points=img_arr.tolist(),
            ground_points_cm=gnd_arr.tolist(),
        )

    def ground_to_image(
        self, points_cm: Iterable[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Project ground (x_cm, y_cm) points to image (u, v) pixels.

        Returns NaN for points behind the camera plane (w <= 1e-4).
        """
        pts = np.asarray(points_cm, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
        proj = (self.h_ground_to_img @ hom.T).T
        w = proj[:, 2]
        out = np.full((len(pts), 2), np.nan, dtype=np.float64)
        valid = w > 1e-3
        out[valid, 0] = proj[valid, 0] / w[valid]
        out[valid, 1] = proj[valid, 1] / w[valid]
        return out

    def image_to_ground(
        self, pixels_uv: Iterable[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Project image (u, v) pixels onto ground (x_cm, y_cm) plane."""
        pts = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
        proj = (self.h_img_to_ground @ hom.T).T
        w = proj[:, 2]
        out = np.full((len(pts), 2), np.nan, dtype=np.float64)
        valid = np.abs(w) > 1e-5
        out[valid, 0] = proj[valid, 0] / w[valid]
        out[valid, 1] = proj[valid, 1] / w[valid]
        return out

    def clip_ground_segment(
        self,
        p1_cm: tuple[float, float],
        p2_cm: tuple[float, float],
        min_w: float | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Clip a ground segment against the positive depth half-space w >= min_w.

        Prevents perspective wraparound when a ground line extends behind the camera.
        """
        if min_w is None:
            min_w = 4.0 if self.mode == "onboard" else 1e-3
        w_row = self.h_ground_to_img[2]
        v1 = np.array([p1_cm[0], p1_cm[1], 1.0], dtype=np.float64)
        v2 = np.array([p2_cm[0], p2_cm[1], 1.0], dtype=np.float64)
        w1 = float(w_row @ v1)
        w2 = float(w_row @ v2)
        if w1 < min_w and w2 < min_w:
            return None
        if w1 >= min_w and w2 >= min_w:
            return p1_cm, p2_cm
        t = (min_w - w1) / (w2 - w1)
        t = max(0.0, min(1.0, t))
        ix = p1_cm[0] + t * (p2_cm[0] - p1_cm[0])
        iy = p1_cm[1] + t * (p2_cm[1] - p1_cm[1])
        if w1 < min_w:
            return (ix, iy), p2_cm
        return p1_cm, (ix, iy)

    def build_bev_transform(
        self,
        x_range_cm: tuple[float, float] = (-50.0, 50.0),
        y_range_cm: tuple[float, float] = (5.0, 125.0),
        px_per_cm: float = 3.0,
    ) -> tuple[np.ndarray, int, int]:
        """Return (warp_matrix_img_to_bev, bev_width, bev_height) for Bird's-Eye IPM."""
        x_min, x_max = x_range_cm
        y_min, y_max = y_range_cm
        bev_w = int(round((x_max - x_min) * px_per_cm))
        bev_h = int(round((y_max - y_min) * px_per_cm))

        # Ground (x_cm, y_cm) -> BEV pixel (bx, by) where y_max is at top (by = 0)
        g2b = np.array(
            [
                [px_per_cm, 0.0, -x_min * px_per_cm],
                [0.0, -px_per_cm, y_max * px_per_cm],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        m_img_to_bev = g2b @ self.h_img_to_ground
        return m_img_to_bev, bev_w, bev_h

    def to_dict(self) -> dict:
        data = asdict(self)
        data["h_ground_to_img"] = self.h_ground_to_img.tolist()
        data["h_img_to_ground"] = self.h_img_to_ground.tolist()
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> GroundCalibration:
        return cls(
            mode=raw["mode"],
            frame_width=int(raw["frame_width"]),
            frame_height=int(raw["frame_height"]),
            h_ground_to_img=np.asarray(raw["h_ground_to_img"], dtype=np.float64),
            h_img_to_ground=np.asarray(raw["h_img_to_ground"], dtype=np.float64),
            method=raw.get("method", "loaded"),
            image_points=raw.get("image_points"),
            ground_points_cm=raw.get("ground_points_cm"),
            mount_height_cm=float(raw.get("mount_height_cm", 48.0)),
            pitch_deg=float(raw.get("pitch_deg", 38.0)),
            cam_offset_y_cm=float(raw.get("cam_offset_y_cm", -18.0)),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> GroundCalibration:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
