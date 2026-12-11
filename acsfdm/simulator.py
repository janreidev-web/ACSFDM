"""Synthetic agricultural camera simulator for testing On-board and Overhead vision."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .calibration import GroundCalibration
from .config import CameraMode, GridConfig
from .state_machine import CheckpointType, PlantingStateMachine, RobotState


class PlantingSimulator:
    """Renders realistic synthetic soil frames with planted seeds, fertilizer, and robot sprite."""

    def __init__(
        self,
        grid_cfg: GridConfig,
        px_per_cm: float = 4.0,
        aruco_id: int = 0,
    ) -> None:
        self.grid_cfg = grid_cfg
        self.px_per_cm = px_per_cm
        self.aruco_id = aruco_id

        # World canvas covers x in [-80, +80] cm, y in [-35, line_length + 75] cm
        self.x_min_cm = -80.0
        self.x_max_cm = 80.0
        self.y_min_cm = -35.0
        self.y_max_cm = max(290.0, grid_cfg.line_length_cm + 90.0)

        self.world_w = int(round((self.x_max_cm - self.x_min_cm) * px_per_cm))
        self.world_h = int(round((self.y_max_cm - self.y_min_cm) * px_per_cm))

        # Matrix converting world (wx, wy) -> world image pixel (px, py)
        # Note py=0 corresponds to y_max_cm so forward (+y) goes upward in overhead image
        self.m_world_to_canvas = np.array(
            [
                [px_per_cm, 0.0, -self.x_min_cm * px_per_cm],
                [0.0, -px_per_cm, self.y_max_cm * px_per_cm],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.m_canvas_to_world = np.linalg.inv(self.m_world_to_canvas)

        self.sim_x_cm: float = 0.0
        self.sim_y_cm: float = 0.0
        self.sim_heading_rad: float = 0.0
        self._stamped_checkpoints: set[int] = set()

        self._base_soil = self._build_soil_canvas()
        self._world_canvas = self._base_soil.copy()
        self._aruco_sprite = self._build_aruco_sprite()

    def _world_pt_to_px(self, wx: float, wy: float) -> tuple[int, int]:
        px = int(round((wx - self.x_min_cm) * self.px_per_cm))
        py = int(round((self.y_max_cm - wy) * self.px_per_cm))
        return px, py

    def _build_soil_canvas(self) -> np.ndarray:
        rng = np.random.default_rng(42)
        base = np.full((self.world_h, self.world_w, 3), (44, 62, 86), dtype=np.uint8)

        # Soil noise & organic clods for rich optical-flow features
        noise = rng.normal(0, 14, (self.world_h, self.world_w, 3)).astype(np.int16)
        soil = np.clip(base.astype(np.int16) + noise, 15, 160).astype(np.uint8)
        soil = cv2.GaussianBlur(soil, (3, 3), 0.7)

        # Scatter pebbles & straw specks so Lucas-Kanade optical flow has crisp textures
        for _ in range(2800):
            x = int(rng.integers(4, self.world_w - 4))
            y = int(rng.integers(4, self.world_h - 4))
            r = int(rng.integers(1, 4))
            shade = int(rng.integers(68, 138))
            cv2.circle(soil, (x, y), r, (shade - 22, shade - 8, shade + 10), -1)

        # Subtle tilled furrow shading every 33 cm row
        for row_idx in range(-2, 3):
            rx = row_idx * self.grid_cfg.row_spacing_cm
            p_top = self._world_pt_to_px(rx, self.y_max_cm)
            p_bot = self._world_pt_to_px(rx, self.y_min_cm)
            cv2.line(soil, p_top, p_bot, (36, 52, 72), int(4 * self.px_per_cm))
            cv2.line(
                soil,
                (p_top[0] + int(3 * self.px_per_cm), p_top[1]),
                (p_bot[0] + int(3 * self.px_per_cm), p_bot[1]),
                (56, 78, 105),
                int(1.5 * self.px_per_cm),
            )

        # Red physical end-of-line marker tape across the row at y = line_length_cm
        eol_y = self.grid_cfg.line_length_cm
        p_l = self._world_pt_to_px(-24.0, eol_y)
        p_r = self._world_pt_to_px(24.0, eol_y)
        cv2.line(soil, p_l, p_r, (35, 35, 225), max(6, int(3.2 * self.px_per_cm)))

        return soil

    def _build_aruco_sprite(self) -> np.ndarray:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tag = cv2.aruco.generateImageMarker(d, self.aruco_id, 84)
        bordered = cv2.copyMakeBorder(tag, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        return cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)

    def reset(self, line_length_cm: Optional[float] = None) -> None:
        if line_length_cm is not None and abs(line_length_cm - self.grid_cfg.line_length_cm) > 1.0:
            self.grid_cfg.line_length_cm = line_length_cm
            self.y_max_cm = max(290.0, line_length_cm + 90.0)
            self.world_h = int(round((self.y_max_cm - self.y_min_cm) * self.px_per_cm))
            self.m_world_to_canvas[1, 2] = self.y_max_cm * self.px_per_cm
            self.m_canvas_to_world = np.linalg.inv(self.m_world_to_canvas)
            self._base_soil = self._build_soil_canvas()
        self.sim_x_cm = 0.0
        self.sim_y_cm = 0.0
        self.sim_heading_rad = 0.0
        self._stamped_checkpoints.clear()
        self._world_canvas = self._base_soil.copy()

    def step_physics(self, sm: PlantingStateMachine, dt_s: float) -> None:
        """Advance simulated robot pose when moving, and stamp holes/seeds/fertilizer."""
        if sm.is_moving_allowed:
            dist = self.grid_cfg.robot_speed_cm_s * max(0.0, min(0.2, dt_s))
            self.sim_x_cm += dist * math.sin(self.sim_heading_rad)
            self.sim_y_cm += dist * math.cos(self.sim_heading_rad)

        # Stamp visual hole + seeds / fertilizer once completed
        for cp in sm.checkpoints:
            if cp.completed and cp.index not in self._stamped_checkpoints:
                self._stamped_checkpoints.add(cp.index)
                cx, cy = self._world_pt_to_px(cp.x_cm, cp.y_cm)
                if 0 <= cx < self.world_w and 0 <= cy < self.world_h:
                    cv2.circle(self._world_canvas, (cx, cy), int(2.6 * self.px_per_cm), (20, 26, 36), -1)
                    if cp.checkpoint_type == CheckpointType.SEED:
                        offsets = [(0, 0)] if cp.actual_seeds_counted <= 1 else [(-3, -2), (3, -1), (0, 3)]
                        for ox, oy in offsets[: max(1, cp.actual_seeds_counted)]:
                            cv2.circle(self._world_canvas, (cx + ox, cy + oy), 3, (60, 225, 250), -1)
                    elif cp.checkpoint_type == CheckpointType.FERTILIZER:
                        for ox, oy in [(-4, -2), (4, -3), (-2, 4), (3, 3), (0, 0)]:
                            cv2.circle(self._world_canvas, (cx + ox, cy + oy), 2, (235, 240, 245), -1)

    def render_frame(
        self,
        camera_mode: CameraMode,
        calibration: GroundCalibration,
        sm: PlantingStateMachine,
    ) -> np.ndarray:
        """Render camera frame matching the active perspective (onboard or overhead)."""
        if camera_mode is CameraMode.ONBOARD:
            return self._render_onboard(calibration, sm)
        return self._render_overhead(calibration, sm)

    def _render_onboard(
        self, calibration: GroundCalibration, sm: PlantingStateMachine
    ) -> np.ndarray:
        # Transform robot-local ground (lx, ly) -> world (wx, wy):
        # wx = sim_x + lx*cos(h) + ly*sin(h)
        # wy = sim_y - lx*sin(h) + ly*cos(h)
        ch = math.cos(self.sim_heading_rad)
        sh = math.sin(self.sim_heading_rad)
        m_local_to_world = np.array(
            [
                [ch, sh, self.sim_x_cm],
                [-sh, ch, self.sim_y_cm],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Image (u, v) -> local ground -> world -> canvas px
        m_img_to_canvas = self.m_world_to_canvas @ m_local_to_world @ calibration.h_img_to_ground
        # warpPerspective with WARP_INVERSE_MAP maps dst(u, v) -> src(canvas)
        frame = cv2.warpPerspective(
            self._world_canvas,
            m_img_to_canvas,
            (calibration.frame_width, calibration.frame_height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(155, 185, 205),  # sky above horizon
        )

        # Paint sky above camera horizon if pitch is shallow enough to reveal it
        v_coords = np.arange(calibration.frame_height, dtype=np.float64)
        u_mid = calibration.frame_width * 0.5
        w_vals = (
            calibration.h_img_to_ground[2, 0] * u_mid
            + calibration.h_img_to_ground[2, 1] * v_coords
            + calibration.h_img_to_ground[2, 2]
        )
        # Ground plane points in front of camera satisfy positive depth scale w matching bottom of frame
        bottom_sign = 1.0 if w_vals[-1] >= 0 else -1.0
        sky_rows = (w_vals * bottom_sign) <= 1e-4
        if np.any(sky_rows):
            frame[sky_rows, :] = (165, 195, 215)

        # Draw robot's front dibbler/nozzle bar at bottom center so user sees physical actuation
        w, h = calibration.frame_width, calibration.frame_height
        bar_y = h - 22
        cv2.rectangle(frame, (w // 2 - 90, bar_y), (w // 2 + 90, h), (48, 54, 62), -1)
        act_color = (70, 220, 120)
        if sm.state == RobotState.DIBBLING_HOLE:
            act_color = (0, 180, 255)
            cv2.circle(frame, (w // 2, h - 28), 11, act_color, -1)
        elif sm.state == RobotState.DISPENSING_SEED:
            act_color = (60, 235, 250)
            cv2.circle(frame, (w // 2, h - 28), 9, act_color, -1)
        elif sm.state == RobotState.DISPENSING_FERTILIZER:
            act_color = (240, 245, 250)
            cv2.circle(frame, (w // 2, h - 28), 9, act_color, -1)
        cv2.rectangle(frame, (w // 2 - 90, bar_y), (w // 2 + 90, h), act_color, 2)
        return frame

    def _render_overhead(
        self, calibration: GroundCalibration, sm: PlantingStateMachine
    ) -> np.ndarray:
        # Image (u, v) -> world ground -> canvas px
        m_img_to_canvas = self.m_world_to_canvas @ calibration.h_img_to_ground
        frame = cv2.warpPerspective(
            self._world_canvas,
            m_img_to_canvas,
            (calibration.frame_width, calibration.frame_height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(32, 38, 42),
        )

        # Draw robot chassis + ArUco marker at (sim_x_cm, sim_y_cm)
        # Robot dimensions in ground cm: width 24 cm, length 28 cm
        hw, hl = 12.0, 14.0
        local_rect = np.array([[-hw, hl], [hw, hl], [hw, -hl], [-hw, -hl]], dtype=np.float64)
        ch = math.cos(self.sim_heading_rad)
        sh = math.sin(self.sim_heading_rad)
        rot = np.array([[ch, sh], [-sh, ch]], dtype=np.float64)
        world_rect = (rot @ local_rect.T).T + np.array([self.sim_x_cm, self.sim_y_cm])
        img_rect = calibration.ground_to_image(world_rect)
        if not np.isnan(img_rect).any():
            cv2.fillPoly(frame, [img_rect.astype(np.int32)], (52, 60, 68))
            cv2.polylines(frame, [img_rect.astype(np.int32)], True, (210, 220, 230), 2, cv2.LINE_AA)

        # Project ArUco marker (18x18 cm) onto top of robot chassis
        ms = 9.0
        tag_local = np.array([[-ms, ms], [ms, ms], [ms, -ms], [-ms, -ms]], dtype=np.float64)
        tag_world = (rot @ tag_local.T).T + np.array([self.sim_x_cm, self.sim_y_cm])
        tag_img = calibration.ground_to_image(tag_world)
        if not np.isnan(tag_img).any():
            sh_src, sw_src = self._aruco_sprite.shape[:2]
            src_pts = np.array([[0, 0], [sw_src, 0], [sw_src, sh_src], [0, sh_src]], dtype=np.float32)
            m_tag = cv2.getPerspectiveTransform(src_pts, tag_img.astype(np.float32))
            warped_tag = cv2.warpPerspective(
                self._aruco_sprite, m_tag, (calibration.frame_width, calibration.frame_height)
            )
            mask = np.zeros((calibration.frame_height, calibration.frame_width), dtype=np.uint8)
            cv2.fillPoly(mask, [tag_img.astype(np.int32)], 255)
            frame[mask > 0] = warped_tag[mask > 0]

        # Status LED on front of robot sprite
        led_world = np.array(
            [[self.sim_x_cm + 11.5 * sh, self.sim_y_cm + 11.5 * ch]], dtype=np.float64
        )
        led_img = calibration.ground_to_image(led_world)[0]
        if not np.isnan(led_img).any():
            led_color = (60, 225, 110) if sm.is_moving_allowed else (0, 200, 255)
            if sm.state in (RobotState.LINE_FINISHED, RobotState.ALERT_STOPPED):
                led_color = (50, 60, 255)
            cv2.circle(frame, (int(round(led_img[0])), int(round(led_img[1]))), 5, led_color, -1)

        return frame
