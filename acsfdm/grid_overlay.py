"""Projects calibrated planting gridlines, stop checkpoints, and robot status HUD onto frames."""

from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

from .calibration import GroundCalibration
from .config import CameraMode, GridConfig
from .state_machine import CheckpointType, PlantingStateMachine, RobotState
from .vision_tracker import VisionObservation


def _world_to_local(
    wx: float,
    wy: float,
    robot_x_cm: float,
    robot_y_cm: float,
    heading_rad: float,
) -> tuple[float, float]:
    dx = wx - robot_x_cm
    dy = wy - robot_y_cm
    ch = math.cos(heading_rad)
    sh = math.sin(heading_rad)
    lx = dx * ch - dy * sh
    ly = dx * sh + dy * ch
    return lx, ly


def _project_segment(
    calibration: GroundCalibration,
    p1_ground: tuple[float, float],
    p2_ground: tuple[float, float],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    clipped = calibration.clip_ground_segment(p1_ground, p2_ground)
    if clipped is None:
        return None
    px = calibration.ground_to_image([clipped[0], clipped[1]])
    if np.isnan(px).any():
        return None
    pt1 = (int(round(px[0, 0])), int(round(px[0, 1])))
    pt2 = (int(round(px[1, 0])), int(round(px[1, 1])))
    return pt1, pt2


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 12,
) -> None:
    dist = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if dist < 2.0:
        return
    steps = max(1, int(dist // dash_px))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        a = (int(round(pt1[0] + t0 * (pt2[0] - pt1[0]))), int(round(pt1[1] + t0 * (pt2[1] - pt1[1]))))
        b = (int(round(pt1[0] + t1 * (pt2[0] - pt1[0]))), int(round(pt1[1] + t1 * (pt2[1] - pt1[1]))))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def render_grid_overlay(
    frame_bgr: np.ndarray,
    calibration: GroundCalibration,
    camera_mode: CameraMode,
    sm: PlantingStateMachine,
    obs: VisionObservation,
    grid_cfg: GridConfig,
    show_bev_inset: bool = True,
) -> np.ndarray:
    """Return annotated BGR frame with projected planting gridlines, stop points, and HUD."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    def to_cal_frame(wx: float, wy: float) -> tuple[float, float]:
        if camera_mode is CameraMode.ONBOARD:
            return _world_to_local(wx, wy, sm.robot_x_cm, sm.robot_y_cm, sm.robot_heading_rad)
        return wx, wy

    # 1. Parallel longitudinal row gridlines spaced every row_spacing_cm (33 cm)
    y_start = -15.0 if camera_mode is CameraMode.OVERHEAD else max(-15.0, sm.robot_y_cm - 20.0)
    y_end = grid_cfg.line_length_cm + 20.0

    for row_idx in range(-grid_cfg.num_side_rows, grid_cfg.num_side_rows + 1):
        wx = row_idx * grid_cfg.row_spacing_cm
        # Sample into short segments so perspective clipping handles any angle cleanly
        y_vals = np.linspace(y_start, y_end, 16)
        for j in range(len(y_vals) - 1):
            p1 = to_cal_frame(wx, float(y_vals[j]))
            p2 = to_cal_frame(wx, float(y_vals[j + 1]))
            seg = _project_segment(calibration, p1, p2)
            if seg is None:
                continue
            if row_idx == 0:
                cv2.line(out, seg[0], seg[1], (255, 220, 40), 2, cv2.LINE_AA)
            else:
                _draw_dashed_line(out, seg[0], seg[1], (180, 190, 120), 1, dash_px=10)

        # Label row spacing at visible bottom/start
        lbl_y = max(15.0, sm.robot_y_cm + 30.0) if camera_mode is CameraMode.ONBOARD else 10.0
        lbl_gnd = to_cal_frame(wx, lbl_y)
        clipped = calibration.clip_ground_segment(lbl_gnd, (lbl_gnd[0], lbl_gnd[1] + 1.0))
        if clipped is not None:
            px = calibration.ground_to_image([lbl_gnd])[0]
            if not np.isnan(px).any() and 15 < px[0] < w - 55 and 25 < px[1] < h - 15:
                tag = "ROW 0" if row_idx == 0 else f"{wx:+.0f}cm"
                cv2.putText(
                    out,
                    tag,
                    (int(px[0]) - 24, int(px[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 235, 90) if row_idx == 0 else (185, 200, 150),
                    1,
                    cv2.LINE_AA,
                )

    # 2. Active row corridor boundary (+/- 14 cm)
    for side_x in (-14.0, 14.0):
        y_vals = np.linspace(y_start, y_end, 16)
        for j in range(len(y_vals) - 1):
            seg = _project_segment(
                calibration,
                to_cal_frame(side_x, float(y_vals[j])),
                to_cal_frame(side_x, float(y_vals[j + 1])),
            )
            if seg is not None:
                _draw_dashed_line(out, seg[0], seg[1], (80, 150, 95), 1, dash_px=14)

    # 3. Stop Checkpoints (S = Seed, F = Fertilizer +7in, EOL = End of Line)
    cur_cp = sm.current_checkpoint
    for cp in sm.checkpoints:
        # Skip far-behind checkpoints in onboard view
        if camera_mode is CameraMode.ONBOARD and cp.y_cm < sm.robot_y_cm - 12.0:
            continue
        p_left = to_cal_frame(-16.0, cp.y_cm)
        p_right = to_cal_frame(16.0, cp.y_cm)
        p_mid = to_cal_frame(0.0, cp.y_cm)
        seg = _project_segment(calibration, p_left, p_right)
        if seg is None:
            continue

        is_active = cur_cp is not None and cp.index == cur_cp.index
        if cp.checkpoint_type == CheckpointType.LINE_END:
            color = (40, 45, 245)
            _draw_dashed_line(out, seg[0], seg[1], color, 3, dash_px=10)
            label = f"EOL {cp.y_cm:.0f}cm"
        elif cp.checkpoint_type == CheckpointType.SEED:
            color = (70, 225, 110) if cp.completed else ((0, 255, 255) if is_active else (50, 195, 90))
            cv2.line(out, seg[0], seg[1], color, 3 if is_active else 2, cv2.LINE_AA)
            label = f"S{cp.hole_number} ({cp.y_cm:.0f}cm)"
        else:
            color = (40, 165, 255) if cp.completed else ((0, 215, 255) if is_active else (30, 145, 235))
            cv2.line(out, seg[0], seg[1], color, 3 if is_active else 2, cv2.LINE_AA)
            label = f"F{cp.hole_number} +7\""

        mid_px = calibration.ground_to_image([p_mid])[0]
        if not np.isnan(mid_px).any():
            mx, my = int(round(mid_px[0])), int(round(mid_px[1]))
            if 10 <= mx < w - 10 and 20 <= my < h - 10:
                if cp.checkpoint_type == CheckpointType.SEED:
                    cv2.circle(out, (mx, my), 7 if is_active else 5, color, -1 if cp.completed else 2, cv2.LINE_AA)
                elif cp.checkpoint_type == CheckpointType.FERTILIZER:
                    pts = np.array([[mx, my - 7], [mx + 7, my], [mx, my + 7], [mx - 7, my]], np.int32)
                    if cp.completed:
                        cv2.fillPoly(out, [pts], color)
                    else:
                        cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
                lbl_pos = (
                    (max(8, seg[0][0] - 92), seg[0][1] + 4)
                    if cp.checkpoint_type == CheckpointType.LINE_END
                    else (seg[1][0] + 6, seg[1][1] + 4)
                )
                cv2.putText(
                    out,
                    label,
                    lbl_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    # 4. Robot / Nozzle Reticle & Detected Marker Outline
    if camera_mode is CameraMode.ONBOARD:
        # Nozzle reference target on ground at (0, 0 cm)
        clipped = calibration.clip_ground_segment((0.0, 0.0), (0.0, 10.0))
        if clipped is not None:
            noz_px = calibration.ground_to_image([clipped[0]])[0]
            if not np.isnan(noz_px).any():
                nx, ny = int(round(noz_px[0])), int(round(noz_px[1]))
                ny = min(h - 28, max(30, ny))
                cv2.circle(out, (nx, ny), 14, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.line(out, (nx - 22, ny), (nx + 22, ny), (0, 230, 255), 2, cv2.LINE_AA)
                cv2.line(out, (nx, ny - 16), (nx, ny + 16), (0, 230, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    out,
                    "NOZZLE TARGET",
                    (nx + 18, ny + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
    else:
        if obs.marker_corners_px:
            poly = np.asarray(obs.marker_corners_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [poly], True, (0, 255, 255), 2, cv2.LINE_AA)
        r_px = calibration.ground_to_image([(sm.robot_x_cm, sm.robot_y_cm)])[0]
        fwd_px = calibration.ground_to_image(
            [
                (
                    sm.robot_x_cm + 16.0 * math.sin(sm.robot_heading_rad),
                    sm.robot_y_cm + 16.0 * math.cos(sm.robot_heading_rad),
                )
            ]
        )[0]
        if not np.isnan(r_px).any() and not np.isnan(fwd_px).any():
            p0 = (int(round(r_px[0])), int(round(r_px[1])))
            p1 = (int(round(fwd_px[0])), int(round(fwd_px[1])))
            cv2.circle(out, p0, 8, (0, 240, 255), 2, cv2.LINE_AA)
            cv2.arrowedLine(out, p0, p1, (0, 240, 255), 2, cv2.LINE_AA, tipLength=0.3)

    # 5. Top HUD Status Banner
    overlay_bar = out.copy()
    cv2.rectangle(overlay_bar, (0, 0), (w, 54), (18, 22, 26), -1)
    cv2.addWeighted(overlay_bar, 0.72, out, 0.28, 0, out)

    state_colors = {
        RobotState.MOVING_FORWARD: (60, 220, 120),
        RobotState.STOPPED_AT_POINT: (0, 220, 255),
        RobotState.DIBBLING_HOLE: (0, 185, 255),
        RobotState.DISPENSING_SEED: (75, 245, 165),
        RobotState.DISPENSING_FERTILIZER: (50, 175, 255),
        RobotState.LINE_FINISHED: (60, 80, 255),
        RobotState.ALERT_STOPPED: (40, 60, 255),
        RobotState.PAUSED: (180, 180, 180),
        RobotState.READY: (230, 210, 80),
        RobotState.POWER_OFF: (110, 110, 110),
    }
    st_color = state_colors.get(sm.state, (220, 220, 220))
    cv2.circle(out, (18, 27), 8, st_color, -1, cv2.LINE_AA)

    hud_top = (
        f"ACSFDM [{camera_mode.value.upper()}] | {sm.state.value} | "
        f"MODE: {sm.seed_mode.value} ({sm.seed_mode.seeds_per_hole} seed) | "
        f"Y={sm.robot_y_cm:.1f}/{grid_cfg.line_length_cm:.0f}cm | "
        f"NEXT STOP: {sm.distance_to_next_stop_cm:.1f}cm"
    )
    cv2.putText(out, hud_top, (34, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 250), 1, cv2.LINE_AA)

    hud_sub = (
        f"Track: {obs.tracking_method} ({'OK' if obs.tracking_ok else 'LOST'}) | "
        f"Lat Err: {sm.robot_x_cm:+.1f}cm | Holes: {sm.total_holes_planted} | "
        f"Seeds: {sm.total_seeds_detected}/{sm.total_seeds_expected} | "
        f"Fert: {sm.total_fertilizer_grams:.1f}g"
    )
    cv2.putText(out, hud_sub, (34, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 210, 220), 1, cv2.LINE_AA)

    # Prominent action callout when stopped at a grid point
    if sm.state in (
        RobotState.STOPPED_AT_POINT,
        RobotState.DIBBLING_HOLE,
        RobotState.DISPENSING_SEED,
        RobotState.DISPENSING_FERTILIZER,
        RobotState.LINE_FINISHED,
        RobotState.ALERT_STOPPED,
    ):
        banner = {
            RobotState.STOPPED_AT_POINT: "STOPPED AT GRID POINT",
            RobotState.DIBBLING_HOLE: "STOPPED -> ACTION: DIBBLING PLANTING HOLE",
            RobotState.DISPENSING_SEED: f"STOPPED -> ACTION: DISPENSING {sm.seed_mode.seeds_per_hole} CORN SEED(S)",
            RobotState.DISPENSING_FERTILIZER: f"STOPPED -> ACTION: DISPENSING {grid_cfg.fertilizer_grams:.0f}g FERTILIZER (+7 in)",
            RobotState.LINE_FINISHED: "STOPPED -> END OF LINE REACHED! MOVE TO NEXT 33cm ROW",
            RobotState.ALERT_STOPPED: f"ALERT: {sm.notifications[-1] if sm.notifications else 'CHECK HOPPERS'}",
        }[sm.state]
        bw = min(w - 40, 620)
        bx0 = (w - bw) // 2
        by0 = 62
        cv2.rectangle(out, (bx0, by0), (bx0 + bw, by0 + 34), (20, 24, 28), -1)
        cv2.rectangle(out, (bx0, by0), (bx0 + bw, by0 + 34), st_color, 2)
        cv2.putText(out, banner, (bx0 + 14, by0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, st_color, 2, cv2.LINE_AA)

    # 6. Optional Bird's-Eye IPM inset in On-board mode
    if show_bev_inset and camera_mode is CameraMode.ONBOARD and obs.bev_preview is not None:
        inset_h = 150
        aspect = obs.bev_preview.shape[1] / max(1, obs.bev_preview.shape[0])
        inset_w = max(80, int(round(inset_h * aspect)))
        inset = cv2.resize(obs.bev_preview, (inset_w, inset_h))
        x0 = w - inset_w - 12
        y0 = 64
        if x0 > 0 and y0 + inset_h < h:
            out[y0 : y0 + inset_h, x0 : x0 + inset_w] = inset
            cv2.rectangle(out, (x0, y0), (x0 + inset_w, y0 + inset_h), (255, 220, 40), 1)
            cv2.putText(
                out,
                "BEV IPM",
                (x0 + 6, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 235, 90),
                1,
                cv2.LINE_AA,
            )

    return out
