"""Dual-mode camera vision tracking: Overhead ArUco/color and On-board BEV optical flow."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import cv2
import numpy as np

from .calibration import GroundCalibration
from .config import CameraMode


@dataclass
class VisionObservation:
    """Output of one frame of vision processing."""

    pose_x_cm: float
    pose_y_cm: float
    heading_rad: float
    tracking_ok: bool
    tracking_method: str
    visual_eol_detected: bool = False
    eol_distance_cm: Optional[float] = None
    delta_x_cm: float = 0.0
    delta_y_cm: float = 0.0
    feature_count: int = 0
    marker_corners_px: list[list[float]] = field(default_factory=list)
    bev_preview: Optional[np.ndarray] = None


def _detect_red_eol_strip(
    bgr_img: np.ndarray,
    calibration: GroundCalibration,
    x_min_cm: float = -22.0,
    x_max_cm: float = 22.0,
    y_min_cm: float = 4.0,
    y_max_cm: float = 40.0,
) -> tuple[bool, Optional[float]]:
    """Detect a red end-of-line boundary tape/marker inside a ground ROI."""
    m_bev, bev_w, bev_h = calibration.build_bev_transform(
        x_range_cm=(x_min_cm, x_max_cm),
        y_range_cm=(y_min_cm, y_max_cm),
        px_per_cm=3.0,
    )
    roi = cv2.warpPerspective(bgr_img, m_bev, (bev_w, bev_h))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 120, 80]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([168, 120, 80]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)

    # Require a substantial horizontal red strip spanning the active row
    row_coverage = np.count_nonzero(mask, axis=1) / max(1, bev_w)
    hit_rows = np.where(row_coverage >= 0.45)[0]
    if len(hit_rows) < 4:
        return False, None
    # Closest red row is largest by (smallest y_cm)
    closest_by = float(np.max(hit_rows))
    red_y_cm = y_max_cm - (closest_by / 3.0)
    return True, round(red_y_cm, 2)


class OverheadVisionTracker:
    """Tracks robot ArUco marker (or fallback colored patch) on calibrated ground."""

    def __init__(self, marker_id: int = 0, eol_marker_id: int = 49, nozzle_offset_cm: float = 0.0) -> None:
        self.marker_id = marker_id
        self.eol_marker_id = eol_marker_id
        self.nozzle_offset_cm = nozzle_offset_cm
        self._dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(self._dict, params)
        self._last_pose = (0.0, 0.0, 0.0)

    def reset(self, x_cm: float = 0.0, y_cm: float = 0.0, heading_rad: float = 0.0) -> None:
        self._last_pose = (x_cm, y_cm, heading_rad)

    def process(self, frame_bgr: np.ndarray, calibration: GroundCalibration) -> VisionObservation:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = self._detector.detectMarkers(gray)

        eol_detected = False
        eol_dist: Optional[float] = None

        if ids is not None and len(corners_list) > 0:
            flat_ids = np.asarray(ids).ravel().tolist()
            robot_idx: Optional[int] = None
            for i, mid in enumerate(flat_ids):
                if int(mid) == self.marker_id:
                    robot_idx = i
                elif int(mid) == self.eol_marker_id:
                    c_eol = corners_list[i].reshape(4, 2)
                    g_eol = calibration.image_to_ground(c_eol.mean(axis=0, keepdims=True))[0]
                    if not np.isnan(g_eol).any():
                        eol_dist = float(g_eol[1] - self._last_pose[1])
                        if eol_dist <= 12.0:
                            eol_detected = True

            if robot_idx is not None:
                c = corners_list[robot_idx].reshape(4, 2)
                top_mid = (c[0] + c[1]) * 0.5
                bot_mid = (c[2] + c[3]) * 0.5
                gnd = calibration.image_to_ground(np.vstack([top_mid, bot_mid]))
                if not np.isnan(gnd).any():
                    fx = float(gnd[0, 0] - gnd[1, 0])
                    fy = float(gnd[0, 1] - gnd[1, 1])
                    heading_rad = math.atan2(fx, fy)
                    cx = float((gnd[0, 0] + gnd[1, 0]) * 0.5)
                    cy = float((gnd[0, 1] + gnd[1, 1]) * 0.5)
                    if self.nozzle_offset_cm != 0.0:
                        cx += self.nozzle_offset_cm * math.sin(heading_rad)
                        cy += self.nozzle_offset_cm * math.cos(heading_rad)
                    self._last_pose = (cx, cy, heading_rad)

                    # Also check visual red EOL strip ahead of robot
                    if not eol_detected:
                        red_hit, red_y_cm = _detect_red_eol_strip(
                            frame_bgr,
                            calibration,
                            x_min_cm=cx - 20.0,
                            x_max_cm=cx + 20.0,
                            y_min_cm=cy + 0.5,
                            y_max_cm=cy + 20.0,
                        )
                        if red_hit and red_y_cm is not None and (red_y_cm - cy) <= 3.0:
                            eol_detected = True
                            eol_dist = max(0.0, red_y_cm - cy)

                    return VisionObservation(
                        pose_x_cm=cx,
                        pose_y_cm=cy,
                        heading_rad=heading_rad,
                        tracking_ok=True,
                        tracking_method="aruco",
                        visual_eol_detected=eol_detected,
                        eol_distance_cm=eol_dist,
                        marker_corners_px=c.tolist(),
                    )

        # Fallback: bright cyan/blue target patch on top of robot
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([88, 130, 90]), np.array([108, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 180.0:
                m = cv2.moments(largest)
                if m["m00"] > 0:
                    u = m["m10"] / m["m00"]
                    v = m["m01"] / m["m00"]
                    gnd = calibration.image_to_ground(np.array([[u, v]]))[0]
                    if not np.isnan(gnd).any():
                        cx, cy = float(gnd[0]), float(gnd[1])
                        self._last_pose = (cx, cy, self._last_pose[2])
                        box = cv2.boxPoints(cv2.minAreaRect(largest))
                        return VisionObservation(
                            pose_x_cm=cx,
                            pose_y_cm=cy,
                            heading_rad=self._last_pose[2],
                            tracking_ok=True,
                            tracking_method="color_blob",
                            visual_eol_detected=eol_detected,
                            eol_distance_cm=eol_dist,
                            marker_corners_px=box.tolist(),
                        )

        return VisionObservation(
            pose_x_cm=self._last_pose[0],
            pose_y_cm=self._last_pose[1],
            heading_rad=self._last_pose[2],
            tracking_ok=False,
            tracking_method="hold_last",
        )


class OnboardVisionTracker:
    """Bird's-Eye IPM optical-flow odometry + visual end-of-line detector for on-board camera."""

    def __init__(self, px_per_cm: float = 3.0) -> None:
        self.px_per_cm = px_per_cm
        self._pose_x_cm: float = 0.0
        self._pose_y_cm: float = 0.0
        self._heading_rad: float = 0.0
        self._prev_bev_gray: Optional[np.ndarray] = None
        self._prev_valid_mask: Optional[np.ndarray] = None

    def reset(self, x_cm: float = 0.0, y_cm: float = 0.0, heading_rad: float = 0.0) -> None:
        self._pose_x_cm = float(x_cm)
        self._pose_y_cm = float(y_cm)
        self._heading_rad = float(heading_rad)
        self._prev_bev_gray = None
        self._prev_valid_mask = None

    def process(
        self,
        frame_bgr: np.ndarray,
        calibration: GroundCalibration,
        integrate_motion: bool = True,
    ) -> VisionObservation:
        y_min_bev = -2.0
        y_max_bev = 118.0
        m_img_to_bev, bev_w, bev_h = calibration.build_bev_transform(
            x_range_cm=(-45.0, 45.0),
            y_range_cm=(y_min_bev, y_max_bev),
            px_per_cm=self.px_per_cm,
        )
        bev_bgr = cv2.warpPerspective(frame_bgr, m_img_to_bev, (bev_w, bev_h))
        bev_gray = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY)

        # Valid ground mask excludes black border regions and near-bottom robot dibbler zone
        valid_mask = (bev_gray > 10).astype(np.uint8) * 255
        valid_mask = cv2.erode(valid_mask, np.ones((11, 11), np.uint8))
        valid_mask[max(0, bev_h - 36) :, :] = 0

        dx_cm = 0.0
        dy_cm = 0.0
        feat_count = 0
        tracking_ok = False
        method = "bev_init"

        if (
            self._prev_bev_gray is not None
            and self._prev_bev_gray.shape == bev_gray.shape
            and integrate_motion
        ):
            pts0 = cv2.goodFeaturesToTrack(
                self._prev_bev_gray,
                maxCorners=140,
                qualityLevel=0.015,
                minDistance=10,
                mask=self._prev_valid_mask,
            )
            if pts0 is not None and len(pts0) >= 6:
                pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_bev_gray,
                    bev_gray,
                    pts0,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                )
                if pts1 is not None and status is not None:
                    good_mask = status.ravel() == 1
                    p0 = pts0[good_mask].reshape(-1, 2)
                    p1 = pts1[good_mask].reshape(-1, 2)
                    if len(p0) >= 5:
                        flow = p1 - p0
                        # Reject extreme outliers via MAD around median
                        med = np.median(flow, axis=0)
                        dists = np.linalg.norm(flow - med, axis=1)
                        inliers = dists <= max(2.5, float(np.median(dists)) * 2.5 + 1.0)
                        inlier_flow = flow[inliers] if np.count_nonzero(inliers) >= 4 else flow
                        feat_count = int(len(inlier_flow))
                        med_flow = np.median(inlier_flow, axis=0)

                        # Stationary ground moving +by downward means robot moved +dy forward
                        step_forward_cm = float(med_flow[1] / self.px_per_cm)
                        step_lateral_cm = float(-med_flow[0] / self.px_per_cm)

                        # Suppress sub-pixel camera sensor noise when stationary
                        if abs(step_forward_cm) < 0.04:
                            step_forward_cm = 0.0
                        if abs(step_lateral_cm) < 0.04:
                            step_lateral_cm = 0.0

                        # Ignore huge anomalous jumps (e.g. abrupt hand cover)
                        if abs(step_forward_cm) <= 18.0 and abs(step_lateral_cm) <= 12.0:
                            dx_cm = step_lateral_cm
                            dy_cm = step_forward_cm
                            self._pose_x_cm += (
                                dy_cm * math.sin(self._heading_rad)
                                + dx_cm * math.cos(self._heading_rad)
                            )
                            self._pose_y_cm += (
                                dy_cm * math.cos(self._heading_rad)
                                - dx_cm * math.sin(self._heading_rad)
                            )
                            tracking_ok = True
                            method = "bev_optical_flow"
        elif not integrate_motion:
            tracking_ok = True
            method = "stopped_hold"

        self._prev_bev_gray = bev_gray
        self._prev_valid_mask = valid_mask

        # Check for red end-of-line ribbon at nozzle zone (y_rel in [0, 4.5] cm)
        hsv_bev = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv_bev, np.array([0, 130, 85]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv_bev, np.array([168, 130, 85]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(m1, m2)
        cx_mid = bev_w // 2
        lane_half_px = int(18.0 * self.px_per_cm)
        y_top_px = int(round((y_max_bev - 4.5) * self.px_per_cm))
        y_bot_px = int(round((y_max_bev - 0.0) * self.px_per_cm))
        near_roi = red_mask[
            max(0, y_top_px) : min(bev_h, y_bot_px),
            max(0, cx_mid - lane_half_px) : min(bev_w, cx_mid + lane_half_px),
        ]
        row_cov = np.count_nonzero(near_roi, axis=1) / max(1, near_roi.shape[1]) if near_roi.size else np.array([])
        visual_eol = bool(np.count_nonzero(row_cov >= 0.48) >= 3)

        return VisionObservation(
            pose_x_cm=self._pose_x_cm,
            pose_y_cm=self._pose_y_cm,
            heading_rad=self._heading_rad,
            tracking_ok=tracking_ok,
            tracking_method=method,
            visual_eol_detected=visual_eol,
            eol_distance_cm=2.0 if visual_eol else None,
            delta_x_cm=dx_cm,
            delta_y_cm=dy_cm,
            feature_count=feat_count,
            bev_preview=bev_bgr,
        )


class DualVisionTracker:
    """Unified wrapper switching seamlessly between On-board and Overhead tracking."""

    def __init__(self, mode: CameraMode = CameraMode.ONBOARD, aruco_id: int = 0) -> None:
        self.mode = mode
        self.overhead = OverheadVisionTracker(marker_id=aruco_id)
        self.onboard = OnboardVisionTracker()

    def set_mode(self, mode: CameraMode) -> None:
        self.mode = mode

    def reset(self, x_cm: float = 0.0, y_cm: float = 0.0, heading_rad: float = 0.0) -> None:
        self.overhead.reset(x_cm, y_cm, heading_rad)
        self.onboard.reset(x_cm, y_cm, heading_rad)

    def process(
        self,
        frame_bgr: np.ndarray,
        calibration: GroundCalibration,
        integrate_motion: bool = True,
    ) -> VisionObservation:
        if self.mode is CameraMode.OVERHEAD:
            return self.overhead.process(frame_bgr, calibration)
        return self.onboard.process(frame_bgr, calibration, integrate_motion=integrate_motion)
