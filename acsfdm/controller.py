"""Thread-safe runtime controller coordinating camera input, vision, state machine, and ESP32."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from .calibration import GroundCalibration
from .config import CameraMode, InputSourceType, SeedMode, SystemConfig
from .esp32_bridge import ESP32Bridge
from .grid_overlay import render_grid_overlay
from .simulator import PlantingSimulator
from .state_machine import PlantingStateMachine, RobotState
from .vision_tracker import DualVisionTracker, VisionObservation


class ACSFDMController:
    """Runs the real-time vision -> gridline -> stop-at-point -> ESP32 action loop."""

    def __init__(self, config: Optional[SystemConfig] = None, config_dir: str | Path = "config") -> None:
        self.config = config or SystemConfig()
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self.cal_onboard = self._load_or_default_calibration(CameraMode.ONBOARD)
        self.cal_overhead = self._load_or_default_calibration(CameraMode.OVERHEAD)

        self.sm = PlantingStateMachine(self.config.grid, self.config.seed_mode)
        self.tracker = DualVisionTracker(
            mode=self.config.camera_mode,
            aruco_id=self.config.overhead.aruco_marker_id,
        )
        self.simulator = PlantingSimulator(
            grid_cfg=self.config.grid,
            aruco_id=self.config.overhead.aruco_marker_id,
        )
        self.bridge = ESP32Bridge()
        self.bridge.connect(
            transport=self.config.esp32_transport,
            host=self.config.esp32_host,
            port=self.config.esp32_port,
            serial_port=self.config.esp32_serial_port,
            baudrate=self.config.esp32_baudrate,
        )

        self.show_bev_inset: bool = True
        self.track_when_idle: bool = False
        self.pending_cal_points_px: list[list[float]] = []

        self._lock = threading.RLock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_tick_time = time.monotonic()

        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: bytes = b""
        self._latest_obs = VisionObservation(
            pose_x_cm=0.0,
            pose_y_cm=0.0,
            heading_rad=0.0,
            tracking_ok=True,
            tracking_method="init",
        )
        self._fps: float = 0.0

    def _cal_path(self, mode: CameraMode) -> Path:
        return self.config_dir / f"calibration_{mode.value}.json"

    def _load_or_default_calibration(self, mode: CameraMode) -> GroundCalibration:
        p = self._cal_path(mode)
        if p.exists():
            try:
                return GroundCalibration.load(p)
            except Exception:
                pass
        if mode is CameraMode.ONBOARD:
            ob = self.config.onboard
            return GroundCalibration.from_onboard_extrinsics(
                frame_width=ob.frame_width,
                frame_height=ob.frame_height,
                mount_height_cm=ob.mount_height_cm,
                pitch_deg=ob.pitch_deg,
                cam_offset_y_cm=ob.cam_offset_y_cm,
                hfov_deg=ob.hfov_deg,
            )
        oh = self.config.overhead
        hw = oh.field_width_cm * 0.5
        return GroundCalibration.from_overhead_bounds(
            frame_width=oh.frame_width,
            frame_height=oh.frame_height,
            x_min_cm=-hw,
            x_max_cm=hw,
            y_min_cm=-20.0,
            y_max_cm=oh.field_length_cm - 20.0,
        )

    @property
    def active_calibration(self) -> GroundCalibration:
        return self.cal_onboard if self.config.camera_mode is CameraMode.ONBOARD else self.cal_overhead

    def start_loop(self) -> None:
        if self._running:
            return
        self._running = True
        self._last_tick_time = time.monotonic()
        self._thread = threading.Thread(target=self._run_loop, name="acsfdm-vision", daemon=True)
        self._thread.start()

    def stop_loop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._close_capture()
        self.bridge.disconnect()

    def _close_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _open_capture(self) -> None:
        self._close_capture()
        src = self.config.source_type
        if src is InputSourceType.SIMULATOR:
            return
        if src is InputSourceType.WEBCAM:
            cap = cv2.VideoCapture(self.config.webcam_index)
        elif src is InputSourceType.VIDEO_FILE:
            cap = cv2.VideoCapture(self.config.video_path)
        elif src is InputSourceType.STREAM_URL:
            cap = cv2.VideoCapture(self.config.stream_url)
        else:
            return
        if cap is not None and cap.isOpened():
            cal = self.active_calibration
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cal.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cal.frame_height)
            self._cap = cap
        else:
            if cap is not None:
                cap.release()
            self._cap = None

    def _read_camera_frame(self) -> np.ndarray:
        cal = self.active_calibration
        if self.config.source_type is InputSourceType.SIMULATOR:
            return self.simulator.render_frame(self.config.camera_mode, cal, self.sm)

        if self._cap is None:
            self._open_capture()
        if self._cap is not None and self._cap.isOpened():
            ok, frame = self._cap.read()
            if not ok and self.config.source_type is InputSourceType.VIDEO_FILE:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if ok and frame is not None:
                if frame.shape[1] != cal.frame_width or frame.shape[0] != cal.frame_height:
                    frame = cv2.resize(frame, (cal.frame_width, cal.frame_height))
                return frame

        # Informative fallback frame if live camera isn't attached
        blank = np.full((cal.frame_height, cal.frame_width, 3), (24, 28, 34), dtype=np.uint8)
        msg = f"Camera unavailable ({self.config.source_type.value}). Check connection or switch to Simulator."
        cv2.putText(blank, msg, (40, cal.frame_height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (120, 180, 255), 2)
        return blank

    def step_once(self, dt_s: Optional[float] = None) -> np.ndarray:
        """Execute a single vision -> gridline -> state machine -> ESP32 update cycle."""
        with self._lock:
            now = time.monotonic()
            if dt_s is None:
                dt_s = max(0.005, min(0.15, now - self._last_tick_time))
            self._last_tick_time = now
            if dt_s > 0:
                inst_fps = 1.0 / dt_s
                self._fps = inst_fps if self._fps == 0.0 else (0.9 * self._fps + 0.1 * inst_fps)

            # 1. Process incoming ESP32 telemetry
            for ev, val in self.bridge.poll_telemetry():
                if ev == "PROX_SEED":
                    try:
                        self.sm.notify_proximity_seed_pulse(int(val))
                    except ValueError:
                        pass
                elif ev == "ACTION_DONE":
                    self.sm.notify_hardware_action_done()
                elif ev == "LOW_SEED":
                    self.sm._trigger_alert("LOW_SEED", "ESP32 sensor: Seeds ran out!")
                elif ev == "LOW_FERT":
                    self.sm._trigger_alert("LOW_FERTILIZER", "ESP32 sensor: Fertilizer ran out!")
                elif ev == "BTN_MODE":
                    self.set_seed_mode(SeedMode.OPV if val == "OPV" else SeedMode.HYBRID)
                elif ev == "BTN_POWER":
                    self.sm.set_power(val == "ON")

            # 2. Step simulator physics if running simulator
            if self.config.source_type is InputSourceType.SIMULATOR:
                self.simulator.step_physics(self.sm, dt_s)

            # 3. Acquire camera frame and track pose via OpenCV
            cal = self.active_calibration
            raw = self._read_camera_frame()
            integrate_motion = self.sm.is_moving_allowed or (
                self.track_when_idle and self.config.source_type is not InputSourceType.SIMULATOR
            )
            obs = self.tracker.process(raw, cal, integrate_motion=integrate_motion)
            self._latest_obs = obs

            # 4. Update thesis state machine & dispatch ESP32 commands
            cmds = self.sm.update(
                robot_x_cm=obs.pose_x_cm,
                robot_y_cm=obs.pose_y_cm,
                robot_heading_rad=obs.heading_rad,
                visual_eol_detected=obs.visual_eol_detected,
                simulate_proximity=(self.config.esp32_transport == "sim"),
            )
            self.bridge.send_commands(cmds)

            # 5. Render gridline + stop checkpoints + HUD
            annotated = render_grid_overlay(
                raw,
                cal,
                self.config.camera_mode,
                self.sm,
                obs,
                self.config.grid,
                show_bev_inset=self.show_bev_inset,
            )

            # Draw any in-progress 4-point calibration points
            for idx, pt in enumerate(self.pending_cal_points_px):
                px = (int(round(pt[0])), int(round(pt[1])))
                cv2.circle(annotated, px, 7, (0, 120, 255), -1)
                cv2.putText(annotated, f"P{idx + 1}", (px[0] + 8, px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 210, 255), 2)

            self._latest_frame_bgr = annotated
            ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                self._latest_jpeg = enc.tobytes()
            return annotated

    def _run_loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                self.step_once()
            except Exception as exc:
                # Keep background thread alive and surface error in status
                with self._lock:
                    self.sm._notify(f"Vision loop error: {exc}")
            elapsed = time.monotonic() - t0
            sleep_s = max(0.005, (1.0 / 30.0) - elapsed)
            time.sleep(sleep_s)

    # --- Control Actions ---
    def set_camera_mode(self, mode: CameraMode) -> None:
        with self._lock:
            self.config.camera_mode = mode
            self.tracker.set_mode(mode)
            self.tracker.reset(self.sm.robot_x_cm, self.sm.robot_y_cm, self.sm.robot_heading_rad)
            self.pending_cal_points_px.clear()

    def set_seed_mode(self, mode: SeedMode) -> None:
        with self._lock:
            self.config.seed_mode = mode
            self.sm.set_seed_mode(mode)
            self.bridge.send_commands(self.sm.pop_commands())

    def set_source(
        self,
        source_type: InputSourceType,
        webcam_index: int = 0,
        video_path: str = "",
        stream_url: str = "",
    ) -> None:
        with self._lock:
            self.config.source_type = source_type
            self.config.webcam_index = webcam_index
            self.config.video_path = video_path
            self.config.stream_url = stream_url
            self._open_capture()
            self.reset_line(next_row=False)

    def set_power(self, on: bool) -> None:
        with self._lock:
            self.sm.set_power(on)
            self.bridge.send_commands(self.sm.pop_commands())

    def start_planting(self) -> None:
        with self._lock:
            self.sm.start()
            self.bridge.send_commands(self.sm.pop_commands())

    def pause_planting(self) -> None:
        with self._lock:
            self.sm.pause()
            self.bridge.send_commands(self.sm.pop_commands())

    def reset_line(self, next_row: bool = False) -> None:
        with self._lock:
            self.sm.reset_line(next_row=next_row)
            self.tracker.reset(0.0, 0.0, 0.0)
            self.simulator.reset(self.config.grid.line_length_cm)
            self.bridge.send_commands(self.sm.pop_commands())

    def refill_hoppers(self) -> None:
        with self._lock:
            self.sm.refill_hoppers()

    def update_grid_settings(
        self,
        line_length_cm: Optional[float] = None,
        row_spacing_cm: Optional[float] = None,
        fertilizer_offset_cm: Optional[float] = None,
        next_hole_step_cm: Optional[float] = None,
        robot_speed_cm_s: Optional[float] = None,
    ) -> None:
        with self._lock:
            g = self.config.grid
            if line_length_cm is not None:
                g.line_length_cm = max(60.0, min(5000.0, float(line_length_cm)))
            if row_spacing_cm is not None:
                g.row_spacing_cm = max(15.0, min(150.0, float(row_spacing_cm)))
            if fertilizer_offset_cm is not None:
                g.fertilizer_offset_cm = max(5.0, min(50.0, float(fertilizer_offset_cm)))
            if next_hole_step_cm is not None:
                g.next_hole_step_cm = max(10.0, min(100.0, float(next_hole_step_cm)))
            if robot_speed_cm_s is not None:
                g.robot_speed_cm_s = max(4.0, min(80.0, float(robot_speed_cm_s)))
            self.reset_line(next_row=False)

    def update_onboard_extrinsics(
        self, mount_height_cm: float, pitch_deg: float, cam_offset_y_cm: float, hfov_deg: float = 68.0
    ) -> None:
        with self._lock:
            ob = self.config.onboard
            ob.mount_height_cm = float(mount_height_cm)
            ob.pitch_deg = float(pitch_deg)
            ob.cam_offset_y_cm = float(cam_offset_y_cm)
            ob.hfov_deg = float(hfov_deg)
            self.cal_onboard = GroundCalibration.from_onboard_extrinsics(
                frame_width=ob.frame_width,
                frame_height=ob.frame_height,
                mount_height_cm=ob.mount_height_cm,
                pitch_deg=ob.pitch_deg,
                cam_offset_y_cm=ob.cam_offset_y_cm,
                hfov_deg=ob.hfov_deg,
            )
            self.cal_onboard.save(self._cal_path(CameraMode.ONBOARD))
            self.tracker.reset(self.sm.robot_x_cm, self.sm.robot_y_cm, self.sm.robot_heading_rad)

    def apply_4point_calibration(
        self, image_points: list[list[float]], ground_points_cm: list[list[float]]
    ) -> None:
        with self._lock:
            mode = self.config.camera_mode
            cur = self.active_calibration
            cal = GroundCalibration.from_correspondences(
                mode=mode.value,
                frame_width=cur.frame_width,
                frame_height=cur.frame_height,
                image_points=image_points,
                ground_points_cm=ground_points_cm,
                method="4point_ui",
            )
            if mode is CameraMode.ONBOARD:
                self.cal_onboard = cal
            else:
                self.cal_overhead = cal
            cal.save(self._cal_path(mode))
            self.pending_cal_points_px.clear()
            self.tracker.reset(self.sm.robot_x_cm, self.sm.robot_y_cm, self.sm.robot_heading_rad)

    def reset_calibration_default(self) -> None:
        with self._lock:
            mode = self.config.camera_mode
            p = self._cal_path(mode)
            if p.exists():
                p.unlink()
            if mode is CameraMode.ONBOARD:
                self.cal_onboard = self._load_or_default_calibration(CameraMode.ONBOARD)
            else:
                self.cal_overhead = self._load_or_default_calibration(CameraMode.OVERHEAD)
            self.pending_cal_points_px.clear()

    def connect_esp32(
        self,
        transport: str,
        host: str = "192.168.4.1",
        port: int = 8888,
        serial_port: str = "COM3",
        baudrate: int = 115200,
    ) -> dict[str, Any]:
        with self._lock:
            self.config.esp32_transport = transport
            self.config.esp32_host = host
            self.config.esp32_port = port
            self.config.esp32_serial_port = serial_port
            self.config.esp32_baudrate = baudrate
            st = self.bridge.connect(transport, host, port, serial_port, baudrate)
            return self.bridge.status_dict()

    def send_manual_test_action(self, action: str) -> list[str]:
        from .state_machine import ActionCommand

        with self._lock:
            act = action.upper().strip()
            if act == "DIBBLE":
                cmds = [ActionCommand("DIBBLE", {"manual": True})]
            elif act == "SEED":
                cmds = [ActionCommand("DISPENSE_SEED", {"seeds": self.config.seed_mode.seeds_per_hole, "manual": True})]
            elif act == "FERTILIZER":
                cmds = [ActionCommand("DISPENSE_FERTILIZER", {"grams": self.config.grid.fertilizer_grams, "manual": True})]
            elif act == "STOP":
                self.sm.pause()
                cmds = self.sm.pop_commands()
            else:
                cmds = [ActionCommand(act)]
            return self.bridge.send_commands(cmds)

    def nudge_simulated_pose(self, dy_cm: float = 5.0, dx_cm: float = 0.0) -> None:
        """Advance pose manually for testing stop points when using a stationary webcam."""
        with self._lock:
            if self.config.camera_mode is CameraMode.ONBOARD:
                self.tracker.onboard._pose_y_cm += dy_cm
                self.tracker.onboard._pose_x_cm += dx_cm
            else:
                self.simulator.sim_y_cm += dy_cm
                self.simulator.sim_x_cm += dx_cm

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame_bgr is None else self._latest_frame_bgr.copy()

    def get_status_payload(self) -> dict[str, Any]:
        with self._lock:
            snap = self.sm.status_snapshot()
            snap["fps"] = round(self._fps, 1)
            snap["config"] = self.config.to_dict()
            snap["tracking"] = {
                "ok": self._latest_obs.tracking_ok,
                "method": self._latest_obs.tracking_method,
                "feature_count": self._latest_obs.feature_count,
                "visual_eol": self._latest_obs.visual_eol_detected,
                "track_when_idle": self.track_when_idle,
                "show_bev_inset": self.show_bev_inset,
            }
            snap["calibration"] = {
                "mode": self.active_calibration.mode,
                "method": self.active_calibration.method,
                "frame_width": self.active_calibration.frame_width,
                "frame_height": self.active_calibration.frame_height,
                "mount_height_cm": self.config.onboard.mount_height_cm,
                "pitch_deg": self.config.onboard.pitch_deg,
                "cam_offset_y_cm": self.config.onboard.cam_offset_y_cm,
            }
            snap["esp32"] = self.bridge.status_dict()
            return snap

    def export_trial_csv(self) -> str:
        with self._lock:
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "checkpoint_index",
                    "hole_number",
                    "type",
                    "target_y_cm",
                    "completed",
                    "expected_seeds",
                    "actual_seeds_counted",
                    "fertilizer_grams_dispensed",
                ]
            )
            for cp in self.sm.checkpoints:
                writer.writerow(
                    [
                        cp.index,
                        cp.hole_number,
                        cp.checkpoint_type.value,
                        cp.y_cm,
                        cp.completed,
                        cp.expected_seeds,
                        cp.actual_seeds_counted,
                        cp.fertilizer_grams_dispensed,
                    ]
                )
            return buf.getvalue()
