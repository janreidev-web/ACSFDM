"""Native OpenCV desktop window runner for ACSFDM camera vision (no browser needed)."""

from __future__ import annotations

import argparse
import time

import cv2

from acsfdm.config import CameraMode, InputSourceType, SeedMode, SystemConfig
from acsfdm.controller import ACSFDMController


def main() -> None:
    parser = argparse.ArgumentParser(description="ACSFDM Native OpenCV Window")
    parser.add_argument("--camera-mode", choices=["onboard", "overhead"], default="onboard")
    parser.add_argument("--source", choices=["simulator", "webcam", "video_file", "stream_url"], default="simulator")
    parser.add_argument("--webcam-index", type=int, default=0)
    parser.add_argument("--video-path", default="")
    parser.add_argument("--stream-url", default="")
    parser.add_argument("--seed-mode", choices=["HYBRID", "OPV"], default="HYBRID")
    args = parser.parse_args()

    cfg = SystemConfig(
        camera_mode=CameraMode(args.camera_mode),
        seed_mode=SeedMode(args.seed_mode),
        source_type=InputSourceType(args.source),
        webcam_index=args.webcam_index,
        video_path=args.video_path,
        stream_url=args.stream_url,
    )
    ctrl = ACSFDMController(config=cfg)
    win = "ACSFDM Camera Vision (Space: Start/Pause | M: Mode | V: CamView | C: 4-Pt Cal | R: Reset | Q: Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    cal_active = False

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal cal_active
        if not cal_active or event != cv2.EVENT_LBUTTONDOWN:
            return
        ctrl.pending_cal_points_px.append([float(x), float(y)])
        if len(ctrl.pending_cal_points_px) == 4:
            # Default 4-point physical rectangle: 66 cm wide (rows -33..+33) by 80 cm long (y=20..100)
            gnd = [[-33.0, 100.0], [33.0, 100.0], [33.0, 20.0], [-33.0, 20.0]]
            ctrl.apply_4point_calibration(ctrl.pending_cal_points_px, gnd)
            cal_active = False
            print("Applied 4-point ground calibration.")

    cv2.setMouseCallback(win, on_mouse)
    print("Controls: [Space] Start/Pause | [M] Hybrid/OPV | [V] Onboard/Overhead | [C] 4-pt Cal | [N] Next Row | [R] Reset | [Q] Quit")

    try:
        while True:
            frame = ctrl.step_once()
            cv2.imshow(win, frame)
            key = cv2.waitKey(25) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord(" "):
                if ctrl.sm.state.value in ("READY", "PAUSED", "ALERT_STOPPED"):
                    ctrl.start_planting()
                else:
                    ctrl.pause_planting()
            elif key == ord("m"):
                next_mode = SeedMode.OPV if ctrl.config.seed_mode is SeedMode.HYBRID else SeedMode.HYBRID
                ctrl.set_seed_mode(next_mode)
            elif key == ord("v"):
                next_cam = CameraMode.OVERHEAD if ctrl.config.camera_mode is CameraMode.ONBOARD else CameraMode.ONBOARD
                ctrl.set_camera_mode(next_cam)
            elif key == ord("r"):
                ctrl.reset_line(next_row=False)
            elif key == ord("n"):
                ctrl.reset_line(next_row=True)
            elif key == ord("c"):
                ctrl.pending_cal_points_px.clear()
                cal_active = not cal_active
                print("4-point calibration:", "ON (click TL, TR, BR, BL of 66x80 cm rect)" if cal_active else "CANCELLED")
            time.sleep(0.005)
    finally:
        ctrl.stop_loop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
