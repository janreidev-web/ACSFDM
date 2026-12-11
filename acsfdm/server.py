"""FastAPI web server providing MJPEG live camera feed, REST controls, and CSV export."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import CameraMode, InputSourceType, SeedMode
from .controller import ACSFDMController

STATIC_DIR = Path(__file__).parent / "static"


class ModePayload(BaseModel):
    camera_mode: Optional[str] = None
    seed_mode: Optional[str] = None
    powered_on: Optional[bool] = None
    show_bev_inset: Optional[bool] = None
    track_when_idle: Optional[bool] = None


class SourcePayload(BaseModel):
    source_type: str
    webcam_index: int = 0
    video_path: str = ""
    stream_url: str = ""


class GridPayload(BaseModel):
    line_length_cm: Optional[float] = None
    row_spacing_cm: Optional[float] = None
    fertilizer_offset_cm: Optional[float] = None
    next_hole_step_cm: Optional[float] = None
    robot_speed_cm_s: Optional[float] = None


class ExtrinsicsPayload(BaseModel):
    mount_height_cm: float
    pitch_deg: float
    cam_offset_y_cm: float
    hfov_deg: float = 68.0


class FourPointCalPayload(BaseModel):
    image_points: list[list[float]]
    ground_points_cm: list[list[float]]


class ESP32Payload(BaseModel):
    transport: str
    host: str = "192.168.4.1"
    port: int = 8888
    serial_port: str = "COM3"
    baudrate: int = 115200


class ActionPayload(BaseModel):
    action: str


class NudgePayload(BaseModel):
    dy_cm: float = 5.0
    dx_cm: float = 0.0


def create_app(controller: Optional[ACSFDMController] = None) -> FastAPI:
    ctrl = controller or ACSFDMController()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ctrl.step_once(dt_s=0.03)
        ctrl.start_loop()
        try:
            yield
        finally:
            ctrl.stop_loop()

    app = FastAPI(title="ACSFDM Camera Vision Controller", lifespan=lifespan)
    app.state.controller = ctrl

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            return "<h1>ACSFDM UI missing</h1>"
        return idx.read_text(encoding="utf-8")

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return ctrl.get_status_payload()

    @app.get("/api/video.mjpg")
    async def video_stream() -> StreamingResponse:
        async def frame_gen():
            while True:
                jpg = ctrl.get_latest_jpeg()
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.035)

        return StreamingResponse(
            frame_gen(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    @app.post("/api/control/{cmd}")
    async def control_action(cmd: str) -> dict[str, Any]:
        c = cmd.lower().strip()
        if c == "start":
            ctrl.start_planting()
        elif c == "pause":
            ctrl.pause_planting()
        elif c == "reset":
            ctrl.reset_line(next_row=False)
        elif c == "next_row":
            ctrl.reset_line(next_row=True)
        elif c == "refill":
            ctrl.refill_hoppers()
        else:
            raise HTTPException(status_code=400, detail=f"Unknown command: {cmd}")
        return ctrl.get_status_payload()

    @app.post("/api/mode")
    async def update_mode(body: ModePayload) -> dict[str, Any]:
        if body.camera_mode is not None:
            ctrl.set_camera_mode(CameraMode(body.camera_mode))
        if body.seed_mode is not None:
            ctrl.set_seed_mode(SeedMode(body.seed_mode))
        if body.powered_on is not None:
            ctrl.set_power(body.powered_on)
        if body.show_bev_inset is not None:
            ctrl.show_bev_inset = body.show_bev_inset
        if body.track_when_idle is not None:
            ctrl.track_when_idle = body.track_when_idle
        return ctrl.get_status_payload()

    @app.post("/api/source")
    async def update_source(body: SourcePayload) -> dict[str, Any]:
        ctrl.set_source(
            source_type=InputSourceType(body.source_type),
            webcam_index=body.webcam_index,
            video_path=body.video_path,
            stream_url=body.stream_url,
        )
        return ctrl.get_status_payload()

    @app.post("/api/grid")
    async def update_grid(body: GridPayload) -> dict[str, Any]:
        ctrl.update_grid_settings(
            line_length_cm=body.line_length_cm,
            row_spacing_cm=body.row_spacing_cm,
            fertilizer_offset_cm=body.fertilizer_offset_cm,
            next_hole_step_cm=body.next_hole_step_cm,
            robot_speed_cm_s=body.robot_speed_cm_s,
        )
        return ctrl.get_status_payload()

    @app.post("/api/calibrate/extrinsics")
    async def calibrate_extrinsics(body: ExtrinsicsPayload) -> dict[str, Any]:
        ctrl.update_onboard_extrinsics(
            mount_height_cm=body.mount_height_cm,
            pitch_deg=body.pitch_deg,
            cam_offset_y_cm=body.cam_offset_y_cm,
            hfov_deg=body.hfov_deg,
        )
        return ctrl.get_status_payload()

    @app.post("/api/calibrate/4point")
    async def calibrate_4point(body: FourPointCalPayload) -> dict[str, Any]:
        try:
            ctrl.apply_4point_calibration(body.image_points, body.ground_points_cm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ctrl.get_status_payload()

    @app.post("/api/calibrate/reset")
    async def calibrate_reset() -> dict[str, Any]:
        ctrl.reset_calibration_default()
        return ctrl.get_status_payload()

    @app.post("/api/esp32/connect")
    async def connect_esp32(body: ESP32Payload) -> dict[str, Any]:
        ctrl.connect_esp32(
            transport=body.transport,
            host=body.host,
            port=body.port,
            serial_port=body.serial_port,
            baudrate=body.baudrate,
        )
        return ctrl.get_status_payload()

    @app.post("/api/esp32/action")
    async def esp32_action(body: ActionPayload) -> dict[str, Any]:
        sent = ctrl.send_manual_test_action(body.action)
        return {"sent": sent, "status": ctrl.get_status_payload()}

    @app.post("/api/nudge")
    async def nudge_pose(body: NudgePayload) -> dict[str, Any]:
        ctrl.nudge_simulated_pose(dy_cm=body.dy_cm, dx_cm=body.dx_cm)
        return ctrl.get_status_payload()

    @app.get("/api/export.csv", response_class=PlainTextResponse)
    async def export_csv() -> PlainTextResponse:
        csv_text = ctrl.export_trial_csv()
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=acsfdm_trial_report.csv"},
        )

    return app
