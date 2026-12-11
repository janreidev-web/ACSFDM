"""Configuration constants and dataclasses derived from the ACSFDM thesis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any


INCH_TO_CM: float = 2.54
FERTILIZER_OFFSET_IN: float = 7.0
FERTILIZER_OFFSET_CM: float = round(FERTILIZER_OFFSET_IN * INCH_TO_CM, 2)  # 17.78 cm
NEXT_HOLE_STEP_CM: float = 33.0
ROW_SPACING_CM: float = 33.0
HOLE_PITCH_CM: float = round(FERTILIZER_OFFSET_CM + NEXT_HOLE_STEP_CM, 2)  # 50.78 cm (~50 cm)
FERTILIZER_GRAMS_PER_HOLE: float = 4.0
HYBRID_SEEDS_PER_HOLE: int = 1
OPV_SEEDS_PER_HOLE: int = 3


class SeedMode(str, Enum):
    """Corn seed modes defined in the thesis flowchart."""

    HYBRID = "HYBRID"
    OPV = "OPV"

    @property
    def seeds_per_hole(self) -> int:
        return HYBRID_SEEDS_PER_HOLE if self is SeedMode.HYBRID else OPV_SEEDS_PER_HOLE


class CameraMode(str, Enum):
    """Supported camera mounting perspectives."""

    ONBOARD = "onboard"
    OVERHEAD = "overhead"


class InputSourceType(str, Enum):
    """Supported video sources."""

    SIMULATOR = "simulator"
    WEBCAM = "webcam"
    VIDEO_FILE = "video_file"
    STREAM_URL = "stream_url"


@dataclass
class GridConfig:
    """Planting gridline geometry and action timing parameters."""

    row_spacing_cm: float = ROW_SPACING_CM
    fertilizer_offset_cm: float = FERTILIZER_OFFSET_CM
    next_hole_step_cm: float = NEXT_HOLE_STEP_CM
    first_checkpoint_cm: float = 30.0
    line_length_cm: float = 220.0
    stop_tolerance_cm: float = 1.0
    lateral_warning_cm: float = 5.0
    num_side_rows: int = 2
    fertilizer_grams: float = FERTILIZER_GRAMS_PER_HOLE
    dibble_duration_s: float = 0.65
    seed_dispense_duration_s: float = 0.75
    fertilizer_dispense_duration_s: float = 0.75
    robot_speed_cm_s: float = 18.0
    initial_seed_hopper: int = 60
    initial_fertilizer_grams: float = 250.0


@dataclass
class OnboardMountConfig:
    """Physical mounting geometry for an on-board angled/downward camera."""

    mount_height_cm: float = 48.0
    pitch_deg: float = 42.0
    cam_offset_y_cm: float = -30.0
    hfov_deg: float = 68.0
    frame_width: int = 960
    frame_height: int = 540


@dataclass
class OverheadMountConfig:
    """Field/testbed bounds for an overhead fixed camera."""

    field_width_cm: float = 132.0  # 4 x 33 cm rows visible
    field_length_cm: float = 260.0
    frame_width: int = 960
    frame_height: int = 540
    aruco_marker_id: int = 0
    nozzle_offset_cm: float = 0.0


@dataclass
class SystemConfig:
    """Top-level runtime configuration."""

    camera_mode: CameraMode = CameraMode.ONBOARD
    seed_mode: SeedMode = SeedMode.HYBRID
    source_type: InputSourceType = InputSourceType.SIMULATOR
    webcam_index: int = 0
    video_path: str = ""
    stream_url: str = ""
    esp32_transport: str = "sim"  # "sim", "tcp", "serial"
    esp32_host: str = "192.168.4.1"
    esp32_port: int = 8888
    esp32_serial_port: str = "COM3"
    esp32_baudrate: int = 115200
    grid: GridConfig = field(default_factory=GridConfig)
    onboard: OnboardMountConfig = field(default_factory=OnboardMountConfig)
    overhead: OverheadMountConfig = field(default_factory=OverheadMountConfig)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["camera_mode"] = self.camera_mode.value
        data["seed_mode"] = self.seed_mode.value
        data["source_type"] = self.source_type.value
        return data

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SystemConfig:
        grid = GridConfig(**raw.get("grid", {}))
        onboard = OnboardMountConfig(**raw.get("onboard", {}))
        overhead = OverheadMountConfig(**raw.get("overhead", {}))
        return cls(
            camera_mode=CameraMode(raw.get("camera_mode", CameraMode.ONBOARD.value)),
            seed_mode=SeedMode(raw.get("seed_mode", SeedMode.HYBRID.value)),
            source_type=InputSourceType(raw.get("source_type", InputSourceType.SIMULATOR.value)),
            webcam_index=int(raw.get("webcam_index", 0)),
            video_path=str(raw.get("video_path", "")),
            stream_url=str(raw.get("stream_url", "")),
            esp32_transport=str(raw.get("esp32_transport", "sim")),
            esp32_host=str(raw.get("esp32_host", "192.168.4.1")),
            esp32_port=int(raw.get("esp32_port", 8888)),
            esp32_serial_port=str(raw.get("esp32_serial_port", "COM3")),
            esp32_baudrate=int(raw.get("esp32_baudrate", 115200)),
            grid=grid,
            onboard=onboard,
            overhead=overhead,
        )
