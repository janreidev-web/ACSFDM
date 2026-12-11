"""Launch the ACSFDM Camera Vision Web Dashboard."""

from __future__ import annotations

import argparse
import uvicorn

from acsfdm.config import CameraMode, InputSourceType, SeedMode, SystemConfig
from acsfdm.controller import ACSFDMController
from acsfdm.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="ACSFDM Camera Vision & Planting Controller")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000)")
    parser.add_argument("--camera-mode", choices=["onboard", "overhead"], default="onboard")
    parser.add_argument(
        "--source",
        choices=["simulator", "webcam", "video_file", "stream_url"],
        default="simulator",
    )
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
    controller = ACSFDMController(config=cfg)
    app = create_app(controller)
    print(f"Open ACSFDM Vision Dashboard at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
