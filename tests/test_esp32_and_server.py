"""Tests for ESP32 TCP/wire protocol and FastAPI dashboard endpoints."""

import socket
import threading
import time

from fastapi.testclient import TestClient

from acsfdm.config import InputSourceType, SystemConfig
from acsfdm.controller import ACSFDMController
from acsfdm.esp32_bridge import ESP32Bridge, format_wire_command, parse_telemetry_line
from acsfdm.server import create_app
from acsfdm.state_machine import ActionCommand


def test_wire_protocol_format_and_parse():
    assert format_wire_command(ActionCommand("STOP")) == "CMD:STOP"
    assert format_wire_command(ActionCommand("DISPENSE_SEED", {"seeds": 3})) == "CMD:SEED:3"
    assert format_wire_command(ActionCommand("DISPENSE_FERTILIZER", {"grams": 4.0})) == "CMD:FERT:4.0"
    assert parse_telemetry_line("TEL:PROX_SEED:3\n") == ("PROX_SEED", "3")
    assert parse_telemetry_line("TEL:ACTION_DONE:SEED") == ("ACTION_DONE", "SEED")
    assert parse_telemetry_line("GARBAGE") is None


def test_esp32_tcp_loopback():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    received = []

    def server_worker():
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(1.5)
            data = conn.recv(1024).decode("utf-8")
            received.append(data)
            conn.sendall(b"TEL:PONG\nTEL:PROX_SEED:1\nTEL:ACTION_DONE:SEED\n")
            time.sleep(0.15)
            data2 = conn.recv(1024).decode("utf-8")
            received.append(data2)

    t = threading.Thread(target=server_worker, daemon=True)
    t.start()

    bridge = ESP32Bridge()
    st = bridge.connect(transport="tcp", host="127.0.0.1", port=port)
    assert st.connected
    bridge.send_commands([ActionCommand("DISPENSE_SEED", {"seeds": 1})])
    time.sleep(0.25)
    events = bridge.poll_telemetry()
    bridge.disconnect()
    srv.close()

    assert ("PONG", "") in events
    assert ("PROX_SEED", "1") in events
    assert ("ACTION_DONE", "SEED") in events
    assert any("CMD:SEED:1" in chunk for chunk in received)


def test_fastapi_endpoints(tmp_path):
    ctrl = ACSFDMController(config=SystemConfig(source_type=InputSourceType.SIMULATOR), config_dir=tmp_path)
    app = create_app(ctrl)
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "ACSFDM Camera Vision" in r_home.text

        r_mode = client.post("/api/mode", json={"seed_mode": "OPV", "camera_mode": "overhead"})
        assert r_mode.status_code == 200
        assert r_mode.json()["seed_mode"] == "OPV"
        assert r_mode.json()["config"]["camera_mode"] == "overhead"

        r_start = client.post("/api/control/start")
        assert r_start.status_code == 200
        assert r_start.json()["state"] in ("MOVING_FORWARD", "DIBBLING_HOLE", "DISPENSING_SEED")

        r_cal = client.post(
            "/api/calibrate/4point",
            json={
                "image_points": [[120, 80], [840, 80], [840, 480], [120, 480]],
                "ground_points_cm": [[-33, 100], [33, 100], [33, 20], [-33, 20]],
            },
        )
        assert r_cal.status_code == 200
        assert r_cal.json()["calibration"]["method"] == "4point_ui"

        r_csv = client.get("/api/export.csv")
        assert r_csv.status_code == 200
        assert "checkpoint_index,hole_number,type" in r_csv.text
