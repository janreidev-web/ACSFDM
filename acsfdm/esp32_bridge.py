"""Communication bridge between the Python vision controller and the ESP32 robot."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import socket
import threading
import time
from typing import Any, Optional

from .state_machine import ActionCommand

try:
    import serial  # type: ignore
except ImportError:
    serial = None


def format_wire_command(cmd: ActionCommand) -> str:
    """Serialize an ActionCommand into the ESP32 line protocol."""
    c = cmd.command.upper()
    p = cmd.payload
    if c == "STOP":
        return "CMD:STOP"
    if c == "MOVE_FORWARD":
        return "CMD:MOVE_FWD"
    if c == "SET_MODE":
        return f"CMD:MODE:{p.get('mode', 'HYBRID')}"
    if c == "DIBBLE":
        return "CMD:DIBBLE"
    if c == "DISPENSE_SEED":
        return f"CMD:SEED:{int(p.get('seeds', 1))}"
    if c == "DISPENSE_FERTILIZER":
        return f"CMD:FERT:{float(p.get('grams', 4.0)):.1f}"
    if c == "LINE_END":
        return "CMD:LINE_END"
    if c == "ALERT":
        return f"CMD:ALERT:{p.get('code', 'CHECK')}"
    return f"CMD:{c}"


def parse_telemetry_line(line: str) -> tuple[str, str] | None:
    """Parse an incoming `TEL:<EVENT>[:<VALUE>]` line from the ESP32."""
    text = line.strip()
    if not text.startswith("TEL:"):
        return None
    parts = text.split(":", 2)
    event = parts[1].strip().upper() if len(parts) > 1 else ""
    value = parts[2].strip() if len(parts) > 2 else ""
    if not event:
        return None
    return event, value


@dataclass
class ESP32Status:
    transport: str = "sim"
    connected: bool = True
    endpoint: str = "Simulated ESP32"
    last_command: str = ""
    last_error: str = ""
    tx_count: int = 0
    rx_count: int = 0


class ESP32Bridge:
    """Supports Simulated, Wi-Fi TCP, and optional USB Serial connections to ESP32."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._status = ESP32Status()
        self._sock: Optional[socket.socket] = None
        self._serial: Any = None
        self._rx_queue: deque[tuple[str, str]] = deque(maxlen=128)
        self._tx_history: deque[str] = deque(maxlen=60)
        self._rx_buffer: str = ""

    def connect(
        self,
        transport: str = "sim",
        host: str = "192.168.4.1",
        port: int = 8888,
        serial_port: str = "COM3",
        baudrate: int = 115200,
    ) -> ESP32Status:
        self.disconnect()
        transport = transport.lower().strip()
        with self._lock:
            self._status = ESP32Status(transport=transport, connected=False)
            if transport == "sim":
                self._status.connected = True
                self._status.endpoint = "Simulated ESP32"
                return self._status

            if transport == "tcp":
                try:
                    sock = socket.create_connection((host, int(port)), timeout=2.5)
                    sock.setblocking(False)
                    self._sock = sock
                    self._status.connected = True
                    self._status.endpoint = f"tcp://{host}:{port}"
                    sock.sendall(b"CMD:PING\n")
                except OSError as exc:
                    self._status.connected = False
                    self._status.last_error = f"TCP connect failed: {exc}"
                    self._status.endpoint = f"tcp://{host}:{port}"
                return self._status

            if transport == "serial":
                if serial is None:
                    self._status.last_error = (
                        "pyserial is not installed; install pyserial or use 'tcp' / 'sim'."
                    )
                    self._status.endpoint = serial_port
                    return self._status
                try:
                    ser = serial.Serial(serial_port, int(baudrate), timeout=0.02)
                    self._serial = ser
                    self._status.connected = True
                    self._status.endpoint = f"{serial_port}@{baudrate}"
                    ser.write(b"CMD:PING\n")
                except Exception as exc:
                    self._status.connected = False
                    self._status.last_error = f"Serial open failed: {exc}"
                    self._status.endpoint = serial_port
                return self._status

            self._status.last_error = f"Unknown transport '{transport}'"
            return self._status

    def disconnect(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
                self._serial = None
            self._rx_buffer = ""

    def send_commands(self, commands: list[ActionCommand]) -> list[str]:
        sent_lines: list[str] = []
        if not commands:
            return sent_lines
        with self._lock:
            for cmd in commands:
                line = format_wire_command(cmd)
                sent_lines.append(line)
                self._tx_history.append(f"{time.strftime('%H:%M:%S')} -> {line}")
                self._status.last_command = line
                self._status.tx_count += 1
                raw = (line + "\n").encode("utf-8")

                if self._status.transport == "tcp" and self._sock is not None:
                    try:
                        self._sock.sendall(raw)
                    except OSError as exc:
                        self._status.connected = False
                        self._status.last_error = f"TCP send failed: {exc}"
                elif self._status.transport == "serial" and self._serial is not None:
                    try:
                        self._serial.write(raw)
                    except Exception as exc:
                        self._status.connected = False
                        self._status.last_error = f"Serial send failed: {exc}"
        return sent_lines

    def poll_telemetry(self) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        with self._lock:
            chunk = ""
            if self._status.transport == "tcp" and self._sock is not None:
                try:
                    data = self._sock.recv(1024)
                    if data:
                        chunk = data.decode("utf-8", errors="ignore")
                except BlockingIOError:
                    pass
                except OSError as exc:
                    self._status.connected = False
                    self._status.last_error = f"TCP recv failed: {exc}"
            elif self._status.transport == "serial" and self._serial is not None:
                try:
                    waiting = getattr(self._serial, "in_waiting", 0)
                    if waiting:
                        chunk = self._serial.read(waiting).decode("utf-8", errors="ignore")
                except Exception as exc:
                    self._status.connected = False
                    self._status.last_error = f"Serial recv failed: {exc}"

            if chunk:
                self._rx_buffer += chunk
                while "\n" in self._rx_buffer:
                    line, self._rx_buffer = self._rx_buffer.split("\n", 1)
                    parsed = parse_telemetry_line(line)
                    if parsed is not None:
                        self._status.rx_count += 1
                        self._rx_queue.append(parsed)
                        events.append(parsed)

        return events

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "transport": self._status.transport,
                "connected": self._status.connected,
                "endpoint": self._status.endpoint,
                "last_command": self._status.last_command,
                "last_error": self._status.last_error,
                "tx_count": self._status.tx_count,
                "rx_count": self._status.rx_count,
                "recent_wire": list(self._tx_history)[-15:],
                "pyserial_available": serial is not None,
            }
