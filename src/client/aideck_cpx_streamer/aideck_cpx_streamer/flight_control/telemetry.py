"""Nadawanie telemetrii UDP (:12112) oraz zapis logu CSV sesji lotu."""

from __future__ import annotations

import csv
import json
import socket
import threading
import time
from pathlib import Path
from typing import Optional


class TelemetryPublisher:
    """Wysyła stan kontrolera i drona przez UDP JSON (odbierane przez logger i live_bridge.py)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 12112,
        enabled: bool = True,
        mirror_ports: tuple[int, ...] = (),
    ) -> None:
        self.host = host
        self.port = port
        self.ports: list[int] = [int(port)]
        for p in mirror_ports:
            pi = int(p)
            if pi > 0 and pi not in self.ports:
                self.ports.append(pi)
        self.mirror_ports = tuple(self.ports[1:])
        self.enabled = enabled
        self._sock: Optional[socket.socket] = None
        if self.enabled:
            try:
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                extra = f" (+ mirror: {list(self.mirror_ports)})" if self.mirror_ports else ""
                print(f"📡 [Telemetria] Aktywne nadawanie UDP na {self.host}:{self.port}{extra}")
            except Exception as exc:
                print(f"⚠️ [Telemetria] Błąd tworzenia gniazda UDP: {exc}")
                self.enabled = False

        self._lock = threading.Lock()
        now = time.time()
        self.state = {
            "flight_state": "GROUND",
            "active_command": "idle",
            "command_timestamp": now,
            "detected_gesture": None,
            "gesture_conf": 0.0,
            "gesture_timestamp": now,
            "window_status": "brak",
            "battery_vbat": None,
            "battery_pct": None,
            "battery_state": None,
            "battery_timestamp": 0.0,
        }

    def update_flight(self, flight_state: Optional[str] = None, command: Optional[str] = None) -> None:
        with self._lock:
            now = time.time()
            if flight_state is not None:
                self.state["flight_state"] = flight_state
            if command is not None:
                self.state["active_command"] = command
                self.state["command_timestamp"] = now
        self.send()

    def update_vision(
        self,
        gesture: Optional[str] = None,
        conf: float = 0.0,
        window_status: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.state["detected_gesture"] = gesture
            self.state["gesture_conf"] = round(float(conf), 4)
            self.state["gesture_timestamp"] = time.time()
            if window_status is not None:
                self.state["window_status"] = window_status
        self.send()

    def update_battery(
        self,
        vbat: Optional[float] = None,
        battery_pct: Optional[float] = None,
        battery_state: Optional[int] = None,
    ) -> None:
        with self._lock:
            if vbat is not None:
                self.state["battery_vbat"] = round(float(vbat), 3)
            if battery_pct is not None:
                self.state["battery_pct"] = round(float(battery_pct), 1)
            if battery_state is not None:
                self.state["battery_state"] = int(battery_state)
            self.state["battery_timestamp"] = time.time()
        self.send()

    def get_battery_snapshot(self) -> tuple[Optional[float], Optional[float], Optional[int]]:
        with self._lock:
            return (
                self.state["battery_vbat"],
                self.state["battery_pct"],
                self.state["battery_state"],
            )

    def get_flight_state(self) -> str:
        with self._lock:
            return str(self.state["flight_state"])

    def send(self) -> None:
        if not self.enabled or self._sock is None:
            return
        with self._lock:
            payload = dict(self.state)
            payload["timestamp"] = time.time()
        raw = json.dumps(payload).encode("utf-8")
        for target_port in self.ports:
            try:
                self._sock.sendto(raw, (self.host, target_port))
            except Exception:
                pass

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class SessionCsvLogger:
    """Opcjonalny zapis metryk detekcji i okna przesuwnego klatka po klatce."""

    HEADER = [
        "timestamp", "frame_idx", "fps", "latency_ms",
        "detected", "box_conf", "raw_gesture", "gesture_conf", "valid_gesture",
        "window_top", "window_count", "window_tie",
        "window_size", "min_frames", "resnet_conf", "cooldown",
        "activated_gesture", "paused", "drone_busy", "flight_state",
        "battery_vbat", "battery_pct", "battery_state",
    ]

    def __init__(self, path: Optional[Path]) -> None:
        self._file = None
        self._writer = None
        if path is None:
            return
        resolved = path.expanduser().resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._file = resolved.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        print(f"📝 [Log CSV] Zapis metryk klatek do: {resolved}")

    def write_row(self, row: list) -> None:
        if self._writer is not None:
            self._writer.writerow(row)

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
            self._writer = None
