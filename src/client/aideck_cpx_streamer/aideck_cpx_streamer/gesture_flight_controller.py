#!/usr/bin/env python3
"""
gesture_flight_controller.py

Punkt wejścia kontrolera lotu Crazyflie sterowanego gestami dłoni.
Cała konfiguracja (wagi, przypisania gestów, czułość, tryb awaryjny) znajduje się
w pliku: `flight_config.yaml` obok tego skryptu.

Logika jest podzielona na moduły w pakiecie `flight_control/`:
  - `config.py`         : ładowanie YAML, walidacja i nadpisania CLI
  - `gesture_window.py` : okno przesuwne (N/M), remisy i osobne reguły awaryjne
  - `drone_backend.py`  : sterowanie Crazyflie oraz tryb --dry-run
  - `telemetry.py`      : nadawanie UDP :12112 i opcjonalny log CSV
  - `video_source.py`   : AI-Deck / kamerka / wideo + nagrywanie MP4
  - `hud.py`            : wizualizacja OpenCV i obsługa skrótów klawiszowych
  - `app.py`            : pętla główna kontrolera
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")

_PACKAGE_ROOT = str(Path(__file__).resolve().parent.parent)
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)

from aideck_cpx_streamer.flight_control import (  # noqa: E402
    ACTION_LABELS,
    ACTION_TO_GESTURE,
    ACTION_VELOCITY_DIRS,
    GestureBindings,
    build_gesture_bindings,
    load_config,
)
from aideck_cpx_streamer.flight_control.app import main  # noqa: E402

__all__ = [
    "ACTION_LABELS",
    "ACTION_TO_GESTURE",
    "ACTION_VELOCITY_DIRS",
    "GestureBindings",
    "build_gesture_bindings",
    "load_config",
    "main",
]

if __name__ == "__main__":
    main()
