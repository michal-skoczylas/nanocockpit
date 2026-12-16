"""Wizualizacja OpenCV (HUD lotu, okno przesuwne, podgląd ToF) i obsługa klawiatury."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cv2

from .config import ControllerConfig
from .drone_backend import DroneBackend
from .gesture_window import SlidingWindowDecider, WindowDecision


@dataclass
class HudState:
    paused_commands: bool = False
    fps_ema: float = 0.0


def draw_sliding_window_bar(
    vis: Any,
    gestures: list[Optional[str]],
    win_size: int,
    min_frames: int,
    gesture_colors: dict,
) -> None:
    """Rysuje zawartość okna przesuwnego u dołu podglądu."""
    h, w = vis.shape[:2]
    bar_h = 14
    margin_x = 8
    y2 = h - 8
    y1 = y2 - bar_h
    avail_w = max(40, w - 100)
    cell_gap = 3
    cell_w = max(8, min(28, (avail_w - margin_x - cell_gap * win_size) // max(1, win_size)))

    pad = win_size - len(gestures)
    padded = [None] * pad + gestures

    for idx, g in enumerate(padded):
        x1 = margin_x + idx * (cell_w + cell_gap)
        x2 = x1 + cell_w
        if x2 >= w - 92:
            break
        color = (60, 60, 60) if g is None else gesture_colors.get(g, (0, 255, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (200, 200, 200), 1)

    label_x = min(w - 92, margin_x + min(win_size, len(padded)) * (cell_w + cell_gap) + 6)
    if label_x < w - 110:
        cv2.putText(
            vis,
            f"M={min_frames}/N={win_size}",
            (label_x, y2 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )


def render_hud(
    vis: Any,
    *,
    info: dict[str, Any],
    decision: WindowDecision,
    config: ControllerConfig,
    decider: SlidingWindowDecider,
    backend: DroneBackend,
    hud_state: HudState,
    battery: tuple[Optional[float], Optional[float], Optional[int]],
    gesture_colors: dict,
    tof_frame: Any = None,
) -> None:
    """Renderuje nakładkę diagnostyczną OpenCV i opcjonalne okno czujnika ToF."""
    h, w = vis.shape[:2]

    if info.get("detected") and info.get("box") is not None:
        x1, y1, x2, y2 = info["box"]
        color = gesture_colors.get(decision.raw_gesture, (0, 255, 0)) if decision.has_valid_prediction else (140, 140, 140)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{decision.raw_gesture.upper()} {decision.conf * 100:.0f}%"
            if decision.has_valid_prediction
            else "DLON (brak klasy)"
        )
        cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

    if info.get("crop") is not None:
        crop = cv2.resize(info["crop"], (80, 80))
        vis[h - 85:h - 5, w - 85:w - 5] = crop
        cv2.rectangle(vis, (w - 86, h - 86), (w - 4, h - 4), (0, 255, 255), 1)

    cv2.rectangle(vis, (0, 0), (w, 46), (20, 20, 20), -1)
    flags = []
    if hud_state.paused_commands:
        flags.append("PAUZA")
    if backend.is_busy:
        flags.append("RUCH")
    flag_str = f" [{' '.join(flags)}]" if flags else ""

    bat_vbat, bat_pct, bat_state = battery
    if bat_pct is not None and bat_vbat is not None:
        bat_label = f"{bat_pct:.0f}% {bat_vbat:.2f}V"
    elif bat_vbat is not None:
        bat_label = f"{bat_vbat:.2f}V"
    elif bat_pct is not None:
        bat_label = f"{bat_pct:.0f}%"
    else:
        bat_label = "--"
    low_bat = (bat_state is not None and bat_state >= 3) or (bat_vbat is not None and bat_vbat < 3.3)

    det_label = (
        f"{decision.raw_gesture.upper()} ({decision.conf * 100:.0f}%)"
        if decision.has_valid_prediction
        else "brak dloni"
    )
    mode_tag = f"CONT H={config.drone.hold_timeout_s:.1f}s" if backend.is_continuous else "STEP"
    em_g = (config.bindings.land_gesture or "-").upper()
    hud_line1 = f"AKCJA: {backend.last_action_label}{flag_str} | DET: {det_label} | BAT: {bat_label}"
    hud_line2 = (
        f"OKNO: {decision.window_status} | N={decider.win_size} M={decider.min_frames} "
        f"Conf>={decider.resnet_conf * 100:.0f}% CD={decider.cooldown_s:.1f}s "
        f"EMG:{em_g}({min(config.emergency.min_frames, decider.win_size)}/{decider.win_size}) [{mode_tag}] | {hud_state.fps_ema:.1f} FPS"
    )
    cv2.putText(vis, hud_line1, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, hud_line2, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 255), 1, cv2.LINE_AA)
    if low_bat:
        cv2.rectangle(vis, (max(0, w - 74), 2), (w - 2, 22), (0, 0, 200), -1)
        cv2.putText(vis, "LOW BAT!", (max(4, w - 70), 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    draw_sliding_window_bar(
        vis,
        decider.raw_window_gestures(),
        decider.win_size,
        decider.min_frames,
        gesture_colors,
    )
    cv2.imshow("NanoCockpit AI-Deck: Podglad Kamery Drona", vis)

    if tof_frame is not None:
        tof_norm = cv2.normalize(tof_frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        tof_vis = cv2.applyColorMap(tof_norm, cv2.COLORMAP_TURBO)
        cv2.imshow("Czujnik TOF", cv2.resize(tof_vis, (160, 160), interpolation=cv2.INTER_NEAREST))


def handle_keypress(
    key: int,
    *,
    config: ControllerConfig,
    decider: SlidingWindowDecider,
    backend: DroneBackend,
    hud_state: HudState,
) -> bool:
    """Obsługuje skróty klawiaturowe OpenCV; zwraca True gdy użytkownik zażądał wyjścia."""
    if key in (ord("q"), 27):
        print("🛑 Zatrzymanie przez użytkownika (q/ESC)")
        backend.stop()
        return True

    if key == ord("t") and not backend.is_takeoff_requested:
        if not backend.is_connected:
            print("⏳ [Klawiatura] Dron jeszcze się łączy - poczekaj na komunikat 'Połączono!'.")
            backend.last_action_label = "Łączenie z Crazyflie..."
        else:
            print("🛫 [Klawiatura] Start drona klawiszem 't'")
            backend.request_takeoff(source="keyboard")
            decider.clear()
        return False

    if key == ord("l") and (backend.is_flying or backend.is_takeoff_requested):
        print("🛑 [Klawiatura] Lądowanie awaryjne klawiszem 'l'")
        backend.request_land(source="keyboard")
        return False

    if key == ord("p"):
        hud_state.paused_commands = not hud_state.paused_commands
        decider.clear()
        if hud_state.paused_commands:
            backend.pause_motion()
        state_txt = "WSTRZYMANE (test okna)" if hud_state.paused_commands else "AKTYWNE"
        print(f"{'⏸️ [PAUZA]' if hud_state.paused_commands else '▶️ [WZNOWIONO]'} Wysyłanie komend do drona: {state_txt}")
        return False

    if key == ord("r"):
        decider.clear()
        print("🔄 [Reset] Wyczyszczono bufor okna przesuwnego.")
    elif key == ord("1"):
        val = decider.adjust_conf(-0.05)
        print(f"🎚️ Próg ResNet: {val * 100:.0f}%")
    elif key == ord("2"):
        val = decider.adjust_conf(+0.05)
        print(f"🎚️ Próg ResNet: {val * 100:.0f}%")
    elif key == ord("3"):
        n, m = decider.adjust_window_size(-1)
        print(f"🎚️ Rozmiar okna N={n}, M={m}")
    elif key == ord("4"):
        n, m = decider.adjust_window_size(+1)
        print(f"🎚️ Rozmiar okna N={n}, M={m}")
    elif key == ord("5"):
        m = decider.adjust_min_frames(-1)
        print(f"🎚️ Próg klatek M={m}/{decider.win_size}")
    elif key == ord("6"):
        m = decider.adjust_min_frames(+1)
        print(f"🎚️ Próg klatek M={m}/{decider.win_size}")
    elif key == ord("7"):
        cd = decider.adjust_cooldown(-0.1)
        print(f"🎚️ Cooldown: {cd:.1f}s")
    elif key == ord("8"):
        cd = decider.adjust_cooldown(+0.1)
        print(f"🎚️ Cooldown: {cd:.1f}s")
    elif key == ord("9"):
        config.drone.hold_timeout_s = max(0.2, round(config.drone.hold_timeout_s - 0.1, 1))
        print(f"🎚️ Hold timeout: {config.drone.hold_timeout_s:.1f}s")
    elif key == ord("0"):
        config.drone.hold_timeout_s = min(3.0, round(config.drone.hold_timeout_s + 0.1, 1))
        print(f"🎚️ Hold timeout: {config.drone.hold_timeout_s:.1f}s")

    return False
