"""Główna orkiestracja kontrolera lotu Crazyflie sterowanego gestami."""

from __future__ import annotations

import signal
import sys
import time
from typing import Optional

import cv2

from .config import ACTION_VELOCITY_DIRS, ControllerConfig, load_config
from .drone_backend import create_drone_backend
from .gesture_window import SlidingWindowDecider
from .hud import HudState, handle_keypress, render_hud
from .telemetry import SessionCsvLogger, TelemetryPublisher
from .video_source import VideoSource


class FlightControllerApp:
    """Łączy konfigurację, wizję AI, okno przesuwne, backend drona oraz HUD."""

    def __init__(self, config: ControllerConfig) -> None:
        self.config = config
        self.telemetry = TelemetryPublisher(
            host=config.telemetry.host,
            port=config.telemetry.port,
            enabled=config.telemetry.enabled,
            mirror_ports=config.telemetry.mirror_ports,
        )
        self.backend = create_drone_backend(config, self.telemetry)
        self.decider = SlidingWindowDecider(config)
        self.hud_state = HudState()
        self.video_source: Optional[VideoSource] = None

    def validate_models_or_exit(self) -> None:
        m = self.config.models
        missing = [
            ("YOLO", m.yolo_weights),
            ("ResNet", m.resnet_weights),
            ("ResNet Binary", m.resnet_binary_weights),
        ]
        for label, path in missing:
            if not path.exists():
                print(f"❌ [Błąd]: Plik modelu {label} nie istnieje pod ścieżką:\n   {path}")
                sys.exit(1)

        if self.config.video_path is not None and not self.config.video_path.exists():
            print(f"❌ [Błąd]: Plik wideo nie istnieje: {self.config.video_path}")
            sys.exit(1)

    def print_banner(self, video_label: str) -> None:
        c = self.config
        em = c.emergency
        print("\n" + "=" * 74)
        print("🚁 [KONTROLER CRAZYFLIE - TRYB LABORATORYJNY]")
        print(f"   Konfiguracja:   {c.config_source}")
        print(f"   Źródło wideo:   {video_label}")
        if c.drone.control_mode == "continuous":
            print(f"   Tryb ruchu:     CONTINUOUS (płynny lot) | Prędkość: {c.drone.velocity_ms * 100:.0f} cm/s | Hold: {c.drone.hold_timeout_s:.2f}s")
        else:
            print(f"   Tryb ruchu:     STEP (dyskretne kroki) | Prędkość: {c.drone.velocity_ms * 100:.0f} cm/s | Krok: {c.drone.step_dist_m * 100:.0f} cm")
        print(
            f"   Detekcja gestów: M={self.decider.min_frames} z N={self.decider.win_size} "
            f"| Cooldown: {self.decider.cooldown_s:.1f}s | ResNet >= {self.decider.resnet_conf * 100:.0f}% "
            f"| Crop pad: {c.models.crop_padding_px}px"
        )
        print(
            f"   Gest awaryjny:  [{c.bindings.land_gesture or '-'}] M={em.min_frames}/{self.decider.win_size} "
            f"| Conf >= {em.conf * 100:.0f}% | Omija CD={em.bypass_cooldown} | Omija lock={em.bypass_post_takeoff_lock}"
        )
        for line in c.bindings.format_lines():
            print(line)
        for warn in c.bindings.warnings:
            print(f"   ⚠️ [Konfiguracja gestów]: {warn}")
        if c.telemetry.enabled:
            print(f"   Telemetria UDP: {c.telemetry.host}:{c.telemetry.port}")
        print(f"   Log CSV klatek: {c.log_csv_path if c.log_csv_path is not None else 'wyłączony (--no-log-csv)'}")
        print("   Klawisze lotu:  [t] Start | [l] Ląduj | [p] Pauza komend | [q/ESC] Wyjście")
        print("   Strojenie okna: [1/2] Conf -/+5% | [3/4] N -/+1 | [5/6] M -/+1 | [7/8] Cooldown -/+0.1s | [9/0] Hold -/+0.1s | [r] Reset")
        print("=" * 74 + "\n")

    def _dispatch_decision(self, decision, now: float) -> None:
        if decision.should_extend_hold and self.backend.active_continuous_action:
            self.backend.extend_continuous_hold(self.backend.active_continuous_action, now)
        if decision.reason == "continue_hold":
            return

        act = decision.triggered_action
        g = (decision.triggered_gesture or "").upper()
        if decision.reason == "paused" and decision.activated_gesture:
            print(f"⏸️ [PAUZA - TEST OKNA]: {g} ({decision.count}/{self.decider.win_size}, conf={decision.conf * 100:.0f}%)")
            return
        if decision.reason == "connecting":
            self.backend.last_action_label = "Łączenie z Crazyflie..."
            return
        if not act:
            return

        if act == "takeoff":
            print(f"🛫 [Start] Wykryto {g} ({decision.count}/{self.decider.win_size} klatek) - startuję drona!")
            self.backend.request_takeoff(source="gesture", now=now)
            return

        if act == "land" and decision.is_emergency_trigger:
            print(f"🚨 [GEST AWARYJNY]: {g} ({decision.count}/{self.decider.win_size}, conf={decision.conf * 100:.0f}%) -> NATYCHMIASTOWE LĄDOWANIE!")
            self.backend.send_action("land", now=now)
            return

        if act in ACTION_VELOCITY_DIRS and self.backend.is_continuous:
            print(f"🎮 [Aktywacja płynna]: {g} ({decision.count}/{self.decider.win_size}, conf={decision.conf * 100:.0f}%) -> {self.config.bindings.action_label(act)}")
        else:
            print(f"🎮 [Aktywacja gestu]: {g} ({decision.count}/{self.decider.win_size}, conf={decision.conf * 100:.0f}%) -> {self.config.bindings.action_label(act)}")
        self.backend.send_action(act, now=now)

    def _print_summary(self) -> None:
        stats = self.decider.stats
        if stats["frames"] <= 0:
            return
        avg_lat = sum(stats["latencies_ms"]) / len(stats["latencies_ms"])
        det_pct = (stats["detected"] / stats["frames"]) * 100.0
        acc_pct = (stats["accepted"] / stats["frames"]) * 100.0
        print("\n📊 [Podsumowanie sesji laboratoryjnej]")
        print(f"   Klatki: {stats['frames']} | Wykryta dłoń: {det_pct:.1f}% | Zaakceptowane: {acc_pct:.1f}%")
        print(f"   Odrzucone przez próg pewności: {stats['rejected_conf']} | Remisy w oknie: {stats['ties']}")
        print(f"   Średnia latencja AI: {avg_lat:.1f} ms | Końcowe okno: N={self.decider.win_size}, M={self.decider.min_frames}, CD={self.decider.cooldown_s:.1f}s")
        if stats["activations"]:
            print(f"   Aktywacje gestów: {dict(stats['activations'])}")

    def run(self) -> None:
        from aideck_cpx_streamer.gesture_detector_viewer import DroneGestureDetector, GESTURE_COLORS

        t_startup = time.perf_counter()
        self.validate_models_or_exit()

        def _sigint_handler(_sig, _frame):
            print("\n🛑 [SIGINT / Ctrl+C] Przerwanie skryptu - natychmiastowe lądowanie...")
            self.backend.stop()
            if self.video_source is not None:
                self.video_source.shutdown_client()

        signal.signal(signal.SIGINT, _sigint_handler)

        csv_logger = SessionCsvLogger(self.config.log_csv_path)
        try:
            self.backend.start()

            m = self.config.models
            print("📦 [Załadowane Modele AI]:")
            print(f"   Detektor YOLO:   {m.yolo_weights}")
            print(f"   Klasyfikator 8G: {m.resnet_weights}")
            if m.resnet_binary_weights.resolve() != m.resnet_weights.resolve():
                print(f"   Klasyfikator 2G: {m.resnet_binary_weights}")

            t_models = time.perf_counter()
            detector = DroneGestureDetector(
                yolo_path=m.yolo_weights,
                classifier_bin_path=m.resnet_binary_weights,
                classifier_all_path=m.resnet_weights,
                mode=m.mode,
                conf_thresh=self.config.detection.yolo_conf,
                device_str=m.device,
                smooth_frames=1,
                load_both=False,
                crop_padding=m.crop_padding_px,
            )
            print(f"⚡ [Startup] Modele AI załadowane w {time.perf_counter() - t_models:.2f}s")

            self.video_source = VideoSource(self.config, on_sigint=_sigint_handler)
            self.print_banner(self.video_source.label)

            was_flying = False
            prev_ts = time.time()
            first_frame_logged = False

            for frame, tof_frame, meta in self.video_source.frames(lambda: self.backend.is_stopped):
                if not first_frame_logged:
                    first_frame_logged = True
                    print(f"⚡ [Startup] Pierwsza klatka odebrana po {time.perf_counter() - t_startup:.2f}s")
                if self.backend.is_stopped:
                    break
                self.video_source.ack_frame(meta)

                now = time.time()
                dt = max(1e-4, now - prev_ts)
                prev_ts = now
                inst_fps = 1.0 / dt
                self.hud_state.fps_ema = inst_fps if self.hud_state.fps_ema == 0.0 else (0.85 * self.hud_state.fps_ema + 0.15 * inst_fps)

                self.backend.touch_frame()
                self.backend.tick(now)

                vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if len(frame.shape) == 2 else frame.copy()
                self.video_source.write_record_frame(vis)

                is_flying = self.backend.is_flying
                if is_flying and not was_flying:
                    self.decider.mark_takeoff_completed(now)
                was_flying = is_flying

                info = detector.process_frame(vis)
                raw_gesture = info["gesture"]
                conf = float(info["gesture_conf"])
                box_conf = float(info.get("box_conf", 0.0))
                latency_ms = float(info.get("latency_ms", 0.0))

                decision = self.decider.process_frame(
                    detected=bool(info["detected"]),
                    raw_gesture=raw_gesture,
                    conf=conf,
                    latency_ms=latency_ms,
                    now=now,
                    paused=self.hud_state.paused_commands,
                    is_connected=self.backend.is_connected,
                    is_takeoff_requested=self.backend.is_takeoff_requested,
                    is_flying=is_flying,
                    is_busy=self.backend.is_busy,
                    active_continuous_action=self.backend.active_continuous_action,
                )

                self.telemetry.update_vision(
                    gesture=decision.valid_frame_gesture,
                    conf=conf if info["detected"] else 0.0,
                    window_status=decision.window_status,
                )

                self._dispatch_decision(decision, now)
                battery = self.telemetry.get_battery_snapshot()

                csv_logger.write_row([
                    f"{now:.4f}",
                    self.decider.stats["frames"],
                    f"{self.hud_state.fps_ema:.2f}",
                    f"{latency_ms:.2f}",
                    int(info["detected"]),
                    f"{box_conf:.4f}",
                    raw_gesture if decision.has_valid_prediction else "",
                    f"{conf:.4f}",
                    decision.valid_frame_gesture or "",
                    decision.top_gesture or "",
                    decision.count,
                    int(decision.is_tie),
                    self.decider.win_size,
                    self.decider.min_frames,
                    f"{self.decider.resnet_conf:.2f}",
                    f"{self.decider.cooldown_s:.2f}",
                    decision.activated_gesture or "",
                    int(self.hud_state.paused_commands),
                    int(self.backend.is_busy),
                    self.telemetry.get_flight_state(),
                    "" if battery[0] is None else f"{battery[0]:.3f}",
                    "" if battery[1] is None else f"{battery[1]:.1f}",
                    "" if battery[2] is None else battery[2],
                ])

                render_hud(
                    vis,
                    info=info,
                    decision=decision,
                    config=self.config,
                    decider=self.decider,
                    backend=self.backend,
                    hud_state=self.hud_state,
                    battery=battery,
                    gesture_colors=GESTURE_COLORS,
                    tof_frame=tof_frame,
                )

                key = cv2.waitKey(1) & 0xFF
                if handle_keypress(
                    key,
                    config=self.config,
                    decider=self.decider,
                    backend=self.backend,
                    hud_state=self.hud_state,
                ):
                    break
        finally:
            self.backend.stop()
            csv_logger.close()
            if self.video_source is not None:
                self.video_source.close()
            cv2.destroyAllWindows()
            self.backend.join(timeout=10.0)
            self.telemetry.close()
            self._print_summary()
            print("✅ Program zakończony.")


def main(argv: Optional[list[str]] = None) -> None:
    config = load_config(argv)
    app = FlightControllerApp(config)
    app.run()
