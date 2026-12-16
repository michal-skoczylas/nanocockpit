"""Warstwa wykonawcza drona: jednolity interfejs dla Crazyflie oraz trybu --dry-run."""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

from .config import ACTION_LABELS, ACTION_VELOCITY_DIRS, CF_CACHE_DIR, ControllerConfig
from .telemetry import TelemetryPublisher


class DroneBackend:
    """Wspólny kontrakt sterowania dronem (eliminuje duplikację 'if dry_run' w pętli głównej)."""

    def __init__(self, config: ControllerConfig, telemetry: TelemetryPublisher) -> None:
        self.config = config
        self.telemetry = telemetry
        self.is_continuous = config.drone.control_mode == "continuous"
        self.last_action_label = self._initial_action_label()

    def _initial_action_label(self) -> str:
        tg = self.config.bindings.takeoff_gesture
        return f"Czeka na start ({tg.upper()} / 't')" if tg else "Czeka na start ('t')"

    @property
    def is_connected(self) -> bool:
        return False

    @property
    def is_takeoff_requested(self) -> bool:
        return False

    @property
    def is_flying(self) -> bool:
        return False

    @property
    def is_busy(self) -> bool:
        return False

    @property
    def is_stopped(self) -> bool:
        return False

    @property
    def active_continuous_action(self) -> Optional[str]:
        return None

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def touch_frame(self) -> None:
        pass

    def request_takeoff(self, source: str = "gesture", now: Optional[float] = None) -> None:
        pass

    def send_action(self, action: str, now: Optional[float] = None) -> None:
        pass

    def extend_continuous_hold(self, action: str, now: float) -> None:
        pass

    def pause_motion(self) -> None:
        pass

    def request_land(self, source: str = "keyboard") -> None:
        pass

    def tick(self, now: float) -> None:
        pass

    def join(self, timeout: float = 10.0) -> None:
        pass


class CrazyflieBackend(DroneBackend):
    """Prawdziwy backend radiowy Crazyflie oparty o SyncCrazyflie i MotionCommander."""

    def __init__(self, config: ControllerConfig, telemetry: TelemetryPublisher) -> None:
        super().__init__(config, telemetry)
        self._cmd_queue: queue.Queue[str] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._connected_event = threading.Event()
        self._takeoff_event = threading.Event()
        self._flying_event = threading.Event()
        self._busy_event = threading.Event()
        self._first_frame_event = threading.Event()

        self._frame_lock = threading.Lock()
        self._last_frame_time = time.time()

        self._motion_lock = threading.Lock()
        self._cont_action: Optional[str] = None
        self._cont_expires_at: float = 0.0

        self._thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        return self._connected_event.is_set()

    @property
    def is_takeoff_requested(self) -> bool:
        return self._takeoff_event.is_set()

    @property
    def is_flying(self) -> bool:
        return self._flying_event.is_set()

    @property
    def is_busy(self) -> bool:
        return self._busy_event.is_set()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def active_continuous_action(self) -> Optional[str]:
        with self._motion_lock:
            return self._cont_action

    def start(self) -> None:
        self._thread = threading.Thread(target=self._worker, daemon=False)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 10.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            print("⏳ Czekam na wylądowanie drona i zamknięcie połączenia...")
            self._thread.join(timeout=timeout)

    def touch_frame(self) -> None:
        with self._frame_lock:
            self._last_frame_time = time.time()
        self._first_frame_event.set()

    def _frame_age(self) -> float:
        with self._frame_lock:
            return time.time() - self._last_frame_time

    def _set_continuous_target(self, action: str, hold_timeout_s: float) -> None:
        if action not in ACTION_VELOCITY_DIRS:
            return
        with self._motion_lock:
            self._cont_action = action
            self._cont_expires_at = time.time() + hold_timeout_s

    def _clear_continuous_target(self) -> None:
        with self._motion_lock:
            self._cont_action = None
            self._cont_expires_at = 0.0

    def _get_continuous_target(self) -> tuple[Optional[str], float]:
        with self._motion_lock:
            return self._cont_action, self._cont_expires_at

    def _put_priority_action(self, action: str) -> None:
        try:
            self._cmd_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._cmd_queue.put_nowait(action)
        except queue.Full:
            pass

    def request_takeoff(self, source: str = "gesture", now: Optional[float] = None) -> None:
        if not self._connected_event.is_set() or self._takeoff_event.is_set():
            return
        try:
            self._cmd_queue.get_nowait()
        except queue.Empty:
            pass
        self._takeoff_event.set()
        self.last_action_label = f"Wznoszenie na {int(round(self.config.drone.default_height_m * 100))} cm..."

    def send_action(self, action: str, now: Optional[float] = None) -> None:
        self.last_action_label = self.config.bindings.action_label(action)
        if self.is_continuous and action in ACTION_VELOCITY_DIRS:
            self._set_continuous_target(action, self.config.drone.hold_timeout_s)
            return
        if action in ("land", "stop"):
            self._clear_continuous_target()
            self._put_priority_action(action)
            return
        try:
            self._cmd_queue.put_nowait(action)
        except queue.Full:
            pass

    def extend_continuous_hold(self, action: str, now: float) -> None:
        if self.is_continuous and action in ACTION_VELOCITY_DIRS:
            self._set_continuous_target(action, self.config.drone.hold_timeout_s)

    def pause_motion(self) -> None:
        self._clear_continuous_target()
        if self._flying_event.is_set():
            self._put_priority_action("stop")
            self.last_action_label = "ZAWIS (HOVER) - Pauza"

    def request_land(self, source: str = "keyboard") -> None:
        self._clear_continuous_target()
        self.last_action_label = self.config.bindings.action_label("land")
        if self._flying_event.is_set():
            self._put_priority_action("land")
        else:
            self._stop_event.set()

    def _worker(self) -> None:
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        from cflib.positioning.motion_commander import MotionCommander

        uri = self.config.drone.uri
        velocity = self.config.drone.velocity_ms
        step_dist = self.config.drone.step_dist_m
        default_h = self.config.drone.default_height_m
        watchdog_s = self.config.emergency.watchdog_timeout_s
        takeoff_hint = (self.config.bindings.takeoff_gesture or "").upper()
        land_hint = (self.config.bindings.land_gesture or "brak").upper()
        stop_hint = (self.config.bindings.stop_gesture or "brak").lower()

        self.telemetry.update_flight(flight_state="GROUND", command="idle")
        t_start = time.perf_counter()
        print(f"[Crazyflie] Inicjalizacja CRTP i łączenie z {uri}...")
        cflib.crtp.init_drivers()
        CF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        try:
            with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=str(CF_CACHE_DIR))) as scf:
                self._connected_event.set()
                print(f"🟢 [Crazyflie] Połączono w {time.perf_counter() - t_start:.2f}s! Dron stoi bezpiecznie na ziemi.")
                if takeoff_hint:
                    print(f"👉 Pokaż {takeoff_hint} lub naciśnij klawisz 't' w oknie, aby wystartować.")
                else:
                    print("👉 Naciśnij klawisz 't' w oknie, aby wystartować.")

                bat_log = None
                low_bat_warned = False

                def _on_battery_data(_ts, data, _logconf):
                    nonlocal low_bat_warned
                    vbat = data.get("pm.vbat")
                    pct = data.get("pm.batteryLevel")
                    pm_state = data.get("pm.state")
                    self.telemetry.update_battery(vbat=vbat, battery_pct=pct, battery_state=pm_state)
                    if not low_bat_warned and ((pm_state is not None and pm_state >= 3) or (vbat is not None and vbat < 3.3)):
                        low_bat_warned = True
                        pct_txt = f"{pct}%" if pct is not None else "--%"
                        v_txt = f"{vbat:.2f}V" if vbat is not None else "--V"
                        print(f"⚠️ [Bateria] Niski poziom naładowania Crazyflie ({pct_txt}, {v_txt})!")

                try:
                    bat_log = LogConfig(name="Battery", period_in_ms=200)
                    bat_log.add_variable("pm.vbat", "float")
                    bat_log.add_variable("pm.batteryLevel", "uint8_t")
                    bat_log.add_variable("pm.state", "int8_t")
                    scf.cf.log.add_config(bat_log)
                    bat_log.data_received_cb.add_callback(_on_battery_data)
                    bat_log.start()
                except Exception as exc:
                    print(f"⚠️ [Crazyflie] Nie udało się uruchomić logowania baterii (pm.*): {exc}")
                    bat_log = None

                try:
                    while not self._stop_event.is_set() and not self._takeoff_event.is_set():
                        time.sleep(0.05)

                    if self._stop_event.is_set():
                        return

                    self.telemetry.update_flight(flight_state="TAKING_OFF", command="takeoff")
                    print(f"[Crazyflie] Startuję powoli na bezpieczną wysokość {default_h}m...")
                    with MotionCommander(scf, default_height=default_h) as mc:
                        if self._first_frame_event.is_set():
                            self.touch_frame()
                        self._flying_event.set()
                        self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
                        print("🟢 [Crazyflie] Osiągnięto pułap! Dron w powietrzu - gotowy na komendy.")
                        self.telemetry.update_flight(flight_state="FLYING", command="hover")

                        current_cmd = "hover"
                        step_move_map = {
                            "forward": mc.forward,
                            "back": mc.back,
                            "left": mc.left,
                            "right": mc.right,
                            "up": mc.up,
                            "down": mc.down,
                        }

                        while not self._stop_event.is_set():
                            if self._first_frame_event.is_set() and self._frame_age() > watchdog_s:
                                print(f"⚠️ [Watchdog Failsafe] Utrata klatek z kamery > {watchdog_s}s! Ląduję...")
                                self._clear_continuous_target()
                                mc.stop()
                                self.telemetry.update_flight(flight_state="LANDING", command="failsafe_land")
                                self._stop_event.set()
                                break

                            if self.is_continuous:
                                try:
                                    urgent = self._cmd_queue.get(timeout=0.04)
                                except queue.Empty:
                                    urgent = None

                                if urgent == "land":
                                    print(f"🛑 [Lądowanie] Gest {land_hint} - ląduję natychmiast.")
                                    self._clear_continuous_target()
                                    mc.stop()
                                    self._busy_event.clear()
                                    self.telemetry.update_flight(flight_state="LANDING", command="land")
                                    self._stop_event.set()
                                    break

                                if urgent == "stop":
                                    print(f"✋ [Zawis / Stop] Gest ({stop_hint}) - zatrzymanie w miejscu.")
                                    self._clear_continuous_target()
                                    mc.stop()
                                    self._busy_event.clear()
                                    current_cmd = "hover"
                                    self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
                                    self.telemetry.update_flight(flight_state="FLYING", command="hover")
                                    continue

                                target_action, expires_at = self._get_continuous_target()
                                if target_action in ACTION_VELOCITY_DIRS and time.time() < expires_at:
                                    if current_cmd != target_action:
                                        dx, dy, dz = ACTION_VELOCITY_DIRS[target_action]
                                        mc.start_linear_motion(dx * velocity, dy * velocity, dz * velocity)
                                        self._busy_event.set()
                                        current_cmd = target_action
                                        print(f"🎮 [Ruch płynny]: {ACTION_LABELS.get(target_action, target_action)}")
                                        self.telemetry.update_flight(flight_state="FLYING", command=target_action)
                                elif current_cmd != "hover":
                                    mc.stop()
                                    self._busy_event.clear()
                                    current_cmd = "hover"
                                    self._clear_continuous_target()
                                    self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
                                    print("✋ [Zawis / Hover] Brak aktywnego gestu ruchu.")
                                    self.telemetry.update_flight(flight_state="FLYING", command="hover")
                                continue

                            # Tryb dyskretny 'step'
                            try:
                                action = self._cmd_queue.get(timeout=0.1)
                            except queue.Empty:
                                continue

                            print(f"🎮 [Ruch drona]: {ACTION_LABELS.get(action, action)}")
                            if action == "land":
                                print(f"🛑 [Lądowanie] Gest {land_hint} - ląduję natychmiast.")
                                self.telemetry.update_flight(flight_state="LANDING", command="land")
                                self._stop_event.set()
                                break
                            if action == "stop":
                                print(f"✋ [Zawis / Stop] Gest ({stop_hint}) - zatrzymanie w miejscu.")
                                self.telemetry.update_flight(flight_state="FLYING", command="stop")
                                mc.stop()
                                self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
                                self.telemetry.update_flight(flight_state="FLYING", command="hover")
                                continue
                            if action in step_move_map:
                                self._busy_event.set()
                                try:
                                    self.telemetry.update_flight(flight_state="FLYING", command=action)
                                    step_move_map[action](step_dist, velocity=velocity)
                                finally:
                                    self._busy_event.clear()
                                    if not self._stop_event.is_set():
                                        self.telemetry.update_flight(flight_state="FLYING", command="hover")

                    self.telemetry.update_flight(flight_state="LANDED", command="idle")
                finally:
                    if bat_log is not None:
                        try:
                            bat_log.stop()
                        except Exception:
                            pass
                        try:
                            bat_log.delete()
                        except Exception:
                            pass
        except Exception as exc:
            print(f"❌ [Crazyflie Błąd]: {exc}")
        finally:
            self._clear_continuous_target()
            self._busy_event.clear()
            self._flying_event.clear()
            self._connected_event.clear()
            self.telemetry.update_flight(flight_state="LANDED", command="idle")
            self._stop_event.set()
            print("[Crazyflie] Wątek drona zakończony bezpiecznie.")


class DryRunBackend(DroneBackend):
    """Symulacja maszyny stanów drona bez sprzętu Crazyflie."""

    def __init__(self, config: ControllerConfig, telemetry: TelemetryPublisher) -> None:
        super().__init__(config, telemetry)
        self._takeoff_requested = False
        self._flying = False
        self._stopped = False
        self._takeoff_ready_at: Optional[float] = None
        self._active_cont_action: Optional[str] = None
        self._hold_expires_at: float = 0.0

    @property
    def is_connected(self) -> bool:
        return True

    @property
    def is_takeoff_requested(self) -> bool:
        return self._takeoff_requested

    @property
    def is_flying(self) -> bool:
        return self._flying

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    @property
    def active_continuous_action(self) -> Optional[str]:
        return self._active_cont_action

    def start(self) -> None:
        print("🟡 [TRYB DRY-RUN] Symulacja bez łączenia z dronem (pełna maszyna stanów).")
        self.telemetry.update_flight(flight_state="GROUND", command="idle")

    def stop(self) -> None:
        self._stopped = True

    def request_takeoff(self, source: str = "gesture", now: Optional[float] = None) -> None:
        if self._takeoff_requested:
            return
        ts = time.time() if now is None else now
        self._takeoff_requested = True
        self._takeoff_ready_at = ts + 0.6
        self.last_action_label = f"Wznoszenie na {int(round(self.config.drone.default_height_m * 100))} cm..."
        self.telemetry.update_flight(flight_state="TAKING_OFF", command="takeoff")

    def send_action(self, action: str, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        self.last_action_label = self.config.bindings.action_label(action)

        if action == "land":
            self._active_cont_action = None
            self._flying = False
            self.telemetry.update_flight(flight_state="LANDED", command="idle")
            self._stopped = True
            return

        if action == "stop":
            self._active_cont_action = None
            self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
            self.telemetry.update_flight(flight_state="FLYING", command="hover")
            return

        if self.is_continuous and action in ACTION_VELOCITY_DIRS:
            self._active_cont_action = action
            self._hold_expires_at = ts + self.config.drone.hold_timeout_s
            self.telemetry.update_flight(flight_state="FLYING", command=action)
            return

        self.telemetry.update_flight(flight_state="FLYING", command=action)

    def extend_continuous_hold(self, action: str, now: float) -> None:
        if self.is_continuous and action in ACTION_VELOCITY_DIRS:
            self._active_cont_action = action
            self._hold_expires_at = now + self.config.drone.hold_timeout_s

    def pause_motion(self) -> None:
        self._active_cont_action = None
        if self._flying:
            self.last_action_label = "ZAWIS (HOVER) - Pauza"
            self.telemetry.update_flight(flight_state="FLYING", command="hover")

    def request_land(self, source: str = "keyboard") -> None:
        self.send_action("land")

    def tick(self, now: float) -> None:
        if self._takeoff_requested and not self._flying:
            if self._takeoff_ready_at is not None and now >= self._takeoff_ready_at:
                self._flying = True
                self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
                self.telemetry.update_flight(flight_state="FLYING", command="hover")
        if (
            self.is_continuous
            and self._flying
            and self._active_cont_action in ACTION_VELOCITY_DIRS
            and now >= self._hold_expires_at
        ):
            self._active_cont_action = None
            self.last_action_label = "ZAWIS (HOVER) - Gotowy na gesty"
            self.telemetry.update_flight(flight_state="FLYING", command="hover")


def create_drone_backend(config: ControllerConfig, telemetry: TelemetryPublisher) -> DroneBackend:
    if config.dry_run:
        return DryRunBackend(config, telemetry)
    return CrazyflieBackend(config, telemetry)
