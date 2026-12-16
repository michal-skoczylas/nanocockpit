"""Logika okna przesuwnego (sliding window) z osobnym priorytetem gestu awaryjnego."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

from .config import ACTION_VELOCITY_DIRS, ControllerConfig


@dataclass
class WindowDecision:
    raw_gesture: str
    conf: float
    valid_frame_gesture: Optional[str]
    has_valid_prediction: bool
    top_gesture: Optional[str]
    count: int
    is_tie: bool
    window_status: str
    activated_gesture: Optional[str] = None
    triggered_gesture: Optional[str] = None
    triggered_action: Optional[str] = None
    is_emergency_trigger: bool = False
    should_extend_hold: bool = False
    reason: str = ""


class SlidingWindowDecider:
    """Kwalifikuje klatki w oknie N, rozwiązuje remisy i egzekwuje reguły gestu awaryjnego."""

    def __init__(self, config: ControllerConfig) -> None:
        self.bindings = config.bindings
        self.is_continuous = config.drone.control_mode == "continuous"
        self.post_takeoff_lock_s = config.drone.post_takeoff_lock_s
        self.emergency = config.emergency

        self.win_size = config.detection.window_size
        self.min_frames = config.detection.min_frames
        self.resnet_conf = config.detection.resnet_conf
        self.cooldown_s = config.detection.cooldown_s

        self._frames: deque[tuple[Optional[str], float]] = deque(maxlen=self.win_size)
        self.last_activation_time = 0.0
        self.post_takeoff_lock_until = 0.0

        self.stats = {
            "frames": 0,
            "detected": 0,
            "accepted": 0,
            "rejected_conf": 0,
            "ties": 0,
            "activations": Counter(),
            "latencies_ms": [],
        }

    def clear(self) -> None:
        self._frames.clear()

    def raw_window_gestures(self) -> list[Optional[str]]:
        """Zwraca listę zakwalifikowanych gestów w oknie N do wizualizacji na pasku HUD."""
        out: list[Optional[str]] = []
        for g, c in self._frames:
            if g is None:
                out.append(None)
            elif c >= self.resnet_conf or (self.bindings.is_land(g) and c >= self.emergency.conf):
                out.append(g)
            else:
                out.append(None)
        return out

    def mark_takeoff_completed(self, now: float) -> None:
        self.clear()
        self.post_takeoff_lock_until = now + self.post_takeoff_lock_s
        self.last_activation_time = 0.0

    def adjust_conf(self, delta: float) -> float:
        self.resnet_conf = max(0.05, min(0.95, round(self.resnet_conf + delta, 2)))
        return self.resnet_conf

    def adjust_window_size(self, delta: int) -> tuple[int, int]:
        self.win_size = max(1, min(30, self.win_size + delta))
        self.min_frames = min(self.min_frames, self.win_size)
        recent = list(self._frames)[-self.win_size:]
        self._frames = deque(recent, maxlen=self.win_size)
        return self.win_size, self.min_frames

    def adjust_min_frames(self, delta: int) -> int:
        self.min_frames = max(1, min(self.win_size, self.min_frames + delta))
        return self.min_frames

    def adjust_cooldown(self, delta: float) -> float:
        self.cooldown_s = max(0.0, min(5.0, round(self.cooldown_s + delta, 1)))
        return self.cooldown_s

    def process_frame(
        self,
        *,
        detected: bool,
        raw_gesture: str,
        conf: float,
        latency_ms: float,
        now: float,
        paused: bool,
        is_connected: bool,
        is_takeoff_requested: bool,
        is_flying: bool,
        is_busy: bool,
        active_continuous_action: Optional[str],
    ) -> WindowDecision:
        self.stats["frames"] += 1
        self.stats["latencies_ms"].append(latency_ms)
        if detected:
            self.stats["detected"] += 1

        has_valid_pred = bool(detected and raw_gesture and raw_gesture != "Brak dłoni")
        is_em_candidate = has_valid_pred and self.bindings.is_land(raw_gesture) and conf >= self.emergency.conf
        is_std_accepted = has_valid_pred and conf >= self.resnet_conf

        if is_std_accepted or is_em_candidate:
            valid_frame_gesture: Optional[str] = raw_gesture
            self.stats["accepted"] += 1
        else:
            valid_frame_gesture = None
            if has_valid_pred:
                self.stats["rejected_conf"] += 1

        if (not self.is_continuous) and is_busy and not is_em_candidate:
            self._frames.append((None, 0.0))
        elif has_valid_pred:
            self._frames.append((raw_gesture, conf))
        else:
            self._frames.append((None, 0.0))

        should_extend_hold = False
        if (
            self.is_continuous
            and is_flying
            and not paused
            and active_continuous_action in ACTION_VELOCITY_DIRS
            and self.bindings.flight_action(valid_frame_gesture) == active_continuous_action
        ):
            should_extend_hold = True

        # Priorytet 1: sprawdzenie gestu awaryjnego z osobnymi progami z sekcji emergency
        land_g = self.bindings.land_gesture
        em_eff_min = min(self.emergency.min_frames, self.win_size)
        land_count = 0
        if land_g:
            land_count = sum(
                1 for g, c in self._frames if self.bindings.is_land(g) and c >= self.emergency.conf
            )

        # Podgląd standardowego okna przesuwnego
        std_valid = [g for g, c in self._frames if g is not None and c >= self.resnet_conf]
        counts = Counter(std_valid)
        most_common = counts.most_common(2)
        is_tie = len(most_common) == 2 and most_common[0][1] == most_common[1][1]
        top_gesture, count = most_common[0] if most_common else (None, 0)

        if is_tie and count >= self.min_frames:
            self.stats["ties"] += 1

        if is_tie:
            window_status = f"REMIS ({count}/{self.win_size})"
        elif top_gesture:
            window_status = f"{top_gesture.upper()}: {count}/{self.win_size}"
        else:
            window_status = f"brak (0/{self.win_size})"

        decision = WindowDecision(
            raw_gesture=raw_gesture,
            conf=conf,
            valid_frame_gesture=valid_frame_gesture,
            has_valid_prediction=has_valid_pred,
            top_gesture=top_gesture,
            count=count,
            is_tie=is_tie,
            window_status=window_status,
            should_extend_hold=should_extend_hold,
        )

        # Ocena awaryjnego lądowania (w powietrzu)
        if is_flying and land_g and land_count >= em_eff_min:
            pause_ok = self.emergency.bypass_pause or (not paused)
            cd_ok = self.emergency.bypass_cooldown or ((now - self.last_activation_time) >= self.cooldown_s)
            lock_ok = self.emergency.bypass_post_takeoff_lock or (now >= self.post_takeoff_lock_until)
            if not pause_ok:
                decision.activated_gesture = f"{land_g}(PAUSED)"
                decision.triggered_gesture = land_g
                self.last_activation_time = now
                self.stats["activations"][land_g] += 1
                self.clear()
                decision.reason = "paused"
                return decision
            if cd_ok and lock_ok:
                self.last_activation_time = now
                self.stats["activations"][land_g] += 1
                self.clear()
                decision.top_gesture = land_g
                decision.count = land_count
                decision.is_tie = False
                decision.window_status = f"{land_g.upper()}! {land_count}/{self.win_size}"
                decision.activated_gesture = land_g
                decision.triggered_gesture = land_g
                decision.triggered_action = "land"
                decision.is_emergency_trigger = True
                decision.reason = "emergency_land"
                return decision

        # Ocena standardowego gestu
        if not top_gesture or is_tie or count < self.min_frames:
            decision.reason = "tie" if is_tie else "below_min_frames"
            return decision

        flight_action = self.bindings.flight_action(top_gesture)
        if flight_action == "land":
            # Nie spełniono wyższych/osobnych wymagań emergency (np. emergency.conf) — czekaj dalej
            decision.reason = "below_emergency_thresh"
            return decision

        is_urgent_stop = self.is_continuous and flight_action == "stop"
        cd_ok = is_urgent_stop or ((now - self.last_activation_time) >= self.cooldown_s)
        lock_ok = now >= self.post_takeoff_lock_until

        if not cd_ok:
            decision.reason = "cooldown"
            return decision
        if not lock_ok:
            decision.reason = "post_takeoff_lock"
            return decision

        if paused:
            self.last_activation_time = now
            self.stats["activations"][top_gesture] += 1
            self.clear()
            decision.activated_gesture = f"{top_gesture}(PAUSED)"
            decision.triggered_gesture = top_gesture
            decision.reason = "paused"
            return decision

        if not is_takeoff_requested:
            if not is_connected:
                self.clear()
                decision.reason = "connecting"
                return decision
            if self.bindings.is_takeoff(top_gesture):
                self.last_activation_time = now
                self.stats["activations"]["takeoff"] += 1
                self.clear()
                decision.activated_gesture = f"{top_gesture}(TAKEOFF)"
                decision.triggered_gesture = top_gesture
                decision.triggered_action = "takeoff"
                decision.reason = "takeoff"
                return decision
            decision.reason = "on_ground"
            return decision

        if not is_flying:
            self.clear()
            decision.reason = "taking_off"
            return decision

        if flight_action is None:
            decision.reason = "unmapped"
            return decision

        if self.is_continuous:
            if flight_action == active_continuous_action and flight_action in ACTION_VELOCITY_DIRS:
                decision.triggered_action = flight_action
                decision.triggered_gesture = top_gesture
                decision.should_extend_hold = True
                decision.reason = "continue_hold"
                return decision

            self.last_activation_time = now
            self.stats["activations"][top_gesture] += 1
            self.clear()
            decision.activated_gesture = top_gesture
            decision.triggered_gesture = top_gesture
            decision.triggered_action = flight_action
            decision.reason = "ok"
            return decision

        # Tryb step
        if is_busy:
            decision.reason = "busy"
            return decision

        self.last_activation_time = now
        self.stats["activations"][top_gesture] += 1
        self.clear()
        decision.activated_gesture = top_gesture
        decision.triggered_gesture = top_gesture
        decision.triggered_action = flight_action
        decision.reason = "ok"
        return decision
