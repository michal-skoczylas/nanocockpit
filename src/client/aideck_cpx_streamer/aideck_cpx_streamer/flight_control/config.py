"""Centralna konfiguracja, ładowanie YAML oraz walidacja przypisań gestów."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

PKG_DIR = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = PKG_DIR.parent
REPO_ROOT = PACKAGE_ROOT.parent.parent.parent
DEFAULT_CONFIG_PATH = PKG_DIR / "flight_config.yaml"
CF_CACHE_DIR = PKG_DIR / "cache"

ACTION_TO_GESTURE: dict[str, Optional[str]] = {
    "takeoff": "openhand",
    "land": "ok",
    "stop": "closehand",
    "forward": "openhand",
    "back": "shaka",
    "left": "left",
    "right": "right",
    "up": "v",
    "down": "dislike",
}

ACTION_LABELS: dict[str, str] = {
    "takeoff": "START (takeoff)",
    "land": "LĄDOWANIE AWARYJNE (land)",
    "stop": "STOP / HOVER",
    "forward": "PRZÓD (forward)",
    "back": "TYŁ (back)",
    "left": "LEWO (left)",
    "right": "PRAWO (right)",
    "up": "GÓRA (up)",
    "down": "DÓŁ (down)",
}

ACTION_VELOCITY_DIRS: dict[str, tuple[float, float, float]] = {
    "forward": (1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "up": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
}


def _norm_gesture_name(val: Any) -> Optional[str]:
    if val is None:
        return None
    txt = str(val).strip().lower()
    if not txt or txt in ("none", "null", "off", "-"):
        return None
    return txt


class GestureBindings:
    """Mapowanie gest <-> akcja semantyczna z priorytetem lądowania awaryjnego."""

    def __init__(
        self,
        action_to_gesture: dict[str, Optional[str]],
        gesture_to_flight_action: dict[str, str],
        warnings: list[str],
    ) -> None:
        self.action_to_gesture = dict(action_to_gesture)
        self.gesture_to_flight_action = dict(gesture_to_flight_action)
        self.warnings = list(warnings)
        self.takeoff_gesture = self.action_to_gesture.get("takeoff")
        self.land_gesture = self.action_to_gesture.get("land")
        self.stop_gesture = self.action_to_gesture.get("stop")

    def is_takeoff(self, gesture: Optional[str]) -> bool:
        return bool(self.takeoff_gesture and gesture == self.takeoff_gesture)

    def is_land(self, gesture: Optional[str]) -> bool:
        return bool(self.land_gesture and gesture == self.land_gesture)

    def is_stop(self, gesture: Optional[str]) -> bool:
        return bool(self.stop_gesture and gesture == self.stop_gesture)

    def flight_action(self, gesture: Optional[str]) -> Optional[str]:
        if not gesture:
            return None
        return self.gesture_to_flight_action.get(gesture)

    def gesture_for(self, action: str) -> Optional[str]:
        return self.action_to_gesture.get(action)

    def action_label(self, action: str) -> str:
        return ACTION_LABELS.get(action, action)

    def format_lines(self) -> list[str]:
        land_g = self.land_gesture or "WYŁĄCZONE (klawisz l)"
        takeoff_g = self.takeoff_gesture or "WYŁĄCZONE (klawisz t)"
        stop_g = self.stop_gesture or "WYŁĄCZONE"
        moves = ", ".join(
            f"{self.action_to_gesture.get(act) or '-'}->{act}"
            for act in ("forward", "back", "left", "right", "up", "down")
        )
        return [
            f"   Gesty alarmowe: LĄDOWANIE=[{land_g}] | START=[{takeoff_g}] | STOP=[{stop_g}]",
            f"   Gesty ruchu:    {moves}",
        ]


def build_gesture_bindings(action_map: Optional[dict[str, Optional[str]]] = None) -> GestureBindings:
    """Buduje tabelę przypisań z gwarantowanym najwyższym priorytetem dla 'land'."""
    src = ACTION_TO_GESTURE if action_map is None else action_map
    normalized = {act: _norm_gesture_name(src.get(act)) for act in ACTION_LABELS}
    gesture_to_flight_action: dict[str, str] = {}
    warnings: list[str] = []

    precedence = ("forward", "back", "left", "right", "up", "down", "stop", "land")
    for act in precedence:
        g = normalized.get(act)
        if not g:
            continue
        prev = gesture_to_flight_action.get(g)
        if prev is not None and prev != act:
            warnings.append(f"Konflikt gestu '{g}': akcja '{act}' nadpisała '{prev}'.")
        gesture_to_flight_action[g] = act

    return GestureBindings(normalized, gesture_to_flight_action, warnings)


@dataclass
class ModelsConfig:
    yolo_weights: Path
    resnet_weights: Path
    resnet_binary_weights: Path
    mode: str = "all"
    device: str = "auto"
    crop_padding_px: int = 5


@dataclass
class DroneConfig:
    uri: str = "radio://0/99/2M/E7E7E7E7E7"
    control_mode: str = "continuous"
    default_height_m: float = 0.50
    velocity_ms: float = 0.15
    step_dist_m: float = 0.20
    hold_timeout_s: float = 0.90
    post_takeoff_lock_s: float = 0.80


@dataclass
class DetectionConfig:
    yolo_conf: float = 0.35
    resnet_conf: float = 0.40
    window_size: int = 5
    min_frames: int = 3
    cooldown_s: float = 0.50


@dataclass
class EmergencyConfig:
    conf: float = 0.40
    min_frames: int = 3
    bypass_cooldown: bool = True
    bypass_post_takeoff_lock: bool = True
    bypass_pause: bool = False
    watchdog_timeout_s: float = 2.0


@dataclass
class VideoConfig:
    aideck_host: str = "aideck.local"
    aideck_port: int = 5000


@dataclass
class TelemetryConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 12112
    mirror_ports: tuple[int, ...] = ()


@dataclass
class ControllerConfig:
    models: ModelsConfig
    drone: DroneConfig
    detection: DetectionConfig
    emergency: EmergencyConfig
    video: VideoConfig
    telemetry: TelemetryConfig
    bindings: GestureBindings
    config_source: str = ""
    dry_run: bool = False
    webcam: bool = False
    video_path: Optional[Path] = None
    record_path: Optional[Path] = None
    log_csv_path: Optional[Path] = None


def resolve_model_path(raw_path: Optional[str], config_dir: Optional[Path] = None) -> Path:
    """Rozwiązuje względną ścieżkę do wag AI niezależnie od bieżącego katalogu roboczego."""
    if not raw_path:
        raise ValueError("Brak ścieżki do pliku wag modelu AI.")
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    search_roots = []
    if config_dir is not None:
        search_roots.append(config_dir)
    search_roots.extend([PACKAGE_ROOT, PKG_DIR, Path.cwd()])

    for root in search_roots:
        probe = (root / candidate).resolve()
        if probe.exists():
            return probe

    return (PACKAGE_ROOT / candidate).resolve()


def load_yaml_dict(path: Path, explicit: bool = False) -> dict[str, Any]:
    """Wczytuje plik konfiguracyjny YAML jako słownik."""
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego YAML: {path}")
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Plik konfiguracyjny {path} musi zawierać słownik YAML u góry.")
    return data


def _pick(cli_val: Any, section: dict[str, Any], key: str, default: Any) -> Any:
    if cli_val is not None:
        return cli_val
    return section.get(key, default)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sterowanie Crazyflie gestami dłoni (konfiguracja: flight_config.yaml + nadpisania CLI)"
    )
    parser.add_argument("--config", default=None, help="Ścieżka do pliku YAML z konfiguracją lotu")
    parser.add_argument("-host", default=None, help="Host kamery AI-Deck (nadpisuje video.aideck_host)")
    parser.add_argument("-port", type=int, default=None, help="Port AI-Deck (nadpisuje video.aideck_port)")
    parser.add_argument("--uri", default=None, help="URI radia Crazyflie (nadpisuje drone.uri)")
    parser.add_argument("--dry-run", action="store_true", help="Test wizji bez łączenia z dronem")
    parser.add_argument("--mode", default=None, choices=["all", "binary"], help="Tryb gestów: 'all' lub 'binary'")
    parser.add_argument("--yolo-weights", default=None, help="Ścieżka do wag YOLO")
    parser.add_argument("--resnet-weights", default=None, help="Ścieżka do wag ResNet")
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cuda", "cpu"], help="Urządzenie AI")
    parser.add_argument("--conf", type=float, default=None, help="Próg detekcji dłoni YOLO")
    parser.add_argument("--resnet-conf", type=float, default=None, help="Próg pewności ResNet")
    parser.add_argument("--control-mode", default=None, choices=["continuous", "step"], help="Tryb ruchu drona")
    parser.add_argument("--hold-timeout", type=float, default=None, help="Czas podtrzymania ruchu continuous [s]")
    parser.add_argument("--step-dist", type=float, default=None, help="Krok ruchu w trybie step [m]")
    parser.add_argument("--velocity", type=float, default=None, help="Prędkość lotu [m/s]")
    parser.add_argument("--window-size", type=int, default=None, help="Rozmiar okna przesuwnego N [klatki]")
    parser.add_argument("--min-frames", type=int, default=None, help="Minimalna liczba klatek M w oknie")
    parser.add_argument("--cooldown", type=float, default=None, help="Minimalny odstęp między komendami [s]")
    parser.add_argument("--land-gesture", default=None, help="Nadpisz gest awaryjnego lądowania")
    parser.add_argument("--takeoff-gesture", default=None, help="Nadpisz gest startu (lub 'none')")
    parser.add_argument("--stop-gesture", default=None, help="Nadpisz gest zatrzymania/zawisu (lub 'none')")
    parser.add_argument("--land-conf", type=float, default=None, help="Próg pewności gestu awaryjnego")
    parser.add_argument("--land-min-frames", type=int, default=None, help="Liczba klatek dla gestu awaryjnego")
    parser.add_argument("--webcam", action="store_true", help="Użyj kamerki laptopa zamiast AI-Deck")
    parser.add_argument("--video", default=None, help="Ścieżka do pliku wideo do testów offline")
    parser.add_argument("--record", default=None, help="Zapis surowego wideo do pliku MP4")
    parser.add_argument("--log-csv", default=None, help="Własna ścieżka zapisu metryk klatek do pliku CSV")
    parser.add_argument("--no-log-csv", action="store_true", help="Wyłącz automatyczny zapis metryk klatek do CSV")
    parser.add_argument("--telemetry-host", default=None, help="Host docelowy telemetrii UDP")
    parser.add_argument("--telemetry-port", type=int, default=None, help="Port UDP telemetrii")
    parser.add_argument(
        "--telemetry-mirror-port",
        type=int,
        action="append",
        default=None,
        help="Dodatkowy port UDP do dublowania telemetrii (np. dla osobnego loggera)",
    )
    parser.add_argument("--no-telemetry", action="store_true", help="Wyłącz nadawanie telemetrii UDP")
    return parser


def load_config(argv: Optional[list[str]] = None) -> ControllerConfig:
    """Ładuje konfigurację YAML (domyślną lub --config) oraz nadpisuje ją argumentami CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    explicit_cfg = args.config is not None
    cfg_path = Path(args.config).expanduser().resolve() if explicit_cfg else DEFAULT_CONFIG_PATH
    raw = load_yaml_dict(cfg_path, explicit=explicit_cfg)
    cfg_dir = cfg_path.parent

    m_sec = raw.get("models") or {}
    d_sec = raw.get("drone") or {}
    g_sec = raw.get("gestures") or {}
    det_sec = raw.get("detection") or {}
    em_sec = raw.get("emergency") or {}
    v_sec = raw.get("video") or {}
    t_sec = raw.get("telemetry") or {}

    yolo_raw = _pick(args.yolo_weights, m_sec, "yolo_weights", "models/yolo_hand_detector_2026-11-04.pt")
    res_raw = _pick(args.resnet_weights, m_sec, "resnet_weights", "models/resnet_best_2026-11-04.torchscript.pt")
    bin_raw = m_sec.get("resnet_binary_weights") or res_raw

    yolo_path = resolve_model_path(yolo_raw, cfg_dir)
    resnet_path = resolve_model_path(res_raw, cfg_dir)
    resnet_bin_path = resolve_model_path(bin_raw, cfg_dir)

    models_cfg = ModelsConfig(
        yolo_weights=yolo_path,
        resnet_weights=resnet_path,
        resnet_binary_weights=resnet_bin_path,
        mode=str(_pick(args.mode, m_sec, "mode", "all")).lower(),
        device=str(_pick(args.device, m_sec, "device", "auto")).lower(),
        crop_padding_px=max(0, int(m_sec.get("crop_padding_px", 5))),
    )

    env_uri = os.environ.get("CRAZYFLIE_URI") or os.environ.get("URI")
    uri_val = args.uri if args.uri is not None else (env_uri or str(d_sec.get("uri", "radio://0/99/2M/E7E7E7E7E7")))
    drone_cfg = DroneConfig(
        uri=uri_val,
        control_mode=str(_pick(args.control_mode, d_sec, "control_mode", "continuous")).lower(),
        default_height_m=max(0.15, float(d_sec.get("default_height_m", 0.50))),
        velocity_ms=max(0.05, min(1.0, float(_pick(args.velocity, d_sec, "velocity_ms", 0.15)))),
        step_dist_m=max(0.05, min(1.5, float(_pick(args.step_dist, d_sec, "step_dist_m", 0.20)))),
        hold_timeout_s=max(0.20, float(_pick(args.hold_timeout, d_sec, "hold_timeout_s", 0.90))),
        post_takeoff_lock_s=max(0.0, float(d_sec.get("post_takeoff_lock_s", 0.80))),
    )

    win_size = max(1, min(30, int(_pick(args.window_size, det_sec, "window_size", 5))))
    min_frames = max(1, min(win_size, int(_pick(args.min_frames, det_sec, "min_frames", 3))))
    detection_cfg = DetectionConfig(
        yolo_conf=max(0.05, min(0.99, float(_pick(args.conf, det_sec, "yolo_conf", 0.35)))),
        resnet_conf=max(0.05, min(0.99, float(_pick(args.resnet_conf, det_sec, "resnet_conf", 0.40)))),
        window_size=win_size,
        min_frames=min_frames,
        cooldown_s=max(0.0, float(_pick(args.cooldown, det_sec, "cooldown_s", 0.50))),
    )

    em_min = max(1, min(win_size, int(_pick(args.land_min_frames, em_sec, "min_frames", 3))))
    emergency_cfg = EmergencyConfig(
        conf=max(0.05, min(0.99, float(_pick(args.land_conf, em_sec, "conf", 0.40)))),
        min_frames=em_min,
        bypass_cooldown=bool(em_sec.get("bypass_cooldown", True)),
        bypass_post_takeoff_lock=bool(em_sec.get("bypass_post_takeoff_lock", True)),
        bypass_pause=bool(em_sec.get("bypass_pause", False)),
        watchdog_timeout_s=max(0.5, float(em_sec.get("watchdog_timeout_s", 2.0))),
    )

    video_cfg = VideoConfig(
        aideck_host=str(_pick(args.host, v_sec, "aideck_host", "aideck.local")),
        aideck_port=int(_pick(args.port, v_sec, "aideck_port", 5000)),
    )

    tel_enabled = False if args.no_telemetry else bool(t_sec.get("enabled", True))
    yaml_mirrors = t_sec.get("mirror_ports") or []
    cli_mirrors = args.telemetry_mirror_port or []
    merged_mirrors: list[int] = []
    for mp in list(yaml_mirrors) + list(cli_mirrors):
        mpi = int(mp)
        if mpi > 0 and mpi not in merged_mirrors:
            merged_mirrors.append(mpi)
    telemetry_cfg = TelemetryConfig(
        enabled=tel_enabled,
        host=str(_pick(args.telemetry_host, t_sec, "host", "127.0.0.1")),
        port=int(_pick(args.telemetry_port, t_sec, "port", 12112)),
        mirror_ports=tuple(merged_mirrors),
    )

    action_map = dict(ACTION_TO_GESTURE)
    for act in ACTION_LABELS:
        if act in g_sec:
            action_map[act] = g_sec[act]
    if args.land_gesture is not None:
        action_map["land"] = args.land_gesture
    if args.takeoff_gesture is not None:
        action_map["takeoff"] = args.takeoff_gesture
    if args.stop_gesture is not None:
        action_map["stop"] = args.stop_gesture
    bindings = build_gesture_bindings(action_map)
    if models_cfg.mode == "binary":
        bin_classes = {"closehand", "openhand"}
        if bindings.land_gesture and bindings.land_gesture not in bin_classes:
            bindings.warnings.append(
                f"W trybie 'binary' gest lądowania '{bindings.land_gesture}' nie występuje (dostępne: closehand/openhand)."
            )
        if bindings.takeoff_gesture and bindings.takeoff_gesture not in bin_classes:
            bindings.warnings.append(
                f"W trybie 'binary' gest startu '{bindings.takeoff_gesture}' nie występuje (dostępne: closehand/openhand)."
            )

    video_path = Path(args.video).expanduser().resolve() if args.video else None
    record_path = Path(args.record).expanduser().resolve() if args.record else None

    log_sec = raw.get("logging") or {}
    if args.no_log_csv:
        log_csv_path = None
    elif args.log_csv:
        log_csv_path = Path(args.log_csv).expanduser().resolve()
    elif bool(log_sec.get("auto_csv", True)):
        log_dir_raw = str(log_sec.get("dir", "tools/tracking/flight_logs"))
        log_dir_cand = Path(log_dir_raw).expanduser()
        if log_dir_cand.is_absolute():
            log_dir = log_dir_cand.resolve()
        else:
            base_root = REPO_ROOT if (REPO_ROOT / "tools").exists() else PACKAGE_ROOT
            log_dir = (base_root / log_dir_cand).resolve()
        log_csv_path = log_dir / f"controller_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    else:
        log_csv_path = None

    src_label = str(cfg_path) if cfg_path.exists() else "domyślne (brak YAML)"
    return ControllerConfig(
        models=models_cfg,
        drone=drone_cfg,
        detection=detection_cfg,
        emergency=emergency_cfg,
        video=video_cfg,
        telemetry=telemetry_cfg,
        bindings=bindings,
        config_source=src_label,
        dry_run=bool(args.dry_run),
        webcam=bool(args.webcam),
        video_path=video_path,
        record_path=record_path,
        log_csv_path=log_csv_path,
    )
