#!/usr/bin/env python3
"""
launch_flight_system.py — Zintegrowany launcher systemu lotu (w stylu ROS launch)

Uruchamia jedną komendą:
  1. [BRIDGE]     Mostek OptiTrack + telemetrii UDP -> WebSocket / HTTP (`live_bridge.py`)
  2. [UI]         DroneTrack Studio w przeglądarce (automatycznie otwarte w trybie Live)
  3. [CONTROLLER] Kontroler lotu Crazyflie sterowany gestami (`gesture_flight_controller.py`)
  4. [LOGGER]     Rejestrator CSV lotów OptiTrack (domyślnie aktywny w trybie lab; wyłącz: `--no-logger`)

Przykłady:
  python3 launch_flight_system.py                  # Pełny tryb laboratoryjny (OptiTrack + Logger CSV + Crazyflie + Live 3D)
  python3 launch_flight_system.py --no-logger      # Laboratorium bez rejestratora CSV OptiTrack
  python3 launch_flight_system.py --sim            # Test przy biurku (Demo OptiTrack + kamerka + --dry-run + auto CSV klatek)
  python3 launch_flight_system.py --dry-print      # Pokaż wygenerowane komendy bez uruchamiania
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent
BRIDGE_SCRIPT = REPO_ROOT / "tools" / "course_designer" / "live_bridge.py"
LOGGER_SCRIPT = REPO_ROOT / "tools" / "tracking" / "optitrack_flight_logger.py"
CONTROLLER_SCRIPT = (
    REPO_ROOT
    / "src"
    / "client"
    / "aideck_cpx_streamer"
    / "aideck_cpx_streamer"
    / "gesture_flight_controller.py"
)

ANSI_RESET = "\033[0m"
ANSI_COLORS = {
    "LAUNCH": "\033[1;33m",      # żółty bold
    "BRIDGE": "\033[36m",        # cyjan
    "LOGGER": "\033[35m",        # magenta
    "CONTROLLER": "\033[32m",    # zielony
}


def resolve_python(explicit: Optional[str]) -> str:
    if explicit:
        return str(Path(explicit).expanduser())
    venv_py = REPO_ROOT / "venv" / "bin" / "python"
    if venv_py.exists() and venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _prefix(tag: str, use_color: bool = True) -> str:
    label = f"[{tag:<10}]"
    if not use_color:
        return label
    col = ANSI_COLORS.get(tag, "")
    return f"{col}{label}{ANSI_RESET}" if col else label


@dataclass
class NodeSpec:
    name: str
    cmd: list[str]
    cwd: Path
    stop_signal: int = signal.SIGTERM
    stop_timeout: float = 5.0


@dataclass
class RunningNode:
    spec: NodeSpec
    proc: subprocess.Popen
    reader_thread: Optional[threading.Thread] = None
    finished_reported: bool = False


class LaunchSupervisor:
    """Zarządza cyklem życia węzłów (uruchamianie, logi, bezpieczne zamykanie)."""

    def __init__(self, use_color: Optional[bool] = None) -> None:
        self.use_color = sys.stdout.isatty() if use_color is None else use_color
        self._print_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._nodes: list[RunningNode] = []

    def log(self, tag: str, msg: str) -> None:
        with self._print_lock:
            print(f"{_prefix(tag, self.use_color)} {msg}", flush=True)

    def _stream_output(self, tag: str, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                self.log(tag, line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def start_node(self, spec: NodeSpec) -> RunningNode:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.log("LAUNCH", f"Startuję [{spec.name}]: {' '.join(shlex.quote(c) for c in spec.cmd)}")
        proc = subprocess.Popen(
            spec.cmd,
            cwd=str(spec.cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        t = threading.Thread(target=self._stream_output, args=(spec.name, proc), daemon=True)
        t.start()
        node = RunningNode(spec=spec, proc=proc, reader_thread=t)
        self._nodes.append(node)
        return node

    def wait_for_http(self, url: str, bridge_node: RunningNode, timeout_s: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self._stop_event.is_set():
            if bridge_node.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout=0.6) as resp:
                    if 200 <= resp.status < 400:
                        return True
            except (urllib.error.URLError, OSError):
                time.sleep(0.15)
        return False

    def request_shutdown(self, reason: str = "") -> None:
        if not self._stop_event.is_set():
            if reason:
                self.log("LAUNCH", reason)
            self._stop_event.set()

    def shutdown_all(self) -> int:
        # Zatrzymujemy w odwrotnej kolejności (albo wg ważności: CONTROLLER -> LOGGER -> BRIDGE)
        priority = {"CONTROLLER": 0, "LOGGER": 1, "BRIDGE": 2}
        ordered = sorted(self._nodes, key=lambda n: priority.get(n.spec.name, 99))

        for node in ordered:
            rc = node.proc.poll()
            if rc is not None:
                continue
            sig_name = signal.Signals(node.spec.stop_signal).name
            self.log("LAUNCH", f"Zatrzymuję [{node.spec.name}] ({sig_name})...")
            try:
                node.proc.send_signal(node.spec.stop_signal)
            except OSError:
                pass
            try:
                node.proc.wait(timeout=node.spec.stop_timeout)
            except subprocess.TimeoutExpired:
                self.log("LAUNCH", f"[{node.spec.name}] nie odpowiada na {sig_name}, wysyłam SIGTERM...")
                try:
                    node.proc.terminate()
                    node.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.log("LAUNCH", f"[{node.spec.name}] wymuszam SIGKILL.")
                    try:
                        node.proc.kill()
                        node.proc.wait(timeout=2.0)
                    except OSError:
                        pass
                except OSError:
                    pass

        for node in self._nodes:
            if node.reader_thread is not None:
                node.reader_thread.join(timeout=1.0)

        return 0


def _resolve_cli_path(raw_path: str) -> str:
    return str(Path(raw_path).expanduser().resolve())


def _resolve_controller_extra_paths(extra: list[str]) -> list[str]:
    path_flags = {"--config", "--video", "--record", "--log-csv", "--yolo-weights", "--resnet-weights"}
    out: list[str] = []
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok in path_flags and (i + 1) < len(extra):
            out.append(tok)
            out.append(_resolve_cli_path(extra[i + 1]))
            i += 2
            continue
        matched_eq = next((f for f in path_flags if tok.startswith(f + "=")), None)
        if matched_eq is not None:
            val = tok[len(matched_eq) + 1:]
            out.append(f"{matched_eq}={_resolve_cli_path(val)}")
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def build_node_specs(args: argparse.Namespace, python_bin: str) -> tuple[list[NodeSpec], str]:
    specs: list[NodeSpec] = []
    use_demo_bridge = bool(args.sim or args.demo_bridge)
    enable_logger = (not args.no_logger) and (bool(args.with_logger) or not bool(args.sim))
    mirror_logger_port: Optional[int] = (args.telemetry_port + 1) if (enable_logger and not args.no_bridge) else None

    if not args.no_bridge:
        bridge_cmd = [
            python_bin,
            str(BRIDGE_SCRIPT),
            "--host", args.host,
            "--port", str(args.port),
            "--ot-port", str(args.ot_port),
            "--telemetry-port", str(args.telemetry_port),
            "--up-axis", args.up_axis,
            "--ws-hz", str(args.ws_hz),
        ]
        if args.body:
            bridge_cmd.extend(["--body", args.body])
        if use_demo_bridge:
            bridge_cmd.append("--demo")
        specs.append(
            NodeSpec(
                name="BRIDGE",
                cmd=bridge_cmd,
                cwd=BRIDGE_SCRIPT.parent,
                stop_signal=signal.SIGTERM,
                stop_timeout=3.0,
            )
        )

    if enable_logger:
        logger_tel_port = mirror_logger_port if mirror_logger_port is not None else args.telemetry_port
        logger_cmd = [
            python_bin,
            str(LOGGER_SCRIPT),
            "--ot-port", str(args.ot_port),
            "--telemetry-port", str(logger_tel_port),
            "--up-axis", args.up_axis,
        ]
        if args.body:
            logger_cmd.extend(["--body-name", args.body])
        specs.append(
            NodeSpec(
                name="LOGGER",
                cmd=logger_cmd,
                cwd=LOGGER_SCRIPT.parent,
                stop_signal=signal.SIGINT,
                stop_timeout=5.0,
            )
        )

    if not args.no_controller:
        ctrl_cmd = [
            python_bin,
            str(CONTROLLER_SCRIPT),
            "--telemetry-host", "127.0.0.1",
            "--telemetry-port", str(args.telemetry_port),
        ]
        if mirror_logger_port is not None:
            ctrl_cmd.extend(["--telemetry-mirror-port", str(mirror_logger_port)])
        if args.config:
            ctrl_cmd.extend(["--config", _resolve_cli_path(args.config)])
        if args.dry_run or args.sim:
            ctrl_cmd.append("--dry-run")
        if args.no_log_csv:
            ctrl_cmd.append("--no-log-csv")
        if (args.webcam or args.sim) and not args.video:
            ctrl_cmd.append("--webcam")
        if args.video:
            ctrl_cmd.extend(["--video", _resolve_cli_path(args.video)])
        if args.uri:
            ctrl_cmd.extend(["--uri", args.uri])
        if args.mode:
            ctrl_cmd.extend(["--mode", args.mode])
        if args.control_mode:
            ctrl_cmd.extend(["--control-mode", args.control_mode])
        if args.land_gesture:
            ctrl_cmd.extend(["--land-gesture", args.land_gesture])
        if args.takeoff_gesture:
            ctrl_cmd.extend(["--takeoff-gesture", args.takeoff_gesture])
        if args.stop_gesture:
            ctrl_cmd.extend(["--stop-gesture", args.stop_gesture])
        if args.land_conf is not None:
            ctrl_cmd.extend(["--land-conf", str(args.land_conf)])
        if args.land_min_frames is not None:
            ctrl_cmd.extend(["--land-min-frames", str(args.land_min_frames)])

        extra = list(args.controller_args or [])
        if extra and extra[0] == "--":
            extra = extra[1:]
        ctrl_cmd.extend(_resolve_controller_extra_paths(extra))

        specs.append(
            NodeSpec(
                name="CONTROLLER",
                cmd=ctrl_cmd,
                cwd=CONTROLLER_SCRIPT.parent,
                stop_signal=signal.SIGINT,
                stop_timeout=10.0,
            )
        )

    ui_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    query = "live=1&demo_plan=1" if args.sim else "live=1"
    ui_url = f"http://{ui_host}:{args.port}/?{query}"
    return specs, ui_url


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ROS-style launcher: uruchamia Live Bridge + DroneTrack Studio + Kontroler gestów (+ opcjonalny Logger CSV)."
    )
    # Tryby ogólne
    p.add_argument("--sim", action="store_true", help="Tryb testowy przy biurku: Bridge --demo + DroneTrack (?demo_plan=1) + Kontroler (--dry-run --webcam)")
    p.add_argument("--demo-bridge", action="store_true", help="Uruchom Live Bridge w trybie --demo (odtwarzanie lotu 03.12)")
    p.add_argument("--with-logger", action="store_true", help="Wymuś uruchomienie rejestratora CSV (domyślnie aktywny poza --sim)")
    p.add_argument("--no-logger", action="store_true", help="Wyłącz automatyczny rejestrator CSV optitrack_flight_logger.py")
    p.add_argument("--no-log-csv", action="store_true", help="Wyłącz automatyczny zapis logu CSV klatek kontrolera")
    p.add_argument("--no-browser", action="store_true", help="Nie otwieraj automatycznie przeglądarki")
    p.add_argument("--no-controller", action="store_true", help="Uruchom bez kontrolera gestów (tylko wizualizacja/logger)")
    p.add_argument("--no-bridge", action="store_true", help="Uruchom bez live_bridge.py")
    p.add_argument("--keep-alive", action="store_true", help="Nie zamykaj Bridge/Loggera automatycznie po wyjściu z kontrolera")
    p.add_argument("--dry-print", "--list-commands", action="store_true", dest="dry_print", help="Wypisz komendy węzłów i zakończ bez uruchamiania")
    p.add_argument("--python", default=None, help="Ścieżka do interpretera Pythona (domyślnie venv/bin/python jeśli istnieje)")

    # Sieć / OptiTrack / UI
    p.add_argument("--host", default="127.0.0.1", help="Host HTTP/WS dla Live Bridge (domyślnie 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Port HTTP/WS dla Live Bridge (domyślnie 8765)")
    p.add_argument("--ot-port", type=int, default=12111, help="Port UDP OptiTrack (domyślnie 12111)")
    p.add_argument("--telemetry-port", type=int, default=12112, help="Port UDP telemetrii gestów (domyślnie 12112)")
    p.add_argument("--up-axis", choices=["z", "y"], default="z", help="Oś pionowa OptiTrack: z lub y (domyślnie z)")
    p.add_argument("--ws-hz", type=float, default=30.0, help="Częstotliwość WebSocket Live Bridge [Hz] (domyślnie 30)")
    p.add_argument("--body", default="", help="Nazwa rigid body w OptiTrack (puste = auto)")

    # Przekazywane do kontrolera lotu
    p.add_argument("--config", default=None, help="Ścieżka do pliku YAML kontrolera (domyślnie flight_config.yaml)")
    p.add_argument("--dry-run", action="store_true", help="Przekaż --dry-run do kontrolera lotu")
    p.add_argument("--webcam", action="store_true", help="Przekaż --webcam do kontrolera lotu")
    p.add_argument("--video", default=None, help="Przekaż --video <plik> do kontrolera lotu")
    p.add_argument("--uri", default=None, help="Nadpisz URI radia Crazyflie")
    p.add_argument("--mode", default=None, choices=["all", "binary"], help="Tryb gestów kontrolera")
    p.add_argument("--control-mode", default=None, choices=["continuous", "step"], help="Tryb sterowania dronem")
    p.add_argument("--land-gesture", default=None, help="Nadpisz gest awaryjnego lądowania")
    p.add_argument("--takeoff-gesture", default=None, help="Nadpisz gest startu")
    p.add_argument("--stop-gesture", default=None, help="Nadpisz gest zatrzymania/zawisu")
    p.add_argument("--land-conf", type=float, default=None, help="Nadpisz próg pewności gestu awaryjnego")
    p.add_argument("--land-min-frames", type=int, default=None, help="Nadpisz liczbę klatek gestu awaryjnego")
    p.add_argument("controller_args", nargs=argparse.REMAINDER, help="Dodatkowe argumenty dla kontrolera po '--'")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    python_bin = resolve_python(args.python)
    specs, ui_url = build_node_specs(args, python_bin)

    for s in specs:
        script_path = Path(s.cmd[1])
        if not script_path.exists():
            print(f"❌ Brak pliku węzła [{s.name}]: {script_path}", file=sys.stderr)
            return 1

    if args.dry_print:
        print(f"Python: {python_bin}")
        print(f"UI URL: {ui_url}")
        for s in specs:
            print(f"[{s.name}] (cwd={s.cwd})")
            print(f"  {' '.join(shlex.quote(c) for c in s.cmd)}")
        return 0

    if not specs:
        print("⚠️ Nie wybrano żadnych węzłów do uruchomienia.", file=sys.stderr)
        return 1

    supervisor = LaunchSupervisor()

    def _on_signal(signum, _frame):
        sig_name = signal.Signals(signum).name
        supervisor.request_shutdown(f"Odebrano {sig_name} — bezpieczne zamykanie wszystkich węzłów...")

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    supervisor.log("LAUNCH", f"Uruchamianie systemu ({len(specs)} węzły), Python: {python_bin}")

    bridge_node: Optional[RunningNode] = None
    controller_node: Optional[RunningNode] = None

    try:
        # 1. Najpierw startujemy BRIDGE, żeby UI było gotowe przed otwarciem przeglądarki
        for spec in specs:
            if spec.name == "BRIDGE":
                bridge_node = supervisor.start_node(spec)
                probe_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
                ready = supervisor.wait_for_http(f"http://{probe_host}:{args.port}/", bridge_node, timeout_s=8.0)
                if ready:
                    supervisor.log("LAUNCH", f"Live Bridge gotowy pod adresem: {ui_url}")
                    if not args.no_browser:
                        supervisor.log("LAUNCH", f"Otwieram DroneTrack Studio: {ui_url}")
                        try:
                            webbrowser.open(ui_url)
                        except Exception as exc:
                            supervisor.log("LAUNCH", f"Nie udało się otworzyć przeglądarki: {exc}")
                elif bridge_node.proc.poll() is not None:
                    supervisor.log("LAUNCH", f"[BRIDGE] zakończył się przedwcześnie z kodem {bridge_node.proc.returncode}.")
                    supervisor.shutdown_all()
                    return int(bridge_node.proc.returncode or 1)
                else:
                    supervisor.log("LAUNCH", "Przekroczono czas oczekiwania na HTTP Live Bridge — kontynuuję.")

        # 2. Następnie LOGGER i CONTROLLER
        for spec in specs:
            if spec.name == "BRIDGE":
                continue
            node = supervisor.start_node(spec)
            if spec.name == "CONTROLLER":
                controller_node = node

        # 3. Pętla nadzoru
        while not supervisor._stop_event.is_set():
            if controller_node is not None:
                rc = controller_node.proc.poll()
                if rc is not None:
                    if not args.keep_alive:
                        supervisor.request_shutdown(f"[CONTROLLER] zakończył działanie (kod={rc}) — zamykam pozostałe węzły.")
                        break
                    elif not controller_node.finished_reported:
                        controller_node.finished_reported = True
                        supervisor.log("LAUNCH", f"[CONTROLLER] zakończył działanie (kod={rc}); --keep-alive aktywny.")

            # Gdy brak kontrolera (--no-controller), zakończ jeśli wszystkie procesy same się zamknęły
            if all(n.proc.poll() is not None for n in supervisor._nodes):
                supervisor.request_shutdown("Wszystkie węzły zakończyły działanie.")
                break

            time.sleep(0.25)

    finally:
        supervisor.shutdown_all()

    supervisor.log("LAUNCH", "System zamknięty bezpiecznie.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
