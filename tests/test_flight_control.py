"""Offline unit tests for flight_control package and launch_flight_system.py."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_PARENT = REPO_ROOT / "src" / "client" / "aideck_cpx_streamer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

import launch_flight_system  # noqa: E402
from aideck_cpx_streamer.flight_control.app import FlightControllerApp  # noqa: E402
from aideck_cpx_streamer.flight_control.config import load_config  # noqa: E402
from aideck_cpx_streamer.flight_control.drone_backend import DryRunBackend  # noqa: E402
from aideck_cpx_streamer.flight_control.gesture_window import SlidingWindowDecider  # noqa: E402
from aideck_cpx_streamer.flight_control.hud import HudState, handle_keypress  # noqa: E402
from aideck_cpx_streamer.flight_control.telemetry import TelemetryPublisher  # noqa: E402


def test_frame1_no_gesture_has_triggered_gesture_and_dispatches_cleanly():
    cfg = load_config(["--dry-run", "--no-telemetry"])
    app = FlightControllerApp(cfg)
    decision = app.decider.process_frame(
        detected=False,
        raw_gesture="Brak dłoni",
        conf=0.0,
        latency_ms=5.0,
        now=100.0,
        paused=False,
        is_connected=True,
        is_takeoff_requested=False,
        is_flying=False,
        is_busy=False,
        active_continuous_action=None,
    )
    assert decision.triggered_gesture is None
    assert decision.triggered_action is None
    app._dispatch_decision(decision, now=100.0)


def test_paused_emergency_land_sets_triggered_gesture():
    cfg = load_config(["--dry-run", "--no-telemetry", "--window-size", "3", "--land-min-frames", "2"])
    decider = SlidingWindowDecider(cfg)
    d = None
    for i in range(2):
        d = decider.process_frame(
            detected=True,
            raw_gesture="ok",
            conf=0.95,
            latency_ms=4.0,
            now=200.0 + i * 0.1,
            paused=True,
            is_connected=True,
            is_takeoff_requested=True,
            is_flying=True,
            is_busy=False,
            active_continuous_action=None,
        )
    assert d is not None
    assert d.reason == "paused"
    assert d.activated_gesture == "ok(PAUSED)"
    assert d.triggered_gesture == "ok"


def test_continue_hold_does_not_spam_or_resend_action(capsys):
    cfg = load_config([
        "--dry-run",
        "--no-telemetry",
        "--control-mode", "continuous",
        "--window-size", "3",
        "--min-frames", "1",
    ])
    app = FlightControllerApp(cfg)
    calls = {"send": 0, "extend": 0}
    app.backend.request_takeoff(source="test", now=100.0)
    app.backend.tick(101.0)
    app.decider.mark_takeoff_completed(101.0)
    app.backend._active_cont_action = "forward"

    orig_send = app.backend.send_action
    orig_ext = app.backend.extend_continuous_hold

    def wrapped_send(action, now=None):
        calls["send"] += 1
        return orig_send(action, now=now)

    def wrapped_ext(action, now):
        calls["extend"] += 1
        return orig_ext(action, now)

    app.backend.send_action = wrapped_send  # type: ignore[method-assign]
    app.backend.extend_continuous_hold = wrapped_ext  # type: ignore[method-assign]

    decision = app.decider.process_frame(
        detected=True,
        raw_gesture="openhand",
        conf=0.90,
        latency_ms=3.0,
        now=103.0,
        paused=False,
        is_connected=True,
        is_takeoff_requested=True,
        is_flying=True,
        is_busy=False,
        active_continuous_action="forward",
    )
    assert decision.reason == "continue_hold"
    app._dispatch_decision(decision, now=103.0)
    out = capsys.readouterr().out
    assert calls["extend"] == 1
    assert calls["send"] == 0
    assert "[Aktywacja płynna]" not in out


def test_telemetry_publisher_mirrors_to_second_udp_port():
    s1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s1.bind(("127.0.0.1", 0))
        s2.bind(("127.0.0.1", 0))
        s1.settimeout(1.0)
        s2.settimeout(1.0)
        p1 = s1.getsockname()[1]
        p2 = s2.getsockname()[1]

        pub = TelemetryPublisher(host="127.0.0.1", port=p1, enabled=True, mirror_ports=(p2,))
        try:
            pub.update_vision(gesture="openhand", conf=0.88, window_status="OPENHAND: 3/5")
        finally:
            pub.close()

        d1 = json.loads(s1.recvfrom(4096)[0].decode("utf-8"))
        d2 = json.loads(s2.recvfrom(4096)[0].decode("utf-8"))
        assert d1 == d2
        assert d1["detected_gesture"] == "openhand"
        assert d1["gesture_conf"] == 0.88
    finally:
        s1.close()
        s2.close()


def test_keypress_l_lands_during_takeoff():
    cfg = load_config(["--dry-run", "--no-telemetry"])
    tel = TelemetryPublisher(enabled=False)
    backend = DryRunBackend(cfg, tel)
    decider = SlidingWindowDecider(cfg)
    hud_state = HudState()

    backend.request_takeoff(source="keyboard", now=10.0)
    assert backend.is_takeoff_requested
    assert not backend.is_flying

    should_exit = handle_keypress(
        ord("l"),
        config=cfg,
        decider=decider,
        backend=backend,
        hud_state=hud_state,
    )
    assert not should_exit
    assert backend.is_stopped
    assert not backend.is_flying


def test_binary_mode_warns_when_land_gesture_unreachable():
    cfg = load_config(["--dry-run", "--no-telemetry", "--mode", "binary"])
    assert any("binary" in w and "ok" in w for w in cfg.bindings.warnings)


def test_launch_build_node_specs_resolves_paths_and_logger_mirror(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = launch_flight_system.parse_args([
        "--sim",
        "--with-logger",
        "--host", "0.0.0.0",
        "--port", "8765",
        "--telemetry-port", "12112",
        "--config", "my_cfg.yaml",
        "--", "--record", "out/rec.mp4", "--log-csv=out/log.csv",
    ])
    specs, ui_url = launch_flight_system.build_node_specs(args, sys.executable)
    assert ui_url.startswith("http://127.0.0.1:8765/?live=1&demo_plan=1")

    by_name = {s.name: s.cmd for s in specs}
    assert by_name["LOGGER"][by_name["LOGGER"].index("--telemetry-port") + 1] == "12113"
    ctrl = by_name["CONTROLLER"]
    assert ctrl[ctrl.index("--telemetry-port") + 1] == "12112"
    assert ctrl[ctrl.index("--telemetry-mirror-port") + 1] == "12113"
    assert ctrl[ctrl.index("--config") + 1] == str((tmp_path / "my_cfg.yaml").resolve())
    assert ctrl[ctrl.index("--record") + 1] == str((tmp_path / "out" / "rec.mp4").resolve())
    assert f"--log-csv={(tmp_path / 'out' / 'log.csv').resolve()}" in ctrl


def test_dry_run_takeoff_label_uses_configured_height():
    cfg = load_config(["--dry-run", "--no-telemetry"])
    cfg.drone.default_height_m = 0.75
    tel = TelemetryPublisher(enabled=False)
    backend = DryRunBackend(cfg, tel)
    backend.request_takeoff(source="test", now=1.0)
    assert backend.last_action_label == "Wznoszenie na 75 cm..."


def test_auto_csv_logging_enabled_by_default_and_disabled_by_flag():
    cfg_default = load_config(["--dry-run", "--no-telemetry"])
    assert cfg_default.log_csv_path is not None
    assert cfg_default.log_csv_path.parent == (REPO_ROOT / "tools" / "tracking" / "flight_logs").resolve()
    assert cfg_default.log_csv_path.name.startswith("controller_session_")
    assert cfg_default.log_csv_path.suffix == ".csv"

    cfg_off = load_config(["--dry-run", "--no-telemetry", "--no-log-csv"])
    assert cfg_off.log_csv_path is None


def test_launch_default_enables_logger_and_respects_no_logger_and_sim():
    specs_default, _ = launch_flight_system.build_node_specs(
        launch_flight_system.parse_args([]),
        sys.executable,
    )
    names_default = {s.name: s.cmd for s in specs_default}
    assert "BRIDGE" in names_default
    assert "LOGGER" in names_default
    assert "CONTROLLER" in names_default
    assert names_default["LOGGER"][names_default["LOGGER"].index("--telemetry-port") + 1] == "12113"
    assert "--telemetry-mirror-port" in names_default["CONTROLLER"]

    specs_no_log, _ = launch_flight_system.build_node_specs(
        launch_flight_system.parse_args(["--no-logger", "--no-log-csv"]),
        sys.executable,
    )
    names_no_log = {s.name: s.cmd for s in specs_no_log}
    assert "LOGGER" not in names_no_log
    assert "--telemetry-mirror-port" not in names_no_log["CONTROLLER"]
    assert "--no-log-csv" in names_no_log["CONTROLLER"]

    specs_sim, _ = launch_flight_system.build_node_specs(
        launch_flight_system.parse_args(["--sim"]),
        sys.executable,
    )
    names_sim = {s.name: s.cmd for s in specs_sim}
    assert "LOGGER" not in names_sim
    assert "--no-log-csv" not in names_sim["CONTROLLER"]
