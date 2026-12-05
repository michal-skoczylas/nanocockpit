#!/usr/bin/env python3
"""
plot_flight_data.py

Narzędzie analityczne i generator wykresów do pracy inżynierskiej:
1. Wizualizacja trajektorii 3D drona w przestrzeni z podziałem na komendy ruchu i gesty.
2. Przebiegi czasowe X(t), Y(t), Z(t) z zaznaczonymi przedziałami czasowymi poszczególnych komend.
3. Analiza wykrywania gestów (klasyfikacja, pewność modelu w czasie).
4. Wyznaczanie kluczowych metryk lotu (dystans, prędkość, stabilność wysokości).

Użycie:
    python3 plot_flight_data.py [--csv flight_logs/flight_session_XXXXXXXX_XXXXXX.csv] [--save] [--show] [--open]
"""

import sys
import json
import argparse
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

_TRACKING_DIR = str(Path(__file__).resolve().parent)
if _TRACKING_DIR not in sys.path:
    sys.path.insert(0, _TRACKING_DIR)
from step_loader import load_step_obstacles


# Spójna paleta kolorów dla komend ruchu i gestów
CMD_COLORS = {
    "idle": "#7f7f7f",       # Szary
    "takeoff": "#17becf",    # Błękitny
    "hover": "#2ca02c",      # Zielony
    "forward": "#1f77b4",    # Niebieski
    "back": "#ff7f0e",       # Pomarańczowy
    "left": "#9467bd",       # Fioletowy
    "right": "#8c564b",      # Brązowy
    "up": "#e377c2",         # Różowy
    "down": "#bcbd22",       # Oliwkowy
    "stop": "#d62728",       # Czerwony
    "land": "#d62728",       # Czerwony
    "failsafe_land": "#800000",
}


def _extract_battery_series(df: pd.DataFrame):
    """Zwraca serie (vbat, pct, state) jako wartości numeryczne (NaN gdy brak kolumn lub danych)."""
    idx = df.index
    vbat = pd.to_numeric(df["battery_vbat"], errors="coerce") if "battery_vbat" in df.columns else pd.Series(np.nan, index=idx, dtype=float)
    pct = pd.to_numeric(df["battery_pct"], errors="coerce") if "battery_pct" in df.columns else pd.Series(np.nan, index=idx, dtype=float)
    state = pd.to_numeric(df["battery_state"], errors="coerce") if "battery_state" in df.columns else pd.Series(np.nan, index=idx, dtype=float)
    return vbat, pct, state


def _compute_metrics(df: pd.DataFrame) -> dict:
    """Oblicza słownik metryk lotu dla podanego DataFrame."""
    duration = float(df["time_rel"].iloc[-1] - df["time_rel"].iloc[0])
    total_samples = len(df)
    hz = total_samples / (duration + 1e-5)

    dx = np.diff(df["pos_x"])
    dy = np.diff(df["pos_y"])
    dz = np.diff(df["pos_z"])
    dist_segments = np.sqrt(dx**2 + dy**2 + dz**2)
    total_distance = float(np.sum(dist_segments))

    dt = np.diff(df["time_rel"])
    dt[dt == 0] = 1e-4
    speeds = dist_segments / dt

    vbat, pct, _ = _extract_battery_series(df)
    vbat_valid = vbat.dropna()
    pct_valid = pct.dropna()
    battery_summary = {
        "hasVbat": bool(len(vbat_valid) > 0),
        "hasPct": bool(len(pct_valid) > 0),
        "vbatMin": round(float(vbat_valid.min()), 3) if len(vbat_valid) else None,
        "vbatMax": round(float(vbat_valid.max()), 3) if len(vbat_valid) else None,
        "vbatStart": round(float(vbat_valid.iloc[0]), 3) if len(vbat_valid) else None,
        "vbatEnd": round(float(vbat_valid.iloc[-1]), 3) if len(vbat_valid) else None,
        "pctMin": round(float(pct_valid.min()), 1) if len(pct_valid) else None,
        "pctMax": round(float(pct_valid.max()), 1) if len(pct_valid) else None,
        "pctStart": round(float(pct_valid.iloc[0]), 1) if len(pct_valid) else None,
        "pctEnd": round(float(pct_valid.iloc[-1]), 1) if len(pct_valid) else None,
    }

    return {
        "duration": duration,
        "samples": total_samples,
        "hz": hz,
        "distance": total_distance,
        "mean_speed": float(np.mean(speeds)) if len(speeds) else 0.0,
        "max_speed": float(np.max(speeds)) if len(speeds) else 0.0,
        "z_mean": float(df["pos_z"].mean()),
        "z_std": float(df["pos_z"].std()),
        "commands": df["command"].value_counts().to_dict(),
        "battery": battery_summary,
    }


def _downsample_for_html(df: pd.DataFrame, max_points: int = 2500) -> pd.DataFrame:
    """Redukuje liczbę próbek do płynnego renderowania 3D w przeglądarce, zachowując punkty zmiany komend."""
    n = len(df)
    if n <= max_points:
        return df.reset_index(drop=True)

    step = max(1, n // max_points)
    keep_idx = set(range(0, n, step))
    keep_idx.add(0)
    keep_idx.add(n - 1)

    change_idx = df.index[df["command"] != df["command"].shift()].tolist()
    for idx in change_idx:
        keep_idx.add(int(idx))
        if idx > 0:
            keep_idx.add(int(idx) - 1)

    return df.iloc[sorted(keep_idx)].reset_index(drop=True)


def plot_trajectory_3d(
    df: pd.DataFrame,
    out_path: Path = None,
    show: bool = True,
    close_fig: bool = True,
    obstacles: dict = None,
):
    """Wykres 3D trajektorii lotu - ciągła linia ze zmianą kolorów wg komend (opcjonalnie z przeszkodami STEP)."""
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    has_obstacles = bool(obstacles and obstacles.get("faces") and obstacles.get("vertices"))

    # 1. Rzut trajektorii na płaszczyznę podłogi (cień pomocniczy do percepcji 3D)
    z_floor = max(0.0, float(df["pos_z"].min()) - 0.05)
    if has_obstacles:
        bmin = obstacles["bounds"]["min"]
        bmax = obstacles["bounds"]["max"]
        z_floor = min(z_floor, float(bmin[2]))

    if has_obstacles:
        verts = obstacles["vertices"]
        polys = [[verts[i] for i in face] for face in obstacles["faces"]]
        poly_col = Poly3DCollection(
            polys,
            facecolors="#f59e0b",
            edgecolors="#92400e",
            linewidths=0.45,
            alpha=0.25,
            zorder=1,
        )
        ax.add_collection3d(poly_col)

    ax.plot(
        df["pos_x"],
        df["pos_y"],
        np.full_like(df["pos_z"], z_floor),
        color="#bbbbbb",
        linestyle=":",
        linewidth=1.2,
        alpha=0.6,
        label="Rzut na podłogę",
    )

    # 2. Rysujemy ciągłą linię trajektorii segmentami odpowiadającymi komendom ruchu
    change_indices = df.index[df["command"] != df["command"].shift()].tolist()
    if 0 not in change_indices:
        change_indices = [0] + change_indices
    change_indices.append(len(df))

    labeled_cmds = set()
    for i in range(len(change_indices) - 1):
        idx_start = change_indices[i]
        idx_end = change_indices[i + 1]
        # Bierzemy punkt styku z następnym segmentem (idx_end + 1), aby linia była idealnie ciągła
        slice_end = min(len(df), idx_end + 1)
        seg = df.iloc[idx_start:slice_end]

        cmd = str(df.loc[idx_start, "command"])
        color = CMD_COLORS.get(cmd, "#333333")

        label = f"Komenda: {cmd}" if cmd not in labeled_cmds else None
        if label:
            labeled_cmds.add(cmd)

        # Ciągła linia trajektorii
        ax.plot(
            seg["pos_x"],
            seg["pos_y"],
            seg["pos_z"],
            color=color,
            linewidth=2.8,
            alpha=0.9,
            solid_capstyle="round",
            label=label,
        )

    # 3. Zaznaczenie punktu startu i końca
    ax.scatter(
        df["pos_x"].iloc[0], df["pos_y"].iloc[0], df["pos_z"].iloc[0],
        color="#00ff00", s=140, marker="o", edgecolor="black", linewidth=1.5, label="Start lotu", zorder=10
    )
    ax.scatter(
        df["pos_x"].iloc[-1], df["pos_y"].iloc[-1], df["pos_z"].iloc[-1],
        color="#ff0000", s=140, marker="X", edgecolor="black", linewidth=1.5, label="Koniec lotu", zorder=10
    )

    # Zachowanie proporcji metrycznych 1:1:1 osi X, Y, Z (z uwzględnieniem ewentualnych przeszkód)
    x_min, x_max = float(df["pos_x"].min()), float(df["pos_x"].max())
    y_min, y_max = float(df["pos_y"].min()), float(df["pos_y"].max())
    z_max = float(df["pos_z"].max())
    if has_obstacles:
        x_min = min(x_min, float(bmin[0]))
        x_max = max(x_max, float(bmax[0]))
        y_min = min(y_min, float(bmin[1]))
        y_max = max(y_max, float(bmax[1]))
        z_max = max(z_max, float(bmax[2]))

    span_x = max(0.15, x_max - x_min)
    span_y = max(0.15, y_max - y_min)
    span_z = max(0.15, z_max - z_floor)
    if has_obstacles:
        pad_x, pad_y, pad_z = span_x * 0.04, span_y * 0.04, span_z * 0.04
        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        ax.set_zlim(z_floor, z_max + pad_z)
    ax.set_box_aspect((span_x, span_y, span_z))

    ax.set_title("Trajektoria 3D Drona w Przestrzeni OptiTrack (Ciągła Trasa)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("X [m]", fontsize=11, labelpad=8)
    ax.set_ylabel("Y [m]", fontsize=11, labelpad=8)
    ax.set_zlabel("Wysokość Z [m]", fontsize=11, labelpad=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    handles, _ = ax.get_legend_handles_labels()
    if has_obstacles:
        handles.append(
            Patch(
                facecolor="#f59e0b",
                edgecolor="#92400e",
                alpha=0.35,
                label=f"Przeszkody: {obstacles.get('name', 'STEP')}",
            )
        )
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=9)
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"📊 Zapisano wykres 3D: {out_path}")
    if show:
        plt.show()
    if close_fig:
        plt.close(fig)
    return fig


def export_trajectory_3d_html(df: pd.DataFrame, out_path: Path, title: str = None, obstacles: dict = None) -> Path:
    """Generuje samodzielny, interaktywny wykres 3D HTML (obracanie, zoom, pan, tooltipy, odtwarzanie, warstwa baterii i przeszkody STEP)."""
    ds = _downsample_for_html(df, max_points=2500)
    metrics = _compute_metrics(df)
    ds_vbat, ds_pct, ds_bstate = _extract_battery_series(ds)

    points = []
    for i, r in enumerate(ds.itertuples(index=False)):
        v_val = ds_vbat.iloc[i]
        p_val = ds_pct.iloc[i]
        s_val = ds_bstate.iloc[i]
        points.append({
            "t": round(float(r.time_rel), 3),
            "x": round(float(r.pos_x), 4),
            "y": round(float(r.pos_y), 4),
            "z": round(float(r.pos_z), 4),
            "cmd": str(r.command),
            "gest": str(r.gesture),
            "conf": round(float(r.gesture_conf) * 100.0, 1),
            "state": str(r.flight_state),
            "vbat": round(float(v_val), 3) if pd.notna(v_val) else None,
            "bat": round(float(p_val), 1) if pd.notna(p_val) else None,
            "bstate": int(s_val) if pd.notna(s_val) else None,
        })

    z_floor = round(max(0.0, float(df["pos_z"].min()) - 0.05), 4)
    cmds_in_order = list(dict.fromkeys(str(c) for c in ds["command"]))
    cmd_palette = {cmd: CMD_COLORS.get(cmd, "#333333") for cmd in cmds_in_order}
    page_title = title or f"Trajektoria 3D — {out_path.stem.replace('_traj3d', '')}"

    payload_json = json.dumps(
        {
            "points": points,
            "colors": cmd_palette,
            "zFloor": z_floor,
            "battery": metrics["battery"],
            "obstacles": obstacles,
            "metrics": {
                "duration": round(metrics["duration"], 2),
                "distance": round(metrics["distance"], 2),
                "meanSpeed": round(metrics["mean_speed"], 2),
                "zMean": round(metrics["z_mean"], 2),
                "samples": metrics["samples"],
            },
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{page_title}</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 16px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
    }}
    .title {{ font-weight: 700; font-size: 15px; }}
    .stats {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12px;
      color: var(--muted);
    }}
    .stats strong {{ color: var(--text); }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}
    button {{
      background: #334155;
      color: var(--text);
      border: 1px solid #475569;
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
      cursor: pointer;
    }}
    button:hover {{ background: #475569; }}
    button.active {{ background: #0284c7; border-color: #38bdf8; }}
    button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
    .main {{
      flex: 1;
      display: flex;
      min-height: 0;
      position: relative;
    }}
    #viewport {{
      flex: 1;
      width: 100%;
      height: 100%;
      display: block;
      cursor: grab;
    }}
    #viewport:active {{ cursor: grabbing; }}
    aside {{
      width: 280px;
      background: var(--panel);
      border-left: 1px solid var(--border);
      padding: 12px;
      overflow-y: auto;
      font-size: 12px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .section-title {{
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      font-size: 11px;
      letter-spacing: 0.04em;
      margin-bottom: 6px;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 4px 6px;
      border-radius: 5px;
      cursor: pointer;
      user-select: none;
    }}
    .legend-item:hover {{ background: rgba(255,255,255,0.06); }}
    .legend-item.off {{ opacity: 0.35; }}
    .legend-item.disabled {{ opacity: 0.45; cursor: not-allowed; }}
    .swatch {{
      width: 12px;
      height: 12px;
      border-radius: 3px;
      flex-shrink: 0;
    }}
    .battery-panel {{
      margin-top: 6px;
      padding: 8px;
      border-radius: 6px;
      background: rgba(15, 23, 42, 0.55);
      border: 1px solid var(--border);
      display: none;
      flex-direction: column;
      gap: 8px;
    }}
    .battery-panel.visible {{ display: flex; }}
    .metric-tabs {{
      display: flex;
      gap: 6px;
    }}
    .metric-tabs button {{
      flex: 1;
      padding: 4px 6px;
      font-size: 11px;
    }}
    .color-bar {{
      height: 10px;
      border-radius: 5px;
      background: linear-gradient(90deg, #ef4444 0%, #f97316 25%, #eab308 50%, #84cc16 75%, #22c55e 100%);
      border: 1px solid #475569;
    }}
    .color-bar-labels {{
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--muted);
    }}
    #batteryChart {{
      width: 100%;
      height: 74px;
      display: block;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid var(--border);
      border-radius: 4px;
    }}
    .low-badge {{
      color: #fca5a5;
      font-weight: 700;
    }}
    .obstacle-panel {{
      margin-top: 6px;
      padding: 8px;
      border-radius: 6px;
      background: rgba(15, 23, 42, 0.55);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .obstacle-meta {{
      font-size: 11px;
      color: var(--muted);
      line-height: 1.35;
      word-break: break-word;
    }}
    .obstacle-meta strong {{ color: #fbbf24; }}
    .obstacle-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
      color: var(--muted);
    }}
    .obstacle-row input[type="range"] {{
      flex: 1;
      accent-color: #f59e0b;
    }}
    .xyz-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 4px;
    }}
    .num-field {{
      display: flex;
      flex-direction: column;
      gap: 2px;
      font-size: 10px;
      color: var(--muted);
    }}
    .num-field input {{
      width: 100%;
      background: #0f172a;
      color: var(--text);
      border: 1px solid #475569;
      border-radius: 4px;
      padding: 3px 5px;
      font-size: 11px;
    }}
    .yaw-row {{
      display: flex;
      align-items: flex-end;
      gap: 6px;
    }}
    .yaw-row .num-field {{ flex: 1; }}
    .btn-small {{
      padding: 4px 8px;
      font-size: 11px;
    }}
    .hint {{
      color: var(--muted);
      font-size: 11px;
      line-height: 1.45;
      border-top: 1px solid var(--border);
      padding-top: 10px;
    }}
    footer {{
      background: var(--panel);
      border-top: 1px solid var(--border);
      padding: 8px 16px;
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 12px;
    }}
    #scrubber {{ flex: 1; accent-color: var(--accent); }}
    #tooltip {{
      position: absolute;
      pointer-events: none;
      background: rgba(15, 23, 42, 0.94);
      border: 1px solid #475569;
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 12px;
      line-height: 1.45;
      display: none;
      box-shadow: 0 8px 24px rgba(0,0,0,0.45);
      z-index: 10;
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">{page_title}</div>
      <div class="stats" id="statsBar"></div>
    </div>
    <div class="controls">
      <button onclick="setView(-0.75, 0.55)">Izometria</button>
      <button onclick="setView(0, Math.PI/2 - 0.001)">Góra (XY)</button>
      <button onclick="setView(0, 0)">Przód (YZ)</button>
      <button onclick="setView(-Math.PI/2, 0)">Bok (XZ)</button>
      <button onclick="resetCamera()">Reset</button>
    </div>
  </header>

  <div class="main">
    <canvas id="viewport"></canvas>
    <div id="tooltip"></div>
    <aside>
      <div>
        <div class="section-title">Komendy ruchu (kliknij aby ukryć)</div>
        <div id="legend"></div>
      </div>
      <div>
        <div class="section-title">Warstwy</div>
        <label class="legend-item"><input type="checkbox" id="toggleFloor" checked /> Rzut na podłogę</label>
        <label class="legend-item"><input type="checkbox" id="toggleGrid" checked /> Siatka metryczna 3D</label>
        <label class="legend-item" id="batteryLayerLabel"><input type="checkbox" id="toggleBatteryLayer" /> Warstwa baterii (naładowanie / napięcie)</label>
        <div class="battery-panel" id="batteryPanel">
          <div class="metric-tabs">
            <button type="button" id="btnMetricPct" data-metric="pct">Naładowanie [%]</button>
            <button type="button" id="btnMetricVbat" data-metric="vbat">Napięcie [V]</button>
          </div>
          <label class="legend-item" style="padding:2px 0;"><input type="checkbox" id="toggleBatteryAutoScale" checked /> Autoskala zakresu</label>
          <div>
            <div class="color-bar"></div>
            <div class="color-bar-labels">
              <span id="batMinLabel">--</span>
              <span id="batMidLabel">--</span>
              <span id="batMaxLabel">--</span>
            </div>
          </div>
          <canvas id="batteryChart" width="218" height="74"></canvas>
        </div>
        <label class="legend-item" id="obstacleLayerLabel"><input type="checkbox" id="toggleObstacles" /> Przeszkody 3D (STEP)</label>
        <div class="obstacle-panel" id="obstaclePanel">
          <div style="display:flex; gap:6px; align-items:center;">
            <button type="button" id="btnLoadStep" class="btn-small" style="flex:1;">📂 Wczytaj plik .stp</button>
            <input type="file" id="stepFileInput" accept=".stp,.step" style="display:none;" />
          </div>
          <div class="obstacle-meta" id="obstacleMeta">Brak wczytanego toru przeszkód</div>
          <div id="obstacleControls" style="display:none; flex-direction:column; gap:7px;">
            <div class="obstacle-row">
              <span>Krycie</span>
              <input type="range" id="obstacleAlpha" min="0.1" max="0.9" step="0.02" value="0.42" />
              <span id="obstacleAlphaVal">42%</span>
            </div>
            <label class="legend-item" style="padding:2px 0;"><input type="checkbox" id="toggleObstacleBounds" checked /> Uwzględnij przeszkody w skali</label>
            <div class="xyz-grid">
              <label class="num-field">ΔX [m]<input type="number" id="obsDx" step="0.05" value="0" /></label>
              <label class="num-field">ΔY [m]<input type="number" id="obsDy" step="0.05" value="0" /></label>
              <label class="num-field">ΔZ [m]<input type="number" id="obsDz" step="0.05" value="0" /></label>
            </div>
            <div class="yaw-row">
              <label class="num-field">Obrót Z [°]<input type="number" id="obsYaw" step="5" value="0" /></label>
              <button type="button" id="btnResetObs" class="btn-small">Resetuj pozycję</button>
            </div>
          </div>
        </div>
      </div>
      <div id="cursorInfo" style="border-top:1px solid var(--border); padding-top:10px;"></div>
      <div class="hint">
        <strong>Sterowanie:</strong><br/>
        • Lewy przycisk: obracanie 3D<br/>
        • Scroll / kółko: zoom<br/>
        • Prawy przycisk / Shift+drag: przesuwanie<br/>
        • Najazd na trasę: podgląd próbki
      </div>
    </aside>
  </div>

  <footer>
    <button id="playBtn">▶ Odtwórz</button>
    <input type="range" id="scrubber" min="0" max="1" value="1" />
    <span id="timeReadout">0.00 s</span>
  </footer>

  <script>
    const DATA = {payload_json};
    const pts = DATA.points;
    const colors = DATA.colors;
    const zFloor = DATA.zFloor;
    const batMeta = DATA.battery || {{}};
    const hasBatteryData = Boolean(batMeta.hasPct || batMeta.hasVbat);

    const statsBar = document.getElementById("statsBar");
    function renderStatsBar() {{
      let statsHtml =
        `<span>Czas: <strong>${{DATA.metrics.duration}} s</strong></span>` +
        `<span>Dystans: <strong>${{DATA.metrics.distance}} m</strong></span>` +
        `<span>Śr. prędkość: <strong>${{DATA.metrics.meanSpeed}} m/s</strong></span>` +
        `<span>Śr. Z: <strong>${{DATA.metrics.zMean}} m</strong></span>` +
        `<span>Próbki: <strong>${{DATA.metrics.samples}}</strong></span>`;
      if (hasBatteryData) {{
        const batParts = [];
        if (batMeta.hasPct && batMeta.pctStart !== null && batMeta.pctEnd !== null) {{
          batParts.push(`${{batMeta.pctStart.toFixed(0)}}% → ${{batMeta.pctEnd.toFixed(0)}}%`);
        }}
        if (batMeta.hasVbat && batMeta.vbatStart !== null && batMeta.vbatEnd !== null) {{
          batParts.push(`${{batMeta.vbatStart.toFixed(2)}} → ${{batMeta.vbatEnd.toFixed(2)}} V`);
        }}
        if (batParts.length) {{
          statsHtml += `<span>Bateria: <strong>${{batParts.join(" · ")}}</strong></span>`;
        }}
      }}
      if (activeObstacles) {{
        statsHtml += `<span>Przeszkody: <strong>${{activeObstacles.name}} (${{activeObstacles.solidCount}} brył)</strong></span>`;
      }}
      statsBar.innerHTML = statsHtml;
    }}

    // Stan przeszkód STEP i wspólne granice sceny 1:1:1
    let activeObstacles = DATA.obstacles || null;
    let obsDx = 0, obsDy = 0, obsDz = 0, obsYawDeg = 0;
    let obsCacheKey = null;
    let obsTransformed = null;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = zFloor, maxZ = -Infinity;
    let cx = 0, cy = 0, cz = 0, maxSpan = 0.3, activeZFloor = zFloor;

    const hiddenCmds = new Set();
    const legendEl = document.getElementById("legend");
    for (const [cmd, col] of Object.entries(colors)) {{
      const item = document.createElement("div");
      item.className = "legend-item";
      item.innerHTML = `<span class="swatch" style="background:${{col}}"></span><span>${{cmd}}</span>`;
      item.onclick = () => {{
        if (hiddenCmds.has(cmd)) {{ hiddenCmds.delete(cmd); item.classList.remove("off"); }}
        else {{ hiddenCmds.add(cmd); item.classList.add("off"); }}
        draw();
      }};
      legendEl.appendChild(item);
    }}

    const canvas = document.getElementById("viewport");
    const ctx = canvas.getContext("2d");
    const tooltip = document.getElementById("tooltip");
    const scrubber = document.getElementById("scrubber");
    const timeReadout = document.getElementById("timeReadout");
    const cursorInfo = document.getElementById("cursorInfo");
    const playBtn = document.getElementById("playBtn");
    const toggleFloor = document.getElementById("toggleFloor");
    const toggleGrid = document.getElementById("toggleGrid");
    const toggleBatteryLayer = document.getElementById("toggleBatteryLayer");
    const batteryLayerLabel = document.getElementById("batteryLayerLabel");
    const batteryPanel = document.getElementById("batteryPanel");
    const btnMetricPct = document.getElementById("btnMetricPct");
    const btnMetricVbat = document.getElementById("btnMetricVbat");
    const toggleBatteryAutoScale = document.getElementById("toggleBatteryAutoScale");
    const batMinLabel = document.getElementById("batMinLabel");
    const batMidLabel = document.getElementById("batMidLabel");
    const batMaxLabel = document.getElementById("batMaxLabel");
    const batteryChart = document.getElementById("batteryChart");
    const batCtx = batteryChart.getContext("2d");

    const toggleObstacles = document.getElementById("toggleObstacles");
    const btnLoadStep = document.getElementById("btnLoadStep");
    const stepFileInput = document.getElementById("stepFileInput");
    const obstacleMeta = document.getElementById("obstacleMeta");
    const obstacleControls = document.getElementById("obstacleControls");
    const obstacleAlpha = document.getElementById("obstacleAlpha");
    const obstacleAlphaVal = document.getElementById("obstacleAlphaVal");
    const toggleObstacleBounds = document.getElementById("toggleObstacleBounds");
    const obsDxInput = document.getElementById("obsDx");
    const obsDyInput = document.getElementById("obsDy");
    const obsDzInput = document.getElementById("obsDz");
    const obsYawInput = document.getElementById("obsYaw");
    const btnResetObs = document.getElementById("btnResetObs");

    function stripStepComments(text) {{
      let out = "";
      let inStr = false;
      for (let i = 0; i < text.length; i++) {{
        const ch = text[i];
        if (ch === "'") {{
          inStr = !inStr;
          out += ch;
        }} else if (!inStr && ch === "/" && text[i + 1] === "*") {{
          const end = text.indexOf("*/", i + 2);
          i = end === -1 ? text.length : end + 1;
        }} else {{
          out += ch;
        }}
      }}
      return out;
    }}

    function splitStepRecords(section) {{
      const records = [];
      let buf = "";
      let inStr = false;
      for (let i = 0; i < section.length; i++) {{
        const ch = section[i];
        if (ch === "'") {{
          if (inStr && section[i + 1] === "'") {{
            buf += "''";
            i++;
            continue;
          }}
          inStr = !inStr;
          buf += ch;
        }} else if (ch === ";" && !inStr) {{
          const rec = buf.trim();
          if (rec) records.push(rec);
          buf = "";
        }} else {{
          buf += ch;
        }}
      }}
      const tail = buf.trim();
      if (tail) records.push(tail);
      return records;
    }}

    function splitTopLevelArgs(argsStr) {{
      const parts = [];
      let buf = "";
      let depth = 0;
      let inStr = false;
      for (let i = 0; i < argsStr.length; i++) {{
        const ch = argsStr[i];
        if (ch === "'") {{
          if (inStr && argsStr[i + 1] === "'") {{
            buf += "''";
            i++;
            continue;
          }}
          inStr = !inStr;
          buf += ch;
        }} else if (!inStr) {{
          if (ch === "(") {{ depth++; buf += ch; }}
          else if (ch === ")") {{ depth = Math.max(0, depth - 1); buf += ch; }}
          else if (ch === "," && depth === 0) {{ parts.push(buf.trim()); buf = ""; }}
          else buf += ch;
        }} else {{
          buf += ch;
        }}
      }}
      const tail = buf.trim();
      if (tail) parts.push(tail);
      return parts;
    }}

    function parseIdList(expr) {{
      const ids = [];
      const re = /#(\\d+)/g;
      let m;
      while ((m = re.exec(expr)) !== null) ids.push(parseInt(m[1], 10));
      return ids;
    }}

    function parseSingleId(expr) {{
      const m = /#(\\d+)/.exec(expr);
      return m ? parseInt(m[1], 10) : null;
    }}

    function detectUnitScale(text) {{
      const m = /SI_UNIT\\s*\\(\\s*([^,)]*)\\s*,\\s*\\.METRE\\.\\s*\\)/i.exec(text);
      if (!m) return 0.001;
      const p = m[1].trim().toUpperCase();
      const map = {{
        ".MILLI.": 1e-3, ".CENTI.": 1e-2, ".DECI.": 1e-1,
        ".MICRO.": 1e-6, ".KILO.": 1e3, "$": 1.0, "": 1.0
      }};
      return map[p] !== undefined ? map[p] : 0.001;
    }}

    function computeNewellNormal(poly) {{
      let nx = 0, ny = 0, nz = 0;
      const m = poly.length;
      for (let i = 0; i < m; i++) {{
        const a = poly[i], b = poly[(i + 1) % m];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
      }}
      const len = Math.hypot(nx, ny, nz);
      if (len < 1e-12) return [0, 0, 1];
      return [nx / len, ny / len, nz / len];
    }}

    function parseStepText(text, fileName) {{
      let cleaned = stripStepComments(text);
      const mData = /\\bDATA\\s*;/i.exec(cleaned);
      if (mData) {{
        cleaned = cleaned.slice(mData.index + mData[0].length);
        const mEnd = /\\bENDSEC\\s*;/i.exec(cleaned);
        if (mEnd) cleaned = cleaned.slice(0, mEnd.index);
      }}
      const entities = new Map();
      for (const rec of splitStepRecords(cleaned)) {{
        const m = /^#(\\d+)\\s*=\\s*([\\s\\S]+)$/.exec(rec);
        if (!m) continue;
        const id = parseInt(m[1], 10);
        const body = m[2].trim();
        if (body.startsWith("(") && body.endsWith(")")) {{
          entities.set(id, ["COMPOUND", body.slice(1, -1).trim()]);
          continue;
        }}
        const mt = /^([A-Z0-9_]+)\\s*\\(([\\s\\S]*)\\)$/i.exec(body);
        if (mt) entities.set(id, [mt[1].toUpperCase(), mt[2].trim()]);
      }}
      if (entities.size === 0) throw new Error("Plik STEP nie zawiera encji geometrycznych.");

      const unitScale = detectUnitScale(text);
      let courseName = fileName.replace(/\\.(stp|step)$/i, "");
      const cartesianPts = new Map();
      const vertexPts = new Map();
      const edgeCurves = new Map();
      const orientedEdges = new Map();
      const edgeLoops = new Map();
      const faceBounds = new Map();
      const advancedFaces = new Map();
      const closedShells = new Map();
      const solidBreps = [];

      for (const [eid, [etype, argsStr]] of entities.entries()) {{
        if (etype === "PRODUCT") {{
          const args = splitTopLevelArgs(argsStr);
          for (const cand of args.slice(0, 2)) {{
            if (cand.startsWith("'") && cand.endsWith("'")) {{
              const val = cand.slice(1, -1).replace(/''/g, "'").trim();
              if (val) {{ courseName = val; break; }}
            }}
          }}
        }} else if (etype === "CARTESIAN_POINT") {{
          const args = splitTopLevelArgs(argsStr);
          if (args.length >= 2) {{
            const nums = args[1].match(/[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?/g);
            if (nums && nums.length >= 3) {{
              cartesianPts.set(eid, [parseFloat(nums[0]), parseFloat(nums[1]), parseFloat(nums[2])]);
            }}
          }}
        }} else if (etype === "VERTEX_POINT") {{
          const cp = parseSingleId(argsStr);
          if (cp !== null) vertexPts.set(eid, cp);
        }} else if (etype === "EDGE_CURVE") {{
          const args = splitTopLevelArgs(argsStr);
          if (args.length >= 3) {{
            const v1 = parseSingleId(args[1]), v2 = parseSingleId(args[2]);
            if (v1 !== null && v2 !== null) edgeCurves.set(eid, [v1, v2]);
          }}
        }} else if (etype === "ORIENTED_EDGE") {{
          const args = splitTopLevelArgs(argsStr);
          if (args.length >= 5) {{
            const ec = parseSingleId(args[3]);
            const orient = args[4].trim().toUpperCase() !== ".F.";
            if (ec !== null) orientedEdges.set(eid, [ec, orient]);
          }}
        }} else if (etype === "EDGE_LOOP") {{
          edgeLoops.set(eid, parseIdList(argsStr));
        }} else if (etype === "FACE_OUTER_BOUND" || etype === "FACE_BOUND") {{
          const args = splitTopLevelArgs(argsStr);
          if (args.length >= 2) {{
            const lid = parseSingleId(args[1]);
            if (lid !== null) faceBounds.set(eid, lid);
          }}
        }} else if (etype === "ADVANCED_FACE") {{
          const args = splitTopLevelArgs(argsStr);
          if (args.length >= 2) {{
            const bids = parseIdList(args[1]);
            if (bids.length) advancedFaces.set(eid, bids);
          }}
        }} else if (etype === "CLOSED_SHELL") {{
          closedShells.set(eid, parseIdList(argsStr));
        }} else if (etype === "MANIFOLD_SOLID_BREP") {{
          const sh = parseSingleId(argsStr);
          if (sh !== null) solidBreps.push(sh);
        }}
      }}

      let targetFaceIds = [];
      if (solidBreps.length) {{
        for (const sh of solidBreps) {{
          const fids = closedShells.get(sh);
          if (fids) targetFaceIds.push(...fids);
        }}
      }} else {{
        targetFaceIds = Array.from(advancedFaces.keys());
      }}

      const round4 = v => Math.round(v * 10000) / 10000;
      const rawPolys = [];
      for (const fid of targetFaceIds) {{
        const bids = advancedFaces.get(fid);
        if (!bids || !bids.length) continue;
        let chosen = bids[0];
        for (const bid of bids) {{
          const ent = entities.get(bid);
          if (ent && ent[0] === "FACE_OUTER_BOUND") {{ chosen = bid; break; }}
        }}
        const lid = faceBounds.get(chosen);
        if (lid === undefined) continue;
        const oeIds = edgeLoops.get(lid) || [];
        const poly = [];
        for (const oeId of oeIds) {{
          const oe = orientedEdges.get(oeId);
          if (!oe) continue;
          const ec = edgeCurves.get(oe[0]);
          if (!ec) continue;
          const vStart = oe[1] ? ec[0] : ec[1];
          const cpId = vertexPts.get(vStart);
          if (cpId === undefined) continue;
          const pt = cartesianPts.get(cpId);
          if (!pt) continue;
          const tPt = [round4(pt[0] * unitScale), round4(pt[1] * unitScale), round4(pt[2] * unitScale)];
          const last = poly[poly.length - 1];
          if (!last || last[0] !== tPt[0] || last[1] !== tPt[1] || last[2] !== tPt[2]) {{
            poly.push(tPt);
          }}
        }}
        if (poly.length >= 2) {{
          const f0 = poly[0], fl = poly[poly.length - 1];
          if (f0[0] === fl[0] && f0[1] === fl[1] && f0[2] === fl[2]) poly.pop();
        }}
        if (poly.length >= 3) rawPolys.push(poly);
      }}
      if (!rawPolys.length) throw new Error("Nie znaleziono ścian wielokątnych w pliku STEP.");

      const keyForPoly = poly => poly.map(p => `${{p[0]}},${{p[1]}},${{p[2]}}`).sort().join("|");
      const counts = new Map();
      const polyKeys = rawPolys.map(keyForPoly);
      for (const k of polyKeys) counts.set(k, (counts.get(k) || 0) + 1);
      let polys = rawPolys.filter((_, idx) => counts.get(polyKeys[idx]) !== 2);
      if (!polys.length) polys = rawPolys;

      const vertMap = new Map();
      const vertices = [];
      const faces = [];
      const normals = [];
      for (const poly of polys) {{
        const fIdx = [];
        for (const pt of poly) {{
          const vk = `${{pt[0]}},${{pt[1]}},${{pt[2]}}`;
          let idx = vertMap.get(vk);
          if (idx === undefined) {{
            idx = vertices.length;
            vertMap.set(vk, idx);
            vertices.push(pt);
          }}
          fIdx.push(idx);
        }}
        faces.push(fIdx);
        normals.push(computeNewellNormal(poly));
      }}

      let bmin = [Infinity, Infinity, Infinity], bmax = [-Infinity, -Infinity, -Infinity];
      for (const v of vertices) {{
        for (let k = 0; k < 3; k++) {{
          if (v[k] < bmin[k]) bmin[k] = v[k];
          if (v[k] > bmax[k]) bmax[k] = v[k];
        }}
      }}
      return {{
        name: courseName,
        source: fileName,
        unitScale,
        offset: [0, 0, 0],
        yawDeg: 0,
        solidCount: solidBreps.length || 1,
        faceCount: faces.length,
        bounds: {{ min: bmin, max: bmax }},
        vertices,
        faces,
        normals,
      }};
    }}

    function getTransformedObstacles() {{
      if (!activeObstacles || !activeObstacles.vertices || !activeObstacles.faces) return null;
      const key = `${{activeObstacles.source}}|${{activeObstacles.faceCount}}|${{obsDx}}|${{obsDy}}|${{obsDz}}|${{obsYawDeg}}`;
      if (obsCacheKey === key && obsTransformed) return obsTransformed;
      const rad = obsYawDeg * Math.PI / 180;
      const cyaw = Math.cos(rad), syaw = Math.sin(rad);
      const verts = activeObstacles.vertices.map(([x, y, z]) => [
        x * cyaw - y * syaw + obsDx,
        x * syaw + y * cyaw + obsDy,
        z + obsDz,
      ]);
      const norms = (activeObstacles.normals || []).map(([nx, ny, nz]) => [
        nx * cyaw - ny * syaw,
        nx * syaw + ny * cyaw,
        nz,
      ]);
      obsCacheKey = key;
      obsTransformed = {{ verts, norms, faces: activeObstacles.faces }};
      return obsTransformed;
    }}

    function recomputeBounds() {{
      minX = Infinity; maxX = -Infinity; minY = Infinity; maxY = -Infinity; minZ = zFloor; maxZ = -Infinity;
      for (const p of pts) {{
        if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
        if (p.z < minZ) minZ = p.z; if (p.z > maxZ) maxZ = p.z;
      }}
      activeZFloor = zFloor;
      if (toggleObstacles.checked && activeObstacles && toggleObstacleBounds.checked) {{
        const tr = getTransformedObstacles();
        if (tr) {{
          for (const [x, y, z] of tr.verts) {{
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
            if (z < activeZFloor) activeZFloor = z;
          }}
        }}
      }}
      cx = (minX + maxX) / 2;
      cy = (minY + maxY) / 2;
      cz = (minZ + maxZ) / 2;
      maxSpan = Math.max(0.3, maxX - minX, maxY - minY, maxZ - minZ);
    }}

    function syncObstaclePanel() {{
      const hasObs = Boolean(activeObstacles && activeObstacles.faces && activeObstacles.faces.length);
      toggleObstacles.disabled = !hasObs;
      obstacleControls.style.display = hasObs ? "flex" : "none";
      if (hasObs) {{
        const cliInfo = (activeObstacles.offset && (activeObstacles.offset[0] || activeObstacles.offset[1] || activeObstacles.offset[2] || activeObstacles.yawDeg))
          ? `<br/>CLI: [${{activeObstacles.offset.join(", ")}}] m, ${{activeObstacles.yawDeg}}°`
          : "";
        obstacleMeta.innerHTML =
          `<strong>${{activeObstacles.name}}</strong><br/>` +
          `${{activeObstacles.source}} · ${{activeObstacles.solidCount}} brył · ${{activeObstacles.faceCount}} ścian` +
          cliInfo;
      }} else {{
        obstacleMeta.textContent = "Brak wczytanego toru przeszkód";
      }}
    }}

    toggleObstacles.checked = Boolean(activeObstacles);
    syncObstaclePanel();
    renderStatsBar();
    recomputeBounds();

    btnLoadStep.addEventListener("click", () => stepFileInput.click());
    stepFileInput.addEventListener("change", e => {{
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {{
        try {{
          activeObstacles = parseStepText(String(reader.result || ""), file.name);
          obsDx = 0; obsDy = 0; obsDz = 0; obsYawDeg = 0;
          obsDxInput.value = "0"; obsDyInput.value = "0"; obsDzInput.value = "0"; obsYawInput.value = "0";
          obsCacheKey = null;
          toggleObstacles.checked = true;
          syncObstaclePanel();
          renderStatsBar();
          recomputeBounds();
          draw();
        }} catch (err) {{
          alert("Błąd wczytywania pliku STEP: " + err.message);
        }} finally {{
          stepFileInput.value = "";
        }}
      }};
      reader.readAsText(file);
    }});

    toggleObstacles.addEventListener("change", () => {{ recomputeBounds(); draw(); }});
    toggleObstacleBounds.addEventListener("change", () => {{ recomputeBounds(); draw(); }});
    obstacleAlpha.addEventListener("input", () => {{
      obstacleAlphaVal.textContent = `${{Math.round(parseFloat(obstacleAlpha.value) * 100)}}%`;
      draw();
    }});
    function onObsTransformChange() {{
      obsDx = parseFloat(obsDxInput.value) || 0;
      obsDy = parseFloat(obsDyInput.value) || 0;
      obsDz = parseFloat(obsDzInput.value) || 0;
      obsYawDeg = parseFloat(obsYawInput.value) || 0;
      obsCacheKey = null;
      recomputeBounds();
      draw();
    }}
    obsDxInput.addEventListener("input", onObsTransformChange);
    obsDyInput.addEventListener("input", onObsTransformChange);
    obsDzInput.addEventListener("input", onObsTransformChange);
    obsYawInput.addEventListener("input", onObsTransformChange);
    btnResetObs.addEventListener("click", () => {{
      obsDx = 0; obsDy = 0; obsDz = 0; obsYawDeg = 0;
      obsDxInput.value = "0"; obsDyInput.value = "0"; obsDzInput.value = "0"; obsYawInput.value = "0";
      obsCacheKey = null;
      recomputeBounds();
      draw();
    }});

    let batteryMetric = batMeta.hasPct ? "pct" : "vbat";
    if (!hasBatteryData) {{
      toggleBatteryLayer.disabled = true;
      batteryLayerLabel.classList.add("disabled");
      batteryLayerLabel.title = "Brak danych baterii w tym pliku CSV";
    }} else {{
      btnMetricPct.disabled = !batMeta.hasPct;
      btnMetricVbat.disabled = !batMeta.hasVbat;
    }}

    function syncBatteryButtons() {{
      btnMetricPct.classList.toggle("active", batteryMetric === "pct");
      btnMetricVbat.classList.toggle("active", batteryMetric === "vbat");
      batteryPanel.classList.toggle("visible", toggleBatteryLayer.checked && hasBatteryData);
    }}
    syncBatteryButtons();

    btnMetricPct.addEventListener("click", () => {{
      if (!batMeta.hasPct) return;
      batteryMetric = "pct";
      syncBatteryButtons();
      draw();
    }});
    btnMetricVbat.addEventListener("click", () => {{
      if (!batMeta.hasVbat) return;
      batteryMetric = "vbat";
      syncBatteryButtons();
      draw();
    }});
    toggleBatteryLayer.addEventListener("change", () => {{
      syncBatteryButtons();
      draw();
    }});
    toggleBatteryAutoScale.addEventListener("change", draw);

    scrubber.max = Math.max(0, pts.length - 1);
    scrubber.value = pts.length - 1;

    let yaw = -0.75, pitch = 0.55, zoom = 1.0, panX = 0, panY = 0;
    let activeIdx = pts.length - 1;
    let hoverIdx = -1;
    let screenPts = [];
    let playing = false;
    let playTimer = null;

    function setView(newYaw, newPitch) {{
      yaw = newYaw;
      pitch = newPitch;
      draw();
    }}
    function resetCamera() {{
      yaw = -0.75; pitch = 0.55; zoom = 1.0; panX = 0; panY = 0;
      draw();
    }}

    function project(x, y, z) {{
      const dx = (x - cx) / maxSpan;
      const dy = (y - cy) / maxSpan;
      const dz = (z - cz) / maxSpan;

      const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);

      // Obrót wokół osi Z (yaw), następnie pochylenie (pitch)
      const x1 = dx * cyaw - dy * syaw;
      const y1 = dx * syaw + dy * cyaw;
      const y2 = y1 * cp + dz * sp;
      const z2 = -y1 * sp + dz * cp;

      const camDist = 2.6;
      const persp = camDist / Math.max(0.4, camDist - y2);
      const scale = Math.min(canvas.width, canvas.height) * 0.68 * zoom * persp;

      return {{
        sx: canvas.width / 2 + panX + x1 * scale,
        sy: canvas.height / 2 + panY - z2 * scale,
        depth: y2
      }};
    }}

    function drawLine3D(a, b, color, width = 1, dash = []) {{
      const pa = project(a[0], a[1], a[2]);
      const pb = project(b[0], b[1], b[2]);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(pa.sx, pa.sy);
      ctx.lineTo(pb.sx, pb.sy);
      ctx.stroke();
      ctx.restore();
    }}

    function drawLabel3D(pos, text, color = "#94a3b8", sizeCss = 13, bold = false) {{
      const dpr = window.devicePixelRatio || 1;
      const p = project(pos[0], pos[1], pos[2]);
      const px = Math.round(sizeCss * dpr);
      ctx.save();
      ctx.font = `${{bold ? "700 " : "500 "}}${{px}}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      ctx.lineJoin = "round";
      ctx.lineWidth = Math.max(2, 3 * dpr);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.88)";
      ctx.strokeText(text, p.sx + 6 * dpr, p.sy - 5 * dpr);
      ctx.fillStyle = color;
      ctx.fillText(text, p.sx + 6 * dpr, p.sy - 5 * dpr);
      ctx.restore();
    }}

    function formatBattery(p) {{
      if (!p) return "brak danych";
      const parts = [];
      if (p.bat !== null && p.bat !== undefined) parts.push(`${{p.bat.toFixed(0)}}%`);
      if (p.vbat !== null && p.vbat !== undefined) parts.push(`${{p.vbat.toFixed(3)}} V`);
      if (!parts.length) return "brak danych";
      let txt = parts.length === 2 ? `${{parts[0]}} (${{parts[1]}})` : parts[0];
      if (p.bstate !== null && p.bstate !== undefined && p.bstate >= 3) {{
        txt += ` <span class="low-badge">⚠ LOW</span>`;
      }}
      return txt;
    }}

    function getBatteryValue(p) {{
      if (!p) return null;
      return batteryMetric === "pct" ? p.bat : p.vbat;
    }}

    function getBatteryRange() {{
      const isPct = batteryMetric === "pct";
      if (!toggleBatteryAutoScale.checked) {{
        return isPct ? {{ min: 0, max: 100 }} : {{ min: 3.2, max: 4.2 }};
      }}
      let minV = isPct ? batMeta.pctMin : batMeta.vbatMin;
      let maxV = isPct ? batMeta.pctMax : batMeta.vbatMax;
      if (minV === null || minV === undefined || maxV === null || maxV === undefined) {{
        return isPct ? {{ min: 0, max: 100 }} : {{ min: 3.2, max: 4.2 }};
      }}
      const minSpan = isPct ? 5.0 : 0.1;
      if (maxV - minV < minSpan) {{
        const mid = (minV + maxV) / 2;
        minV = mid - minSpan / 2;
        maxV = mid + minSpan / 2;
      }}
      return {{ min: minV, max: maxV }};
    }}

    function batteryColor(val, range) {{
      if (val === null || val === undefined) return "#64748b";
      const t = Math.max(0, Math.min(1, (val - range.min) / Math.max(1e-6, range.max - range.min)));
      const stops = [
        [239, 68, 68],   // #ef4444
        [249, 115, 22],  // #f97316
        [234, 179, 8],   // #eab308
        [132, 204, 22],  // #84cc16
        [34, 197, 94],   // #22c55e
      ];
      const scaled = t * (stops.length - 1);
      const i0 = Math.min(stops.length - 2, Math.floor(scaled));
      const f = scaled - i0;
      const c0 = stops[i0], c1 = stops[i0 + 1];
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
      return `rgb(${{r}},${{g}},${{b}})`;
    }}

    function updateBatteryLabels(range) {{
      const fmt = v => batteryMetric === "pct" ? `${{v.toFixed(0)}}%` : `${{v.toFixed(2)}}V`;
      batMinLabel.textContent = fmt(range.min);
      batMidLabel.textContent = fmt((range.min + range.max) / 2);
      batMaxLabel.textContent = fmt(range.max);
    }}

    function drawBatterySparkline(range, focusIdx) {{
      const w = batteryChart.width, h = batteryChart.height;
      batCtx.clearRect(0, 0, w, h);
      const padL = 6, padR = 6, padT = 8, padB = 8;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const tMax = Math.max(1e-5, pts[pts.length - 1].t);

      // Linia bazowa
      batCtx.strokeStyle = "rgba(148,163,184,0.22)";
      batCtx.lineWidth = 1;
      batCtx.beginPath();
      batCtx.moveTo(padL, padT + plotH / 2);
      batCtx.lineTo(w - padR, padT + plotH / 2);
      batCtx.stroke();

      let prevX = null, prevY = null;
      batCtx.lineWidth = 1.8;
      for (let i = 0; i <= activeIdx; i++) {{
        const val = getBatteryValue(pts[i]);
        if (val === null || val === undefined) {{ prevX = null; prevY = null; continue; }}
        const x = padL + (pts[i].t / tMax) * plotW;
        const norm = Math.max(0, Math.min(1, (val - range.min) / Math.max(1e-6, range.max - range.min)));
        const y = padT + (1 - norm) * plotH;
        if (prevX !== null) {{
          batCtx.strokeStyle = batteryColor(val, range);
          batCtx.beginPath();
          batCtx.moveTo(prevX, prevY);
          batCtx.lineTo(x, y);
          batCtx.stroke();
        }}
        prevX = x;
        prevY = y;
      }}

      const pf = pts[focusIdx];
      const fv = getBatteryValue(pf);
      if (pf) {{
        const fx = padL + (pf.t / tMax) * plotW;
        batCtx.strokeStyle = "rgba(226,232,240,0.45)";
        batCtx.lineWidth = 1;
        batCtx.beginPath();
        batCtx.moveTo(fx, 2);
        batCtx.lineTo(fx, h - 2);
        batCtx.stroke();
        if (fv !== null && fv !== undefined) {{
          const norm = Math.max(0, Math.min(1, (fv - range.min) / Math.max(1e-6, range.max - range.min)));
          const fy = padT + (1 - norm) * plotH;
          batCtx.fillStyle = "#ffffff";
          batCtx.beginPath();
          batCtx.arc(fx, fy, 3.2, 0, Math.PI * 2);
          batCtx.fill();
        }}
      }}
    }}

    function updateReadout(idx) {{
      const p = pts[idx];
      if (!p) return;
      timeReadout.textContent = `${{p.t.toFixed(2)}} / ${{pts[pts.length - 1].t.toFixed(2)}} s`;
      cursorInfo.innerHTML =
        `<div class="section-title">Wybrana próbka</div>` +
        `Czas: <strong>${{p.t.toFixed(3)}} s</strong><br/>` +
        `Pozycja: <strong>[${{p.x.toFixed(3)}}, ${{p.y.toFixed(3)}}, ${{p.z.toFixed(3)}}] m</strong><br/>` +
        `Komenda: <strong>${{p.cmd}}</strong> (${{p.state}})<br/>` +
        `Gest: <strong>${{p.gest}}</strong> (${{p.conf.toFixed(0)}}%)<br/>` +
        `Bateria: <strong>${{formatBattery(p)}}</strong>`;
    }}

    function draw() {{
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {{
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
      }}
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const bx0 = cx - maxSpan * 0.55, bx1 = cx + maxSpan * 0.55;
      const by0 = cy - maxSpan * 0.55, by1 = cy + maxSpan * 0.55;
      const bz0 = activeZFloor, bz1 = Math.max(maxZ + 0.05, activeZFloor + maxSpan * 0.8);

      if (toggleGrid.checked) {{
        const gridN = 6;
        for (let i = 0; i <= gridN; i++) {{
          const t = i / gridN;
          const gx = bx0 + (bx1 - bx0) * t;
          const gy = by0 + (by1 - by0) * t;
          drawLine3D([gx, by0, bz0], [gx, by1, bz0], "rgba(148,163,184,0.16)", 1);
          drawLine3D([bx0, gy, bz0], [bx1, gy, bz0], "rgba(148,163,184,0.16)", 1);
        }}
        // Osie XYZ z początku pudełka
        drawLine3D([bx0, by0, bz0], [bx1, by0, bz0], "#ef4444", 2.0 * dpr);
        drawLine3D([bx0, by0, bz0], [bx0, by1, bz0], "#22c55e", 2.0 * dpr);
        drawLine3D([bx0, by0, bz0], [bx0, by0, bz1], "#38bdf8", 2.0 * dpr);

        // Podziałki odległości wzdłuż osi X, Y, Z
        const tickFracs = [0.25, 0.5, 0.75];
        for (const f of tickFracs) {{
          const tx = bx0 + (bx1 - bx0) * f;
          const ty = by0 + (by1 - by0) * f;
          const tz = bz0 + (bz1 - bz0) * f;
          drawLabel3D([tx, by0, bz0], `${{tx.toFixed(2)}}m`, "rgba(252,165,165,0.85)", 11, false);
          drawLabel3D([bx0, ty, bz0], `${{ty.toFixed(2)}}m`, "rgba(134,239,172,0.85)", 11, false);
          drawLabel3D([bx0, by0, tz], `${{tz.toFixed(2)}}m`, "rgba(125,211,252,0.85)", 11, false);
        }}

        drawLabel3D([bx1, by0, bz0], `X (${{bx1.toFixed(2)}} m)`, "#fca5a5", 14, true);
        drawLabel3D([bx0, by1, bz0], `Y (${{by1.toFixed(2)}} m)`, "#86efac", 14, true);
        drawLabel3D([bx0, by0, bz1], `Z (${{bz1.toFixed(2)}} m)`, "#7dd3fc", 14, true);
      }}

      // Rzut na podłogę
      if (toggleFloor.checked && activeIdx > 0) {{
        ctx.save();
        ctx.strokeStyle = "rgba(148,163,184,0.35)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        let started = false;
        for (let i = 0; i <= activeIdx; i++) {{
          const p = pts[i];
          if (hiddenCmds.has(p.cmd)) {{ started = false; continue; }}
          const sp = project(p.x, p.y, activeZFloor);
          if (!started) {{ ctx.moveTo(sp.sx, sp.sy); started = true; }}
          else ctx.lineTo(sp.sx, sp.sy);
        }}
        ctx.stroke();
        ctx.restore();
      }}

      const useBatteryLayer = toggleBatteryLayer.checked && hasBatteryData;
      const batRange = useBatteryLayer ? getBatteryRange() : null;

      // Projekcja punktów trajektorii
      screenPts = new Array(pts.length);
      for (let i = 0; i <= activeIdx; i++) {{
        screenPts[i] = project(pts[i].x, pts[i].y, pts[i].z);
      }}

      // Kolejka prymitywów do sortowania po głębokości (algorytm malarza)
      const drawQueue = [];

      if (toggleObstacles.checked && activeObstacles) {{
        const tr = getTransformedObstacles();
        if (tr) {{
          const projObs = tr.verts.map(v => project(v[0], v[1], v[2]));
          const alpha = Math.max(0.05, Math.min(0.95, parseFloat(obstacleAlpha.value) || 0.42));
          const strokeStyle = `rgba(120, 53, 15, ${{Math.min(0.9, alpha + 0.28).toFixed(2)}})`;
          const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
          const cp = Math.cos(pitch), sp = Math.sin(pitch);

          for (let fi = 0; fi < tr.faces.length; fi++) {{
            const face = tr.faces[fi];
            if (face.length < 3) continue;
            let depthSum = 0;
            for (let k = 0; k < face.length; k++) depthSum += projObs[face[k]].depth;
            const nrm = tr.norms[fi] || [0, 0, 1];
            const nx1 = nrm[0] * cyaw - nrm[1] * syaw;
            const ny1 = nrm[0] * syaw + nrm[1] * cyaw;
            const ny2 = ny1 * cp + nrm[2] * sp;
            const nz2 = -ny1 * sp + nrm[2] * cp;
            const dot = Math.abs(nx1 * 0.32 + ny2 * 0.72 + nz2 * 0.61);
            const shade = 0.48 + 0.52 * Math.min(1, dot);
            const r = Math.round(245 * shade);
            const g = Math.round(158 * shade);
            const b = Math.round(11 * shade);
            drawQueue.push({{
              type: "face",
              depth: depthSum / face.length,
              face,
              projObs,
              fillStyle: `rgba(${{r}},${{g}},${{b}},${{alpha.toFixed(2)}})`,
              strokeStyle,
            }});
          }}
        }}
      }}

      for (let i = 0; i < activeIdx; i++) {{
        const a = pts[i], b = pts[i + 1];
        if (hiddenCmds.has(a.cmd) && hiddenCmds.has(b.cmd)) continue;
        const pa = screenPts[i], pb = screenPts[i + 1];
        let segColor;
        if (useBatteryLayer) {{
          const val = getBatteryValue(a) !== null ? getBatteryValue(a) : getBatteryValue(b);
          segColor = batteryColor(val, batRange);
        }} else {{
          segColor = colors[a.cmd] || "#ffffff";
        }}
        drawQueue.push({{
          type: "seg",
          depth: (pa.depth + pb.depth) * 0.5,
          pa,
          pb,
          color: segColor,
        }});
      }}

      const pStart = screenPts[0];
      if (pStart) {{
        drawQueue.push({{ type: "marker", depth: pStart.depth + 0.002, sp: pStart, r: 6.5, color: "#22c55e" }});
      }}
      const pCur = screenPts[activeIdx];
      if (pCur) {{
        drawQueue.push({{
          type: "marker",
          depth: pCur.depth + 0.002,
          sp: pCur,
          r: 7,
          color: activeIdx === pts.length - 1 ? "#ef4444" : "#facc15",
        }});
      }}

      drawQueue.sort((a, b) => a.depth - b.depth);

      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (const item of drawQueue) {{
        if (item.type === "face") {{
          const {{ face, projObs }} = item;
          ctx.beginPath();
          const p0 = projObs[face[0]];
          ctx.moveTo(p0.sx, p0.sy);
          for (let k = 1; k < face.length; k++) {{
            const pk = projObs[face[k]];
            ctx.lineTo(pk.sx, pk.sy);
          }}
          ctx.closePath();
          ctx.fillStyle = item.fillStyle;
          ctx.fill();
          ctx.strokeStyle = item.strokeStyle;
          ctx.lineWidth = Math.max(0.8, 0.9 * dpr);
          ctx.stroke();
        }} else if (item.type === "seg") {{
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 3.2;
          ctx.beginPath();
          ctx.moveTo(item.pa.sx, item.pa.sy);
          ctx.lineTo(item.pb.sx, item.pb.sy);
          ctx.stroke();
        }} else if (item.type === "marker") {{
          ctx.fillStyle = item.color;
          ctx.strokeStyle = "#000";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(item.sp.sx, item.sp.sy, item.r, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }}
      }}

      if (hoverIdx >= 0 && hoverIdx <= activeIdx && screenPts[hoverIdx]) {{
        const ph = screenPts[hoverIdx];
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(ph.sx, ph.sy, 9, 0, Math.PI * 2);
        ctx.stroke();
      }}
      const focusIdx = hoverIdx >= 0 ? hoverIdx : activeIdx;
      updateReadout(focusIdx);
      if (useBatteryLayer) {{
        updateBatteryLabels(batRange);
        drawBatterySparkline(batRange, focusIdx);
      }}
    }}

    // Obsługa myszy (obracanie, pan, zoom, hover)
    let dragging = false, dragMode = "orbit", lastX = 0, lastY = 0;
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("mousedown", e => {{
      dragging = true;
      dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
      lastX = e.clientX; lastY = e.clientY;
    }});
    window.addEventListener("mouseup", () => {{ dragging = false; }});
    window.addEventListener("mousemove", e => {{
      const dpr = window.devicePixelRatio || 1;
      if (dragging) {{
        const dx = e.clientX - lastX, dy = e.clientY - lastY;
        lastX = e.clientX; lastY = e.clientY;
        if (dragMode === "orbit") {{
          yaw += dx * 0.008;
          pitch = Math.max(-Math.PI / 2 + 0.02, Math.min(Math.PI / 2 - 0.02, pitch + dy * 0.008));
        }} else {{
          panX += dx * dpr;
          panY += dy * dpr;
        }}
        draw();
        return;
      }}
      const rect = canvas.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * dpr;
      const my = (e.clientY - rect.top) * dpr;
      if (mx < 0 || my < 0 || mx > canvas.width || my > canvas.height) return;

      let best = -1, bestDist = 18 * dpr;
      for (let i = 0; i <= activeIdx; i++) {{
        const sp = screenPts[i];
        if (!sp || hiddenCmds.has(pts[i].cmd)) continue;
        const d = Math.hypot(sp.sx - mx, sp.sy - my);
        if (d < bestDist) {{ bestDist = d; best = i; }}
      }}
      if (best !== hoverIdx) {{
        hoverIdx = best;
        draw();
      }}
      if (best >= 0) {{
        const p = pts[best];
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(rect.width - 230, e.clientX - rect.left + 14) + "px";
        tooltip.style.top = Math.min(rect.height - 120, e.clientY - rect.top + 14) + "px";
        tooltip.innerHTML =
          `<strong>t = ${{p.t.toFixed(3)}} s</strong> (${{p.cmd}})<br/>` +
          `XYZ: [${{p.x.toFixed(3)}}, ${{p.y.toFixed(3)}}, ${{p.z.toFixed(3)}}] m<br/>` +
          `Gest: ${{p.gest}} (${{p.conf.toFixed(0)}}%)<br/>` +
          `Bateria: <strong>${{formatBattery(p)}}</strong>`;
      }} else {{
        tooltip.style.display = "none";
      }}
    }});
    canvas.addEventListener("wheel", e => {{
      e.preventDefault();
      zoom *= e.deltaY < 0 ? 1.12 : 0.89;
      zoom = Math.max(0.25, Math.min(8.0, zoom));
      draw();
    }}, {{ passive: false }});

    scrubber.addEventListener("input", () => {{
      activeIdx = parseInt(scrubber.value, 10);
      draw();
    }});
    toggleFloor.addEventListener("change", draw);
    toggleGrid.addEventListener("change", draw);

    playBtn.addEventListener("click", () => {{
      playing = !playing;
      playBtn.textContent = playing ? "⏸ Pauza" : "▶ Odtwórz";
      if (playing) {{
        if (activeIdx >= pts.length - 1) activeIdx = 0;
        playTimer = setInterval(() => {{
          activeIdx = Math.min(pts.length - 1, activeIdx + Math.max(1, Math.floor(pts.length / 220)));
          scrubber.value = activeIdx;
          draw();
          if (activeIdx >= pts.length - 1) {{
            playing = false;
            playBtn.textContent = "▶ Odtwórz";
            clearInterval(playTimer);
          }}
        }}, 25);
      }} else {{
        clearInterval(playTimer);
      }}
    }});

    window.addEventListener("resize", draw);
    draw();
  </script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    print(f"🌐 Zapisano interaktywny wykres 3D HTML: {out_path}")
    return out_path


def plot_time_series(df: pd.DataFrame, out_path: Path = None, show: bool = True, close_fig: bool = True):
    """Przebiegi współrzędnych X, Y, Z (oraz baterii jeśli dostępna) w czasie z przedziałami komend."""
    vbat, pct, _ = _extract_battery_series(df)
    has_vbat = vbat.notna().any()
    has_pct = pct.notna().any()
    has_bat = bool(has_vbat or has_pct)
    n_rows = 4 if has_bat else 3

    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 11 if has_bat else 9), sharex=True)

    t = df["time_rel"]

    axes[0].plot(t, df["pos_x"], color="#1f77b4", linewidth=1.5, label="Pozycja X")
    axes[0].set_ylabel("X [m]", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(t, df["pos_y"], color="#2ca02c", linewidth=1.5, label="Pozycja Y")
    axes[1].set_ylabel("Y [m]", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].plot(t, df["pos_z"], color="#d62728", linewidth=1.5, label="Wysokość Z")
    axes[2].set_ylabel("Z [m]", fontsize=11)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    if has_bat:
        ax_bat = axes[3]
        if has_vbat:
            ax_bat.plot(t, vbat, color="#0284c7", linewidth=1.6, label="Napięcie [V]")
            ax_bat.set_ylabel("Napięcie [V]", fontsize=11, color="#0284c7")
        if has_pct:
            ax_pct = ax_bat.twinx() if has_vbat else ax_bat
            ax_pct.plot(t, pct, color="#16a34a", linewidth=1.4, linestyle="--", label="Naładowanie [%]")
            ax_pct.set_ylabel("Naładowanie [%]", fontsize=11, color="#16a34a")
            ax_pct.set_ylim(0, 105)
        ax_bat.grid(True, linestyle="--", alpha=0.5)
        ax_bat.set_xlabel("Czas względny [s]", fontsize=11)
    else:
        axes[2].set_xlabel("Czas względny [s]", fontsize=11)

    # Zaznaczenie przedziałów czasowych komend w tle + legenda kolorów
    change_indices = df.index[df["command"] != df["command"].shift()].tolist() + [len(df) - 1]
    seen_cmds = []
    for i in range(len(change_indices) - 1):
        idx_start = change_indices[i]
        idx_end = change_indices[i + 1]
        t_start = df.loc[idx_start, "time_rel"]
        t_end = df.loc[idx_end, "time_rel"]
        cmd = str(df.loc[idx_start, "command"])
        color = CMD_COLORS.get(cmd, "#cccccc")
        if cmd not in seen_cmds:
            seen_cmds.append(cmd)

        for ax in axes:
            ax.axvspan(t_start, t_end, color=color, alpha=0.16)

    legend_patches = [
        Patch(facecolor=CMD_COLORS.get(cmd, "#cccccc"), alpha=0.35, label=cmd)
        for cmd in seen_cmds
    ]
    if legend_patches:
        axes[0].legend(
            handles=legend_patches,
            loc="upper right",
            ncol=min(len(legend_patches), 6),
            fontsize=8,
            framealpha=0.85,
            title="Komendy w tle",
            title_fontsize=8,
        )

    axes[0].set_title("Przebieg Współrzędnych Lotu w Czasie (Zaznaczone Aktywne Komendy)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"📊 Zapisano wykres czasowy: {out_path}")
    if show:
        plt.show()
    if close_fig:
        plt.close(fig)
    return fig


def plot_gestures_and_confidence(df: pd.DataFrame, out_path: Path = None, show: bool = True, close_fig: bool = True):
    """Wykres detekcji gestów i pewności klasyfikacji w czasie."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    t = df["time_rel"]

    # Wykres pewności
    ax1.plot(t, df["gesture_conf"] * 100.0, color="purple", linewidth=1.3)
    ax1.axhline(65.0, color="red", linestyle="--", alpha=0.7, label="Próg aktywacji (65%)")
    ax1.set_ylabel("Pewność [%]", fontsize=11)
    ax1.set_title("Dynamika Detekcji Gestów w Czasie", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    # Rozkład wykrytych gestów (scatter)
    valid_gestures = df[df["gesture"] != "none"]
    if not valid_gestures.empty:
        unique_g = sorted(valid_gestures["gesture"].unique())
        g_map = {name: i for i, name in enumerate(unique_g)}
        y_vals = [g_map[g] for g in valid_gestures["gesture"]]
        ax2.scatter(valid_gestures["time_rel"], y_vals, c="navy", s=15, alpha=0.6)
        ax2.set_yticks(list(g_map.values()))
        ax2.set_yticklabels(list(g_map.keys()))
    else:
        ax2.text(0.5, 0.5, "Brak zarejestrowanych gestów w sesji", ha="center", va="center")

    ax2.set_ylabel("Wykryty gest", fontsize=11)
    ax2.set_xlabel("Czas względny [s]", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"📊 Zapisano wykres gestów: {out_path}")
    if show:
        plt.show()
    if close_fig:
        plt.close(fig)
    return fig


def print_flight_statistics(df: pd.DataFrame):
    """Oblicza i drukuje kluczowe parametry telemetryczne lotu (cała sesja oraz sam aktywny lot)."""
    m = _compute_metrics(df)

    print("\n" + "=" * 64)
    print("📈 [PODSUMOWANIE PARAMETRÓW LOTU]")
    print(f"   Czas trwania sesji:       {m['duration']:.2f} s")
    print(f"   Liczba próbek:            {m['samples']} (śr. {m['hz']:.1f} Hz)")
    print(f"   Długość trajektorii:      {m['distance']:.2f} m")
    print(f"   Średnia prędkość:         {m['mean_speed']:.2f} m/s ({m['mean_speed']*100:.0f} cm/s)")
    print(f"   Maksymalna prędkość:      {m['max_speed']:.2f} m/s ({m['max_speed']*100:.0f} cm/s)")
    print(f"   Średnia wysokość Z:       {m['z_mean']:.2f} m (odch. std: {m['z_std']:.3f} m)")
    bat = m.get("battery", {})
    if bat.get("hasPct") or bat.get("hasVbat"):
        parts = []
        if bat.get("hasPct"):
            parts.append(f"{bat['pctStart']:.0f}% → {bat['pctEnd']:.0f}% (min {bat['pctMin']:.0f}%)")
        if bat.get("hasVbat"):
            parts.append(f"{bat['vbatStart']:.2f} → {bat['vbatEnd']:.2f} V (min {bat['vbatMin']:.2f} V)")
        print(f"   Bateria (lot):            {' | '.join(parts)}")
    print(f"   Wykonane komendy:         {m['commands']}")

    if "flight_state" in df.columns:
        active = df[df["flight_state"] != "DISCONNECTED"]
        if 2 <= len(active) < len(df):
            am = _compute_metrics(active)
            print("   --- Tylko aktywna telemetria (bez DISCONNECTED) ---")
            print(f"   Czas aktywnego lotu:      {am['duration']:.2f} s | Dystans: {am['distance']:.2f} m")
            print(f"   Śr./Maks. prędkość:       {am['mean_speed']:.2f} / {am['max_speed']:.2f} m/s")
    print("=" * 64 + "\n")


def find_latest_csv(logs_dir: Path = None) -> Path:
    """Znajduje najnowszy plik flight_session_*.csv w katalogu logów."""
    search_dir = logs_dir or (Path(__file__).resolve().parent / "flight_logs")
    csv_files = sorted(search_dir.glob("flight_session_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not csv_files:
        raise FileNotFoundError(f"Brak plików flight_session_*.csv w katalogu: {search_dir}")
    return csv_files[0]


def process_csv(
    csv_path: Path,
    save_png: bool = True,
    save_html: bool = True,
    show: bool = False,
    open_html: bool = False,
    step_path: Path = None,
    step_offset: tuple = (0.0, 0.0, 0.0),
    step_yaw: float = 0.0,
    step_scale: float = None,
    obstacles: dict = None,
) -> dict:
    """Przetwarza pojedynczy plik CSV i generuje wykresy PNG oraz interaktywny 3D HTML."""
    csv_path = Path(csv_path).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"Plik nie istnieje: {csv_path}")

    if obstacles is None and step_path is not None:
        obstacles = load_step_obstacles(
            Path(step_path),
            scale=step_scale,
            offset=tuple(step_offset),
            yaw_deg=step_yaw,
        )
        bmin, bmax = obstacles["bounds"]["min"], obstacles["bounds"]["max"]
        print(
            f"🧱 Wczytano przeszkody STEP: {obstacles['name']} "
            f"({obstacles['solidCount']} brył, {obstacles['faceCount']} ścian, "
            f"X=[{bmin[0]:.2f}, {bmax[0]:.2f}] Y=[{bmin[1]:.2f}, {bmax[1]:.2f}] Z=[{bmin[2]:.2f}, {bmax[2]:.2f}] m)"
        )

    print(f"📂 Wczytywanie danych z: {csv_path}...")
    df = pd.read_csv(csv_path)

    if df.empty or len(df) < 2:
        raise ValueError(f"Plik CSV zawiera zbyt mało danych do analizy: {csv_path}")

    print_flight_statistics(df)

    base_dir = csv_path.parent
    stem = csv_path.stem

    p3d = base_dir / f"{stem}_traj3d.png" if save_png else None
    pts = base_dir / f"{stem}_timeseries.png" if save_png else None
    pgest = base_dir / f"{stem}_gestures.png" if save_png else None
    phtml = base_dir / f"{stem}_traj3d.html" if save_html else None

    figs = [
        plot_trajectory_3d(df, out_path=p3d, show=False, close_fig=not show, obstacles=obstacles),
        plot_time_series(df, out_path=pts, show=False, close_fig=not show),
        plot_gestures_and_confidence(df, out_path=pgest, show=False, close_fig=not show),
    ]

    if phtml:
        export_trajectory_3d_html(df, phtml, obstacles=obstacles)
        if open_html:
            webbrowser.open(phtml.as_uri())

    if show:
        plt.show()
        for fig in figs:
            plt.close(fig)

    return {"traj3d_png": p3d, "timeseries_png": pts, "gestures_png": pgest, "traj3d_html": phtml}


def main():
    parser = argparse.ArgumentParser(description="Generowanie wykresów trajektorii lotu drona i detekcji gestów")
    parser.add_argument("--csv", default=None, help="Ścieżka do pliku CSV z sesji lotu (domyślnie najnowszy z flight_logs/)")
    parser.add_argument("--all", action="store_true", help="Przelicz wykresy dla wszystkich sesji w flight_logs/")
    parser.add_argument("--save", action="store_true", default=True, help="Zapisz wykresy PNG (domyślnie włączone)")
    parser.add_argument("--no-save", action="store_false", dest="save", help="Nie zapisuj plików PNG")
    parser.add_argument("--no-html", action="store_false", dest="html", default=True, help="Nie generuj interaktywnego wykresu 3D HTML")
    parser.add_argument("--show", action="store_true", help="Wyświetl interaktywne okna Matplotlib")
    parser.add_argument("--open", action="store_true", help="Otwórz wygenerowany wykres 3D HTML w przeglądarce")
    parser.add_argument("--step", default=None, help="Ścieżka do pliku STEP (.stp/.step) z przeszkodami 3D")
    parser.add_argument("--step-offset", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"), help="Przesunięcie przeszkód STEP w metrach względem układu OptiTrack")
    parser.add_argument("--step-yaw", type=float, default=0.0, help="Obrót przeszkód STEP wokół osi Z [stopnie]")
    parser.add_argument("--step-scale", type=float, default=None, help="Ręczna skala jednostek pliku STEP do metrów (domyślnie autodetekcja)")
    args = parser.parse_args()

    try:
        if args.all:
            logs_dir = Path(__file__).resolve().parent / "flight_logs"
            targets = sorted(logs_dir.glob("flight_session_*.csv"))
            if not targets:
                print(f"❌ Brak plików flight_session_*.csv w: {logs_dir}")
                sys.exit(1)
        elif args.csv:
            targets = [Path(args.csv)]
        else:
            targets = [find_latest_csv()]
            print(f"🔎 Automatycznie wybrano najnowszą sesję: {targets[0].name}")

        preloaded_obstacles = None
        if args.step:
            preloaded_obstacles = load_step_obstacles(
                Path(args.step),
                scale=args.step_scale,
                offset=tuple(args.step_offset),
                yaw_deg=args.step_yaw,
            )
            bmin, bmax = preloaded_obstacles["bounds"]["min"], preloaded_obstacles["bounds"]["max"]
            print(
                f"🧱 Wczytano przeszkody STEP: {preloaded_obstacles['name']} "
                f"({preloaded_obstacles['solidCount']} brył, {preloaded_obstacles['faceCount']} ścian, "
                f"X=[{bmin[0]:.2f}, {bmax[0]:.2f}] Y=[{bmin[1]:.2f}, {bmax[1]:.2f}] Z=[{bmin[2]:.2f}, {bmax[2]:.2f}] m)"
            )

        for csv_target in targets:
            process_csv(
                csv_target,
                save_png=args.save,
                save_html=args.html,
                show=args.show,
                open_html=args.open and csv_target == targets[-1],
                obstacles=preloaded_obstacles,
            )
    except Exception as e:
        print(f"❌ {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

