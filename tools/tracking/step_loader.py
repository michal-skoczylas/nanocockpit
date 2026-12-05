#!/usr/bin/env python3
"""
step_loader.py

Lekki parser plików CAD STEP (.stp / .step — ISO 10303-21 AP214/AP203)
przeznaczony do wczytywania przeszkód 3D (np. z DroneTrack CAD 3D) bez
zewnętrznych zależności OpenCASCADE.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np


_SI_PREFIX_SCALE = {
    ".EXA.": 1e18,
    ".PETA.": 1e15,
    ".TERA.": 1e12,
    ".GIGA.": 1e9,
    ".MEGA.": 1e6,
    ".KILO.": 1e3,
    ".HECTO.": 1e2,
    ".DECA.": 1e1,
    ".DECI.": 1e-1,
    ".CENTI.": 1e-2,
    ".MILLI.": 1e-3,
    ".MICRO.": 1e-6,
    ".NANO.": 1e-9,
    ".PICO.": 1e-12,
    "$": 1.0,
    "": 1.0,
}


def _strip_step_comments(text: str) -> str:
    """Usuwa komentarze blokowe /* ... */ poza literałami tekstowymi."""
    out = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if ch == "'":
            in_str = not in_str
            out.append(ch)
            i += 1
        elif not in_str and ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_step_records(data_section: str) -> list[str]:
    """Dzieli sekcję DATA na rekordy rozdzielone średnikiem, respektując cudzysłowy '...'."""
    records: list[str] = []
    buf: list[str] = []
    in_str = False
    i = 0
    n = len(data_section)
    while i < n:
        ch = data_section[i]
        if ch == "'":
            if in_str and i + 1 < n and data_section[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            in_str = not in_str
            buf.append(ch)
        elif ch == ";" and not in_str:
            rec = "".join(buf).strip()
            if rec:
                records.append(rec)
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        records.append(tail)
    return records


def _parse_step_entities(text: str) -> dict[int, tuple[str, str]]:
    """Wyodrębnia mapę encji STEP: id -> (TYPE, args_str)."""
    cleaned = _strip_step_comments(text)
    m_data = re.search(r"\bDATA\s*;", cleaned, flags=re.IGNORECASE)
    if m_data:
        cleaned = cleaned[m_data.end():]
        m_end = re.search(r"\bENDSEC\s*;", cleaned, flags=re.IGNORECASE)
        if m_end:
            cleaned = cleaned[:m_end.start()]

    entities: dict[int, tuple[str, str]] = {}
    for rec in _split_step_records(cleaned):
        m = re.match(r"^#(\d+)\s*=\s*(.+)$", rec, flags=re.DOTALL)
        if not m:
            continue
        ent_id = int(m.group(1))
        body = m.group(2).strip()
        if body.startswith("(") and body.endswith(")"):
            entities[ent_id] = ("COMPOUND", body[1:-1].strip())
            continue
        m_type = re.match(r"^([A-Z0-9_]+)\s*\((.*)\)$", body, flags=re.DOTALL | re.IGNORECASE)
        if m_type:
            entities[ent_id] = (m_type.group(1).upper(), m_type.group(2).strip())
    return entities


def _split_top_level_args(args_str: str) -> list[str]:
    """Dzieli listę argumentów po przecinku na najwyższym poziomie nawiasów."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    i = 0
    n = len(args_str)
    while i < n:
        ch = args_str[i]
        if ch == "'":
            if in_str and i + 1 < n and args_str[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            in_str = not in_str
            buf.append(ch)
        elif not in_str:
            if ch == "(":
                depth += 1
                buf.append(ch)
            elif ch == ")":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf.clear()
            else:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_id_list(expr: str) -> list[int]:
    """Wyciąga identyfikatory #123 z wyrażenia typu (#1,#2,#3)."""
    return [int(x) for x in re.findall(r"#(\d+)", expr)]


def _parse_single_id(expr: str) -> int | None:
    m = re.search(r"#(\d+)", expr)
    return int(m.group(1)) if m else None


def _detect_unit_scale(text: str) -> float:
    """Wykrywa współczynnik konwersji jednostek długości na metry z SI_UNIT(..., .METRE.)."""
    m = re.search(r"SI_UNIT\s*\(\s*([^,)]*)\s*,\s*\.METRE\.\s*\)", text, flags=re.IGNORECASE)
    if not m:
        return 0.001
    prefix = m.group(1).strip().upper()
    return _SI_PREFIX_SCALE.get(prefix, 0.001)


def _newell_normal(poly: list[tuple[float, float, float]]) -> list[float]:
    """Oblicza znormalizowaną normalną wielokąta 3D metodą Newella."""
    nx = ny = nz = 0.0
    m = len(poly)
    for i in range(m):
        x1, y1, z1 = poly[i]
        x2, y2, z2 = poly[(i + 1) % m]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-12:
        return [0.0, 0.0, 1.0]
    return [round(nx / length, 5), round(ny / length, 5), round(nz / length, 5)]


def _extract_product_name(entities: dict[int, tuple[str, str]], fallback: str) -> str:
    for etype, args_str in entities.values():
        if etype == "PRODUCT":
            args = _split_top_level_args(args_str)
            for candidate in args[:2]:
                if candidate.startswith("'") and candidate.endswith("'"):
                    val = candidate[1:-1].replace("''", "'").strip()
                    if val:
                        return val
    return fallback


def _transform_points(
    pts: Iterable[tuple[float, float, float]],
    unit_scale: float,
    yaw_deg: float,
    offset: tuple[float, float, float],
) -> dict:
    """Placeholder typing helper — nieużywany bezpośrednio."""
    return {}


def load_step_obstacles(
    step_path: Path,
    scale: float | None = None,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    cull_internal_faces: bool = True,
) -> dict:
    """
    Wczytuje plik STEP (.stp / .step) i zwraca słownik z siatką wielokątną przeszkód 3D
    w metrach gotową do renderowania w Matplotlib i HTML5 Canvas.
    """
    step_path = Path(step_path).resolve()
    if not step_path.exists():
        raise FileNotFoundError(f"Plik STEP nie istnieje: {step_path}")

    text = step_path.read_text(encoding="utf-8", errors="replace")
    entities = _parse_step_entities(text)
    if not entities:
        raise ValueError(f"Plik STEP nie zawiera poprawnych encji: {step_path}")

    unit_scale = float(scale) if scale is not None else _detect_unit_scale(text)
    course_name = _extract_product_name(entities, step_path.stem)

    cartesian_pts: dict[int, tuple[float, float, float]] = {}
    vertex_pts: dict[int, int] = {}
    edge_curves: dict[int, tuple[int, int]] = {}
    oriented_edges: dict[int, tuple[int, bool]] = {}
    edge_loops: dict[int, list[int]] = {}
    face_bounds: dict[int, int] = {}
    advanced_faces: dict[int, list[int]] = {}
    closed_shells: dict[int, list[int]] = {}
    solid_breps: list[int] = []

    for eid, (etype, args_str) in entities.items():
        if etype == "CARTESIAN_POINT":
            args = _split_top_level_args(args_str)
            if len(args) >= 2:
                coords = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", args[1])
                if len(coords) >= 3:
                    cartesian_pts[eid] = (float(coords[0]), float(coords[1]), float(coords[2]))
        elif etype == "VERTEX_POINT":
            cp_id = _parse_single_id(args_str)
            if cp_id is not None:
                vertex_pts[eid] = cp_id
        elif etype == "EDGE_CURVE":
            args = _split_top_level_args(args_str)
            if len(args) >= 3:
                v1 = _parse_single_id(args[1])
                v2 = _parse_single_id(args[2])
                if v1 is not None and v2 is not None:
                    edge_curves[eid] = (v1, v2)
        elif etype == "ORIENTED_EDGE":
            args = _split_top_level_args(args_str)
            if len(args) >= 5:
                ec_id = _parse_single_id(args[3])
                orient = args[4].strip().upper() != ".F."
                if ec_id is not None:
                    oriented_edges[eid] = (ec_id, orient)
        elif etype == "EDGE_LOOP":
            edge_loops[eid] = _parse_id_list(args_str)
        elif etype in ("FACE_OUTER_BOUND", "FACE_BOUND"):
            args = _split_top_level_args(args_str)
            if len(args) >= 2:
                loop_id = _parse_single_id(args[1])
                if loop_id is not None:
                    face_bounds[eid] = loop_id
        elif etype == "ADVANCED_FACE":
            args = _split_top_level_args(args_str)
            if len(args) >= 2:
                b_ids = _parse_id_list(args[1])
                if b_ids:
                    advanced_faces[eid] = b_ids
        elif etype == "CLOSED_SHELL":
            closed_shells[eid] = _parse_id_list(args_str)
        elif etype == "MANIFOLD_SOLID_BREP":
            sh_id = _parse_single_id(args_str)
            if sh_id is not None:
                solid_breps.append(sh_id)

    # Zbieramy ID ścian: z MANIFOLD_SOLID_BREP -> CLOSED_SHELL, lub fallback ze wszystkich ADVANCED_FACE
    target_face_ids: list[int] = []
    if solid_breps:
        for sh_id in solid_breps:
            target_face_ids.extend(closed_shells.get(sh_id, []))
    if not target_face_ids:
        target_face_ids = list(advanced_faces.keys())

    yaw_rad = math.radians(float(yaw_deg))
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    ox, oy, oz = (float(offset[0]), float(offset[1]), float(offset[2]))

    def _transform_pt(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        sx = pt[0] * unit_scale
        sy = pt[1] * unit_scale
        sz = pt[2] * unit_scale
        rx = sx * cos_y - sy * sin_y + ox
        ry = sx * sin_y + sy * cos_y + oy
        rz = sz + oz
        return (round(rx, 4), round(ry, 4), round(rz, 4))

    raw_polygons: list[list[tuple[float, float, float]]] = []
    for fid in target_face_ids:
        bound_ids = advanced_faces.get(fid)
        if not bound_ids:
            continue
        # Preferujemy FACE_OUTER_BOUND jeśli istnieje, w przeciwnym razie pierwszy dostępny bound
        chosen_bound = bound_ids[0]
        for bid in bound_ids:
            if bid in entities and entities[bid][0] == "FACE_OUTER_BOUND":
                chosen_bound = bid
                break
        loop_id = face_bounds.get(chosen_bound)
        if loop_id is None:
            continue
        oe_ids = edge_loops.get(loop_id, [])
        if not oe_ids:
            continue

        poly_pts: list[tuple[float, float, float]] = []
        for oe_id in oe_ids:
            oe = oriented_edges.get(oe_id)
            if oe is None:
                continue
            ec_id, orient = oe
            ec = edge_curves.get(ec_id)
            if ec is None:
                continue
            v_start = ec[0] if orient else ec[1]
            cp_id = vertex_pts.get(v_start)
            if cp_id is None:
                continue
            pt = cartesian_pts.get(cp_id)
            if pt is None:
                continue
            t_pt = _transform_pt(pt)
            if not poly_pts or poly_pts[-1] != t_pt:
                poly_pts.append(t_pt)

        if len(poly_pts) >= 2 and poly_pts[0] == poly_pts[-1]:
            poly_pts.pop()
        if len(poly_pts) >= 3:
            raw_polygons.append(poly_pts)

    if not raw_polygons:
        raise ValueError(f"Nie znaleziono żadnych wielokątnych ścian 3D w pliku STEP: {step_path}")

    if cull_internal_faces:
        key_counts = Counter(tuple(sorted(poly)) for poly in raw_polygons)
        polygons = [poly for poly in raw_polygons if key_counts[tuple(sorted(poly))] != 2]
        if not polygons:
            polygons = raw_polygons
    else:
        polygons = raw_polygons

    vert_index: dict[tuple[float, float, float], int] = {}
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    normals: list[list[float]] = []

    for poly in polygons:
        face_indices: list[int] = []
        for pt in poly:
            idx = vert_index.get(pt)
            if idx is None:
                idx = len(vertices)
                vert_index[pt] = idx
                vertices.append([pt[0], pt[1], pt[2]])
            face_indices.append(idx)
        faces.append(face_indices)
        normals.append(_newell_normal(poly))

    arr = np.asarray(vertices, dtype=float)
    bmin = [round(float(v), 4) for v in arr.min(axis=0)]
    bmax = [round(float(v), 4) for v in arr.max(axis=0)]

    return {
        "name": course_name,
        "source": step_path.name,
        "unitScale": unit_scale,
        "offset": [round(ox, 4), round(oy, 4), round(oz, 4)],
        "yawDeg": round(float(yaw_deg), 3),
        "solidCount": len(solid_breps) if solid_breps else 1,
        "faceCount": len(faces),
        "bounds": {"min": bmin, "max": bmax},
        "vertices": vertices,
        "faces": faces,
        "normals": normals,
    }
