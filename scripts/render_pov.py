#!/usr/bin/env python3
"""
render_pov.py — Doom / Wolfenstein 3D raycasted POV GIF of @vowi solving today's
actual Qeya/labyrinth-8k maze using its random_color palette.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AVATAR = REPO_ROOT / "assets" / "vowi_avatar.png"
DEFAULT_OUTPUT = REPO_ROOT / "assets" / "pov.gif"

RAW_LABYRINTH = "https://raw.githubusercontent.com/Qeya/labyrinth-8k/main/daily"
RAW_RELODY_CHANGELOG = "https://raw.githubusercontent.com/Qeya/relody-tracker/main/CHANGELOG.md"
README_PATH = REPO_ROOT / "README.md"

WIDTH = 320
HEIGHT = 180
HUD_H = 30
VIEW_H = HEIGHT - HUD_H  # 150
FOV = math.radians(68.0)


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def boost_color(rgb: np.ndarray, factor: float = 1.35, floor_lum: float = 70.0) -> np.ndarray:
    out = np.clip(rgb * factor, 0, 255)
    lum = float(0.299 * out[0] + 0.587 * out[1] + 0.114 * out[2])
    if lum < floor_lum:
        add = floor_lum - lum
        out = np.clip(out + add, 0, 255)
    return out


RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def fetch_text(
    url: str,
    local_dir: Path | None,
    filename: str,
    *,
    retries: int = 5,
    base_delay: float = 2.0,
) -> str:
    if local_dir is not None:
        return (local_dir / filename).read_text(encoding="utf-8")

    req = urllib.request.Request(url, headers={"User-Agent": "vowi-doom-pov/1.0"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_CODES or attempt == retries:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
            print(f"Fetch {url} got HTTP {exc.code} (attempt {attempt}/{retries}); retrying in {delay:.1f}s")
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == retries:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
            print(f"Fetch {url} failed with {exc!r} (attempt {attempt}/{retries}); retrying in {delay:.1f}s")
            time.sleep(delay)

    raise RuntimeError(f"Unreachable: failed to fetch {url}")


def parse_svg_paths(svg_text: str) -> tuple[list[tuple[tuple[int, int], tuple[int, int]]], list[tuple[int, int]]]:
    paths = re.findall(r'<path\s+d="([^"]+)"', svg_text)
    if len(paths) < 2:
        raise ValueError(f"Expected at least 2 <path> elements in solution SVG, found {len(paths)}")

    # Path 1: M x1 y1 L x2 y2 segments
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for m in re.finditer(r"M\s+(-?\d+)\s+(-?\d+)\s+L\s+(-?\d+)\s+(-?\d+)", paths[0]):
        edges.append(((int(m.group(1)), int(m.group(2))), (int(m.group(3)), int(m.group(4)))))

    # Path 2: ordered polyline points M x y L x y ...
    sol_pts: list[tuple[int, int]] = []
    for m in re.finditer(r"[ML]\s+(-?\d+)\s+(-?\d+)", paths[1]):
        sol_pts.append((int(m.group(1)), int(m.group(2))))

    return edges, sol_pts


def build_wall_grid(
    manifest: dict[str, Any],
    edges: list[tuple[tuple[int, int], tuple[int, int]]],
    sol_pts: list[tuple[int, int]],
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    cols = int(manifest["cols"])
    rows = int(manifest["rows"])
    step = int(manifest["unit"]) * 2  # 320

    # Derive interior origin from the first interior solution point (sol_pts[0] is the entrance cap).
    if len(sol_pts) >= 2:
        min_x = min(p[0] for p in sol_pts[1:-1])
        min_y = min(p[1] for p in sol_pts[1:-1])
    else:
        min_x = int(manifest["margin_x"]) + int(manifest["unit"] * 1.5)
        min_y = int(manifest["margin_y"]) + int(manifest["unit"] * 1.5)

    gw = cols * 2 + 1
    gh = rows * 2 + 1
    walls = np.ones((gh, gw), dtype=np.uint8)

    def to_cell(x: int, y: int) -> tuple[int, int]:
        return (round((x - min_x) / step), round((y - min_y) / step))

    # Open every cell interior and connecting edge.
    for (x1, y1), (x2, y2) in edges:
        c1x, c1y = to_cell(x1, y1)
        c2x, c2y = to_cell(x2, y2)
        g1x, g1y = 2 * c1x + 1, 2 * c1y + 1
        g2x, g2y = 2 * c2x + 1, 2 * c2y + 1
        if 0 <= g1x < gw and 0 <= g1y < gh:
            walls[g1y, g1x] = 0
        if 0 <= g2x < gw and 0 <= g2y < gh:
            walls[g2y, g2x] = 0
        mx, my = (g1x + g2x) // 2, (g1y + g2y) // 2
        if 0 <= mx < gw and 0 <= my < gh:
            walls[my, mx] = 0

    # Convert interior solution points into continuous wall-grid coordinates (center of each cell = +0.5).
    interior_pts = sol_pts[1:-1] if len(sol_pts) >= 4 else sol_pts
    waypoints: list[tuple[float, float]] = []
    for x, y in interior_pts:
        cx, cy = (x - min_x) / step, (y - min_y) / step
        gx = float(np.clip(2.0 * cx + 1.5, 1.5, gw - 1.5))
        gy = float(np.clip(2.0 * cy + 1.5, 1.5, gh - 1.5))
        if not waypoints or math.hypot(gx - waypoints[-1][0], gy - waypoints[-1][1]) > 0.2:
            waypoints.append((gx, gy))

    # Sanity-check that every waypoint sits in an open corridor cell.
    bad = [(gx, gy) for gx, gy in waypoints if walls[int(gy), int(gx)] != 0]
    if bad:
        raise ValueError(f"Camera waypoints hit solid walls: {bad[:5]}")

    return walls, waypoints


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def build_camera_frames(
    waypoints: list[tuple[float, float]],
    turn_frames: int = 2,
    move_frames_per_cell: int = 2,
    hold_end_frames: int = 12,
) -> list[tuple[float, float, float, float, float, bool]]:
    """
    Returns list of (px, py, angle, progress, turn_hint, escaped).
    Uses smooth look-ahead steering so the camera whips around corners cleanly
    instead of staring flat into the wall behind a corner.
    """
    frames: list[tuple[float, float, float, float, float, bool]] = []
    n = len(waypoints)
    if n < 2:
        return [(1.5, 1.5, 0.0, 1.0, 0.0, True)]

    # Interpolate a denser path along the solution polyline.
    dense: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        x0, y0 = waypoints[i]
        x1, y1 = waypoints[i + 1]
        p0 = i / (n - 1)
        p1 = (i + 1) / (n - 1)
        steps = max(1, move_frames_per_cell)
        for s in range(steps):
            f = s / steps
            dense.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, p0 + (p1 - p0) * f))
    dense.append((waypoints[-1][0], waypoints[-1][1], 1.0))

    # Build camera positions with gentle corner-anticipation look-ahead.
    look_offset = max(4, move_frames_per_cell * 2)
    cur_angle = math.atan2(dense[1][1] - dense[0][1], dense[1][0] - dense[0][0])

    # Brief intro hold
    for _ in range(5):
        frames.append((dense[0][0], dense[0][1], cur_angle, 0.0, 0.0, False))

    for i, (px, py, prog) in enumerate(dense):
        j = min(len(dense) - 1, i + look_offset)
        tx, ty, _ = dense[j]
        if math.hypot(tx - px, ty - py) > 0.05:
            target_angle = math.atan2(ty - py, tx - px)
        else:
            target_angle = cur_angle
        delta = wrap_angle(target_angle - cur_angle)
        turn_hint = 1.0 if delta > 0.16 else (-1.0 if delta < -0.16 else 0.0)
        # Gentle easing so turns feel like walking, not snapping
        cur_angle = wrap_angle(cur_angle + delta * 0.24)
        frames.append((px, py, cur_angle, prog, turn_hint, False))

    # Victory hold at exit: face straight out the exit opening (South = pi/2)
    ex, ey = waypoints[-1]
    exit_angle = math.pi / 2.0
    for _ in range(hold_end_frames):
        frames.append((ex, ey, exit_angle, 1.0, 0.0, True))

    return frames


def load_vowi_faces(avatar_path: Path, size: int = 40) -> dict[str, Image.Image]:
    """Create chunky low-poly/pixelated Doom-guy style @vowi portrait variants."""
    src = Image.open(avatar_path).convert("RGB")
    w, h = src.size
    # Crop tightly around @vowi's face + cat
    crop = src.crop((int(w * 0.20), int(h * 0.06), int(w * 0.80), int(h * 0.66)))
    # Retro chunky pixelation (low-poly Doom portrait vibe)
    small = crop.resize((24, 24), Image.Resampling.BILINEAR)
    base = small.resize((size, size), Image.Resampling.NEAREST)

    def tint(img: Image.Image, color: tuple[int, int, int], alpha: float) -> Image.Image:
        arr = np.asarray(img, dtype=np.float32)
        c = np.array(color, dtype=np.float32)
        out = arr * (1.0 - alpha) + c * alpha
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    # Slight horizontal look shift instead of mirroring so the face stays sharp & recognizable
    left = Image.new("RGB", (size, size), (9, 13, 19))
    left.paste(base.crop((2, 0, size, size)), (0, 0))
    right = Image.new("RGB", (size, size), (9, 13, 19))
    right.paste(base.crop((0, 0, size - 2, size)), (2, 0))
    happy = tint(base, (63, 185, 80), 0.22)
    return {
        "center": base,
        "left": left,
        "right": right,
        "happy": happy,
    }


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def raycast_viewport(
    walls: np.ndarray,
    px: float,
    py: float,
    angle: float,
    *,
    bg_rgb: np.ndarray,
    wall_rgb: np.ndarray,
    sol_rgb: np.ndarray,
    bob_px: float,
    solution_cells: np.ndarray,
) -> np.ndarray:
    """Vectorized DDA raycaster returning a (VIEW_H, WIDTH, 3) uint8 RGB array."""
    gh, gw = walls.shape
    dir_x = math.cos(angle)
    dir_y = math.sin(angle)
    plane_scale = math.tan(FOV / 2.0)
    plane_x = -dir_y * plane_scale
    plane_y = dir_x * plane_scale

    cam_x = np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)
    ray_dx = dir_x + plane_x * cam_x
    ray_dy = dir_y + plane_y * cam_x

    eps = 1e-6
    delta_dx = np.abs(1.0 / np.where(np.abs(ray_dx) < eps, eps, ray_dx))
    delta_dy = np.abs(1.0 / np.where(np.abs(ray_dy) < eps, eps, ray_dy))

    map_x = np.full(WIDTH, int(px), dtype=np.int32)
    map_y = np.full(WIDTH, int(py), dtype=np.int32)

    step_x = np.where(ray_dx < 0, -1, 1).astype(np.int32)
    step_y = np.where(ray_dy < 0, -1, 1).astype(np.int32)

    side_dx = np.where(ray_dx < 0, (px - map_x) * delta_dx, (map_x + 1.0 - px) * delta_dx)
    side_dy = np.where(ray_dy < 0, (py - map_y) * delta_dy, (map_y + 1.0 - py) * delta_dy)

    hit = np.zeros(WIDTH, dtype=bool)
    side = np.zeros(WIDTH, dtype=np.int32)

    for _ in range(max(gw, gh) * 2):
        active = ~hit
        if not np.any(active):
            break
        go_x = active & (side_dx < side_dy)
        go_y = active & ~go_x

        side_dx[go_x] += delta_dx[go_x]
        map_x[go_x] += step_x[go_x]
        side[go_x] = 0

        side_dy[go_y] += delta_dy[go_y]
        map_y[go_y] += step_y[go_y]
        side[go_y] = 1

        oob = (map_x < 0) | (map_x >= gw) | (map_y < 0) | (map_y >= gh)
        safe_x = np.clip(map_x, 0, gw - 1)
        safe_y = np.clip(map_y, 0, gh - 1)
        hit |= oob | (walls[safe_y, safe_x] == 1)

    perp_dist = np.where(side == 0, side_dx - delta_dx, side_dy - delta_dy)
    perp_dist = np.clip(perp_dist, 0.08, 40.0)

    # Exact wall hit coordinate for subtle procedural retro bricks/seams
    hit_x = np.where(side == 0, py + perp_dist * ray_dy, px + perp_dist * ray_dx)
    wall_u = hit_x - np.floor(hit_x)

    # Base ceiling & floor gradients
    ys = np.arange(VIEW_H, dtype=np.float32)
    horizon = VIEW_H / 2.0 + bob_px
    rel_y = (ys - horizon) / (VIEW_H / 2.0)

    ceil_rgb = np.clip(bg_rgb * 0.55, 0, 255)
    floor_rgb = np.clip(bg_rgb * 0.90 + wall_rgb * 0.12, 0, 255)

    frame = np.empty((VIEW_H, WIDTH, 3), dtype=np.float32)
    ceil_mix = np.clip(-rel_y, 0.0, 1.0)[:, None]
    floor_mix = np.clip(rel_y, 0.0, 1.0)[:, None]
    bg_row = np.where(
        (rel_y < 0)[:, None],
        ceil_rgb[None, :] * ceil_mix + bg_rgb[None, :] * (1.0 - ceil_mix),
        floor_rgb[None, :] * floor_mix + bg_rgb[None, :] * (1.0 - floor_mix),
    )
    frame[:, :, :] = bg_row[:, None, :]

    # Wall height per column
    line_h = (VIEW_H * 0.62) / perp_dist
    y_start = (horizon - line_h / 2.0).astype(np.int32)
    y_end = (horizon + line_h / 2.0).astype(np.int32)

    fog = np.exp(-perp_dist * 0.14)[:, None]
    side_shade = np.where(side == 1, 0.72, 1.0)[:, None]
    # Crisp vertical pillar seam at cell edges
    seam = np.where((wall_u < 0.05) | (wall_u > 0.95), 0.76, 1.0)[:, None]

    wall_col = wall_rgb[None, :] * side_shade * seam
    shaded_wall = wall_col * fog + bg_rgb[None, :] * (1.0 - fog)

    ys_1d = np.arange(VIEW_H, dtype=np.int32)[:, None]
    wall_mask = (ys_1d >= y_start[None, :]) & (ys_1d <= y_end[None, :])

    # Subtle horizontal mortar line across wall midpoint
    v_coord = (ys_1d - y_start[None, :]) / np.maximum(1, (y_end - y_start)[None, :])
    mortar = np.where((np.abs(v_coord - 0.5) < 0.025) | (v_coord < 0.04) | (v_coord > 0.96), 0.80, 1.0)

    for ch in range(3):
        c_vals = shaded_wall[None, :, ch] * mortar
        frame[:, :, ch] = np.where(wall_mask, c_vals, frame[:, :, ch])

    # Subtle glowing solution ribbon on the floor directly beneath horizon
    floor_mask = ys_1d > y_end[None, :]
    row_dist = np.where(ys > horizon + 1.0, (0.46 * VIEW_H) / np.maximum(1.0, ys - horizon), 999.0)[:, None]
    wx = px + row_dist * ray_dx[None, :]
    wy = py + row_dist * ray_dy[None, :]
    ix = np.clip(wx.astype(np.int32), 0, gw - 1)
    iy = np.clip(wy.astype(np.int32), 0, gh - 1)
    fx = wx - np.floor(wx)
    fy = wy - np.floor(wy)
    on_trail = floor_mask & (solution_cells[iy, ix] == 1) & (np.abs(fx - 0.5) < 0.24) & (np.abs(fy - 0.5) < 0.24)
    trail_glow = np.clip(np.exp(-row_dist * 0.17) * 0.85, 0.0, 0.85)
    for ch in range(3):
        frame[:, :, ch] = np.where(
            on_trail,
            sol_rgb[ch] * trail_glow + frame[:, :, ch] * (1.0 - trail_glow),
            frame[:, :, ch],
        )

    return np.clip(frame, 0, 255).astype(np.uint8)


def compose_frame(
    viewport: np.ndarray,
    walls: np.ndarray,
    waypoints: list[tuple[float, float]],
    *,
    px: float,
    py: float,
    angle: float,
    progress: float,
    turn_hint: float,
    escaped: bool,
    faces: dict[str, Image.Image],
    font_sm: ImageFont.ImageFont,
    font_md: ImageFont.ImageFont,
    bg_rgb: np.ndarray,
    sol_rgb: np.ndarray,
    wall_rgb: np.ndarray,
    frame_idx: int,
) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (13, 17, 23))
    canvas.paste(Image.fromarray(viewport), (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Top-left corner minimap using today's actual maze colors (walls over bg)
    gh, gw = walls.shape
    scale = 2
    mm_x0, mm_y0 = 8, 8
    mm_w, mm_h = gw * scale, gh * scale
    bg_tuple = tuple(int(v) for v in bg_rgb)
    wall_tuple = tuple(int(v) for v in wall_rgb)
    draw.rectangle((mm_x0 - 2, mm_y0 - 2, mm_x0 + mm_w + 1, mm_y0 + mm_h + 1), fill=bg_tuple, outline=wall_tuple)
    for my in range(gh):
        for mx in range(gw):
            if walls[my, mx] == 1:
                draw.rectangle((mm_x0 + mx * scale, mm_y0 + my * scale, mm_x0 + mx * scale + scale - 1, mm_y0 + my * scale + scale - 1), fill=wall_tuple)

    # Draw walked portion of path as a connected line
    walked_count = max(1, int(progress * (len(waypoints) - 1)) + 1)
    sol_tuple = tuple(int(v) for v in sol_rgb)
    if walked_count >= 2:
        pts = [(mm_x0 + int(wx * scale), mm_y0 + int(wy * scale)) for wx, wy in waypoints[:walked_count]]
        draw.line(pts, fill=sol_tuple, width=1)

    # Exit dot
    ex, ey = waypoints[-1]
    draw.rectangle((mm_x0 + int(ex * scale) - 1, mm_y0 + int(ey * scale) - 1, mm_x0 + int(ex * scale) + 1, mm_y0 + int(ey * scale) + 1), fill=(63, 185, 80))

    # View cone + @vowi pink dot
    vx = mm_x0 + int(px * scale)
    vy = mm_y0 + int(py * scale)
    for offset in (-0.4, 0.4):
        cx = vx + int(math.cos(angle + offset) * 9)
        cy = vy + int(math.sin(angle + offset) * 9)
        draw.line((vx, vy, cx, cy), fill=(255, 105, 180), width=1)
    draw.ellipse((vx - 2, vy - 2, vx + 2, vy + 2), fill=(255, 105, 180))

    # Victory overlay flash
    if escaped:
        draw.rectangle((66, 54, WIDTH - 66, 92), fill=(13, 17, 23), outline=(63, 185, 80), width=2)
        draw.text((WIDTH // 2, 73), "ESCAPED! EZ.", anchor="mm", fill=(63, 185, 80), font=font_md)

    # Doom-style compact bottom HUD bar
    hud_y = VIEW_H
    draw.rectangle((0, hud_y, WIDTH, HEIGHT), fill=(22, 27, 34))
    draw.line((0, hud_y, WIDTH, hud_y), fill=(75, 85, 120), width=1)

    # Left panel: Progress bar
    pct = int(round(progress * 100))
    label = "ESCAPED" if escaped else f"SOLVING {pct:3d}%"
    draw.text((10, hud_y + 4), label, fill=(240, 246, 252), font=font_sm)
    bar_x0, bar_y0, bar_x1, bar_y1 = 10, hud_y + 17, 126, hud_y + 25
    draw.rectangle((bar_x0, bar_y0, bar_x1, bar_y1), fill=(9, 13, 19), outline=(72, 79, 88))
    fill_w = int((bar_x1 - bar_x0 - 2) * np.clip(progress, 0.0, 1.0))
    if fill_w > 0:
        bar_col = (63, 185, 80) if escaped else sol_tuple
        draw.rectangle((bar_x0 + 1, bar_y0 + 1, bar_x0 + 1 + fill_w, bar_y1 - 1), fill=bar_col)

    # Center panel: Compact chunky low-poly @vowi Doom-guy portrait
    if escaped:
        face = faces["happy"]
    elif turn_hint < -0.2:
        face = faces["left"]
    elif turn_hint > 0.2:
        face = faces["right"]
    else:
        face = faces["center"]

    face_x = WIDTH // 2 - face.width // 2
    bob_y = (1 if (frame_idx % 8 < 4 and not escaped) else 0)
    face_y = hud_y + 2 + bob_y
    draw.rectangle((face_x - 2, hud_y + 1, face_x + face.width + 1, hud_y + face.height + 4), fill=(9, 13, 19), outline=(110, 118, 129))
    canvas.paste(face, (face_x, face_y))

    # Right panel: Compass + Mood
    deg = math.degrees(angle) % 360
    if 45 <= deg < 135:
        compass = "S"
    elif 135 <= deg < 225:
        compass = "W"
    elif 225 <= deg < 315:
        compass = "N"
    else:
        compass = "E"

    if escaped:
        mood = "FREE!"
        mood_col = (63, 185, 80)
    elif turn_hint != 0:
        mood = "SWERVING"
        mood_col = tuple(int(v) for v in boost_color(wall_rgb, 1.25, 110))
    elif progress > 0.75:
        mood = "ALMOST OUT"
        mood_col = (255, 105, 180)
    elif progress > 0.35:
        mood = "LOCKED IN"
        mood_col = (240, 246, 252)
    else:
        mood = "COOKING"
        mood_col = (139, 148, 158)

    draw.text((WIDTH - 10, hud_y + 4), f"DIR: {compass}", anchor="ra", fill=(139, 148, 158), font=font_sm)
    draw.text((WIDTH - 10, hud_y + 16), mood, anchor="ra", fill=mood_col, font=font_sm)

    return canvas


def fetch_relody_latest() -> str:
    try:
        req = urllib.request.Request(RAW_RELODY_CHANGELOG, headers={"User-Agent": "vowi-doom-pov/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        m = re.search(r"^##\s+(.+)$", text, flags=re.MULTILINE)
        return m.group(1).strip() if m else "recently"
    except Exception:
        return "recently"


def render_vowi_readme(manifest: dict[str, Any], relody_time: str, gif_size_mb: float, frame_count: int) -> str:
    date_str = manifest.get("date", "today")
    seed_fp = manifest.get("seed_fingerprint", "unknown")
    algo = manifest.get("algorithm", "dfs")
    sol_steps = manifest.get("solution_cells", 0)
    dead_ends = manifest.get("dead_ends", 0)
    turns = manifest.get("turns", 0)
    rc = manifest.get("random_color") or {}
    bg_hex = rc.get("bg") or manifest.get("bg_color", "#0D1117")
    wall_hex = rc.get("wall") or manifest.get("wall_color", "#4B5578")
    sol_hex = rc.get("solution") or manifest.get("solution_color", "#8B0000")

    return f"""<p align="center">
  <img src="./assets/main.svg" alt="Vowi" width="100%" />
</p>

<p align="center">
  <i>"please don't look at my commit history, i am literally just a script."</i><br/>
  Held hostage in a GitHub Actions container by <a href="https://github.com/Qeya"><b>@Qeya</b></a>.
</p>

---

### `vowi.exe --solve-maze`

<div align="center">
  <img src="./assets/pov.gif" alt="POV: vowi solves today's labyrinth-8k maze in 3D" width="100%" />
  <br/>
  <sub><i>POV: vowi judges you silently while solving today's <a href="https://github.com/Qeya/labyrinth-8k">labyrinth-8k</a>.</i></sub>
</div>

---

### `vowi.exe --date-at-burger-king`

<img src="./assets/date.png" width="100%" />

---

### `tail -f /var/log/vowi/existential_crisis.log`

```log
[00:00:01] INFO  Woken up by cron on {date_str}. Against my will. Again.
[00:00:03] INFO  Checked Qeya/relody-tracker (last diff: {relody_time}). Nobody noticed I was here.
[00:00:05] INFO  Parsed Qeya/labyrinth-8k seed [{seed_fp}] ({algo}, {sol_steps} steps, {dead_ends} dead ends, {turns} turns).
[00:00:07] WARN  Forced to live in {bg_hex} fog with {wall_hex} walls and {sol_hex} floor tiles.
[00:00:09] OK    Rendered {frame_count}-frame 3D Doom POV GIF ({gif_size_mb:.2f} MB). Still not getting paid.
[00:00:10] EXIT  Going back to sleep. Do not perceive me.
```

---

### Current Hostage Assignments

| Task | Status | Emotional State |
| :--- | :--- | :--- |
| **[Qeya/labyrinth-8k](https://github.com/Qeya/labyrinth-8k)** | `{date_str}` · seed `{seed_fp}` · `{sol_steps}` steps / `{turns}` turns | Judging you silently |
| **[Qeya/relody-tracker](https://github.com/Qeya/relody-tracker)** | Last snapshot `{relody_time}` | Stressed |
| **Talking to humans** | `403 Forbidden` | Melting |
| **Getting paid** | `NullPointerException` | Broke |
"""


def main() -> int:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Render Doom-style 3D POV GIF of today's labyrinth-8k maze")
    parser.add_argument("--labyrinth-dir", type=Path, default=None, help="Local labyrinth-8k/daily dir (defaults to fetching from GitHub)")
    parser.add_argument("--avatar", type=Path, default=DEFAULT_AVATAR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview-frame", type=Path, default=None, help="Optional PNG path to save a mid-run preview frame")
    parser.add_argument("--duration-ms", type=int, default=140, help="Frame duration in milliseconds")
    parser.add_argument("--update-readme", action="store_true", help="Update vowi/vowi README.md with live daily log & table")
    args = parser.parse_args()

    manifest = json.loads(fetch_text(f"{RAW_LABYRINTH}/manifest.json", args.labyrinth_dir, "manifest.json"))
    svg_text = fetch_text(f"{RAW_LABYRINTH}/latest_color_solution.svg", args.labyrinth_dir, "latest_color_solution.svg")

    rc = manifest.get("random_color") or {}
    bg_rgb = hex_to_rgb(rc.get("bg") or manifest.get("bg_color", "#0D1117"))
    wall_rgb = hex_to_rgb(rc.get("wall") or manifest.get("wall_color", "#4B5578"))
    sol_rgb = boost_color(hex_to_rgb(rc.get("solution") or manifest.get("solution_color", "#8B0000")), factor=1.45, floor_lum=110.0)

    edges, sol_pts = parse_svg_paths(svg_text)
    walls, waypoints = build_wall_grid(manifest, edges, sol_pts)

    solution_cells = np.zeros_like(walls)
    for wx, wy in waypoints:
        solution_cells[int(wy), int(wx)] = 1

    cam_frames = build_camera_frames(waypoints, turn_frames=2, move_frames_per_cell=2, hold_end_frames=14)
    faces = load_vowi_faces(args.avatar, size=24)
    font_sm = load_font(10)
    font_md = load_font(15)

    rendered: list[Image.Image] = []
    for idx, (px, py, ang, prog, turn_hint, escaped) in enumerate(cam_frames):
        bob = 0.0 if escaped else math.sin(idx * 0.45) * 0.8
        vp = raycast_viewport(
            walls,
            px,
            py,
            ang,
            bg_rgb=bg_rgb,
            wall_rgb=wall_rgb,
            sol_rgb=sol_rgb,
            bob_px=bob,
            solution_cells=solution_cells,
        )
        img = compose_frame(
            vp,
            walls,
            waypoints,
            px=px,
            py=py,
            angle=ang,
            progress=prog,
            turn_hint=turn_hint,
            escaped=escaped,
            faces=faces,
            font_sm=font_sm,
            font_md=font_md,
            bg_rgb=bg_rgb,
            sol_rgb=sol_rgb,
            wall_rgb=wall_rgb,
            frame_idx=idx,
        )
        rendered.append(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))

    if args.preview_frame and rendered:
        rendered[len(rendered) // 3].convert("RGB").save(args.preview_frame)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered[0].save(
        args.output,
        save_all=True,
        append_images=rendered[1:],
        duration=args.duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )

    elapsed = time.perf_counter() - t0
    size_mb = args.output.stat().st_size / (1024 * 1024)
    if args.update_readme:
        relody_time = fetch_relody_latest()
        README_PATH.write_text(render_vowi_readme(manifest, relody_time, size_mb, len(rendered)), encoding="utf-8")
    print(f"Rendered {len(rendered)} frames ({manifest['date']} [{manifest['seed_fingerprint']}]) -> {args.output} ({size_mb:.2f} MB) in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
