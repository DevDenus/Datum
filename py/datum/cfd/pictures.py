"""Срез XY и стрелки в окне из тех же ячеек, что и измерения."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from datum.io.glb import mesh_to_glb
from datum.viz.section import BACKGROUND, DIM, TEXT, _font
from .domain import Domain

NAME = "CFD · воздух"
PALETTE = np.array([[25, 44, 75], [26, 91, 145], [16, 156, 169], [114, 198, 155],
                    [246, 209, 99], [242, 122, 64], [203, 54, 60]])


def _colors(t: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t, np.linspace(0, 1, len(col)), col)
                     for col in PALETTE.T], axis=-1).astype(np.uint8)


def section(d: Domain, velocity: np.ndarray, pressure: np.ndarray, layer: int,
            field: str) -> tuple[bytes, bytes, dict]:
    """Цвет — модуль трёхмерной скорости или давление. Стрелки — направление в XY."""
    mask = d.air[:, :, layer]
    nx, ny = mask.shape
    if not mask.any():
        raise ValueError("На этом срезе нет воздуха")
    rows = np.nonzero(d.air)[2] == layer
    values = pressure if field == "pressure" else np.linalg.norm(velocity, axis=1)
    lo = float(values.min()) if field == "pressure" else 0.0
    hi = float(values.max())
    color = _colors((values[rows] - lo) / max(hi - lo, 1e-15))
    rgb = np.full((nx, ny, 3), (65, 72, 86), dtype=np.uint8)
    rgb[mask] = color
    scale = min(1050/nx, 620/ny)
    w, h = max(1, round(nx*scale)), max(1, round(ny*scale))
    left, top = 60 + (1050-w)//2, 128
    z = d.origin[2] + (layer + 0.5)*d.step
    image = Image.new("RGB", (1320, max(84, h) + 248), BACKGROUND)
    image.paste(Image.fromarray(rgb[:, ::-1].transpose(1, 0, 2)).resize(
        (w, h), Image.Resampling.NEAREST), (left, top))
    draw = ImageDraw.Draw(image)
    label = "Давление относительно выхода" if field == "pressure" else "Скорость воздуха"
    unit = "Па" if field == "pressure" else "м/с"
    draw.text((54, 24), label, font=_font(34), fill="white")
    flow_label = "своб. расход" if d.fan_pa is not None else "задано"
    draw.text((56, 76), f"Срез XY    /    Z = {z:g} мм    /    шаг {d.step:g} мм    /    "
              f"{flow_label} {d.flow:g} м³/ч    /    {d.model}", font=_font(21), fill=TEXT)
    draw.text((1260, 40), "DATUM   /   CFD", font=_font(20), fill=(109, 211, 199), anchor="ra")
    bar_h = max(84, h)
    bar = _colors(np.linspace(1, 0, bar_h)[:, None])
    image.paste(Image.fromarray(bar).resize((20, bar_h)), (1140, top))
    for f in np.linspace(0, 1, 5):
        draw.text((1174, top+f*bar_h), f"{hi-f*(hi-lo):.4g}", fill=TEXT, font=_font(17), anchor="lm")
    draw.text((1140, top-32), unit, font=_font(18), fill=TEXT)
    draw.text((56, top+bar_h+23), "X →     Y ↑      Стрелки показывают направление потока в плоскости среза.",
              fill=TEXT, font=_font(20))
    draw.text((56, top+bar_h+63), "Серый — материал корпуса.   Цветовая шкала общая для всего объёма.",
              fill=DIM, font=_font(18))

    # Квадраты с цветом в вершинах. Стрелка чуть выше плоскости, чтобы не мерцала.
    cells = np.argwhere(mask)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    squares = (cells[:, None, :] + corners).reshape(-1, 2)
    vertices = np.column_stack((squares, np.full(len(squares), layer + 0.5)))
    triangles = (np.arange(len(cells))[:, None, None] * 4 +
                 np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
    stride = max(1, round(34/scale))
    unit_arrow = np.array([[-0.40, -0.045], [0.08, -0.045], [0.08, -0.16], [0.43, 0],
                           [0.08, 0.16], [0.08, 0.045], [-0.40, 0.045]])
    arrows = []
    samples = (cells % stride == stride//2).all(axis=1)
    for (x, y), vec in zip(cells[samples], velocity[rows, :2][samples]):
        speed = float(np.linalg.norm(vec))
        if speed < d.speed * 0.01:
            continue
        a, b = vec / speed
        points = unit_arrow @ np.array([[a, b], [-b, a]]) * stride + [x+0.5, y+0.5]
        if (points.min(axis=0) < 0).any() or (points.max(axis=0) >= [nx, ny]).any():
            continue
        shaft = np.linspace(points[0], points[3], 2*stride + 1)
        if not mask[tuple(np.vstack((points, shaft)).astype(int).T)].all():
            continue
        draw.polygon([tuple(p) for p in (points * [w/nx, -h/ny] + [left, top+h])],
                     fill="white", outline=(18, 30, 43))
        arrows.append(points)
    colors = color.repeat(4, axis=0)
    if arrows:
        pts = np.vstack(arrows)
        idx = len(vertices) + np.arange(len(arrows))[:, None, None] * 7
        triangles = np.vstack((triangles, (idx + [[0, 1, 5], [0, 5, 6], [2, 3, 4]]).reshape(-1, 3)))
        vertices = np.vstack((vertices, np.column_stack((pts, np.full(len(pts), layer + 0.53)))))
        colors = np.vstack((colors, np.full((len(pts), 3), 255)))
    vertices = d.origin + vertices*d.step
    blob = mesh_to_glb(vertices, triangles, name=NAME, vertex_colors=colors)
    png = BytesIO()
    image.save(png, "PNG")
    return png.getvalue(), blob, dict(tris=len(triangles), verts=len(vertices),
                                     cfd_legend=[f"{lo:.3g}", f"{hi:.3g} {unit}", f"Z = {z:g} мм"],
                                     bbox=[*vertices.min(axis=0), *vertices.max(axis=0)])
