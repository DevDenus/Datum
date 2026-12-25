"""Сечения произвольной ориентации и границы расчётной сетки."""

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


def _polygons(mesh, normal, offset):
    """Пересечение реальных рёбер polyMesh с плоскостью, по многоугольнику на ячейку."""
    dist = mesh.points @ normal - offset
    dist[abs(dist) < 1e-7] = 0
    a = mesh.nodes
    b = np.roll(a, -1)
    b[mesh.offsets[1:]-1] = a[mesh.offsets[:-1]]
    cross = (dist[a] < 0) != (dist[b] < 0)
    faces = np.searchsorted(mesh.offsets[1:], np.flatnonzero(cross), side="right")
    a, b = a[cross], b[cross]
    t = dist[a]/(dist[a]-dist[b])
    points = mesh.points[a] + (mesh.points[b]-mesh.points[a])*t[:, None]
    neighbors = mesh.other[faces]
    ids = np.r_[mesh.owner[faces], neighbors[neighbors >= 0]]
    points = np.vstack((points, points[neighbors >= 0]))
    order = ids.argsort()
    ids, points = ids[order], points[order]
    for start, end in zip(np.r_[0, np.flatnonzero(np.diff(ids))+1], np.r_[np.flatnonzero(np.diff(ids))+1, len(ids)]):
        p = np.unique(points[start:end].round(7), axis=0)
        if len(p) >= 3:
            yield int(ids[start]), p


def section(d: Domain, data: dict, offset: float, field: str, normal=None):
    if normal is None:
        normal = [0., 0., 1.]
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,) or not 1e-10 < np.linalg.norm(n) < 1e10 or not np.isfinite(offset):
        raise ValueError("Для среза нужны ненулевая нормаль XYZ и конечное смещение в мм")
    n /= np.linalg.norm(n)
    u = np.eye(3)[np.argmin(abs(n))]
    u = (u - n*(u @ n))/np.linalg.norm(u - n*(u @ n))
    basis = np.stack((u, np.cross(n, u))).T
    values = data["pressure"] if field == "pressure" else np.linalg.norm(data["velocity"], axis=1)
    lo = float(values.min()) if field == "pressure" else 0.
    hi = float(values.max())
    label, unit = ("Давление", "Па") if field == "pressure" else ("Скорость", "м/с")
    caption = f"Z = {offset:g} мм" if np.allclose(n, [0, 0, 1]) else f"n = {n.round(2)}, d = {offset:g} мм"
    if d.momentum_scheme == "upwind":
        caption += " · upwind"
    polygons = []
    ids = []
    for i, points in _polygons(data["mesh"], n, offset):
        xy = points @ basis
        x, y = (xy - xy.mean(0)).T
        polygons.append(xy[np.argsort(np.arctan2(y, x))])
        ids.append(i)
    if not ids:
        raise ValueError("На этом срезе нет воздуха")
    colors = _colors((values[ids]-lo)/max(hi-lo, 1e-15))
    pts = np.vstack(polygons)
    origin = pts.min(0)
    scale = min(1050/max(np.ptp(pts[:, 0]), 1e-8), 620/max(np.ptp(pts[:, 1]), 1e-8))
    w, h = np.maximum(1, np.ceil(np.ptp(pts, axis=0)*scale).astype(int))
    left, top = 60+(1050-w)//2, 128
    image = Image.new("RGB", (1320, int(max(84, h)+248)), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((54, 24), label+" воздуха", font=_font(34), fill="white")
    draw.text((56, 76), f"{caption}    /    {d.model}", font=_font(21), fill=TEXT)
    draw.text((1260, 40), "DATUM   /   CFD", font=_font(20), fill=(109, 211, 199), anchor="ra")
    bar_h = int(max(84, h))
    image.paste(Image.fromarray(_colors(np.linspace(1, 0, bar_h)[:, None])).resize((20, bar_h)), (1140, top))
    for f in np.linspace(0, 1, 5):
        draw.text((1174, top+f*bar_h), f"{hi-f*(hi-lo):.4g}", fill=TEXT, font=_font(17), anchor="lm")
    draw.text((1140, top-32), unit, font=_font(18), fill=TEXT)
    draw.text((56, top+bar_h+24), "Стрелки показывают направление потока в плоскости среза. "
              "Шкала общая для всего объёма.", fill=DIM, font=_font(18))

    def pixels(poly):
        return [tuple(x) for x in ((poly-origin)*[scale, -scale]+[left, top+h])]

    vertices, triangles, rgb, arrows = [], [], [], []
    count = 0
    occupied = set()
    for poly, i, color in zip(polygons, ids, colors):
        draw.polygon(pixels(poly), fill=tuple(color))
        vertices.append(poly @ basis.T + n*offset)
        rgb.append(np.tile(color, (len(poly), 1)))
        k = np.arange(1, len(poly)-1)
        triangles.append(np.column_stack((k*0, k, k+1))+count)
        count += len(poly)
        v = data["velocity"][i] @ basis
        mid = poly.mean(0)
        block = tuple(np.floor((mid-origin)*scale/32))
        if block in occupied or np.linalg.norm(v) < 1e-9:
            continue
        occupied.add(block)
        a, b = v/np.linalg.norm(v)
        arrow = np.array([[-.45,-.05],[.08,-.05],[.08,-.18],[.46,0],
                          [.08,.18],[.08,.05],[-.45,.05]])
        size = min(28/scale, 2*np.ptp(poly, axis=0).max())
        arrows.append(mid + size*arrow @ np.array([[a,b],[-b,a]]))
    for arrow in arrows:
        draw.polygon(pixels(arrow), fill="white", outline=(18,30,43))
        vertices.append(arrow @ basis.T + n*(offset+.01*d.step))
        triangles.append(count+np.array([[0,1,5],[0,5,6],[2,3,4]]))
        rgb.append(np.full((7,3), 255))
        count += 7
    v, f = np.vstack(vertices), np.vstack(triangles)
    blob = mesh_to_glb(v, f, name=NAME, vertex_colors=np.vstack(rgb))
    png = BytesIO()
    image.save(png, "PNG")
    return png.getvalue(), blob, dict(tris=len(f), verts=len(v),
                                     cfd_legend=[f"{lo:.3g}", f"{hi:.3g} {unit}", caption],
                                     bbox=[*v.min(axis=0), *v.max(axis=0)])


def mesh_picture(mesh, bad_cells: np.ndarray, quality: dict):
    """Границы сетки и клетки из диагностических наборов checkMesh."""
    from datum.viz.render import render_views

    bad = np.isin(mesh.owner, bad_cells) | np.isin(mesh.other, bad_cells)
    ids = np.flatnonzero((mesh.other < 0) | bad)
    if len(bad_cells):
        ids = np.flatnonzero(bad)
    if not len(ids):
        raise ValueError("Не удалось отобразить сетку")
    lengths = np.diff(mesh.offsets)[ids]
    face = np.repeat(ids, lengths)
    k = np.arange(len(face))-np.repeat(np.cumsum(lengths)-lengths, lengths)
    a = mesh.points[mesh.nodes[mesh.offsets[face]+k]]
    b = mesh.points[mesh.nodes[mesh.offsets[face]+(k+1)%np.diff(mesh.offsets)[face]]]
    c = mesh.fc[face]
    v = np.stack((c, .94*a+.06*c, .94*b+.06*c), axis=1).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    rgb = np.tile([92,170,215], (len(f),1))
    rgb[mesh.other[face] < -1] = [86,221,158]
    for i in quality.get("bad_ports", []):
        rgb[mesh.other[face] == -2-i] = [255,98,63]
    rgb[bad[face]] = [255,98,63]
    title = f"Сетка · {quality['cells']} ячеек"
    colors = {"Стенки":"#5caad7", "Порты":"#56dd9e", "Проблемы":"#ff623f"}
    if len(bad_cells):
        title = f"Проблемные ячейки · {len(bad_cells)}"
    png = render_views(v, f, title=title, tile=640, views=("изометрия", "спереди"),
                       style="render", face_colors=rgb, legend=tuple(colors.items()))
    return png, mesh_to_glb(v, f, name=NAME, vertex_colors=rgb.repeat(3, axis=0)), dict(
        tris=len(f), verts=len(v), cfd_legend=["", "", title], cfd_colors=colors,
        bbox=[*v.min(axis=0), *v.max(axis=0)])
