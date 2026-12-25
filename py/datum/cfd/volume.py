"""Линии тока по нормальным потокам OpenFOAM и векторы в ячейках polyMesh."""

from __future__ import annotations

import math

import numpy as np

from datum.io.glb import mesh_to_glb
from datum.viz.render import render_views
from .domain import Domain
from .mesh import Mesh
from .pictures import NAME, _colors
from .results import cell


def _trace(mesh: Mesh, phi: np.ndarray, start: np.ndarray, index: int, limit: int):
    """Восстанавливаем вектор по нормалям, вес грани обратно пропорционален расстоянию.

    На паре параллельных граней получаем линейную интерполяцию. Ближе к границе
    преобладает её phi. Переход в соседнюю ячейку разрешён только по потоку.
    """
    path, cells = [start], []
    point = start
    for _ in range(limit):
        ids = mesh.cell_faces(index)
        sign = np.where(mesh.owner[ids] == index, 1, -1)
        areas = mesh.areas[ids]*sign[:, None]
        magnitude = np.linalg.norm(areas, axis=1)
        normals = areas/magnitude[:, None]
        fc = mesh.fc[ids]
        flow = phi[ids]*sign
        center = mesh.centers[index]
        span = np.einsum("ij,ij->i", fc-center, normals)
        step = float(span.max())*.8
        eps = 1e-6 * step

        # От центра каждой грани к её рёбрам. Одна сторона крупной ячейки
        # может состоять из нескольких граней, ведущих к разным соседям.
        lengths = mesh.offsets[ids+1] - mesh.offsets[ids]
        ends = lengths.cumsum()
        face = np.repeat(np.arange(len(ids)), lengths)
        local = np.arange(len(face)) - (ends-lengths)[face]
        nodes = mesh.nodes[mesh.offsets[ids[face]] + local]
        a = mesh.points[nodes] - fc[face]
        b = np.roll(a, -1, axis=0)
        b[ends-1] = a[ends-lengths]
        planes = np.cross(a, b)
        det = np.einsum("ij,ij->i", planes, planes)
        # Барицентрические координаты без деления на площадь узких треугольников.
        da = np.cross(b, planes)
        db = np.cross(planes, a)
        planes *= sign[face, None]

        def crossing(ray):
            # Пересечение луча с треугольником, лежащим на выходе из ячейки.
            delta = point - fc[face]
            denom = planes @ ray
            t = -np.einsum("ij,ij->i", delta, planes) / np.where(denom > 0, denom, 1)
            q = delta + t[:, None]*ray
            x = np.einsum("ij,ij->i", q, da)
            y = np.einsum("ij,ij->i", q, db)
            tol = 1e-8 * det
            valid = ((denom > 0) & (t >= -eps) & (x >= -tol) & (y >= -tol) & (x+y <= det+tol))
            t[~valid] = np.inf
            i = t.argmin()
            return face[i], max(t[i], 0.)

        def direction(x):
            gaps = np.einsum("ij,ij->i", fc-x, normals).clip(min=eps)
            weighted = normals.T/gaps
            u = np.linalg.solve(weighted @ areas, weighted @ flow)
            return u / max(np.linalg.norm(u), 1e-20)

        for _sub in range(32):
            u = direction(point)
            if np.linalg.norm(u) < .1:
                return np.array(path), np.array(cells), -1
            _, distance = crossing(u)
            mid = point + u*(.5*min(step, distance))
            v = direction(mid)
            # При резком повороте середина шага может указывать назад
            # через только что пройденную грань. Уменьшаем шаг интегрирования.
            advance_limit = step
            k, t = crossing(v)
            for _refine in range(10):
                if t > advance_limit or flow[k] > 0:
                    break
                advance_limit *= .5
                v = direction(point + u*(.5*min(advance_limit, distance)))
                k, t = crossing(v)
            if not np.isfinite(t):
                return np.array(path), np.array(cells), -1
            hit = t <= advance_limit
            advance = min(advance_limit, t)
            if hit and flow[k] <= 0:
                hit = False
                advance *= .5
            point = point + advance*v
            if np.linalg.norm(path[-1]-point) > eps:
                path.append(point)
                cells.append(index)
            if hit:
                f = ids[k]
                index = int(mesh.other[f] if mesh.owner[f] == index else mesh.owner[f])
                if index < 0:
                    return np.array(path), np.array(cells), index
                break
        else:
            return np.array(path), np.array(cells), -1
    return np.array(path), np.array(cells), -1


def streamlines(mesh: Mesh, phi: np.ndarray, seed_mm=None):
    if seed_mm is not None:
        seeds = [(np.array(seed_mm), cell(mesh, seed_mm), -1)]
    else:
        seeds = []
        incoming = np.flatnonzero((mesh.other < -1) & (phi < 0))
        patches = np.unique(mesh.other[incoming])
        for patch in patches:
            if phi[mesh.other == patch].sum() >= 0:
                continue
            faces = incoming[mesh.other[incoming] == patch]
            # Распределяем по расходу, а не по числу граней: у стенок сетка мельче.
            weights = -np.cumsum(phi[faces])
            n = min(24, 192//len(patches))
            selected = faces[np.searchsorted(weights, (np.arange(n)+.5)*weights[-1]/n)]
            for j, f in enumerate(selected):
                poly = mesh.polygon(f)
                p = .7*mesh.fc[f] + .3*poly[j % len(poly)]
                seeds.append((p, int(mesh.owner[f]), int(patch)))
    for point, index, source in seeds:
        path, cells, end = _trace(mesh, phi, point, index, 1600)
        yield path, cells, source, end


def _tube(path: np.ndarray, radii: np.ndarray, colors: np.ndarray):
    """Шестигранная трубка с непрерывно поворачивающимся сечением."""
    tangent = np.gradient(path, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    u = np.empty_like(tangent)
    prev = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    for i, t in enumerate(tangent):
        v = prev - t*np.dot(prev, t)
        length = np.linalg.norm(v)
        if length < 1e-8:
            v = np.cross(t, np.eye(3)[np.argmin(np.abs(t))])
            length = np.linalg.norm(v)
        prev = u[i] = v/length
    angles = np.arange(6)*math.pi/3
    ring = u[:, None]*np.cos(angles)[:, None] + np.cross(tangent, u)[:, None]*np.sin(angles)[:, None]
    verts = path[:, None] + ring*radii[:, None, None]
    a = np.arange(6*(len(path)-1))
    b = a + np.where(a % 6 == 5, -5, 1)
    faces = np.vstack((np.column_stack((a, b, b+6)), np.column_stack((a, b+6, a+6))))
    return verts.reshape(-1, 3), faces, colors.repeat(6, axis=0)


def volume(d: Domain, data: dict, mode: str, seed_mm=None, color_by="speed", port=None):
    """Трубки строятся в координатах сборки, цвет портов одинаков для всех видов."""
    import colorsys

    mesh = data["mesh"]
    velocity = data["velocity"]
    speed = np.linalg.norm(velocity, axis=1)
    vmax = float(speed.max())
    if not vmax:
        raise ValueError("В поле нет движения воздуха")
    if port is not None and not any(p.name == port for p in d.ports):
        raise ValueError(f"В задаче нет порта «{port}»")
    vertices, triangles, rgb = [], [], []
    count = 0
    z_values = []
    stats = {"mode": mode, "max_m_s": vmax, "outlet": 0, "color_by": color_by}
    radius = min(0.23*d.step, np.linalg.norm(d.span)/365)
    palette = np.array([colorsys.hsv_to_rgb((.53 + .618*i) % 1, .78, 1)
                        for i in range(len(d.ports))])*255
    labels = {}

    def add(path, radii, colors):
        nonlocal count
        z_values.extend([path[:, 2].min(), path[:, 2].max()])
        v, f, c = _tube(path, radii, colors)
        vertices.append(v)
        triangles.append(f + count)
        rgb.append(c)
        count += len(v)

    if mode == "streamlines":
        if seed_mm is not None and color_by == "source":
            raise ValueError("Линия из заданной точки не имеет входного порта")
        walls = d.surface.submesh([np.flatnonzero(d.patch == -1)], append=True, repair=False)
        for path, cells, source, end in streamlines(mesh, data["phi"], seed_mm):
            if len(path) < 2:
                continue
            if port and not any(i < -1 and d.ports[-2-i].name == port for i in (source, end)):
                continue
            if end < -1:
                stats["outlet"] += 1
            if color_by == "speed":
                values = speed[cells]
                colors = _colors(np.r_[values, values[-1]]/vmax)
            else:
                index = -2-(source if color_by == "source" else end)
                color = palette[index] if index >= 0 else np.full(3, 150)
                name = d.ports[index].name if index >= 0 else "Не дошла до выхода"
                labels[name] = "#%02x%02x%02x" % tuple(color.astype(int))
                colors = np.tile(color, (len(path), 1)).astype(np.uint8)
            r = np.full(len(path), radius)
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            spacing = max(6*d.step, np.linalg.norm(d.span)/7)
            for i in np.searchsorted(length, np.arange(spacing/2, length[-1], spacing)):
                if 1 <= i < len(path)-1:
                    r[i:i+2] = [3*radius, 0.6*radius]
                    colors[i:i+2] = (247, 247, 242)
            # Ограничиваем и трубку, и широкие указатели у полок и стенок.
            # Сами проёмы не должны сужать концы линий.
            clearance = walls.nearest.on_surface(path)[1]
            add(path, np.minimum(r, .92*clearance), colors)
    else:
        if seed_mm is not None or port or color_by != "speed":
            raise ValueError("Начальная точка и выбор портов поддерживаются только для линий тока")
        pos = mesh.centers
        stride = max(d.step, (np.prod(d.span)/1000)**(1/3))
        active = np.flatnonzero(speed > 0.01*vmax)
        blocks = (pos[active] - pos.min(0))/stride
        order = np.argsort(((blocks % 1 - .5)**2).sum(axis=1), kind="stable")
        _, first = np.unique(np.floor(blocks[order]), axis=0, return_index=True)
        for i in active[order[first]]:
            direction = velocity[i]/speed[i]
            faces = mesh.cell_faces(i)
            # Умещаем каждую стрелку в её ячейке даже в тонких каналах.
            area = mesh.areas[faces]
            distance = abs(np.einsum("ij,ij->i", mesh.fc[faces]-pos[i], area))
            size = 1.7*float(np.min(distance/np.linalg.norm(area, axis=1)))
            if size > 1e-8:
                path = pos[i]+np.array([-.5, .12, .13, .5])[:, None]*direction*size
                add(path, np.array([.055, .055, .17, .005])*size, _colors(np.full(4, speed[i]/vmax)))
    if not vertices:
        raise ValueError("Нет видимых линий или стрелок. Выберите другую начальную точку или срез")
    v, f = np.vstack(vertices), np.vstack(triangles)
    rgb = np.vstack(rgb)
    blob = mesh_to_glb(v, f, name=NAME, vertex_colors=rgb)
    title = "Линии тока" if mode == "streamlines" else "Векторы скорости"
    legend = (("0", "#192c4b"), (f"{vmax/2:.3g}", "#72c69b"), (f"{vmax:.3g} м/с", "#cb363c"))
    if labels:
        title += " по входу" if color_by == "source" else " по выходу"
        legend = tuple(labels.items())[:6]
    if d.momentum_scheme == "upwind":
        title += " · upwind"
    png = render_views(v, f, title=title, tile=640, views=("изометрия", "спереди"), style="render",
                       face_colors=rgb[f].mean(axis=1), legend=legend)
    stats.update(count=len(vertices), z_range_mm=[float(min(z_values)), float(max(z_values))], colors=labels)
    info = dict(tris=len(f), verts=len(v), bbox=[*v.min(axis=0), *v.max(axis=0)],
                cfd_legend=["0", f"{vmax:.3g} м/с", title], cfd_colors=labels)
    return png, blob, info, stats
