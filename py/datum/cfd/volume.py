"""Объёмное поле. Линии тока по потокам phi на гранях, стрелки по U в центрах."""

from __future__ import annotations

import math

import numpy as np

from datum.io.glb import mesh_to_glb
from datum.viz.render import render_views
from .domain import Domain
from .pictures import NAME, _colors
from .results import cell


def _normal_flux(d: Domain, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Два значения на ось в ячейке. На стенках нормальный поток равен нулю."""
    plus = np.zeros((*d.air.shape, 3))
    plus[d.air] = faces
    minus = np.zeros_like(plus)
    for axis in range(3):
        a = np.moveaxis(plus[..., axis], axis, 0)
        b = np.moveaxis(minus[..., axis], axis, 0)
        b[1:] = a[:-1]
    # Кеш содержит внутренние грани. На торцевом окне шестую грань
    # восстанавливаем из пяти остальных по неразрывности в данной ячейке.
    minus[0, :, :, 0] = (plus[0] - minus[0]).sum(axis=-1)
    plus[-1, :, :, 0] = (minus[-1] - plus[-1]).sum(axis=-1)
    return minus, plus


def _trace(air: np.ndarray, minus: np.ndarray, plus: np.ndarray, seed: np.ndarray,
           limit: int) -> tuple[np.ndarray, np.ndarray, str]:
    """В координатах сетки. Каждая компонента линейна между двумя гранями.

    Решаем dx/dt = a + (b-a)*x отдельно по осям. До первого пересечения
    грани кривая целиком внутри текущей ячейки. Общий множитель времени
    для всех осей одинаков, для формы линии он не нужен.
    """
    idx = np.floor(seed).astype(int)
    local = seed - idx
    points = [seed]
    cells = []
    end = "limit"
    for _ in range(limit):
        key = tuple(idx)
        a, b = minus[key], plus[key]
        slopes = b - a
        velocity = a + slopes*local
        crossing = math.inf
        for axis in range(3):
            v = velocity[axis]
            target = b[axis] if v > 0 else a[axis]
            if v*target <= 0:
                continue
            delta = (1 if v > 0 else 0) - local[axis]
            t = (math.log(target/v)/slopes[axis] if abs(slopes[axis]) > abs(v)*1e-9
                 else delta/v)
            if t < crossing:
                crossing, side, sign = max(0.0, t), axis, 1 if v > 0 else -1
        if not math.isfinite(crossing):
            end = "stagnation"
            break
        for axis in range(3):
            s = slopes[axis]
            if velocity[axis] != 0:
                local[axis] += velocity[axis] * (math.expm1(s*crossing)/s if s else crossing)
        local = np.clip(local, 0, 1)
        local[side] = 1 if sign > 0 else 0
        nxt = idx + local
        if np.linalg.norm(nxt - points[-1]) > 1e-8:
            points.append(nxt)
            cells.append(key)
        idx[side] += sign
        local[side] = 0 if sign > 0 else 1
        if not 0 <= idx[side] < air.shape[side]:
            end = "outlet" if side == 0 and sign > 0 else "inlet"
            break
        if not air[tuple(idx)]:
            raise ValueError("Линия тока пересекла стенку. Проверьте потоки на гранях")
    return np.asarray(points), np.asarray(cells, dtype=int), end


def streamlines(d: Domain, faces: np.ndarray, seed_mm: list[float] | None = None):
    minus, plus = _normal_flux(d, faces)
    if seed_mm is not None:
        if not d.air[cell(d, seed_mm)]:
            raise ValueError("Начало линии внутри твёрдой детали")
        seeds = [(np.array(seed_mm) - d.origin)/d.step]
    else:
        yz = np.argwhere(d.air[0])
        lo, span = yz.min(axis=0), np.ptp(yz, axis=0) + 1
        # Равномерно по площади входа. Число линий не означает расход.
        seeds = [np.r_[0.0, lo + span * [(i+0.5)/6, (j+0.5)/4]]
                 for i in range(6) for j in range(4)]
    for seed in seeds:
        if seed[0] == 0 and minus[tuple(seed.astype(int))][0] <= 0:
            continue
        yield _trace(d.air, minus, plus, seed, min(3200, 8*sum(d.air.shape)))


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


def volume(d: Domain, velocity: np.ndarray, faces: np.ndarray, mode: str,
           seed_mm: list[float] | None = None) -> tuple[bytes, bytes, dict, dict]:
    """GLB для общего окна и численная сводка для агента."""
    speed = np.linalg.norm(velocity, axis=1)
    vmax = float(speed.max())
    if not vmax:
        raise ValueError("В поле нет движения воздуха")
    vertices, triangles, rgb = [], [], []
    count = 0
    z_values = []
    stats = {"mode": mode, "max_m_s": vmax, "outlet": 0}
    radius = min(0.32*d.step, np.linalg.norm(d.air.shape)*d.step/365)

    def add(path, radii, colors):
        nonlocal count
        z_values.extend([path[:, 2].min(), path[:, 2].max()])
        v, f, c = _tube(path, radii, colors)
        vertices.append(v)
        triangles.append(f + count)
        rgb.append(c)
        count += len(v)

    if mode == "streamlines":
        magnitude = np.zeros(d.air.shape)
        magnitude[d.air] = speed
        for path, cells, end in streamlines(d, faces, seed_mm):
            if len(path) < 2:
                continue
            stats[end] = stats.get(end, 0) + 1
            path = d.origin + path*d.step
            values = magnitude[tuple(cells.T)]
            colors = _colors(np.r_[values, values[-1]]/vmax)
            r = np.full(len(path), radius)
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            spacing = max(7*d.step, np.linalg.norm(d.air.shape)*d.step/7)
            for i in np.searchsorted(length, np.arange(spacing/2, length[-1], spacing)):
                if 1 <= i < len(path)-1:
                    r[i:i+2] = [3*radius, 0.6*radius]
                    colors[i:i+2] = (247, 247, 242)
            add(path, r, colors)
    else:
        if seed_mm is not None:
            raise ValueError("Начальная точка поддерживается только для линий тока")
        pos = np.argwhere(d.air)
        stride = max(1, math.ceil((d.air.size / 1000)**(1/3)))
        # По одной движущейся ячейке на блок. Его центр может лежать
        # в материале стенки даже на всём протяжении узкого канала.
        active = np.flatnonzero(speed > 0.01*vmax)
        distance = ((pos[active] % stride - stride//2)**2).sum(axis=1)
        ordered = active[np.argsort(distance, kind="stable")]
        _, first = np.unique(pos[ordered] // stride, axis=0, return_index=True)
        for i in ordered[first]:
            direction = velocity[i]/speed[i]
            center = pos[i] + 0.5
            size = stride*0.8
            while size > 1:
                along = center + np.linspace(-size/2, size/2, 2*stride+1)[:, None]*direction
                if ((along >= 0) & (along < d.air.shape)).all() and d.air[tuple(along.astype(int).T)].all():
                    break
                size *= 0.5
            path = center + np.array([-0.5, 0.12, 0.13, 0.5])[:, None]*direction*size
            add(d.origin + path*d.step, np.array([0.048, 0.048, 0.15, 0.005])*size*d.step,
                _colors(np.full(4, speed[i]/vmax)))
    if not vertices:
        raise ValueError("Нет видимых линий или стрелок. Выберите другую начальную точку или срез")
    v, f = np.vstack(vertices), np.vstack(triangles)
    rgb = np.vstack(rgb)
    blob = mesh_to_glb(v, f, name=NAME, vertex_colors=rgb)
    title = "Линии тока" if mode == "streamlines" else "Векторы скорости"
    png = render_views(v, f, title=f"{title} · шаг {d.step:g} мм", tile=640,
                       views=("изометрия", "спереди"), style="render",
                       face_colors=rgb[f].mean(axis=1),
                       legend=(("0", "#192c4b"), (f"{vmax/2:.3g}", "#72c69b"),
                               (f"{vmax:.3g} м/с", "#cb363c")))
    stats.update(count=len(vertices), z_range_mm=[float(min(z_values)), float(max(z_values))])
    info = dict(tris=len(f), verts=len(v), bbox=[*v.min(axis=0), *v.max(axis=0)],
                cfd_legend=["0", f"{vmax:.3g} м/с", title])
    return png, blob, info, stats
