"""Поле хранится в кеше. При чтении сверяем и отпечаток, и актуальность задачи."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from datum.doc.project import Project
from .domain import Domain, prepare


def _fingerprint(d: Domain) -> str:
    h = hashlib.sha256(d.air.tobytes())
    h.update(json.dumps([d.air.shape, d.origin.tolist(), d.step, d.flow,
                         d.rho, d.nu, d.model, d.fan_pa]).encode("ascii"))
    return h.hexdigest()


def save(project: Project, d: Domain, result: dict, step_override: float) -> str:
    fields = np.column_stack((result["velocity"], result["pressure"], result["faces"]))
    meta = dict(fingerprint=_fingerprint(d), step_override=step_override,
                version=result["version"], ranks=result["ranks"])
    data = json.dumps(meta).encode("ascii") + b"\n" + fields.astype("<f8").tobytes()
    return project.cache.put_blob(data, "cfd", kind="sim", meta=meta)


def load(project: Project, digest: str) -> tuple[Domain, np.ndarray]:
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Нужен отпечаток поля из cfd_run (64 символа)")
    data = project.cache.get_blob(digest, "cfd")
    if not data or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Поле отсутствует или повреждено. Повторите cfd_run")
    line, _, body = data.partition(b"\n")
    meta = json.loads(line)
    d = prepare(project, meta["step_override"])
    if meta["fingerprint"] != _fingerprint(d):
        raise ValueError("Изменились геометрия или условия. Поле устарело, повторите cfd_run")
    return d, np.frombuffer(body, dtype="<f8").reshape(int(d.air.sum()), 7)


def cell(d: Domain, point: list[float]) -> tuple[int, int, int]:
    if len(point) != 3:
        raise ValueError("Нужны три координаты в мм")
    pos = (np.array(point) - d.origin) / d.step
    if not ((pos >= 0) & (pos < d.air.shape)).all():
        raise ValueError("Координата вне расчётной области")
    return tuple(int(i) for i in pos)


def flux(d: Domain, data: np.ndarray, bounds: list[float]) -> dict:
    """Интеграл phi через прямоугольник на внутренних гранях, нормаль вдоль +оси."""
    if len(bounds) != 6:
        raise ValueError("Для расхода нужны две точки x0,y0,z0,x1,y1,z1 в мм")
    pos = (np.array(bounds).reshape(2, 3) - d.origin) / d.step
    if not ((pos >= 0) & (pos <= d.air.shape)).all() or not np.allclose(pos, pos.round(), rtol=0, atol=1e-6):
        raise ValueError("Границы сечения должны совпадать с сеткой и лежать в корпусе")
    lo, hi = pos.round().astype(int)
    flat = np.flatnonzero(lo == hi)
    if len(flat) != 1 or (lo > hi).any():
        raise ValueError("Нужен прямоугольник с постоянной X, Y или Z и возрастающими координатами")
    axis = int(flat[0])
    if not 0 < lo[axis] < d.air.shape[axis]:
        raise ValueError("Выберите внутреннюю плоскость сетки")
    lo[axis] -= 1
    idx = np.argwhere(d.air)
    select = ((idx >= lo) & (idx < hi)).all(axis=1)
    cells = idx[select]
    cells[:, axis] += 1
    values = data[select, 4+axis][d.air[tuple(cells.T)]]
    if not len(values):
        raise ValueError("В сечении нет открытых граней между ячейками воздуха")
    return dict(axis="XYZ"[axis], area_mm2=len(values)*d.step**2, net_m3h=float(values.sum()),
                positive_m3h=float(values[values > 0].sum()), negative_m3h=float(values[values < 0].sum()))
