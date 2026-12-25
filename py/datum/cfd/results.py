"""Поле, топология polyMesh и замеры без повторного запуска решателя."""

from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
from io import BytesIO
import json
import re

import numpy as np

from datum.doc.project import Project
from .domain import Domain, prepare, section_frame
from .mesh import Mesh


def _fingerprint(d: Domain) -> str:
    h = hashlib.sha256(b"snappy-v1")
    if d.momentum_scheme != "linearUpwind":
        h.update(d.momentum_scheme.encode("ascii"))
    if d.model == "kOmegaSST" and any(p.kind == "fan" and p.direction == "in" for p in d.ports):
        # У старых полей SST турбулентность на входе зависела от свободного расхода.
        h.update(b"fan-inlet-velocity")
    h.update(json.dumps([d.step, d.rho, d.nu, d.model, d.sections, [asdict(p) for p in d.ports]],
                        sort_keys=True).encode())
    # Порядок треугольников после булевых операций может отличаться между процессами.
    tri = np.round(d.surface.triangles, 7)
    tri[tri == 0] = 0
    start = np.lexsort(tri.transpose(2, 0, 1))[..., 0]
    tri = tri[np.arange(len(tri))[:, None], (start[:, None] + np.arange(3)) % 3]
    rows = np.column_stack((d.patch, tri.reshape(len(tri), 9)))
    h.update(rows[np.lexsort(rows.T)].tobytes())
    return h.hexdigest()


def check_budget(project: Project, size: int) -> None:
    limit = project.cache.budget_mb
    if size > limit * 1048576:
        need = (size + 1048575) // 1048576
        raise ValueError(f"Для результата CFD нужно минимум {need} МБ, бюджет кеша {limit} МБ. "
                         "Увеличьте cache.budget_mb или выберите более крупную сетку")


def save(project: Project, d: Domain, result: dict, step_override: float, *, preview_bytes: int = 0) -> str:
    meta = dict(fingerprint=_fingerprint(d), step_override=step_override, attempts=result["attempts"],
                version=result["version"], ranks=result["ranks"])
    buf = BytesIO()
    mesh = result["mesh"]
    np.savez(buf, **{f.name: getattr(mesh, f.name) for f in fields(Mesh)},
             phi=result["phi"], velocity=result["velocity"], pressure=result["pressure"])
    data = json.dumps(meta).encode("ascii") + b"\n" + buf.getvalue()
    check_budget(project, len(data) + preview_bytes)
    digest = project.cache.put_blob(data, "cfd", kind="sim", meta=meta)
    if not preview_bytes and project.cache.over_budget():
        project.cache.gc(keep=((digest, "cfd"),))
    return digest


def load(project: Project, digest: str) -> tuple[Domain, dict]:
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
    with np.load(BytesIO(body), allow_pickle=False) as arrays:
        mesh = Mesh(**{f.name: arrays[f.name] for f in fields(Mesh)})
        if not meta.get("attempts"):
            raise ValueError("Нет отчёта о сетке. Повторите cfd_run")
        return d, dict(mesh=mesh, phi=arrays["phi"], velocity=arrays["velocity"],
                       pressure=arrays["pressure"], attempts=meta["attempts"])


def cell(mesh: Mesh, point: list[float]) -> int:
    """Разбиваем кандидатов на тетраэдры от центра к треугольникам граней."""
    if len(point) != 3 or not np.isfinite(point).all():
        raise ValueError("Нужны три конечные координаты в мм")
    if (point < mesh.points.min(0)).any() or (point > mesh.points.max(0)).any():
        raise ValueError("Координата вне расчётной области")
    # Любая точка ячейки лежит в пределах её ограничивающего параллелепипеда.
    lo = np.minimum.reduceat(mesh.points[mesh.nodes], mesh.offsets[:-1])
    hi = np.maximum.reduceat(mesh.points[mesh.nodes], mesh.offsets[:-1])
    starts, faces = mesh.incidence
    candidates = np.flatnonzero(((point >= np.minimum.reduceat(lo[faces], starts[:-1])) &
                                 (point <= np.maximum.reduceat(hi[faces], starts[:-1]))).all(axis=1))
    for i in candidates:
        center = mesh.centers[i]
        for j in mesh.cell_faces(i):
            v = mesh.polygon(j) - center
            for a, b in zip(v, np.roll(v, -1, axis=0)):
                mat = np.column_stack((a, b, mesh.fc[j]-center))
                if abs(np.linalg.det(mat)) < 1e-16:
                    continue
                x = np.linalg.solve(mat, point-center)
                if min(x) >= -1e-7 and x.sum() <= 1+1e-7:
                    return int(i)
    raise ValueError("Точка внутри твёрдой детали или вне сетки воздуха")


def flux(mesh: Mesh, phi: np.ndarray, bounds: list[float]) -> dict:
    """Консервативный ступенчатый разрез по граням между центрами с двух сторон плоскости."""
    origin, axes, sizes, normal, axis = section_frame(bounds)
    x = (mesh.centers-origin) @ normal < 0
    ids = np.flatnonzero((mesh.other >= 0) & (x[mesh.owner] != x[mesh.other.clip(min=0)]))
    uv = (mesh.fc[ids]-origin) @ axes.T
    ids = ids[((uv >= 0) & (uv < sizes)).all(axis=1)]
    if not len(ids):
        raise ValueError("В сечении нет открытых граней между ячейками воздуха")
    sign = np.where(x[mesh.owner[ids]], 1, -1)
    values = phi[ids]*sign
    return dict(axis=axis, normal=normal.tolist(), area_mm2=float((mesh.areas[ids] @ normal) @ sign),
                net_m3h=float(values.sum()), positive_m3h=float(values[values > 0].sum()),
                negative_m3h=float(values[values < 0].sum()))
