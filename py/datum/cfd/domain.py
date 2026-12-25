"""Ячейки воздуха из окончательной сборки. Границы стенок обязаны лежать на сетке."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
from shapely import contains_xy

from datum.doc.project import Project
from datum.doc.units import unit_kind
from datum.geom.convert import vertices_faces
from datum.geom.measure import bbox, section_xy

MAX_CELLS = 500_000


@dataclass(frozen=True)
class Domain:
    air: np.ndarray                 # xyz; именно этот порядок нумерации у OpenFOAM
    origin: np.ndarray              # мм
    step: float                     # мм
    flow: float                     # м³/ч на входе или свободный расход вентилятора
    rho: float                      # кг/м³
    nu: float                       # м²/с
    model: str
    fan_pa: float | None = None     # полный напор при нулевом расходе

    @property
    def speed(self) -> float:
        return self.flow / 3600 / (self.air[0].sum() * (self.step / 1000) ** 2)

    @property
    def reynolds(self) -> float:
        ny, nz = np.ptp(np.argwhere(self.air[0]), axis=0) + 1
        diameter = 2 * ny * nz / (ny + nz) * self.step / 1000
        return float(self.speed * diameter / self.nu)


def validate(air: np.ndarray, ports: list[tuple[int, ...]]) -> None:
    """Ровно два объявленных окна, связный объём, остальные стенки закрыты."""
    if any(air.take(i, axis=a).any() for a in (1, 2) for i in (0, -1)):
        raise ValueError("Утечка через боковую стенку, дно или крышку корпуса")
    for face, dims, name in zip((air[0], air[-1]), ports, ("вход", "выход"), strict=True):
        y0, y1, z0, z1 = dims
        if not (0 <= y0 < y1 <= face.shape[0] and 0 <= z0 < z1 <= face.shape[1]):
            raise ValueError(f"{name}: окно выходит за границы корпуса или пусто")
        expected = np.zeros_like(face)
        expected[y0:y1, z0:z1] = True
        if not np.array_equal(expected, face):
            raise ValueError(f"{name}: окно перекрыто или есть незаявленная щель "
                             f"({np.count_nonzero(expected != face)} ячеек расхождения)")
    _, count = ndimage.label(air)
    if count != 1:
        raise ValueError(f"Объём воздуха несвязный ({count} областей). "
                         "Проверьте проходы и изолированные полости")


def prepare(project: Project, step_mm: float = 0) -> Domain:
    cfg = project.manifest.get("cfd")
    fields = {"parts", "inlet", "outlet", "step", "flow", "density", "viscosity", "model"}
    fan = isinstance(cfg, dict) and "fan_pressure" in cfg
    if fan:
        fields = (fields - {"flow"}) | {"fan_flow", "fan_pressure"}
    if not isinstance(cfg, dict) or set(cfg) != fields:
        raise ValueError("В datum.toml нужна секция [cfd] с полями " + ", ".join(sorted(fields)))
    parts = cfg["parts"]
    if not isinstance(parts, list) or not parts or not all(isinstance(p, str) and p for p in parts):
        raise ValueError("cfd.parts — непустой список имён деталей")
    values = project.params.resolve()

    def param(key: str, kind: str) -> float:
        if not isinstance(key, str) or key not in values or unit_kind(project.params[key].unit) != kind:
            raise ValueError(f"Для CFD нужен параметр {key!r} размерности {kind}")
        return values[key]

    step = step_mm or param(cfg["step"], "length")
    flow = param(cfg["fan_flow" if fan else "flow"], "air_flow")
    fan_pa = param(cfg["fan_pressure"], "stress") * 1e6 if fan else None
    if fan_pa is not None and not 0 < fan_pa <= 1500:
        raise ValueError("Полный напор вентилятора должен быть больше нуля и не выше 1500 Па")
    rho = param(cfg["density"], "density") * 1000
    nu = param(cfg["viscosity"], "kinematic_viscosity")
    model = cfg["model"]
    if model not in ("laminar", "kOmegaSST"):
        raise ValueError("cfd.model — laminar или kOmegaSST")
    if not all(math.isfinite(v) and v > 0 for v in (step, flow, rho, nu)):
        raise ValueError("Шаг, расход, плотность и кинематическая вязкость должны быть положительными")
    solids = []
    for name, result in project.build(parts).items():
        if not result.ok:
            raise ValueError(f"Не собрать {name}: {result.line()}")
        solids.append(result.solid)
    bounds = np.array([bbox(s) for s in solids])
    origin = bounds[:, 0].min(axis=0)
    extent = (bounds[:, 1].max(axis=0) - origin) / step
    if not np.isfinite(extent).all() or np.prod(extent) > MAX_CELLS + 0.1 or max(extent) > 2048:
        raise ValueError(f"Слишком мелкий шаг {step:g} мм. Предел {MAX_CELLS} ячеек "
                         "и 2048 по одной оси")
    shape = np.rint(extent).astype(int)
    if min(shape) < 3:
        raise ValueError("Меньше трёх ячеек по одной из осей. Уменьшите шаг")
    # Для ортогонального тела между соседними плоскостями сетки сечение постоянно.
    # Проверяем это ДО растрирования, чтобы не потерять тонкую перегородку.
    air = np.ones(shape, dtype=bool)
    x, y, z = [o + (np.arange(n) + 0.5) * step for n, o in zip(shape, origin)]
    for solid in solids:
        v, f = vertices_faces(solid.manifold)
        planes = np.ptp(v[f], axis=1) < 1e-6
        if not planes.any(axis=1).all():
            raise ValueError("Сейчас CFD поддерживает только плоские стенки вдоль осей XYZ")
        # На шве булевой операции возможны произвольные вершины ВНУТРИ
        # плоской грани. Для сетки важна только координата её плоскости.
        rows, axes = np.nonzero(planes)
        indices = (v[f[rows, 0], axes] - origin[axes]) / step
        if np.max(np.abs(indices - np.rint(indices))) > 1e-5:
            raise ValueError(f"Грани не совпадают с сеткой {step:g} мм. Подберите меньший шаг")
        for i, height in enumerate(z):
            air[:, :, i] &= ~contains_xy(section_xy(solid, height), x[:, None], y)
    ports = []
    for key in ("inlet", "outlet"):
        names = cfg[key]
        if not isinstance(names, list) or len(names) != 4:
            raise ValueError(f"cfd.{key} — имена параметров [y0, y1, z0, z1]")
        coords = np.array([param(n, "length") for n in names])
        pos = (coords - origin[[1, 1, 2, 2]]) / step
        if not np.isfinite(pos).all() or np.max(np.abs(pos - np.rint(pos))) > 1e-5:
            raise ValueError(f"cfd.{key}: края окна должны совпадать с сеткой")
        ports.append(tuple(round(float(i)) for i in pos))
    validate(air, ports)
    domain = Domain(air, origin, step, flow, rho, nu, model, fan_pa)
    if not 0 < domain.speed <= 50:
        raise ValueError("Скорость на входе вне диапазона 0…50 м/с. Проверьте расход и площадь")
    return domain
