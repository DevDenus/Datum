"""Воздух из сборки. Заглушки закрывают только объявленные проёмы на время булевой операции."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import trimesh

from datum.doc.project import Project
from datum.doc.units import unit_kind
from datum.geom import Solid, bbox, box, inter_vol, place
from datum.geom.cavity import enclosed_volume

MAX_CELLS = 500_000
CAP_TOL_MM = 1e-4  # запас на округление вершин CAD в кеше float32, только для заглушек


@dataclass(frozen=True)
class Port:
    name: str
    kind: str
    direction: str
    normal: tuple[float, ...]  # наружу из корпуса
    flow: float = 0.0
    pressure: float = 0.0
    curve: tuple[tuple[float, float], ...] = ()


@dataclass
class Domain:
    surface: trimesh.Trimesh  # замкнутая граница воздуха, мм
    patch: np.ndarray         # номер порта у каждого треугольника, -1 — стенка
    ports: list[Port]
    step: float
    rho: float
    nu: float
    model: str
    sections: dict[str, list[float]]
    momentum_scheme: str = "linearUpwind"

    @property
    def scheme_warning(self) -> str:
        if self.momentum_scheme == "upwind":
            return ("upwind — схема первого порядка. Численная диффузия может сгладить струи "
                    "и зоны обратного течения. Сравните с более мелкой сеткой.")
        return ""

    @property
    def areas(self) -> np.ndarray:
        return np.bincount(self.patch + 1, weights=self.surface.area_faces,
                           minlength=len(self.ports) + 1)[1:]

    @property
    def span(self) -> np.ndarray:
        return self.surface.extents


def extract(parts: list[Solid], caps: list[Solid], ports: list[Port]) -> tuple[trimesh.Trimesh, np.ndarray]:
    for i, cap in enumerate(caps):
        if any(inter_vol(cap, other) > 1e-8 for other in caps[:i]):
            raise ValueError(f"Пересекаются заглушки портов у «{ports[i].name}»")
    surface, patch = enclosed_volume(parts, caps)
    for i, port in enumerate(ports):
        mask = patch == i
        if not mask.any() or (surface.face_normals[mask] @ port.normal < 0.99999).any():
            raise ValueError(f"Порт «{port.name}» не перекрывает плоский проём. Проверьте нормаль и размеры")
    return surface, patch


def _vector(raw, n: int, read) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError(f"Для CFD нужен список из {n} значений")
    return np.array([read(x) for x in raw], dtype=float)


def _number(x) -> float:
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Нужно конечное число")
    return float(x)


def section_frame(bounds: list[float]):
    """Два противоположных угла осевого сечения или угол и две соседние вершины."""
    if len(bounds) not in (6, 9) or not np.isfinite(bounds).all() or max(map(abs, bounds)) > 1e7:
        raise ValueError("Для расхода нужны две или три точки XYZ в мм")
    points = np.array(bounds, dtype=float).reshape(-1, 3)
    a, b = points[:2]
    if len(points) == 2:
        flat = np.flatnonzero(a == b)
        if len(flat) != 1 or (a > b).any():
            raise ValueError("Для двух углов нужна постоянная X, Y или Z и возрастающие координаты")
        i = int(flat[0])
        axes = np.delete(np.eye(3), i, axis=0)
        return a, axes, axes @ (b-a), np.eye(3)[i], "XYZ"[i]
    edges = points[1:] - a
    sizes = np.linalg.norm(edges, axis=1)
    if min(sizes) < 1e-8:
        raise ValueError("У сечения нулевая сторона")
    axes = edges/sizes[:, None]
    if abs(axes[0] @ axes[1]) > 1e-6:
        raise ValueError("Стороны сечения AB и AC должны быть перпендикулярны")
    return a, axes, sizes, np.cross(*axes), None


def _cap(cfg, bounds, length):
    """Плоская рамка перекрывает и некруглое окно. Форму сечения задаёт сам корпус."""
    if "face" in cfg:
        face = cfg["face"]
        if face not in ("-X", "+X", "-Y", "+Y", "-Z", "+Z"):
            raise ValueError("Грань порта должна быть ±X, ±Y или ±Z")
        axis = "XYZ".index(face[1])
        sign = 1 if face[0] == "+" else -1
        normal = np.eye(3)[axis] * sign
        u, v = np.delete(np.eye(3), axis, axis=0)
        a, b, c, e = _vector(cfg.get("bounds"), 4, length)
        size = np.array([b-a, e-c])
        center = (a+b)/2*u + (c+e)/2*v
        center[axis] = bounds[int(sign > 0), axis]
    else:
        center = _vector(cfg.get("center"), 3, length)
        size = _vector(cfg.get("size"), 2, length)
        normal = _vector(cfg.get("normal"), 3, _number)
        if not 1e-10 < np.linalg.norm(normal) < 1e10:
            raise ValueError("Укажите ненулевую внешнюю нормаль порта")
        normal /= np.linalg.norm(normal)
        # Заглушку на торце ставим на фактическую плоскость детали.
        # В остальных случаях нужен небольшой заход внутрь при повороте.
        axis = int(np.argmax(abs(normal)))
        plane = bounds[int(normal[axis] > 0), axis] if bounds is not None else None
        if np.count_nonzero(normal) == 1 and plane is not None and abs(center[axis]-plane) <= CAP_TOL_MM:
            center[axis] = plane
        else:
            center -= normal * CAP_TOL_MM
        u = np.eye(3)[np.argmin(np.abs(normal))]
        u = u - normal * (u @ normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
    if min(size) <= 0 or not np.isfinite(center).all() or max(size) > 1e6 or max(abs(center)) > 1e7:
        raise ValueError("Недопустимые размеры или положение рамки порта")
    frame = np.eye(4)
    frame[:3] = np.column_stack((u, v, normal, center))
    # Границы рамки из параметров могут на доли микрона не доходить до
    # края отверстия. Детали и зазоры между ними не изменяем.
    a, b = size/2 + CAP_TOL_MM
    cap = place(box(-a, a, -b, b, 0, .1), frame)
    return cap, tuple(normal.tolist())


def prepare(project: Project, step_mm: float = 0) -> Domain:
    cfg = project.manifest.get("cfd")
    fields = {"parts", "ports", "step", "density", "viscosity", "model"}
    if not isinstance(cfg, dict) or set(cfg) - {"sections", "momentum_scheme"} != fields:
        raise ValueError("В datum.toml нужна секция [cfd] с полями " + ", ".join(sorted(fields)))
    parts = cfg["parts"]
    if not isinstance(parts, list) or not parts or not all(isinstance(p, str) and p for p in parts):
        raise ValueError("cfd.parts — непустой список имён деталей")
    values = project.params.resolve()

    def param(key, kind: str) -> float:
        if not isinstance(key, str) or key not in values or unit_kind(project.params[key].unit) != kind:
            raise ValueError(f"Для CFD нужен параметр {key!r} размерности {kind}")
        return _number(values[key])

    def length(x):
        return param(x, "length") if isinstance(x, str) else _number(x)

    step = step_mm or param(cfg["step"], "length")
    rho = param(cfg["density"], "density") * 1000
    nu = param(cfg["viscosity"], "kinematic_viscosity")
    model = cfg["model"]
    if model not in ("laminar", "kOmegaSST"):
        raise ValueError("cfd.model — laminar или kOmegaSST")
    scheme = cfg.get("momentum_scheme", "linearUpwind")
    if scheme not in ("linearUpwind", "upwind"):
        raise ValueError("cfd.momentum_scheme — linearUpwind или upwind")
    if scheme == "upwind" and model != "kOmegaSST":
        raise ValueError("Схема upwind доступна только для kOmegaSST")
    if not all(math.isfinite(v) and v > 0 for v in (step, rho, nu)):
        raise ValueError("Шаг, плотность и кинематическая вязкость должны быть положительными")
    solids = []
    for name, result in project.build(parts).items():
        if not result.ok:
            raise ValueError(f"Не собрать {name}: {result.line()}")
        solids.append(result.solid)
    if not solids:
        raise ValueError("Для CFD нет твёрдых тел")
    bb = np.array([bbox(s) for s in solids])
    bounds = np.array([bb[:, 0].min(0), bb[:, 1].max(0)])
    if not isinstance(cfg["ports"], list) or not 2 <= len(cfg["ports"]) <= 128:
        raise ValueError("Нужно от 2 до 128 портов [[cfd.ports]]")
    ports, caps = [], []
    for raw in cfg["ports"]:
        if not isinstance(raw, dict):
            raise ValueError("Каждый порт должен быть таблицей [[cfd.ports]]")
        name, kind = raw.get("name"), raw.get("type")
        if not isinstance(name, str) or not name.strip() or any(p.name == name for p in ports):
            raise ValueError("У каждого порта должно быть уникальное имя")
        keys = {"face", "bounds"} if "face" in raw else {"center", "normal", "size"}
        keys |= {"name", "type"}
        direction = ""
        flow = pressure = 0.
        curve = ()
        if kind in ("fan", "flow"):
            keys.add("direction")
            direction = raw.get("direction")
            if direction not in ("in", "out"):
                raise ValueError(f"Порт «{name}»: укажите direction = in или out")
        if kind == "fan":
            if "curve" in raw:
                keys.add("curve")
                pairs = raw["curve"]
                if not isinstance(pairs, list) or len(pairs) < 2 or not all(
                        isinstance(row, list) and len(row) == 2 for row in pairs):
                    raise ValueError("curve — список пар параметров расхода и напора")
                curve = tuple((param(q, "air_flow"), param(h, "stress")*1e6) for q, h in pairs)
            else:
                keys |= {"fan_flow", "fan_pressure"}
                curve = ((0., param(raw.get("fan_pressure"), "stress")*1e6),
                         (param(raw.get("fan_flow"), "air_flow"), 0.))
            pressure, flow = curve[0][1], curve[-1][0]
            if (curve[0][0] != 0 or curve[-1][1] != 0 or not 0 < pressure <= 1500
                    or any(b[0] <= a[0] or b[1] > a[1] for a, b in zip(curve, curve[1:]))):
                raise ValueError("Кривая вентилятора от нулевого расхода до нулевого напора: "
                                 "расход возрастает, напор не растёт и не превышает 1500 Па")
        elif kind == "flow":
            keys.add("flow")
            flow = param(raw.get("flow"), "air_flow")
            if flow <= 0:
                raise ValueError("Задайте положительный расход")
        elif kind == "pressure":
            keys.add("pressure")
            pressure = param(raw.get("pressure"), "stress")*1e6
        elif kind != "opening":
            raise ValueError("Тип порта — fan, flow, pressure или opening")
        if set(raw) != keys:
            raise ValueError(f"Порт «{name}»: проверьте поля {', '.join(sorted(set(raw) ^ keys))}")
        cap, normal = _cap(raw, bounds, length)
        caps.append(cap)
        ports.append(Port(name, kind, direction, normal, flow, pressure, curve))
    if all(p.kind == "flow" for p in ports):
        raise ValueError("Нужен хотя бы один порт с давлением, вентилятор или свободное окно")
    if not any(p.flow for p in ports) and len({p.pressure for p in ports}) < 2:
        raise ValueError("Для движения воздуха задайте расход, вентилятор или разность давлений")
    if all(p.direction == "in" for p in ports) or all(p.direction == "out" for p in ports):
        raise ValueError("Проверьте направления: нужны и приток, и отток")
    surface, patch = extract(solids, caps, ports)
    sections = {}
    if not isinstance(cfg.get("sections", []), list):
        raise ValueError("Сечения задаются списком [[cfd.sections]]")
    for item in cfg.get("sections", []):
        if not isinstance(item, dict) or set(item) != {"name", "bounds"}:
            raise ValueError("Для сечения нужны name и bounds")
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name in sections:
            raise ValueError("Сечениям нужны уникальные имена")
        if not isinstance(item["bounds"], list) or len(item["bounds"]) not in (6, 9):
            raise ValueError("Для сечения нужны две или три точки XYZ в мм")
        sections[name] = [length(x) for x in item["bounds"]]
        section_frame(sections[name])
    d = Domain(surface, patch, ports, step, rho, nu, model, sections, scheme)
    if max(d.span)/step > 2048 or np.prod(np.ceil(d.span/(2*step)) + 6) > MAX_CELLS:
        raise ValueError(f"Слишком мелкий шаг {step:g} мм для исходной сетки")
    if min(d.span) < step * 2:
        raise ValueError("Уменьшите шаг сетки, по толщине корпуса меньше двух ячеек")
    for p, area in zip(ports, d.areas):
        if area <= 0 or p.flow / (0.0036*area) > 50:
            raise ValueError(f"Порт «{p.name}»: скорость выше 50 м/с или нет прохода")
    return d
