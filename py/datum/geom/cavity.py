"""Выделение связной полости из деталей и временных заглушек проёмов."""

import numpy as np
import trimesh

from datum.geom.booleans import union
from datum.geom.prims import box
from datum.geom.solid import Solid


def _ids(mesh) -> np.ndarray:
    return np.repeat(mesh.run_original_id, np.diff(mesh.run_index) // 3)


def enclosed_volume(parts: list[Solid], covers: list[Solid]) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Возвращает поверхность полости и номер заглушки на треугольник, −1 для стенки.

    После вычитания внешняя оболочка и стенки пустот имеют разные знаки
    объёма. Идентификаторы исходных тел сохраняются через булевы операции.
    """
    if not covers:
        raise ValueError("Для выделения полости нужны заглушки проёмов")
    caps = [cap.manifold.as_original() for cap in covers]
    body = union(parts).manifold
    sealed = union([body, *caps]).manifold
    lo, hi = np.array(sealed.bounding_box()).reshape(2, 3)
    outer = box(*np.column_stack((lo - 5, hi + 5)).ravel()).manifold
    ids = [c.original_id() for c in caps]
    candidates = []
    outside = []
    for shell in (outer - sealed).decompose():
        if shell.bounding_box()[0] < lo[0] - 1:
            continue
        mesh = shell.to_mesh64()
        labels = _ids(mesh)
        # Одна рамка может закрывать группу отверстий. Нельзя брать первую
        # камеру со всеми номерами, если часть той же рамки ведёт в другую.
        covered = np.isin(ids, labels)
        if shell.volume() < 0:
            # На внешней оболочке остаётся и внутренняя сторона заглушки,
            # если под ней есть второе отверстие в негерметичную камеру.
            for i in np.flatnonzero(covered):
                vertices, faces = np.unique(mesh.tri_verts[labels == ids[i]], return_inverse=True)
                part = trimesh.Trimesh(mesh.vert_properties[vertices, :3], faces.reshape(-1, 3), process=False)
                outside.append((i, part))
        elif shell.volume() > 0 and covered.any():
            candidates.append((shell, covered))
    if len(candidates) != 1 or not candidates[0][1].all():
        raise ValueError("Нет единой замкнутой полости со всеми портами. Утечка наружу, "
                         "перекрыто окно или камеры разобщены. Проверьте крышку и границы портов")
    # decompose отделяет также плавающие в полости тела (плата, радиатор).
    # Вычитаем их повторно, чтобы внутри не осталось воздуха в материале.
    air = candidates[0][0] - body
    # Внутри полой детали может остаться ещё одна изолированная камера.
    # Её положительная оболочка не касается заглушек выбранной полости.
    # У decompose в run_original_id остаются и тела с нулём треугольников.
    pockets = [s for s in air.decompose()
               if s.volume() > 0 and ids[0] not in _ids(s.to_mesh64())]
    if pockets:
        air = air - union(pockets).manifold
    mesh = air.to_mesh64()
    surface = trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)
    if not surface.is_volume:
        raise ValueError("Не удалось получить замкнутую поверхность воздуха")
    labels = _ids(mesh)
    patch = np.full(len(labels), -1, dtype=int)
    for i, oid in enumerate(ids):
        mask = labels == oid
        if not mask.any():
            raise ValueError(f"В полости потерян проём под заглушкой №{i+1}")
        patch[mask] = i
    for i, part in outside:
        # Свес рамки за край детали соединён с её боковиной. Отдельный
        # плоский участок на стороне полости ограничен стенками проёма.
        normal = surface.face_normals[patch == i][0]
        for piece in part.split(only_watertight=False, repair=False):
            if (piece.face_normals @ normal > .99999).all():
                raise ValueError(f"Часть проёма под заглушкой №{i+1} сообщается снаружи. "
                                 "Проверьте границы порта и незакрытые отверстия")
    return surface, patch
