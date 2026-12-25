"""Именованные границы snappyHexMesh и чтение polyMesh v1912 в миллиметрах."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import re

import numpy as np

from .domain import Domain, MAX_CELLS


def header(name: str, kind: str) -> str:
    return f"FoamFile\n{{ version 2.0; format ascii; class {kind}; object {name}; }}\n"


@dataclass
class Mesh:
    points: np.ndarray
    nodes: np.ndarray     # вершины граней подряд
    offsets: np.ndarray   # диапазон одной грани [offsets[i], offsets[i+1])
    owner: np.ndarray
    other: np.ndarray     # соседняя ячейка, -1 стенка, -2-i порт i

    @cached_property
    def fc(self) -> np.ndarray:
        return np.add.reduceat(self.points[self.nodes], self.offsets[:-1]) / np.diff(self.offsets)[:, None]

    @cached_property
    def areas(self) -> np.ndarray:
        a = self.points[self.nodes]
        b = np.roll(a, -1, axis=0)
        b[self.offsets[1:]-1] = a[self.offsets[:-1]]
        return np.add.reduceat(np.cross(a, b), self.offsets[:-1]) / 2

    @cached_property
    def centers(self) -> np.ndarray:
        # Опорная точка ячейки — среднее центров её граней.
        inside = self.other >= 0
        ids = np.r_[self.owner, self.other[inside]]
        weights = np.vstack((self.fc, self.fc[inside]))
        return np.column_stack([np.bincount(ids, a) for a in weights.T])/np.bincount(ids)[:, None]

    @cached_property
    def incidence(self):
        inside = np.flatnonzero(self.other >= 0)
        cells = np.r_[self.owner, self.other[inside]]
        faces = np.r_[np.arange(len(self.owner)), inside]
        return np.r_[0, np.cumsum(np.bincount(cells))], faces[cells.argsort(kind="stable")]

    def cell_faces(self, i: int) -> np.ndarray:
        starts, faces = self.incidence
        return faces[starts[i]:starts[i+1]]

    def polygon(self, i: int) -> np.ndarray:
        return self.points[self.nodes[self.offsets[i]:self.offsets[i+1]]]


def _inside(d: Domain, step: float) -> np.ndarray:
    """Середина отрезка внутри CAD. Сдвиг вдоль луча уводит от плоскостей blockMesh."""
    surface = d.surface
    ids = np.argsort(-surface.area_faces)[:32]
    best = 0.
    point = None
    scale = np.linalg.norm(d.span)
    for i in ids:
        origin = surface.triangles_center[i]
        n = surface.face_normals[i]
        hits = surface.ray.intersects_location([origin - n*1e-6], [-n])[0]
        if len(hits):
            length = np.linalg.norm(hits-origin, axis=1).min()
            if length > best:
                best = length
                point = origin - n*length*0.473
    if point is None or best < step:
        raise ValueError("Нет внутренней точки для snappyHexMesh. Уменьшите шаг")
    candidate = point + np.array([.037, .051, .069])*min(step, scale)
    if not surface.contains([candidate])[0]:
        raise ValueError("Точка для snappyHexMesh вне воздуха. Проверьте узкие проходы")
    return candidate/1000


def write_surface(case: Path, d: Domain) -> None:
    folder = case / "constant/triSurface"
    folder.mkdir(exist_ok=True)
    # В словарях и путях только сгенерированные идентификаторы. Имена из
    # проекта, в том числе кириллические, используются лишь в отчёте.
    with (folder/"air.stl").open("w", encoding="ascii") as f:
        for i in range(-1, len(d.ports)):
            name = "walls" if i < 0 else f"port{i}"
            print("solid", name, file=f)
            for k in np.flatnonzero(d.patch == i):
                print("facet normal", *d.surface.face_normals[k], "\nouter loop", file=f)
                for xyz in d.surface.triangles[k] / 1000:
                    print("vertex", *xyz, file=f)
                print("endloop\nendfacet", file=f)
            print("endsolid", name, file=f)


def write_mesh(case: Path, d: Domain, step: float, local: bool) -> None:
    size = 2*step
    shape = np.ceil(d.span/size) + 6
    if max(shape) > 2048 or np.prod(shape) > MAX_CELLS or (
            not local and d.surface.volume/step**3 > MAX_CELLS):
        raise ValueError(f"Сетка превышает бюджет {MAX_CELLS} ячеек. Увеличьте шаг")
    nx, ny, nz = shape.astype(int)
    a, b, c = d.surface.bounds[0] - 3*size
    x, y, z = (a, b, c) + shape*size
    inside = " ".join(map(str, _inside(d, step)))

    def put(name: str, s: str):
        (case/"system"/name).write_text(header(name, "dictionary") + s, encoding="ascii")

    put("blockMeshDict", f"""
scale 0.001;
vertices
(
 ({a} {b} {c}) ({x} {b} {c}) ({x} {y} {c}) ({a} {y} {c})
 ({a} {b} {z}) ({x} {b} {z}) ({x} {y} {z}) ({a} {y} {z})
);
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1));
edges ();
boundary (outside {{type patch; faces ((0 4 7 3)(1 2 6 5)(0 1 5 4)(3 7 6 2)(0 3 2 1)(4 5 6 7));}});
mergePatchPairs ();
""")
    put("surfaceFeatureExtractDict", """
air.stl { extractionMethod extractFromSurface; extractFromSurfaceCoeffs { includedAngle 135; } writeObj no; }
""")
    put("meshQualityDict", '#includeEtc "caseDicts/mesh/generation/meshQualityDict.cfg"\n')
    names = [f"port{i}" for i in range(len(d.ports))] + ["walls"]
    regions = "\n".join(f"{n} {{ name {n}; }}" for n in names)
    patches = "\n".join(f"{n} {{ level (1 1); patchInfo {{ type {'wall' if n=='walls' else 'patch'}; }} }}"
                         for n in names)
    refine = "" if local else "air { mode inside; levels ((1E15 1)); }"
    put("snappyHexMeshDict", f"""
#includeEtc "caseDicts/mesh/generation/snappyHexMeshDict.cfg"
addLayers false;
geometry {{ air.stl {{ type triSurfaceMesh; name air; regions {{ {regions} }} }} }}
castellatedMeshControls
{{
 maxGlobalCells {MAX_CELLS};
 maxLocalCells {MAX_CELLS};
 minRefinementCells 0;
 features ( {{ file "air.eMesh"; level 1; }} );
 refinementSurfaces {{ air {{ level (1 1); regions {{ {patches} }} }} }}
 refinementRegions {{ {refine} }}
 locationInMesh ({inside});
}}
snapControls
{{
 nSolveIter 40;
 implicitFeatureSnap false;
 explicitFeatureSnap true;
 multiRegionFeatureSnap true;
}}
addLayersControls {{ layers {{}} }}
""")


def read_mesh(case: Path, ports: int) -> Mesh:
    folder = case/"constant/polyMesh"

    def rows(name: str) -> str:
        data = (folder/name).read_text()
        match = re.search(r"\n\s*\d+\s*\(\s*\n", data)
        if not match:
            raise ValueError(f"Нет списка polyMesh/{name} в формате ASCII")
        return data[match.end():].split("\n)")[0]

    points = np.fromstring(rows("points").replace("(", " ").replace(")", " "), sep=" ").reshape(-1, 3)*1000
    faces = rows("faces")
    lengths = np.fromiter((int(s[:s.index("(")]) for s in faces.splitlines() if s.strip()), dtype=np.int64)
    nodes = np.fromstring(re.sub(r"\d+\(", "", faces).replace(")", " "), sep=" ", dtype=np.int32)
    offsets = np.r_[0, lengths.cumsum()]
    owner = np.fromstring(rows("owner"), sep=" ", dtype=np.int32)
    neighbour = np.fromstring(rows("neighbour"), sep=" ", dtype=np.int32)
    if (len(owner) != len(lengths) or offsets[-1] != len(nodes) or (lengths < 3).any()
            or min(nodes) < 0 or max(nodes) >= len(points)):
        raise ValueError("Грани polyMesh не согласуются с вершинами")
    other = np.full_like(owner, -ports-2)
    other[:len(neighbour)] = neighbour
    bc = rows("boundary")
    for i in range(-1, ports):
        key = "walls" if i < 0 else f"port{i}"
        found = re.search(r"\b"+key+r"\s*\{[^}]*nFaces\s+(\d+);\s+startFace\s+(\d+)", bc)
        if not found or int(found[1]) == 0:
            raise ValueError(f"Потеряна граница {key}. Проверьте положение окна и шаг")
        n, start = map(int, found.groups())
        other[start:start+n] = -2-i
    if (other < -ports-1).any():
        raise ValueError("Незаявленная внешняя граница в polyMesh")
    return Mesh(points, nodes, offsets, owner, other)
