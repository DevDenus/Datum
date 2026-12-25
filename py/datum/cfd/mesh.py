"""Запись декартовой сетки polyMesh без интерполяции между Datum и OpenFOAM."""

from pathlib import Path

import numpy as np

from .domain import Domain


def header(name: str, kind: str) -> str:
    return f"FoamFile\n{{ version 2.0; format ascii; class {kind}; object {name}; }}\n"


def _write(root: Path, name: str, kind: str, rows: np.ndarray, fmt: str) -> None:
    with (root / name).open("w", encoding="ascii") as f:
        f.write(header(name, kind) + f"{len(rows)}\n(\n")
        np.savetxt(f, rows, fmt=fmt)
        f.write(")\n")


def write_mesh(case: Path, d: Domain) -> tuple[np.ndarray, np.ndarray]:
    """Внутренние грани (owner → neighbour) первыми, затем вход, выход и стенки."""
    mesh = case / "constant/polyMesh"
    mesh.mkdir(parents=True)
    pos = np.argwhere(d.air)
    ids = np.full(d.air.shape, -1, dtype=int)
    ids[d.air] = np.arange(len(pos))
    padded = np.pad(ids, 1, constant_values=-1)
    # Грани +X,+Y,+Z против часовой стрелки снаружи. Обратные разворачиваем.
    corners = np.array([[[1,0,0],[1,1,0],[1,1,1],[1,0,1]],
                        [[0,1,0],[0,1,1],[1,1,1],[1,1,0]],
                        [[0,0,1],[1,0,1],[1,1,1],[0,1,1]]])
    corners = np.concatenate([corners, 1 - corners[:, ::-1]])
    shifts = np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
    near = np.column_stack([padded[tuple((pos + 1 + s).T)] for s in shifts])
    # При нумерации xyz быстрее всех меняется z. Внутри владельца — по номеру соседа.
    owner, reverse = np.nonzero(near[:, 2::-1] >= 0)
    direction = 2 - reverse
    neighbour = near[owner, direction]
    idx, side = np.nonzero(near == -1)
    inlet = (side == 3) & (pos[idx, 0] == 0)
    outlet = (side == 0) & (pos[idx, 0] == d.air.shape[0] - 1)
    patches = {"inlet": inlet, "outlet": outlet, "walls": ~(inlet | outlet)}
    boundary = header("boundary", "polyBoundaryMesh") + "3\n(\n"
    start = len(owner)
    for name, mask in patches.items():
        kind = "wall" if name == "walls" else "patch"
        count = int(mask.sum())
        boundary += f"{name} {{ type {kind}; nFaces {count}; startFace {start}; }}\n"
        start += count
    (mesh / "boundary").write_text(boundary + ")\n", encoding="ascii")
    order = np.concatenate([np.flatnonzero(m) for m in patches.values()])
    all_owners = np.concatenate([owner, idx[order]])
    sides = np.concatenate([direction, side[order]])
    shape = np.array(d.air.shape) + 1
    stride = np.array([shape[1]*shape[2], shape[2], 1])
    points = (pos @ stride)[all_owners, None] + (corners @ stride)[sides]
    used, remap = np.unique(points.ravel(), return_inverse=True)
    coords = np.column_stack(np.unravel_index(used, shape))
    _write(mesh, "points", "vectorField", (d.origin + coords*d.step) / 1000, "(%.12g %.12g %.12g)")
    _write(mesh, "faces", "faceList", remap.reshape(-1, 4), "4(%d %d %d %d)")
    _write(mesh, "owner", "labelList", all_owners, "%d")
    _write(mesh, "neighbour", "labelList", neighbour, "%d")
    return owner, direction
