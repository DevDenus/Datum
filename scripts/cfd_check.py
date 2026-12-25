"""Живой тест OpenFOAM для make cfd. Копии проектов и расчёты остаются во временном каталоге."""

from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

from datum.cfd.domain import prepare
from datum.cfd.foam import solve
from datum.cfd.results import flux, load, save
from datum.cfd.volume import streamlines
from datum.doc.project import Project


def main(root: Path) -> None:
    shutil.copytree(ROOT / "examples/airflow", root, ignore=shutil.ignore_patterns(".datum", "output"))
    project = Project.open(root)
    d = prepare(project, 4)
    result = solve(d)
    key = save(project, d, result, 4)
    _, data = load(project, key)
    # Отвод к дальней стенке, сам проход и возврат к оси выпуска.
    for rect, sign in (([0, 52, 0, 80, 52, 32], 1), ([80, 0, 0, 80, 80, 32], 1),
                       ([80, 52, 0, 160, 52, 32], -1)):
        q = flux(d, data, rect)
        print(f"{rect}: {q['net_m3h']:+.6f} м³/ч по {q['axis']}")
        np.testing.assert_allclose(q["net_m3h"], sign*d.flow, rtol=0.001)

    with (root / "params/base.yaml").open("a") as out:
        out.write((root / "params/fan.yaml").read_text())
    project = Project.open(root)
    cfg = project.manifest["cfd"]
    del cfg["flow"]
    cfg.update(fan_flow="FAN_FLOW", fan_pressure="FAN_HEAD")
    fan = prepare(project, 4)
    test = solve(fan)
    q = test["inlet_m3h"]
    head = fan.fan_pa * (1 - q/fan.flow)
    # Полный напор на входе совпадает с заданной характеристикой. Для
    # pressureInletOutletVelocity на входе скорость направлена по нормали.
    assert 0 < q < fan.flow and test["drop_pa"] < head
    print(f"Вентилятор: {q:.6f} из {fan.flow:g} м³/ч при полном напоре {head:.6g} Па.")


def check_decks(root: Path) -> None:
    shutil.copytree(ROOT / "examples/airflow-3d", root, ignore=shutil.ignore_patterns(".datum", "output"))
    project = Project.open(root)
    d = prepare(project, 4)
    result = solve(d)
    _, data = load(project, save(project, d, result, 4))
    for z in (16, 32):
        for x, sign in ((0, 1), (80, -1)):
            q = flux(d, data, [x, 0, z, x+80, 80, z])
            print(f"Полка Z={z} мм, X={x}…{x+80} мм: {q['net_m3h']:+.6f} м³/ч по Z")
            np.testing.assert_allclose(q["net_m3h"], sign*d.flow, rtol=0.001)
    lines = list(streamlines(d, result["faces"]))
    assert len(lines) == 24
    for path, cells, end in lines:
        assert end == "outlet" and path[:, 2].max()*d.step >= 36
        assert d.air[tuple(cells.T)].all()
    print("Все 24 линии проходят над центральной стенкой и достигают выхода.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        main(Path(work) / "корпус")
        check_decks(Path(work) / "ярусы")
