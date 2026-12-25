"""Живые проверки CPU/OpenFOAM на временных копиях проектов."""

import asyncio
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

from datum.cfd.domain import Domain, Port, _cap, extract, prepare
from datum.cfd.foam import solve
from datum.cfd.results import flux, load, save
from datum.cfd.volume import streamlines
from datum.doc.params_edit import set_fields
from datum.doc.project import Project
from datum.geom import cyl_x, diff, rotate
from datum.tools.ops_cfd import cfd_run


def run(pr, step=0):
    d = prepare(pr, step)
    result = solve(d)
    assert result["balance"] <= .001 and not result["attempts"][-1]["errors"]
    _, data = load(pr, save(pr, d, result, step))
    print(pr.root.name, result["attempts"][-1]["cells"], "ячеек, баланс", result["balance"])
    for p in result["ports"]:
        print(f"  {p['name']}: {p['net_m3h']:+.6f} м³/ч")
    return d, result, data


def check_baffle(pr):
    d, result, data = run(pr, 4)
    for rect, sign in (([0, 52, 0, 80, 52, 32], 1), ([80, 0, 0, 80, 80, 32], 1),
                       ([80, 52, 0, 160, 52, 32], -1)):
        q = flux(data["mesh"], data["phi"], rect)
        np.testing.assert_allclose(q["net_m3h"], sign*d.ports[0].flow, rtol=.001)
    with (pr.root / "params/base.yaml").open("a") as out:
        out.write((pr.root / "params/fan.yaml").read_text())
    pr = Project.open(pr.root)
    inlet = pr.manifest["cfd"]["ports"][0]
    del inlet["flow"]
    inlet.update(type="fan", fan_flow="FAN_FLOW", fan_pressure="FAN_HEAD")
    fan, result, _ = run(pr, 4)
    q = result["inlet_m3h"]
    head = fan.ports[0].pressure * (1-q/fan.ports[0].flow)
    assert 0 < q < fan.ports[0].flow and result["drop_pa"] < head


def check_decks(pr):
    d, _, data = run(pr, 4)
    for z in (16, 32):
        for x, sign in ((0, 1), (80, -1)):
            q = flux(data["mesh"], data["phi"], [x, 0, z, x+80, 80, z])
            np.testing.assert_allclose(q["net_m3h"], sign*d.ports[0].flow, rtol=.001)
    lines = list(streamlines(data["mesh"], data["phi"]))
    assert len(lines) == 24
    for path, cells, source, end in lines:
        assert (source, end) == (-2, -3) and path[:, 2].max() >= 36
        assert np.all(cells >= 0)
    print("Все 24 линии проходят над центральной стенкой и достигают выхода.")


def check_round(pr):
    d, result, data = run(pr)
    _, up, down = result["ports"]
    assert 0 < up["net_m3h"] < down["net_m3h"]
    np.testing.assert_allclose(flux(data["mesh"], data["phi"], d.sections["Над полкой"])["net_m3h"],
                               up["net_m3h"], rtol=.001)
    fan, upper, _ = pr.manifest["cfd"]["ports"]
    fan["direction"] = "out"
    _, result, _ = run(pr)
    assert [p["net_m3h"] > 0 for p in result["ports"]] == [True, False, False]
    fan["direction"] = "in"
    upper.update(type="fan", direction="out", curve=fan["curve"])
    _, result, _ = run(pr)
    assert all(p["fan_head_pa"] > 0 for p in result["ports"][:2])
    # Меняем одно отверстие на временной копии. При равных диаметрах
    # симметрия относительно полки должна восстановить равные расходы.
    params = pr.root / "params/base.yaml"
    params.write_text(set_fields(params.read_text(), "UPPER", {"value": 12}))
    _, symmetric, _ = run(Project.open(pr.root))
    np.testing.assert_allclose([p["out_share"] for p in symmetric["ports"][1:]], [.5, .5], atol=.001)
    assert symmetric["inlet_m3h"] > up["net_m3h"] + down["net_m3h"]


def check_chambers(pr):
    d, result, data = run(pr)
    lower, upper, side, top = [p["net_m3h"] for p in result["ports"]]
    assert lower < 0 and upper < 0 and side > 0 and top > 0
    q = {name: flux(data["mesh"], data["phi"], rect)["net_m3h"] for name, rect in d.sections.items()}
    np.testing.assert_allclose([q["Верхний канал"], q["Нижний канал"], q["Между камерами"]],
                               [top, side, top+upper], rtol=.001)
    lines = list(streamlines(data["mesh"], data["phi"]))
    assert {s for _, _, s, _ in lines} == {-2, -3}
    assert {e for _, _, _, e in lines} == {-4, -5}


def check_fan(pr):
    # Задан только приток. Проверяем, как он делится между одинаковыми окнами.
    result = asyncio.run(cfd_run(str(pr.root)))
    assert result.get("ok"), result.get("error")
    print(pr.root.name, result["summary"])
    assert result["momentum_scheme"] == "upwind" and "первого порядка" in result["summary"]
    assert result["events"][0]["cfd_summary"] == result["summary"]
    assert "upwind" in result["events"][0]["cfd_legend"][2]
    assert result["balance"] <= .001 and not result["attempts"][-1]["errors"]
    np.testing.assert_allclose(result["inlet_m3h"], 60, rtol=.001)
    np.testing.assert_allclose([p["out_share"] for p in result["ports"][1:]], [.5, .5], atol=.001)


def check_rotated():
    # Торцы повёрнутого цилиндра не лежат на плоскостях исходной сетки.
    body = diff(cyl_x(36, 0, 72, n=80), [cyl_x(30, 8, 64, n=80), cyl_x(16, -1, 73, n=64)])
    axis = np.array([np.sqrt(3)/2, .5, 0.])
    caps, ports = [], []
    for x, sign in ((0, -1), (72, 1)):
        cap, n = _cap(dict(center=(x*axis).tolist(), normal=(sign*axis).tolist(),
                           size=[20, 20]), None, float)
        caps.append(cap)
        ports.append(Port(str(x), "pressure", "", n, pressure=.01 if x == 0 else 0.))
    air, patch = extract([rotate(body, rz=30)], caps, ports)
    d = Domain(air, patch, ports, 2., 1.2, 1.5e-5, "laminar", {})
    result = solve(d)
    assert result["drop_pa"] > 0 and result["ports"][0]["net_m3h"] < 0
    a = 36*axis
    b = 22*np.array([-.5, np.sqrt(3)/2, 0])
    c = np.array([0, 0, 22])
    section = np.concatenate((a-b-c, a+b-c, a-b+c))
    rate = flux(result["mesh"], result["phi"], section.tolist())
    np.testing.assert_allclose(rate["net_m3h"], result["inlet_m3h"], rtol=.001)
    print("Корпус под 30°, шаги", [q["step_mm"] for q in result["attempts"]],
          "мм, расход через наклонное сечение", rate["net_m3h"], "м³/ч")


if __name__ == "__main__":
    check_rotated()
    with tempfile.TemporaryDirectory() as work:
        for folder, check in (("airflow", check_baffle), ("airflow-3d", check_decks),
                              ("airflow-round", check_round), ("airflow-chambers", check_chambers),
                              ("airflow-fan", check_fan)):
            path = shutil.copytree(ROOT/"examples"/folder, Path(work)/folder,
                                   ignore=shutil.ignore_patterns(".datum", "output", "__pycache__"))
            check(Project.open(path))
