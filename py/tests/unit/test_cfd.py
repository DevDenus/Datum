"""Область, результат и отказ без OpenFOAM. Сам решатель — отдельная проверка."""

import asyncio
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pytest

from datum.cfd import foam
from datum.cfd.domain import Domain, prepare, validate
from datum.cfd.pictures import section
from datum.cfd.results import flux, load, save
from datum.doc.project import Project

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/airflow"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "корпус"
    shutil.copytree(EXAMPLE, root, ignore=shutil.ignore_patterns(".datum", "__pycache__"))
    return Project.open(root)


def test_geometry_and_units(project):
    d = prepare(project)
    assert d.air.shape == (80, 40, 16)
    assert d.air.sum() == 32064
    assert d.rho == pytest.approx(1.2)
    assert d.speed == pytest.approx(.1)
    assert d.reynolds == pytest.approx(128)
    assert not project.unread_params(project.run_checks())
    assert d.air[40, 30, 8] and not d.air[40, 15, 8]
    coarse = prepare(project, 4)
    assert coarse.air.sum()*8 == d.air.sum()
    assert coarse.speed == pytest.approx(d.speed)


@pytest.mark.parametrize("step,reason", [(3, "совпадают"), (0.01, "мелкий"), (-1, "положительными")])
def test_bad_step(project, step, reason):
    with pytest.raises(ValueError, match=reason):
        prepare(project, step)


@pytest.mark.parametrize("damage,reason", [("gap", "Утечка"), ("inlet", "перекрыто"),
                                             ("wall", "несвязный")])
def test_no_silent_leaks(project, damage, reason):
    air = prepare(project, 4).air
    if damage == "gap":
        air[4, 0, 3] = True
    elif damage == "inlet":
        air[0, 4, 3] = False
    else:
        air[20] = False
    with pytest.raises(ValueError, match=reason):
        validate(air, [(3, 9, 2, 6)]*2)


def test_missing_solver_and_ranks(project, monkeypatch):
    d = prepare(project, 4)
    monkeypatch.setattr(foam.shutil, "which", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="OpenFOAM"):
        foam.solve(d)
    with pytest.raises(ValueError, match="процессов"):
        foam.solve(d, 99)


def test_cache_sections_signed_flux_and_stale(project):
    d = prepare(project, 4)
    n = int(d.air.sum())
    values = np.ones((n, 3))
    values[:, 1] = -1
    r = dict(velocity=values, pressure=np.zeros(n), faces=values, ranks=1, version="тест")
    key = save(project, d, r, 4)
    d, data = load(project, key)
    assert flux(d, data, [80, 0, 0, 80, 80, 32])["net_m3h"] == 36
    assert flux(d, data, [4, 52, 4, 76, 52, 28])["net_m3h"] == -108
    with pytest.raises(ValueError, match="нет открытых"):
        flux(d, data, [80, 0, 0, 80, 52, 32])
    png, glb, info = section(d, data[:, :3], data[:, 3], 4, "speed")
    assert png.startswith(b"\x89PNG") and glb.startswith(b"glTF") and info["tris"] > 0
    with pytest.raises(ValueError, match="отпечаток"):
        load(project, "../bad")
    project.manifest["cfd"]["model"] = "kOmegaSST"
    with pytest.raises(ValueError, match="устарело"):
        load(project, key)


def test_foam_field():
    assert foam._field("internalField uniform (1 0 0);", 3, width=3).shape == (3, 3)
    assert foam._field("value nonuniform List<scalar> 2 (1 -2);", 2, "value").tolist() == [1, -2]
    with pytest.raises(ValueError, match="размер"):
        foam._field("internalField nonuniform List<scalar> 1 (2);", 3)
    with pytest.raises(ValueError, match="Некорректное"):
        foam._field("internalField uniform nan;", 1)


def test_unconverged_does_not_publish(project, monkeypatch):
    d = prepare(project, 4)
    monkeypatch.setattr(foam.shutil, "which", lambda *a, **kw: "/bin/false")
    monkeypatch.setattr(foam.subprocess, "run", lambda *a, **kw:
                        foam.subprocess.CompletedProcess(a, 0, "Mesh OK.\nEnd\n"))
    with pytest.raises(ValueError, match="не сошёлся"):
        foam.solve(replace(d, model="kOmegaSST"))


def test_fan_is_an_alternative_to_fixed_flow(project, tmp_path):
    with (project.root / "params/base.yaml").open("a") as out:
        out.write((project.root / "params/fan.yaml").read_text())
    project = Project.open(project.root)
    cfg = project.manifest["cfd"]
    cfg.update(fan_pressure="FAN_HEAD", fan_flow="FAN_FLOW")
    with pytest.raises(ValueError, match="секция"):
        prepare(project)
    del cfg["flow"]
    d = prepare(project, 4)
    assert d.fan_pa == pytest.approx(.05)
    assert d.flow == pytest.approx(.30)
    foam.write_case(tmp_path, d, 1)
    assert "fanPressure" in (tmp_path / "0/p").read_text()
    assert "pressureInletOutletVelocity" in (tmp_path / "0/U").read_text()


def test_vertical_passages_are_preserved(tmp_path):
    root = tmp_path / "ярусы"
    shutil.copytree(EXAMPLE.parent / "airflow-3d", root, ignore=shutil.ignore_patterns(".datum", "output"))
    pr = Project.open(root)
    d = prepare(pr)
    assert d.air.sum() == 54544
    assert not d.air[40, :, :18].any()
    assert d.air[40, 20, 20]
    assert not d.air[25, 10, 16] and d.air[30, 10, 16]
    assert not pr.unread_params(pr.run_checks())


def test_streamlines_turn_up_and_down_without_cutting_walls():
    from datum.cfd.volume import streamlines

    # Путь шириной в одну ячейку с двумя вертикальными ступенями.
    air = np.zeros((5, 3, 5), bool)
    full = np.zeros((*air.shape, 3))
    route = [(0,1,1), (1,1,1), (1,1,2), (1,1,3), (2,1,3), (3,1,3), (3,1,2), (3,1,1), (4,1,1)]
    for p, q in zip(route, route[1:]):
        air[p] = air[q] = True
        delta = np.subtract(q, p)
        axis = int(np.flatnonzero(delta)[0])
        full[tuple(np.minimum(p, q))][axis] = delta[axis]
    d = Domain(air, np.zeros(3), 1, 1, 1.2, 1.5e-5, "laminar")
    lines = list(streamlines(d, full[air]))
    assert len(lines) == 24
    for points, cells, end in lines:
        assert end == "outlet"
        np.testing.assert_array_equal(cells, route)
        assert np.all(points[:-1] >= cells - 1e-8) and np.all(points[:-1] <= cells + 1 + 1e-8)
        assert np.all(points[1:] >= cells - 1e-8) and np.all(points[1:] <= cells + 1 + 1e-8)
    with pytest.raises(ValueError, match="внутри"):
        list(streamlines(d, full[air], [2, 1, 1]))
    assert list(streamlines(d, full[air], [2.5, 1.5, 3.5]))[0][2] == "outlet"


@pytest.mark.parametrize("factor", [1.0, 0.99])
def test_internal_imbalance_cannot_hide_behind_equal_inlet_and_outlet(monkeypatch, factor):

    d = Domain(np.ones((3, 1, 1), bool), np.zeros(3), 10, .036, 1.2, 1.5e-5, "laminar")
    monkeypatch.setattr(foam.shutil, "which", lambda name, **kwargs: name)

    def fake_run(cmd, cwd, **kwargs):
        if cmd[0] == "checkMesh":
            return foam.subprocess.CompletedProcess(cmd, 0, "Mesh OK.")
        out = cwd / "20"
        out.mkdir()
        (out / "U").write_text("internalField uniform (0.1 0 0);")
        (out / "p").write_text("internalField uniform 0;")
        (out / "phi").write_text(
            f"internalField nonuniform List<scalar> 2 (1e-5 {factor*1e-5});\n"
            "inlet { value uniform -1e-5; } outlet { value uniform 1e-5; }")
        return foam.subprocess.CompletedProcess(cmd, 0, "SIMPLE solution converged in 20 iterations")

    monkeypatch.setattr(foam.subprocess, "run", fake_run)
    if factor == 1:
        assert foam.solve(d)["balance"] < 1e-12
    else:
        with pytest.raises(ValueError, match="баланс"):
            foam.solve(d)


def test_closed_streamline_is_bounded_and_stagnation_is_explicit():
    from datum.cfd.volume import _trace

    air = np.ones((2, 2, 1), bool)
    plus = np.zeros((*air.shape, 3))
    minus = np.zeros_like(plus)
    seed = np.array([.5, .5, .5])
    assert _trace(air, minus, plus, seed, 12)[2] == "stagnation"
    plus[0, 0, 0, 0] = minus[1, 0, 0, 0] = 1
    plus[1, 0, 0, 1] = minus[1, 1, 0, 1] = 1
    plus[0, 1, 0, 0] = minus[1, 1, 0, 0] = -1
    plus[0, 0, 0, 1] = minus[0, 1, 0, 1] = -1
    points, cells, end = _trace(air, minus, plus, seed, 12)
    assert end == "limit" and len(cells) == 12
    assert (points >= 0).all() and (points <= air.shape).all()


def test_vectors_do_not_skip_a_thin_layer():
    from datum.cfd.volume import volume

    # При шаге 2 все центры блоков лежат в стенках узкого канала.
    air = np.zeros((40, 20, 8), bool)
    air[:, 4, 2] = True
    validate(air, [(4, 5, 2, 3)] * 2)
    d = Domain(air, np.zeros(3), 1, 0.00036, 1.2, 1.5e-5, "laminar")
    velocity = np.tile([0.1, 0., 0.], (int(air.sum()), 1))
    _, glb, _, stats = volume(d, velocity, np.zeros_like(velocity), "vectors")
    assert glb.startswith(b"glTF") and stats["count"] > 0
    assert stats["z_range_mm"] == [2.5, 2.5]


@pytest.mark.parametrize("view", ["section", "volume", "run"])
def test_changed_input_during_render_does_not_replace_current_geometry(project, monkeypatch, view):
    from datum.tools.ops_cfd import cfd_run, cfd_section, cfd_volume

    d = prepare(project, 4)
    data = np.zeros((int(d.air.sum()), 3))
    key = save(project, d, dict(velocity=data, faces=data, pressure=data[:, 0], ranks=1, version="тест"), 4)

    def change_flow(*args):
        path = project.root / "params/base.yaml"
        path.write_text(path.read_text().replace("0.13824", "0.12"))
        pic = b"png", b"glb", dict(tris=1, verts=3)
        return pic if view == "section" else (*pic, {"count": 1, "outlet": 1})

    if view == "section":
        monkeypatch.setattr("datum.cfd.pictures.section", change_flow)
        out = asyncio.run(cfd_section(str(project.root), key, 12))
    else:
        monkeypatch.setattr("datum.cfd.volume.volume", change_flow)
        if view == "volume":
            out = asyncio.run(cfd_volume(str(project.root), key))
        else:
            monkeypatch.setattr(foam, "solve", lambda d, ranks: dict(
                velocity=data, faces=data, pressure=data[:, 0], ranks=ranks, version="тест",
                inlet_m3h=d.flow, outlet_m3h=d.flow, backflow_m3h=0, drop_pa=0,
                iterations=1, seconds=0.1, balance=0))
            out = asyncio.run(cfd_run(str(project.root), step=4))
    assert "events" not in out
    assert "устарело" in out["error"]


def test_cancel_removes_openfoam_case(project, tmp_path, monkeypatch):
    from datum.build.worker import BuildWorker

    d = prepare(project, 4)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(foam.shutil, "which", lambda name, **kwargs: name)
    ready = tmp_path / "ready"

    def pause(cmd, cwd, **kwargs):
        ready.write_text(str(cwd))
        time.sleep(20)

    monkeypatch.setattr(foam.subprocess, "run", pause)
    with BuildWorker(foam.solve, (d,)).start() as worker:
        deadline = time.monotonic() + 5
        while (not ready.exists() or not ready.stat().st_size) and time.monotonic() < deadline:
            time.sleep(.01)
        case = Path(ready.read_text())
        assert (case / "system/controlDict").is_file()
        worker.cancel()
        assert worker.wait().status == "cancelled"
    assert not case.exists()
