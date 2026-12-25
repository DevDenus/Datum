"""Булевы операции, polyMesh и диагностика без установленного OpenFOAM."""

import asyncio
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pytest

from datum.cfd import foam
from datum.cfd.domain import Port, _cap, extract, prepare
from datum.cfd.mesh import Mesh
from datum.cfd.pictures import section
from datum.cfd.results import cell, flux, load, save
from datum.cfd.volume import streamlines, volume
from datum.doc.params_edit import set_fields
from datum.doc.project import Project
from datum.geom import box, diff, rotate

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/airflow"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "корпус"
    shutil.copytree(EXAMPLE, root, ignore=shutil.ignore_patterns(".datum", "__pycache__", "output"))
    return Project.open(root)


@pytest.fixture
def field():
    # Две кубические ячейки со сквозным потоком 1 м³/ч по +X.
    points = np.array([[x,y,z] for x in range(3) for y,z in [(0,0),(1,0),(1,1),(0,1)]], float)
    faces = [[4,5,6,7], [3,2,1,0], [8,9,10,11]]
    for x in (0,4):
        for i in range(4):
            a, b = x+i, x+(i+1)%4
            faces.append([a,b,b+4,a+4])
    mesh = Mesh(points, np.array(faces).ravel(), np.arange(0,45,4),
                np.array([0,0,1]+[0]*4+[1]*4), np.array([1,-2,-3]+[-1]*8))
    return dict(mesh=mesh, phi=np.array([1.,-1.,1.]+[0.]*8), pressure=np.array([1.,0.]),
                attempts=[dict(cells=2, step_mm=4, local=False, max_skew=0, max_non_ortho=0,
                               port_area_errors=[0.,0.], errors=[])],
                velocity=np.array([[1.,0,0],[1.,0,0]]), version="тест", ranks=1)


@pytest.mark.parametrize("name,volume_mm3,areas", [
    ("airflow", 256512, [384,384]),
    ("airflow-3d", 436352, [288,288]),
    ("airflow-round", 48879.78, [200.7391,50.18478,112.91574]),
    ("airflow-chambers", 88*40*40 - 60*40*4 + 3*16*12*4 + 16*16*4, [192,192,192,256]),
    ("airflow-fan", 108*108*228 + 2*3024*12 + 25*7233.063, [7233.063,3024,3024]),
])
def test_automatic_air_and_units(name, volume_mm3, areas):
    pr = Project.open(EXAMPLE.parent/name)
    d = prepare(pr)
    assert d.surface.is_volume and d.surface.volume == pytest.approx(volume_mm3)
    np.testing.assert_allclose(d.areas, areas, rtol=1e-5)
    assert d.rho == pytest.approx(1.2)
    assert not pr.unread_params(pr.run_checks())
    if name == "airflow-3d":
        assert d.surface.contains([[80,20,20],[80,20,40]]).tolist() == [False, True]


@pytest.mark.parametrize("step,reason", [(0.01, "мелкий"), (-1, "положительными"), (20, "толщине")])
def test_bad_step(project, step, reason):
    with pytest.raises(ValueError, match=reason):
        prepare(project, step)


@pytest.mark.parametrize("damage", ["leak", "blocked", "disconnected", "overlap"])
def test_no_silent_leaks(project, damage):
    cfg = project.manifest["cfd"]
    if damage == "leak":
        cfg["parts"].remove("крышка")
    elif damage == "blocked":
        cfg["ports"][0]["bounds"] = [5,10,12,16]
    elif damage == "overlap":
        cfg["ports"][0]["face"] = "+X"
    else:
        p = project.root/"parts/case.py"
        p.write_text(p.read_text().replace("P.W-P.T-P.GAP", "P.W-P.T"))
        project = Project.open(project.root)
    with pytest.raises(ValueError, match="полости|Пересекаются"):
        prepare(project)


def test_rotated_body_and_floating_obstacle():
    body = diff(box(0,20,0,20,0,20), [box(2,18,2,18,2,18),box(-1,21,5,15,5,15)])
    parts = [rotate(s, rz=45) for s in (body, box(7,8,7,8,7,8))]
    caps, ports = [], []
    for x, sign in ((0,-1), (20,1)):
        c = np.array([x-10,x+10,10*np.sqrt(2)])/np.sqrt(2)
        cap, n = _cap(dict(center=c.tolist(), size=[12,12], normal=[sign, sign, 0]), None, float)
        caps.append(cap)
        ports.append(Port(str(x),"opening","",n))
    air, patch = extract(parts, caps, ports)
    assert air.volume == pytest.approx(4495 - 2*100*1e-4)
    np.testing.assert_allclose(np.bincount(patch+1, weights=air.area_faces)[1:], [100,100])


def test_decimal_frame_matches_cached_cad_without_closing_real_gaps(project):
    params = project.root / "params/base.yaml"
    text = params.read_text()
    for key, value in (("L", 160.2), ("Y0", 12.2), ("Y1", 36.2)):
        text = set_fields(text, key, {"value": value})
    params.write_text(text)
    pr = Project.open(project.root)
    inlet, outlet = pr.manifest["cfd"]["ports"]
    del outlet["face"], outlet["bounds"]
    outlet.update(center=[160.2, 24.2, 16], normal=[1, 0, 0], size=[24, 16])
    np.testing.assert_allclose(prepare(pr).areas, [384, 384], rtol=1e-6)
    inlet["bounds"][0] = 12.21
    with pytest.raises(ValueError, match="полости"):
        prepare(pr)


def test_one_cover_must_not_lose_openings_in_a_second_chamber():
    from datum.geom.cavity import enclosed_volume

    cuts = [box(2,38,2,18,2,18), box(2,38,22,38,2,18),
            box(-1,41,5,15,5,15), box(-1,5,25,35,5,15)]
    caps = [box(-.1,0,4,36,4,16), box(40,40.1,4,16,4,16)]
    case = diff(box(0,40,0,40,0,20), cuts)
    with pytest.raises(ValueError, match="разобщены"):
        enclosed_volume([case], caps)
    connected = diff(case, [box(10,30,17,23,5,15)])
    air, patch = enclosed_volume([connected], caps)
    np.testing.assert_allclose(np.bincount(patch+1, weights=air.area_faces)[1:], [200, 100])


def test_common_inlet_over_a_leaking_chamber_and_an_overhanging_frame():
    from datum.geom.cavity import enclosed_volume

    cuts = [box(2,38,2,18,2,18), box(2,38,22,38,2,18),
            box(-1,41,5,15,5,15), box(-1,41,25,35,5,15)]
    case = diff(box(0,40,0,40,0,20), cuts)
    inlet = box(-.1,0,-1,41,-1,21)
    with pytest.raises(ValueError, match="сообщается снаружи"):
        enclosed_volume([case], [inlet, box(40,40.1,4,16,4,16)])
    connected = diff(case, [box(10,30,17,23,5,15)])
    air, patch = enclosed_volume([connected], [inlet, box(40,40.1,4,36,4,16)])
    np.testing.assert_allclose(np.bincount(patch+1, weights=air.area_faces)[1:], [200, 200])


def test_sealed_cavity_inside_detached_component_is_excluded():
    from datum.geom.cavity import enclosed_volume

    case = diff(box(0,20,0,20,0,20), [box(2,18,2,18,2,18), box(-1,21,5,15,5,15)])
    part = diff(box(6,14,6,14,6,14), [box(7,13,7,13,7,13)])
    caps = [box(-.1,0,4,16,4,16), box(20,20.1,4,16,4,16)]
    air, _ = enclosed_volume([case, part], caps)
    assert air.volume == pytest.approx(4496 - 512)
    assert air.contains([[10,10,10], [4,4,4]]).tolist() == [False, True]


def test_missing_solver_and_ranks(project, monkeypatch):
    d = prepare(project, 4)
    monkeypatch.setattr(foam.shutil, "which", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="OpenFOAM"):
        foam.solve(d)
    with pytest.raises(ValueError, match="процессов"):
        foam.solve(d, 99)


def test_cache_sections_signed_flux_and_stale(project, field):
    d = prepare(project, 4)
    key = save(project, d, field, 4)
    d, data = load(project, key)
    mesh = data["mesh"]
    assert cell(mesh, [1.25, .6, .2]) == 1
    assert flux(mesh,data["phi"],[1,0,0,1,1,1])["net_m3h"] == 1
    assert flux(mesh,-data["phi"],[1,0,0,1,1,1])["negative_m3h"] == -1
    a, b, c = [1.5, 0, 0], [.5, 1, 0], [1.5, 0, 1]
    assert flux(mesh,data["phi"],a+b+c)["net_m3h"] == 1
    assert flux(mesh,data["phi"],a+c+b)["net_m3h"] == -1
    with pytest.raises(ValueError, match="перпендикулярны"):
        flux(mesh,data["phi"],a+b+[0, 1, 1])
    with pytest.raises(ValueError, match="нет открытых"):
        flux(mesh,data["phi"],[5,0,0,5,1,1])
    for n in (None, [1,1,1]):
        png, glb, info = section(d, data, .5, "speed", n)
        assert png.startswith(b"\x89PNG") and glb.startswith(b"glTF") and info["tris"] > 0
    with pytest.raises(ValueError, match="отпечаток"):
        load(project, "../bad")
    project.manifest["cfd"]["ports"][1]["name"] = "Новый выпуск"
    with pytest.raises(ValueError, match="устарело"):
        load(project, key)


def test_internal_imbalance_cannot_hide_behind_equal_inlet_and_outlet(field):
    assert foam._balance(field["mesh"], field["phi"], 1) == 0
    field["phi"][0] *= .99
    with pytest.raises(ValueError, match="баланс"):
        foam._balance(field["mesh"], field["phi"], 1)


def test_mesh_of_saved_field_keeps_ports_without_running_solver(project, field, monkeypatch):
    from datum.tools.ops_cfd import cfd_mesh

    key = save(project, prepare(project, 4), field, 4)
    monkeypatch.setattr(foam, "solve", lambda *a, **kw: pytest.fail("Повторный запуск OpenFOAM"))
    monkeypatch.setattr("datum.viz.render.render_views", lambda *a, **kw: b"png")
    out = asyncio.run(cfd_mesh(str(project.root), field=key))
    assert out["ok"] and out["field"] == key and out["attempts"] == field["attempts"]
    assert out["events"][0]["cfd_ports"] == ["Приток", "Выпуск"]
    assert "нельзя изменить шаг" in asyncio.run(cfd_mesh(str(project.root), step=2, field=key))["error"]


def test_cfd_cache_budget_keeps_the_whole_published_result(project, field):
    from datum.tools.ops_cfd import _publish

    project.cache.budget_mb = 1
    d = prepare(project, 4)
    key = save(project, d, field, 4)
    old = project.cache.put_blob(b"a" * 800_000, "glb", kind="sim")
    out = _publish(project, key, b"p" * 200_000, b"g" * 200_000, {})
    assert not project.cache.over_budget()
    assert project.cache.blob_path(old, "glb") is None
    assert project.cache.blob_path(key, "cfd") is not None
    for kind in ("image", "glb"):
        assert (project.root / out[kind]["path"]).is_file()
    before = project.cache.stats()
    with pytest.raises(ValueError, match="budget_mb"):
        save(project, d, field, 4, preview_bytes=1048576)
    with pytest.raises(ValueError, match="budget_mb"):
        _publish(project, key, b"p" * 1048576, b"g", {})
    assert project.cache.stats() == before


def test_overlay_never_replaces_a_part_with_the_same_name(project):
    from datum.cfd.pictures import NAME
    from datum.tools.ops_cfd import _publish

    (project.root/"parts/sensor.py").write_text(
        'from datum.build import part\nfrom datum.geom import box\n'
        f'@part("{NAME}")\ndef sensor():\n    return box(0,1,0,1,0,1)\n')
    pr = Project.open(project.root)
    assert pr.build([NAME])[NAME].ok
    out = _publish(pr, None, b"png", b"glb", {})
    assert out["overlay"] == out["events"][0]["part"]
    assert out["overlay"] not in pr.parts


def test_streamline_selects_the_correct_coplanar_outlet(field):
    # Разбиваем выходную сторону второй ячейки пополам. Обе грани лежат
    # в плоскости X=2, сосед по лучу зависит от точки пересечения.
    mesh = field["mesh"]
    points = np.vstack((mesh.points, [[2, .5, 0], [2, .5, 1]]))
    faces = mesh.nodes.reshape(-1, 4).copy()
    faces[2] = [8, 12, 13, 11]
    faces = np.vstack((faces, [12, 9, 10, 13]))
    split = Mesh(points, faces.ravel(), np.arange(0, 49, 4),
                 np.r_[mesh.owner, 1], np.r_[mesh.other, -4])
    phi = np.r_[field["phi"], .5]
    phi[2] = .5
    for y, outlet in ((.25, -3), (.75, -4)):
        path, _, _, end = next(streamlines(split, phi, [.2, y, .5]))
        assert end == outlet
        np.testing.assert_allclose(path[-1], [2, y, .5])


def test_streamline_tube_and_arrows_fit_near_wall(project, field, monkeypatch):
    d = prepare(project)
    d.surface = box(0, 2, 0, 1, 0, 1).to_trimesh()
    d.patch = np.full(len(d.surface.faces), -1)
    d.patch[d.surface.face_normals[:, 0] == -1] = 0
    d.patch[d.surface.face_normals[:, 0] == 1] = 1
    d.step = .1
    vertices = []

    def render(points, faces, **kwargs):
        vertices.extend(points)
        return b"png"

    monkeypatch.setattr("datum.cfd.volume.render_views", render)
    volume(d, field, "streamlines", [.1, .0005, .5])
    y = np.array(vertices)[:, 1]
    assert 0 < min(y) < .0005 < max(y) < .001


def test_streamlines_vectors_and_stagnation(project, field, monkeypatch):
    monkeypatch.setattr("datum.cfd.volume.render_views", lambda *args, **kwargs: b"png")
    mesh, phi = field["mesh"], field["phi"]
    for path, cells, source, end in streamlines(mesh, phi):
        assert (source,end) == (-2,-3)
        assert set(cells) == {0,1}
        assert np.all(path >= -1e-6) and np.all(path <= [2.00001,1,1])
    assert next(streamlines(mesh, phi*0, [.5,.5,.5]))[-1] == -1
    d = prepare(project)
    for mode, color in [("vectors","speed"), ("streamlines","source"), ("streamlines","destination")]:
        _, glb, _, stats = volume(d,field,mode,color_by=color)
        assert glb.startswith(b"glTF") and stats["count"]
        if mode == "streamlines":
            assert stats["outlet"] == 24 and len(stats["colors"]) == 1
        else:
            assert stats["z_range_mm"] == [.5, .5]
    with pytest.raises(ValueError, match="порта"):
        volume(d,field,"streamlines",port="Нет")


def test_check_mesh_rejects_bad_log_despite_zero_exit_code(project, field):
    check = """cells: 2
Number of regions: 1 (OK).
Total volume = 0.000256512.
Max skewness = 0.55
Mesh non-orthogonality Max: 29
***Concave cells
Failed 1 mesh checks."""
    q = foam._quality(prepare(project),field["mesh"],check,2,False)
    assert "Concave" in q["errors"][0]
    assert len(q["errors"]) == 4
    assert q["bad_ports"] == [0, 1]
    assert "стенок" in q["errors"][1]


def test_sst_scheme_requires_explicit_choice_and_invalidates_field(project, field, tmp_path):
    cfg = project.manifest["cfd"]
    cfg["momentum_scheme"] = "upwind"
    with pytest.raises(ValueError, match="только для kOmegaSST"):
        prepare(project)
    cfg["model"] = "kOmegaSST"
    cfg["momentum_scheme"] = "upwind; other"
    with pytest.raises(ValueError, match="momentum_scheme"):
        prepare(project)
    del cfg["momentum_scheme"]
    d = prepare(project)
    assert d.momentum_scheme == "linearUpwind" and not d.scheme_warning
    foam.write_case(tmp_path, d, 1)
    schemes = tmp_path / "system/fvSchemes"
    assert "div(phi,U) bounded Gauss linearUpwind grad(U);" in schemes.read_text()
    settings = (tmp_path / "system/fvSolution").read_text()
    key = save(project, d, field, 0)
    cfg["momentum_scheme"] = "upwind"
    d = prepare(project)
    foam.write_case(tmp_path, d, 1)
    assert "div(phi,U) bounded Gauss upwind;" in schemes.read_text()
    assert settings == (tmp_path / "system/fvSolution").read_text()
    assert "первого порядка" in d.scheme_warning
    with pytest.raises(ValueError, match="устарело"):
        load(project, key)


def test_sst_fan_uses_local_inlet_velocity(project, field, tmp_path):
    project.manifest["cfd"]["model"] = "kOmegaSST"
    d = prepare(project)
    foam.write_case(tmp_path, d, 1)
    foam._boundaries(tmp_path, d, field["mesh"])
    k, omega = tmp_path / "0/k", tmp_path / "0/omega"
    assert "port0 { type fixedValue;" in k.read_text()
    d.ports[0] = Port("Вентилятор", "fan", "in", (-1., 0., 0.), .1, 1., ((0.,1.),(.1,0.)))
    foam._boundaries(tmp_path, d, field["mesh"])
    assert "turbulentIntensityKineticEnergyInlet; intensity 0.05;" in k.read_text()
    assert "turbulentMixingLengthFrequencyInlet; mixingLength 0.001344;" in omega.read_text()
    assert "port1 { type inletOutlet;" in k.read_text()


def test_upwind_views_report_approximation(project, field, monkeypatch):
    from datum.tools.ops_cfd import cfd_prepare, cfd_probe, cfd_run, cfd_section, cfd_volume

    path = project.root / "datum.toml"
    path.write_text(path.read_text().replace('model = "laminar"', 'model = "kOmegaSST"\nmomentum_scheme = "upwind"'))
    root = str(project.root)
    monkeypatch.setattr("datum.cfd.volume.render_views", lambda *args, **kwargs: b"png")

    attempts = []

    def solve(d, ranks, *, allow_local=True):
        attempts.append((d.step, allow_local))
        assert d.momentum_scheme == "upwind"
        ports = [dict(name=p.name, kind=p.kind, net_m3h=q, in_share=int(q<0), out_share=int(q>0))
                 for p, q in zip(d.ports, (-1, 1))]
        return dict(**field, inlet_m3h=1., notes=[d.scheme_warning], ports=ports,
                    iterations=9, balance=0., drop_pa=2.)

    monkeypatch.setattr(foam, "solve", solve)
    run = asyncio.run(cfd_run(root, step=4, compare=True))
    assert attempts == [(4, True), (4/1.5, False)]
    assert run["model"] == "kOmegaSST" and run["comparison"]["momentum_scheme"] == "upwind"
    assert run["summary"].count("первого порядка") == 1
    assert run["events"][0]["cfd_summary"] == run["summary"]
    key = run["field"]
    for result in (run, asyncio.run(cfd_prepare(root)), asyncio.run(cfd_probe(root, key, [.5,.5,.5])),
                   asyncio.run(cfd_section(root, key, .5)), asyncio.run(cfd_volume(root, key, mode="vectors"))):
        assert result["momentum_scheme"] == "upwind"
        assert "первого порядка" in result["report"]
        if "events" in result:
            assert "upwind" in result["events"][0]["cfd_legend"][2]


def test_retry_missing_patch_then_reject_unconverged_result(project, field, monkeypatch):
    calls = []
    project.manifest["cfd"]["model"] = "kOmegaSST"

    def run(cmd, **kwargs):
        calls.append(cmd[0])
        text = "Surface is closed. Surface is not self-intersecting" if cmd[0] == "surfaceCheck" else ""
        if cmd[0] == "simpleFoam":
            text = """
Time = 1500
GAMG: Solving for p, Initial residual = 0.04, Final residual = 1e-7
GAMG: Solving for p, Initial residual = 1e-7, Final residual = 1e-9
smoothSolver: Solving for omega, Initial residual = 0.003, Final residual = 1e-8
"""
        return subprocess.CompletedProcess(cmd, 0, stdout=text)

    def read(case, count):
        if case.name == "0":
            raise ValueError("Потеряна граница port1")
        return field["mesh"]

    monkeypatch.setattr(foam.shutil, "which", lambda name, **kwargs: name)
    monkeypatch.setattr(foam.subprocess, "run", run)
    monkeypatch.setattr(foam, "read_mesh", read)
    monkeypatch.setattr(foam, "_quality", lambda *args: dict(errors=[]))
    monkeypatch.setattr(foam, "_boundaries", lambda *args: None)
    with pytest.raises(ValueError, match=r"linearUpwind.*не сошёлся.*1500.*p=0.04, omega=0.003"):
        foam.solve(prepare(project, 4))
    assert calls.count("snappyHexMesh") == 2 and calls.count("simpleFoam") == 1


def test_fan_curve_and_port_validation(project):
    pr = Project.open(EXAMPLE.parent/"airflow-round")
    np.testing.assert_allclose(prepare(pr).ports[0].curve, ((0.,.05),(.15,.025),(.30,0.)))
    pr.manifest["cfd"]["ports"][0]["curve"].reverse()
    with pytest.raises(ValueError, match="Кривая"):
        prepare(pr)
    ports = project.manifest["cfd"]["ports"]
    ports[0]["direction"] = "backwards"
    with pytest.raises(ValueError, match="direction"):
        prepare(project)
    ports[0].update(direction="out", fan_flow="FLOW")
    with pytest.raises(ValueError, match="поля"):
        prepare(project)


@pytest.mark.parametrize("view", ["section", "volume", "run"])
def test_changed_input_during_render_does_not_replace_current_geometry(project, field, monkeypatch, view):
    from datum.tools.ops_cfd import cfd_run, cfd_section, cfd_volume

    key = save(project, prepare(project, 4), field, 4)

    def change_flow(*args):
        path = project.root / "params/base.yaml"
        path.write_text(path.read_text().replace("0.13824", "0.12"))
        pic = b"png", b"glb", dict(tris=1, verts=3, cfd_legend=["","","Срез"])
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
                **field, inlet_m3h=1., outlet_m3h=1., notes=[], ports=[], drop_pa=0,
                iterations=1, seconds=0.1, balance=0))
            out = asyncio.run(cfd_run(str(project.root), step=4))
    assert "events" not in out
    assert "устарело" in out["error"]


def test_foam_field():
    assert foam._field("internalField uniform (1 0 0);", 3, width=3).shape == (3, 3)
    assert foam._field("value nonuniform List<scalar> 2 (1 -2);", 2, "value").tolist() == [1, -2]
    with pytest.raises(ValueError, match="размер"):
        foam._field("internalField nonuniform List<scalar> 1 (2);", 3)
    with pytest.raises(ValueError, match="Некорректное"):
        foam._field("internalField uniform nan;", 1)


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
