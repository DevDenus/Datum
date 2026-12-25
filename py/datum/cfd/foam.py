"""Локальный simpleFoam v1912. Проект передаёт числа, словари OpenFOAM строит Datum."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from datum.build.worker import stage, worker_directory
from .domain import Domain, MAX_CELLS
from .mesh import Mesh, header, read_mesh, write_mesh, write_surface


def environment() -> dict[str, str]:
    env = os.environ.copy()
    # Локальная распаковка пакетов Ubuntu в окружении самого Datum без sudo.
    prefix = Path(sys.prefix) / "openfoam/usr"
    if (prefix / "bin/simpleFoam").is_file():
        lib = prefix / "lib/x86_64-linux-gnu"
        env.update(PATH=f"{prefix}/bin:{os.defpath}", LD_LIBRARY_PATH=f"{prefix}/lib:{lib}",
                   OPAL_PREFIX=str(prefix), PMIX_PREFIX=str(lib / "pmix2"),
                   WM_PROJECT_DIR=str(prefix / "share/openfoam"),
                   FOAM_ETC=str(prefix / "share/openfoam/etc"),
                   OMPI_MCA_mca_base_component_show_load_errors="0")
    elif Path("/usr/share/openfoam/etc/controlDict").is_file():
        env.setdefault("WM_PROJECT_DIR", "/usr/share/openfoam")
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LC_ALL="C")
    return env


def write_case(case: Path, d: Domain, ranks: int) -> None:
    for folder in ("0", "system", "constant"):
        (case / folder).mkdir(parents=True, exist_ok=True)

    def put(path: str, text: str, kind: str = "dictionary"):
        dest = case / path
        dest.write_text(header(dest.name, kind) + text + "\n", encoding="ascii")

    put("system/controlDict", """
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 1500;
deltaT 1;
writeControl timeStep;
writeInterval 1500;
writeFormat ascii;
writePrecision 12;
writeCompression off;
runTimeModifiable false;""")
    momentum = "upwind" if d.momentum_scheme == "upwind" else "linearUpwind grad(U)"
    put("system/fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss """ + momentum + """;
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }""")
    turbulent = d.model == "kOmegaSST"
    residuals = "k 1e-5; omega 1e-5;" if turbulent else ""
    put("system/fvSolution", """
solvers
{
    p { solver GAMG; tolerance 1e-9; relTol 0.02; smoother GaussSeidel; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    residualControl { p 1e-5; U 1e-6; """ + residuals + """ }
}
relaxationFactors
{
    fields { p 0.3; }
    equations { U 0.7; k 0.6; omega 0.6; }
}""")
    put("system/decomposeParDict", f"""numberOfSubdomains {ranks};
method simple; simpleCoeffs {{ n ({ranks} 1 1); delta 0.001; }}""")
    put("constant/transportProperties",
        f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {d.nu:.12g};")
    put("constant/turbulenceProperties",
        "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }"
        if turbulent else "simulationType laminar;")


def _boundaries(case: Path, d: Domain, mesh: Mesh) -> None:
    """Условия на реальных гранях. Площадь круга после подгонки немного отличается от CAD."""
    fields = {"p": ("0 2 -2", "0", "zeroGradient"), "U": ("0 1 -1", "(0 0 0)", "noSlip")}
    if d.model == "kOmegaSST":
        fields.update(k=("0 2 -2", "1e-6", "kqRWallFunction; value uniform 1e-6"),
                      omega=("0 0 -1", "1", "omegaWallFunction; value uniform 1"),
                      nut=("0 2 -1", "0", "nutkWallFunction; value uniform 0"))
    conditions = []
    for i, port in enumerate(d.ports):
        faces = mesh.areas[mesh.other == -2-i]
        area = float(faces.sum(0) @ port.normal)
        speed = port.flow / (0.0036 * area)
        if speed > 50:
            raise ValueError(f"Скорость на сетке в «{port.name}» выше 50 м/с")
        u = "pressureInletOutletVelocity; value uniform (0 0 0)"
        p = f"fixedValue; value uniform {port.pressure/d.rho:.12g}"
        if port.kind == "opening":
            p = "totalPressure; p0 uniform 0; value uniform 0"
        if port.kind == "flow":
            vector = np.array(port.normal)*speed*(-1 if port.direction == "in" else 1)
            u = "fixedValue; value uniform (" + " ".join(f"{x:.12g}" for x in vector) + ")"
            p = "zeroGradient"
        elif port.kind == "fan":
            curve = " ".join(f"({q/3600:.12g} {h/d.rho:.12g})" for q, h in port.curve)
            (case/f"curve{i}").write_text(f"({curve})", encoding="ascii")
            p = (f'fanPressure; direction {port.direction}; file "curve{i}"; '
                 'outOfBounds clamp; p0 uniform 0; value uniform 0')
        bc = dict(U=u, p=p, nut="calculated; value uniform 0")
        if d.model == "kOmegaSST":
            if port.kind == "fan" and port.direction == "in":
                # Для вентилятора port.flow — расход без сопротивления. Условия
                # OpenFOAM берут скорость на каждой грани текущей рабочей точки.
                length = 0.07 * _diameter(d, i)
                bc.update(k="turbulentIntensityKineticEnergyInlet; intensity 0.05; value uniform 1e-6",
                          omega=f"turbulentMixingLengthFrequencyInlet; mixingLength {length:.12g}; value uniform 1")
            elif port.kind == "flow" and port.direction == "in":
                k = 1.5 * (0.05 * speed)**2
                omega = k**0.5 / (0.09**0.25 * 0.07 * _diameter(d, i))
                bc.update(k=f"fixedValue; value uniform {k}", omega=f"fixedValue; value uniform {omega}")
            else:
                bc.update(k="inletOutlet; inletValue uniform 1e-6; value uniform 1e-6",
                          omega="inletOutlet; inletValue uniform 1; value uniform 1")
        conditions.append(bc)
    for name, (dims, value, wall) in fields.items():
        kind = "volVectorField" if name == "U" else "volScalarField"
        patches = "\n".join(f"port{i} {{ type {bc[name]}; }}" for i, bc in enumerate(conditions))
        (case/"0"/name).write_text(header(name, kind) + f"""
dimensions [{dims} 0 0 0 0];
internalField uniform {value};
boundaryField
{{
    {patches}
    walls {{ type {wall}; }}
}}""", encoding="ascii")


def _diameter(d: Domain, i: int) -> float:
    tri = d.surface.faces[d.patch == i]
    edges = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, n = np.unique(edges, axis=0, return_counts=True)
    perimeter = np.linalg.norm(np.diff(d.surface.vertices[edges[n == 1]], axis=1), axis=2).sum()
    return float(0.004*d.areas[i]/perimeter)


def _field(text: str, count: int, key: str = "internalField", width: int = 1) -> np.ndarray:
    """Читаем только поля собственной задачи (формат ASCII)."""
    match = re.search(r"\b" + key + r"\s+(nonuniform\s+List<\w+>\s+(\d+)|uniform)\s+([^;]+);", text)
    if not match:
        raise ValueError(f"OpenFOAM не записал поле {key}")
    values = np.fromstring(match[3].replace("(", " ").replace(")", " "), sep=" ")
    if match[1] == "uniform":
        values = np.tile(values, count)
    elif int(match[2]) != count:
        raise ValueError(f"Поле {key}: размер не совпадает с сеткой")
    if values.size != count * width or not np.isfinite(values).all():
        raise ValueError(f"Некорректное поле {key} от OpenFOAM")
    return values.reshape(count, width) if width > 1 else values


def _patch(text: str, name: str, count: int, width: int = 1) -> np.ndarray:
    match = re.search(r"\b" + name + r"\s*\{([^}]+)\}", text)
    if not match:
        raise ValueError(f"OpenFOAM не записал границу {name}")
    return _field(match[1], count, "value", width)


def _quality(d: Domain, mesh: Mesh, check: str, step: float, local: bool) -> dict:
    def number(pattern: str) -> float:
        m = re.search(pattern + r"\s*([0-9.eE+-]+)", check)
        if not m or not math.isfinite(value := float(m[1].removesuffix("."))):
            raise ValueError("Неполный отчёт checkMesh")
        return value

    cells = int(number("cells:"))
    volume = number("Total volume =")*1e9
    errors = []
    if "Mesh OK." not in check or number("Number of regions:") != 1:
        details = [s.strip() for s in check.splitlines() if "***" in s or "Failed" in s]
        errors.append("Сетка отклонена checkMesh. " + " ".join(details)[:480])
    if not 0 < cells <= MAX_CELLS or cells != len(mesh.centers):
        raise ValueError(f"Некорректное число ячеек {cells}, предел {MAX_CELLS}")
    if abs(volume/d.surface.volume - 1) > 0.03:
        errors.append(f"Объём воздуха отличается от CAD более чем на 3 % ({volume:.1f} мм³)")
    wall_area = np.linalg.norm(mesh.areas[mesh.other == -1], axis=1).sum()
    wall_error = float(wall_area/d.surface.area_faces[d.patch == -1].sum() - 1)
    if abs(wall_error) > .05:
        errors.append(f"Площадь стенок отличается от CAD на {wall_error:+.2%}. Проверьте тонкие перегородки")
    area_errors, bad_ports = [], []
    for i, (p, area) in enumerate(zip(d.ports, d.areas)):
        vectors = mesh.areas[mesh.other == -2-i]
        delta = float(np.linalg.norm(vectors, axis=1).sum()/area-1)
        area_errors.append(delta)
        if abs(delta) > .05 or vectors.sum(0) @ p.normal < .95*area or len(vectors) < 4:
            bad_ports.append(i)
            errors.append(f"«{p.name}»: {len(vectors)} граней, отклонение площади {delta:+.2%}. "
                          "Нужны ≥4 грани и отклонение до 5 %")
    return dict(cells=cells, step_mm=step, local=local, volume_mm3=volume, errors=errors,
                port_area_errors=area_errors, wall_area_error=wall_error, bad_ports=bad_ports,
                max_skew=number("Max skewness ="),
                max_non_ortho=number("non-orthogonality Max:"))


def _balance(mesh: Mesh, phi: np.ndarray, reference: float) -> float:
    """Сумма абсолютных локальных утечек ловит и взаимно компенсирующиеся ошибки."""
    internal = mesh.other >= 0
    residual = np.bincount(mesh.owner, phi, minlength=len(mesh.centers))
    residual -= np.bincount(mesh.other[internal], phi[internal], minlength=len(residual))
    if reference <= 0 or not math.isfinite(reference):
        raise ValueError("Нет сквозного расхода. Проверьте направления и давления портов")
    error = float(abs(residual).sum()/reference)
    if not math.isfinite(error) or error > 0.001:
        raise ValueError(f"Нарушен баланс расхода по ячейкам: {error:.3%} (допуск 0.1 %)")
    return error


def _results(last: Path, d: Domain, mesh: Mesh) -> dict:
    u_text = (last / "U").read_text()
    p_text = (last / "p").read_text()
    phi_text = (last / "phi").read_text()
    u = _field(u_text, len(mesh.centers), width=3)
    p = _field(p_text, len(mesh.centers))*d.rho
    phi = np.zeros(len(mesh.owner))
    internal = mesh.other >= 0
    phi[internal] = _field(phi_text, int(internal.sum()))*3600
    port_stats = []
    notes = [d.scheme_warning] if d.scheme_warning else []
    pin = pout = qin = qout = reverse = 0.
    for i, port in enumerate(d.ports):
        name = f"port{i}"
        mask = mesh.other == -2-i
        n = int(mask.sum())
        rates = _patch(phi_text, name, n)*3600
        phi[mask] = rates
        incoming = np.maximum(-rates, 0)
        outgoing = np.maximum(rates, 0)
        a, b = float(incoming.sum()), float(outgoing.sum())
        sizes = np.linalg.norm(mesh.areas[mask], axis=1)
        area = float(sizes.sum())
        static = p[mesh.owner[mask]] if port.kind == "flow" else _patch(p_text, name, n)*d.rho
        pin += float(incoming @ static)
        pout += float(outgoing @ static)
        qin += a
        qout += b
        back = b if port.direction == "in" else a if port.direction == "out" else min(a, b)
        reverse += back
        rate = a-b if port.direction == "in" else b-a
        speed = abs(rate)/(0.0036*area)
        re_in = speed*_diameter(d, i)/d.nu
        if speed > 50:
            raise ValueError(f"Скорость в порту «{port.name}» выше 50 м/с")
        if a > b and re_in > 2000 and d.model == "laminar":
            notes.append(f"«{port.name}»: Re ≈ {re_in:.0f}, проверьте применимость laminar.")
        if back > 0.001*max(a, b):
            notes.append(f"«{port.name}»: встречный поток {back:.5g} м³/ч. Проверьте положение границы.")
        stat = dict(name=port.name, kind=port.kind, area_mm2=area, in_m3h=a, out_m3h=b, net_m3h=b-a,
                    reverse_m3h=back, speed_m_s=speed, reynolds=re_in, pressure_pa=float(static @ sizes / area))
        if port.kind == "flow" and abs(rate/port.flow-1) > .001:
            raise ValueError(f"Расход в «{port.name}» не соответствует заданному")
        if port.kind == "fan":
            if not 0 < rate < port.flow:
                raise ValueError(f"Рабочая точка «{port.name}» вне характеристики вентилятора")
            head = float(np.interp(rate, *np.array(port.curve).T))
            if port.direction == "in":
                velocity = _patch(u_text, name, n, 3)
                total = static + .5*d.rho*(velocity**2).sum(axis=1)
                mismatch = abs(total[rates < 0] - head)
            else:
                mismatch = abs(static[rates > 0] + head)
            if np.max(mismatch) > .001*port.pressure:
                raise ValueError(f"Напор «{port.name}» не согласуется с характеристикой вентилятора")
            stat["fan_head_pa"] = head
        port_stats.append(stat)
    balance = _balance(mesh, phi, qin)
    if qout <= 0:
        raise ValueError("В корпусе нет оттока воздуха")
    supply = sum(max(-s["net_m3h"], 0) for s in port_stats)
    exhaust = sum(max(s["net_m3h"], 0) for s in port_stats)
    if min(supply, exhaust) <= 0 or abs(supply-exhaust) > .001*supply:
        raise ValueError("Нарушен баланс суммарных расходов портов")
    for stat in port_stats:
        stat.update(in_share=max(0., -stat["net_m3h"])/supply, out_share=max(0., stat["net_m3h"])/exhaust)
    return dict(mesh=mesh, velocity=u, pressure=p, phi=phi, inlet_m3h=supply, outlet_m3h=exhaust,
                momentum_scheme=d.momentum_scheme,
                drop_pa=pin/qin - pout/qout, balance=balance, backflow_m3h=reverse,
                ports=port_stats, notes=notes)


def _convergence_error(log: str, d: Domain, step: float, cells: int) -> str:
    """Показываем начальные невязки последней внешней итерации SIMPLE."""
    message = (f"Расчёт {d.model} ({d.momentum_scheme}) не сошёлся по невязкам SIMPLE. "
               f"Шаг {step:g} мм, {cells} ячеек. Поле не выдаётся.")
    _, marker, last = log.rpartition("\nTime = ")
    if marker:
        iteration = last.partition("\n")[0].strip()
        residuals = {}
        for key, value in re.findall(r"Solving for (U[xyz]|p|k|omega), Initial residual = ([^,\s]+)", last):
            # Для давления может быть несколько коррекций за одну итерацию.
            residuals.setdefault(key, value)
        if iteration.isdigit() and residuals:
            values = ", ".join(f"{key}={value}" for key, value in residuals.items())
            message += f" Начальные невязки на итерации {iteration} — {values}."
    return message + " Проверьте граничные условия, сетку у стенок и применимость стационарной модели."


def solve(d: Domain, ranks: int = 1, *, mesh_only: bool = False, allow_local: bool = True) -> dict:
    if ranks not in (1, 2, 4, 8):
        raise ValueError("Для CFD выберите 1, 2, 4 или 8 процессов CPU")
    env = environment()
    if not shutil.which("snappyHexMesh", path=env["PATH"]):
        raise ValueError("Для CFD нужен OpenFOAM v1912 со snappyHexMesh. См. docs/cfd.md")
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="datum-cfd-", dir=worker_directory()) as tmp:
        def run(*cmd: str) -> str:
            prog = shutil.which(cmd[0], path=env["PATH"])
            if not prog:
                raise ValueError(f"Для расчёта не найден {cmd[0]}")
            with stage("CFD: " + cmd[0]):
                proc = subprocess.run([prog, *cmd[1:]], cwd=case, env=env, input="",
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace")
            if proc.returncode:
                raise ValueError(f"Ошибка {cmd[0]} ({proc.returncode}): {proc.stdout[-1400:]}")
            return proc.stdout

        # Сначала сгущение у поверхности, на небольших задачах — сразу по всему объёму.
        # При неудаче меняем сетку, критерии приёмки всегда одинаковые.
        attempts = []
        # При неудачной привязке к кромке иногда достаточно уменьшить шаг на 10 %.
        # Уменьшение на четверть увеличивает число ячеек примерно в 2,37 раза.
        plan = [(d.step, False), (.9*d.step, False), (.75*d.step, False), (d.step/1.5, False)]
        if allow_local and d.surface.volume/d.step**3 > 80_000:
            plan.insert(0, (d.step, True))
        for index, (step, local) in enumerate(plan):
            case = Path(tmp)/str(index)
            write_case(case, d, ranks)
            if not index:
                write_surface(case, d)
                surface = run("surfaceCheck", "-checkSelfIntersection", "constant/triSurface/air.stl")
                if "Surface is closed." not in surface or "Surface is not self-intersecting" not in surface:
                    raise ValueError("Поверхность воздуха разомкнута или самопересекается. " + surface[-500:])
            else:
                (case/"constant/triSurface").mkdir()
                shutil.copyfile(Path(tmp)/"0/constant/triSurface/air.stl", case/"constant/triSurface/air.stl")
            try:
                write_mesh(case, d, step, local)
            except ValueError as exc:
                if not attempts:
                    raise
                raise ValueError(" ".join(attempts[-1]["errors"]) + ". " + str(exc)) from exc
            run("blockMesh")
            run("surfaceFeatureExtract")
            try:
                run("snappyHexMesh", "-overwrite")
                check = run("checkMesh", "-allGeometry", "-allTopology", "-meshQuality")
                mesh = read_mesh(case, len(d.ports))
                quality = _quality(d, mesh, check, step, local)
            except ValueError as exc:
                if index + 1 == len(plan):
                    raise
                attempts.append(dict(step_mm=step, local=local, errors=[str(exc)]))
                continue
            attempts.append(quality)
            if not quality["errors"]:
                break
        if mesh_only:
            bad = []
            for file in (case/"constant/polyMesh/sets").glob("*"):
                if not file.is_file():
                    continue
                text = file.read_text()
                values = re.search(r"\n\s*\d+\s*\(([0-9\s]*)\)", text)
                if values:
                    ids = np.fromstring(values[1], sep=" ", dtype=int)
                    if "cellSet;" in text:
                        bad.extend(ids)
                    elif "faceSet;" in text and quality["errors"]:
                        bad.extend(mesh.owner[ids])
            return dict(mesh=mesh, attempts=attempts, bad_cells=np.unique(bad).astype(int))
        if quality["errors"]:
            raise ValueError(" ".join(quality["errors"]) + ". Уточните сетку, см. cfd_mesh")
        _boundaries(case, d, mesh)
        if ranks > 1:
            run("decomposePar")
            mpi = "mpirun.openmpi" if shutil.which("mpirun.openmpi", path=env["PATH"]) else "mpirun"
            log = run(mpi, "--mca", "btl", "self,vader", "--mca", "oob_tcp_if_include", "lo",
                      "-np", str(ranks), "simpleFoam", "-parallel")
        else:
            log = run("simpleFoam")
        converged = re.search(r"SIMPLE solution converged in (\d+) iterations", log)
        if not converged:
            raise ValueError(_convergence_error(log, d, step, len(mesh.centers)))
        if ranks > 1:
            run("reconstructPar", "-latestTime")
        return dict(**_results(case/converged[1], d, mesh), attempts=attempts, iterations=int(converged[1]),
                    seconds=round(time.monotonic() - began, 3), ranks=ranks,
                    version=next((s.strip() for s in log.splitlines() if s.startswith("Build ")), ""))
