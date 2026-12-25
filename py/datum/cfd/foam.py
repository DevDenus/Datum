"""Локальный simpleFoam v1912. Проект передаёт числа, словари OpenFOAM строит Datum."""

from __future__ import annotations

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
from .domain import Domain
from .mesh import header, write_mesh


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
        (case / folder).mkdir(exist_ok=True)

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
    put("system/fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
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
    nNonOrthogonalCorrectors 0;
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

    def field(name: str, dims: str, initial: str, inlet: str, outlet: str, wall: str):
        put("0/" + name, f"""
dimensions [{dims} 0 0 0 0];
internalField uniform {initial};
boundaryField
{{
    inlet {{ type {inlet}; }}
    outlet {{ type {outlet}; }}
    walls {{ type {wall}; }}
}}""", "volVectorField" if name == "U" else "volScalarField")

    u_in = f"fixedValue; value uniform ({d.speed:.12g} 0 0)"
    p_in = "zeroGradient"
    if d.fan_pa is not None:
        # p в simpleFoam — кинематическое давление. Характеристика по полному напору.
        curve = f"((0 {d.fan_pa/d.rho:.12g}) ({d.flow/3600:.12g} 0))"
        (case / "fanCurve").write_text(curve, encoding="ascii")
        u_in = "pressureInletOutletVelocity; value uniform (0 0 0)"
        p_in = ('fanPressure; direction in; file "fanCurve"; outOfBounds clamp; '
                'p0 uniform 0; value uniform 0')
    field("U", "0 1 -1", "(0 0 0)", u_in,
          "pressureInletOutletVelocity; value uniform (0 0 0)" if turbulent else "zeroGradient",
          "noSlip")
    field("p", "0 2 -2", "0", p_in, "fixedValue; value uniform 0", "zeroGradient")
    if turbulent:
        # Предварительная оценка: 5 % пульсаций, масштаб смешения 7 % гидродиаметра.
        k = 1.5 * (0.05 * d.speed) ** 2
        omega = k**0.5 / (0.09**0.25 * 0.07 * d.reynolds * d.nu / d.speed)
        for name, dims, value, wall in (("k", "0 2 -2", k, "kqRWallFunction"),
                                         ("omega", "0 0 -1", omega, "omegaWallFunction")):
            field(name, dims, str(value), f"fixedValue; value uniform {value}",
                  f"inletOutlet; inletValue uniform {value}; value uniform {value}",
                  f"{wall}; value uniform {value}")
        field("nut", "0 2 -1", "0", "calculated; value uniform 0", "calculated; value uniform 0",
              "nutkWallFunction; value uniform 0")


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


def solve(d: Domain, ranks: int = 1) -> dict:
    if ranks not in (1, 2, 4, 8) or ranks > d.air.shape[0]:
        raise ValueError("Для CFD выберите 1, 2, 4 или 8 процессов CPU, не больше числа слоёв X")
    env = environment()
    if not shutil.which("simpleFoam", path=env["PATH"]):
        raise ValueError("Для CFD нужен OpenFOAM v1912 с simpleFoam. См. docs/cfd.md")
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="datum-cfd-", dir=worker_directory()) as tmp:
        case = Path(tmp)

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

        with stage("CFD: построение сетки"):
            owner, direction = write_mesh(case, d)
        write_case(case, d, ranks)
        check = run("checkMesh")
        if "Mesh OK." not in check:
            raise ValueError("Сетка отклонена checkMesh: " + check[-900:])
        if ranks > 1:
            run("decomposePar")
            mpi = "mpirun.openmpi" if shutil.which("mpirun.openmpi", path=env["PATH"]) else "mpirun"
            log = run(mpi, "--mca", "btl", "self,vader", "--mca", "oob_tcp_if_include", "lo",
                      "-np", str(ranks), "simpleFoam", "-parallel")
        else:
            log = run("simpleFoam")
        converged = re.search(r"SIMPLE solution converged in (\d+) iterations", log)
        if not converged:
            raise ValueError("Расчёт не сошёлся по невязкам SIMPLE. Поле не выдаётся. " + log[-500:])
        if ranks > 1:
            run("reconstructPar", "-latestTime")
        last = case / converged[1]
        n = int(d.air.sum())
        u_text = (last / "U").read_text()
        u = _field(u_text, n, width=3)
        p_text = (last / "p").read_text()
        p = _field(p_text, n) * d.rho
        phi = (last / "phi").read_text()
        flux = _field(phi, len(owner))
        rates = [_patch(phi, name, int(face.sum())) * 3600
                 for name, face in (("inlet", d.air[0]), ("outlet", d.air[-1]))]
        qin, qout = -rates[0].sum(), rates[1].sum()
        # Поток через каждую внутреннюю грань со стороны меньшей координаты.
        faces = np.zeros((n, 3))
        faces[owner, direction] = flux * 3600
        qx = np.bincount(np.nonzero(d.air)[0], weights=faces[:, 0])[:-1]
        drop = float(p[:len(rates[0])].mean())
        if d.fan_pa is not None:
            if not 0 < qin < d.flow:
                raise ValueError("Рабочая точка вне характеристики вентилятора")
            static = _patch(p_text, "inlet", len(rates[0])) * d.rho
            drop = float(static.mean())
            velocity = _patch(u_text, "inlet", len(rates[0]), 3)
            incoming = rates[0] < 0
            total = static[incoming] + 0.5 * d.rho * (velocity[incoming]**2).sum(axis=1)
            head = d.fan_pa * (1 - qin/d.flow)
            if np.max(np.abs(total - head)) > 0.001*d.fan_pa:
                raise ValueError("Полный напор на входе не согласуется с характеристикой вентилятора")
        reference = qin if d.fan_pa is not None else d.flow
        error = float(np.max(np.abs(np.r_[qin, qout, qx] / reference - 1)))
        if not np.isfinite(error) or error > 0.001:
            raise ValueError(f"Нарушен баланс расхода по сечениям X: {error:.3%} (допуск 0.1 %)")
        return dict(velocity=u, pressure=p, faces=faces, inlet_m3h=float(qin), outlet_m3h=float(qout),
                    balance=error, backflow_m3h=float(-rates[1][rates[1] < 0].sum()),
                    drop_pa=drop, iterations=int(converged[1]),
                    seconds=round(time.monotonic() - began, 3), ranks=ranks,
                    version=next((s.strip() for s in log.splitlines() if s.startswith("Build ")), ""))
