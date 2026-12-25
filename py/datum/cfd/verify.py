"""Полностью развитое течение Пуазейля в квадратном канале."""

import numpy as np

from datum.geom import box
from .domain import Domain, Port
from .foam import solve


def verify() -> dict:
    # Канал 144×12×12 мм, Re = 40. Берём участок в 6…10 диаметрах от входа.
    a, speed, rho, nu = 0.012, 0.05, 1.2, 1.5e-5
    # Коэффициент сопротивления из решения уравнения Пуассона в квадрате.
    odd = np.arange(1, 200, 2)
    coeff = 12 / (1 - 192 / np.pi**5 * np.sum(np.tanh(odd * np.pi/2) / odd**5))
    expected = float(coeff * rho * nu * speed / a**2)
    cases = []
    air = box(0, 144, 0, 12, 0, 12).to_trimesh()
    ports = [Port("Вход", "flow", "in", (-1., 0., 0.), speed*a*a*3600),
             Port("Выход", "opening", "", (1., 0., 0.))]
    patch = np.full(len(air.faces), -1)
    patch[air.face_normals[:, 0] < -.99] = 0
    patch[air.face_normals[:, 0] > .99] = 1
    for n in (6, 12):
        d = Domain(air, patch, ports, 1000*a/n, rho, nu, "laminar", {})
        result = solve(d)
        x = result["mesh"].centers[:, 0]
        p = [result["pressure"][np.abs(x - (offset + d.step/2)) < .4*d.step].mean()
             for offset in (72, 120)]
        gradient = float((p[0] - p[1]) / (4*a))
        cases.append(dict(step_mm=d.step, gradient_pa_m=gradient, balance=result["balance"],
                          relative_error=abs(gradient / expected - 1)))
    ok = cases[1]["relative_error"] < min(0.05, cases[0]["relative_error"])
    lines = [f"Квадратный канал, Re = 40. Эталон потерь {expected:.5g} Па/м."]
    lines += [f"Шаг {c['step_mm']:g} мм → {c['gradient_pa_m']:.5g} Па/м, "
              f"ошибка {c['relative_error']:.2%}." for c in cases]
    lines.append("Ошибка уменьшается и ниже 5 %." if ok else "Не пройдена проверка по сетке.")
    return dict(ok=ok, reference_pa_m=expected, cases=cases, report="\n".join(lines))
