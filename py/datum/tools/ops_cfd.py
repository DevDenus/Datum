"""Обдув через OpenFOAM. Все операции с проектом выполняются в изолированном процессе."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from datum.tools.ops import Project, _blob_rel, _guard, open_project, project_root_only
from datum.tools.registry import Arg, op

Step = Annotated[float, Arg(help="шаг в мм, 0 — из параметров проекта")]
Digest = Annotated[str, Arg(help="отпечаток field из результата cfd_run")]


def _info(d, actual=None) -> dict:
    q = actual if actual is not None else d.flow
    info = dict(cells=int(d.air.sum()), step_mm=d.step, grid=list(d.air.shape),
                model=d.model, rho_kg_m3=d.rho, nu_m2_s=d.nu, origin_mm=d.origin.tolist())
    if d.fan_pa is not None:
        info.update(fan_free_m3h=d.flow, fan_shutoff_pa=d.fan_pa)
        if actual is None:
            return info
    info.update(flow_m3h=q, inlet_m_s=float(d.speed*q/d.flow), reynolds=d.reynolds*q/d.flow)
    return info


def _summary(d) -> str:
    title = f"CFD · {d.model}, шаг {d.step:g} мм, ячеек воздуха {d.air.sum()}. "
    if d.fan_pa is not None:
        return title + (f"Вентилятор +X: свободный расход {d.flow:g} м³/ч, "
                        f"полный напор при закрытом выходе {d.fan_pa:g} Па.")
    return title + f"Вход +X: задано {d.flow:g} м³/ч, {d.speed:.4g} м/с, Re ≈ {d.reynolds:.0f}."


@op("cfd_prepare", cli_name="cfd-prepare", group="симуляция", isolate=True,
    title="Проверить объём воздуха",
    summary="Проверить стенки и окна секции [cfd] в datum.toml, связность воздуха и размер сетки без запуска OpenFOAM.")
async def cfd_prepare(project: Project, step: Step = 0.0) -> dict[str, Any]:
    def run():
        from datum.cfd.domain import prepare
        d = prepare(open_project(project), step)
        return {**_info(d), "report": _summary(d)}
    return _guard(run)


@op("cfd_verify", cli_name="cfd-verify", group="проверки", isolate=True,
    title="Проверить OpenFOAM на канале",
    summary="Сравнить потери давления в квадратном канале на двух сетках с аналитическим решением Пуазейля.",
    exit_code=lambda r: 0 if r.get("ok") else 1)
async def cfd_verify() -> dict[str, Any]:
    from datum.cfd.verify import verify
    return _guard(verify)


def _preview(project: str, render):
    """Между подготовкой сетки и выдачей GLB проект могли пересобрать."""
    def run():
        from datum.cfd.results import load
        from datum.doc.archive import fingerprint
        from datum.doc.project import Project as Document

        root = project_root_only(project)
        before = fingerprint(root)
        result = render(Document.open(root))
        after = fingerprint(root)
        if before != after:
            # Проверяем именно условия и сетку. Правка заметки расчёт не портит.
            load(Document.open(root), result["field"])
        for event in result["events"]:
            event["cfd_stamp"] = after
        return result
    return _guard(run)


def _publish(pr, field, png, glb, info):
    from datum.cfd.pictures import NAME
    dp = pr.cache.put_blob(png, "png", kind="sim")
    dg = pr.cache.put_blob(glb, "glb", kind="sim")
    # Как в PR #19 @LborV, окно получает временную геометрию с цветом в вершинах.
    event = {"t": "geom.updated", "part": NAME, "cfd_field": field, "digest": dg, "url": f"/obj/{dg}.glb",
             "bytes": len(glb), **info, "draft": False, "volume_mm3": 0.0, "bodies": 1}
    return {"image": {"url": f"/obj/{dp}.png", "path": _blob_rel(pr, dp, "png")},
            "glb": {"url": event["url"], "digest": dg, "path": _blob_rel(pr, dg, "glb")},
            "field": field, "events": [event]}


def _volume(pr, field, d, velocity, faces, mode, seed):
    from datum.cfd.volume import volume
    png, glb, info, stats = volume(d, velocity, faces, mode, seed)
    pic = _publish(pr, field, png, glb, info)
    text = (f"Линии тока: {stats['count']}, дошли до выхода: {stats['outlet']}."
            if mode == "streamlines" else f"Стрелок скорости: {stats['count']}.")
    return {**pic, "volume": stats, "summary": text, "report": f"{text} Вид в окне «CFD · воздух». {pic['image']['path']}"}


@op("cfd_run", cli_name="cfd", group="симуляция", isolate=True, memory_headroom_mb=2048,
    title="Рассчитать обдув корпуса",
    summary=("Стационарное течение с заданным расходом или вентилятором на CPU в OpenFOAM. Нужна секция [cfd] "
             "в datum.toml. Возвращает перепад давления, баланс, объёмные линии тока и отпечаток поля для измерений."))
async def cfd_run(project: Project, step: Step = 0.0,
                  ranks: Annotated[int, Arg(help="число процессов CPU: 1, 2, 4 или 8")] = 1,
                  ) -> dict[str, Any]:
    def run(pr):
        from datum.cfd.domain import prepare
        from datum.cfd.foam import solve
        from datum.cfd.results import save

        d = prepare(pr, step)
        result = solve(d, ranks)
        digest = save(pr, d, result, step)
        pic = _volume(pr, digest, d, result["velocity"], result["faces"], "streamlines", None)
        stats = {k: v for k, v in result.items() if k not in ("velocity", "pressure", "faces")}
        info = _info(d, result["inlet_m3h"])
        notes = ["Одна сетка. Точность на корпусе сверяйте уменьшением шага."]
        if d.fan_pa is not None:
            head = d.fan_pa * (1 - result["inlet_m3h"]/d.flow)
            info["fan_head_pa"] = head
            notes.append(f"Рабочая точка на линейной характеристике: {result['inlet_m3h']:.5g} м³/ч "
                         f"при полном напоре {head:.5g} Па. Re ≈ {info['reynolds']:.0f}.")
        if d.model == "laminar" and info["reynolds"] > 2000:
            notes.append("Большое Re на входе. Ламинарная модель может быть неприменима.")
        if d.model == "kOmegaSST":
            notes.append("Оценка RANS, интенсивность 5 %, масштаб 0.07 Dh. Пристеночная сетка не проверена.")
        if result["backflow_m3h"] > 0.001*result["inlet_m3h"]:
            notes.append(f"Обратный поток через выход {result['backflow_m3h']:.4g} м³/ч. "
                         "Проверьте чувствительность к положению выходной границы.")
        lines = [_summary(d), f"{result['version']}, процессов {ranks}, "
                 f"{result['iterations']} итераций за {result['seconds']} с.",
                 f"Перепад статического давления {result['drop_pa']:.5g} Па. "
                 f"Выход {result['outlet_m3h']:.6g} м³/ч, дисбаланс {result['balance']:.3g}.",
                 *notes, pic["report"], f"Поле: {digest}"]
        return {"ok": True, **info, **stats, **pic, "notes": notes,
                "summary": "\n".join(lines[:-2]), "report": "\n".join(lines)}
    return _preview(project, run)


@op("cfd_section", cli_name="cfd-section", group="симуляция", isolate=True,
    title="Срез поля обдува",
    summary="Срез XY скорости или статического давления с направлениями потока из готового расчёта в кеше.")
async def cfd_section(project: Project, field: Digest,
                      z: Annotated[float, Arg(help="высота среза Z, мм")],
                      quantity: Literal["speed", "pressure"] = "speed") -> dict[str, Any]:
    def run(pr):
        from datum.cfd.results import cell, load
        d, data = load(pr, field)
        layer = cell(d, [*d.origin[:2], z])[2]
        from datum.cfd.pictures import section
        pic = _publish(pr, field, *section(d, data[:, :3], data[:, 3], layer, quantity))
        pic["z_mm"] = float(d.origin[2] + (layer + 0.5)*d.step)
        return {**pic, "summary": f"Срез Z = {pic['z_mm']:g} мм",
                "report": f"Срез Z = {pic['z_mm']:g} мм: {pic['image']['path']}"}
    return _preview(project, run)


@op("cfd_probe", cli_name="cfd-probe", group="замеры", isolate=True,
    title="Измерить скорость воздуха",
    summary="Вектор скорости и статическое давление в ячейке по координатам XYZ в мм из готового расчёта CFD.")
async def cfd_probe(project: Project, field: Digest,
                    point: Annotated[list[float], Arg(help="точка X,Y,Z в мм")]) -> dict[str, Any]:
    def run():
        import numpy as np
        from datum.cfd.results import cell, load
        d, data = load(open_project(project), field)
        idx = cell(d, point)
        if not d.air[idx]:
            raise ValueError("Точка внутри твёрдой детали")
        row = np.count_nonzero(d.air.ravel()[:np.ravel_multi_index(idx, d.air.shape)])
        u, p = data[row, :3], float(data[row, 3])
        center = (d.origin + (np.array(idx) + 0.5)*d.step).tolist()
        return dict(center_mm=center, velocity_m_s=u.tolist(), pressure_pa=p,
                    report=f"Центр ячейки {center} мм, скорость {u.round(6)} м/с, давление {p:.5g} Па.")
    return _guard(run)


@op("cfd_flux", cli_name="cfd-flux", group="замеры", isolate=True,
    title="Расход через сечение",
    summary="Измерить прямой, обратный и суммарный расход через внутренний прямоугольник на гранях сетки CFD.")
async def cfd_flux(project: Project, field: Digest,
                   bounds: Annotated[list[float], Arg(help="x0,y0,z0,x1,y1,z1 в мм, две противоположные вершины")],
                   ) -> dict[str, Any]:
    def run():
        from datum.cfd.results import flux, load
        d, data = load(open_project(project), field)
        q = flux(d, data, bounds)
        return {**q, "report": f"Нормаль +{q['axis']}, открыто {q['area_mm2']:g} мм². "
                f"Расход {q['net_m3h']:.6g} м³/ч "
                f"({q['positive_m3h']:+.6g} и {q['negative_m3h']:+.6g})."}
    return _guard(run)


@op("cfd_volume", cli_name="cfd-volume", group="симуляция", isolate=True,
    title="Объёмное поле обдува",
    summary=("Показать 3D-линии тока от входа или из точки seed, либо поле векторов во всём объёме. "
             "Использует поле cfd_run без повторного запуска решателя."))
async def cfd_volume(project: Project, field: Digest,
                     mode: Literal["streamlines", "vectors"] = "streamlines",
                     seed: Annotated[list[float] | None, Arg(help="начало одной линии X,Y,Z в мм")] = None,
                     ) -> dict[str, Any]:
    def run(pr):
        from datum.cfd.results import load
        d, data = load(pr, field)
        return _volume(pr, field, d, data[:, :3], data[:, 4:], mode, seed)
    return _preview(project, run)
