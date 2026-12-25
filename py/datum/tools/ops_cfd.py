"""Обдув через OpenFOAM. Все операции с проектом выполняются в изолированном процессе."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from datum.tools.ops import Project, _blob_rel, _guard, open_project, project_root_only
from datum.tools.registry import Arg, op

Step = Annotated[float, Arg(help="шаг в мм, 0 — из параметров проекта")]
Digest = Annotated[str, Arg(help="отпечаток field из результата cfd_run")]


def _summary(d) -> str:
    return (f"CFD · {d.model}, {d.momentum_scheme}, заданный шаг {d.step:g} мм, объём воздуха {d.surface.volume/1000:.4g} см³. "
            + " ".join(f"{p.name}: {area:.4g} мм²." for p, area in zip(d.ports, d.areas)))


@op("cfd_prepare", cli_name="cfd-prepare", group="симуляция", isolate=True,
    title="Проверить объём воздуха",
    summary="Проверить стенки и окна секции [cfd] в datum.toml, связность воздуха и размер сетки без запуска OpenFOAM.")
async def cfd_prepare(project: Project, step: Step = 0.0) -> dict[str, Any]:
    def run():
        from datum.cfd.domain import prepare
        d = prepare(open_project(project), step)
        return dict(step_mm=d.step, model=d.model, momentum_scheme=d.momentum_scheme,
                    volume_mm3=float(d.surface.volume),
                    bounds_mm=d.surface.bounds.tolist(), rho_kg_m3=d.rho, nu_m2_s=d.nu,
                    ports=[dict(name=p.name, kind=p.kind, area_mm2=float(area), normal=list(p.normal),
                                direction=p.direction or None, flow_m3h=p.flow if p.kind == "flow" else None,
                                pressure_pa=p.pressure if p.kind == "pressure" else None,
                                fan_curve_m3h_pa=p.curve or None)
                           for p, area in zip(d.ports, d.areas)], report=(_summary(d)+" "+d.scheme_warning).rstrip())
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
            if not result.get("field"):
                raise ValueError("Проект изменился во время построения сетки")
            load(Document.open(root), result["field"])
        for event in result["events"]:
            event["cfd_stamp"] = after
        return result
    return _guard(run)


def _publish(pr, field, png, glb, info):
    from datum.cfd.pictures import NAME
    from datum.cfd.results import check_budget
    size = len(png) + len(glb)
    if field:
        path = pr.cache.blob_path(field, "cfd")
        if path is None:
            raise ValueError("Поле удалено из кеша. Повторите cfd_run")
        size += path.stat().st_size
    check_budget(pr, size)
    dp = pr.cache.put_blob(png, "png", kind="sim")
    dg = pr.cache.put_blob(glb, "glb", kind="sim")
    if pr.cache.over_budget():
        keep = ((dp, "png"), (dg, "glb"))
        pr.cache.gc(keep=keep + ((field, "cfd"),) if field else keep)
    # Как в PR #19 @LborV, окно получает временную геометрию с цветом в вершинах.
    overlay = NAME
    suffix = 2
    while overlay in pr.parts:
        overlay = f"{NAME} ({suffix})"
        suffix += 1
    event = {"t": "geom.updated", "part": overlay, "cfd_field": field, "digest": dg, "url": f"/obj/{dg}.glb",
             "bytes": len(glb), **info, "draft": False, "volume_mm3": 0.0, "bodies": 1}
    return {"image": {"url": f"/obj/{dp}.png", "path": _blob_rel(pr, dp, "png")},
            "glb": {"url": event["url"], "digest": dg, "path": _blob_rel(pr, dg, "glb")},
            "field": field, "overlay": overlay, "events": [event]}


def _volume(pr, field, d, data, mode, seed, color_by="speed", port=None, *, step_override=0.):
    from dataclasses import replace
    from datum.cfd.results import save
    from datum.cfd.volume import volume
    actual = replace(d, step=data["attempts"][-1]["step_mm"])
    png, glb, info, stats = volume(actual, data, mode, seed, color_by, port)
    text = (f"Линии тока: {stats['count']}, дошли до выхода: {stats['outlet']}."
            if mode == "streamlines" else f"Стрелок скорости: {stats['count']}.")
    if field is None:
        field = save(pr, d, data, step_override, preview_bytes=len(png)+len(glb))
    elif d.scheme_warning:
        text += " " + d.scheme_warning
    pic = _publish(pr, field, png, glb, dict(**info, cfd_ports=[p.name for p in d.ports]))
    return {**pic, "volume": stats, "momentum_scheme": d.momentum_scheme, "summary": text,
            "report": f"{text} Вид в окне «{pic['overlay']}». {pic['image']['path']}"}


@op("cfd_mesh", cli_name="cfd-mesh", group="симуляция", isolate=True, memory_headroom_mb=2048,
    title="Проверить и показать сетку CFD",
    summary="Построить сетку без решения потока или показать сетку готового поля и диагностику checkMesh.",
    exit_code=lambda r: 0 if r.get("ok") else 1)
async def cfd_mesh(project: Project, step: Step = 0.0,
                   field: Annotated[str | None, Arg(help="отпечаток готового поля")] = None) -> dict[str, Any]:
    def run(pr):
        import numpy as np
        from datum.cfd.domain import prepare
        from datum.cfd.foam import solve
        from datum.cfd.pictures import mesh_picture
        from datum.cfd.results import load
        if field is None:
            d = prepare(pr, step)
            result = solve(d, mesh_only=True)
            bad = result["bad_cells"]
        else:
            if step:
                raise ValueError("Для готового поля нельзя изменить шаг сетки")
            d, result = load(pr, field)
            bad = np.empty(0, dtype=int)
        quality = result["attempts"][-1]
        png, glb, info = mesh_picture(result["mesh"], bad, quality)
        pic = _publish(pr, field, png, glb, dict(**info, cfd_ports=[p.name for p in d.ports]))
        status = " ".join(quality["errors"]) or "Проверки пройдены."
        text = (f"Сетка {quality['step_mm']:g} мм, {quality['cells']} ячеек. {status} "
                f"Максимальная неортогональность {quality['max_non_ortho']:.2f}°, "
                f"скошенность {quality['max_skew']:.3g}.")
        return dict(**pic, ok=not quality["errors"], attempts=result["attempts"],
                    problem_cells=len(bad), summary=text, report=_summary(d)+"\n"+text)
    return _preview(project, run)


@op("cfd_run", cli_name="cfd", group="симуляция", isolate=True, memory_headroom_mb=2048,
    title="Рассчитать обдув корпуса",
    summary=("Стационарное течение между окнами и вентиляторами на CPU в OpenFOAM. Нужна секция [cfd] "
             "в datum.toml. Возвращает перепад давления, баланс, объёмные линии тока и отпечаток поля для измерений."))
async def cfd_run(project: Project, step: Step = 0.0,
                  ranks: Annotated[int, Arg(help="число процессов CPU: 1, 2, 4 или 8")] = 1,
                  compare: Annotated[bool, Arg(help="сравнить с более мелкой сеткой")] = False,
                  ) -> dict[str, Any]:
    def run(pr):
        from dataclasses import replace
        from datum.cfd.domain import prepare
        from datum.cfd.foam import solve
        from datum.cfd.results import flux

        d = prepare(pr, step)
        result = solve(d, ranks)
        sections = {name: flux(result["mesh"], result["phi"], bounds) for name, bounds in d.sections.items()}
        quality = result["attempts"][-1]
        stats = {k: v for k, v in result.items() if k not in ("velocity", "pressure", "phi", "mesh")}
        notes = stats["notes"]
        if d.model == "kOmegaSST":
            notes.append("Оценка RANS. Для притоков flow и fan приняты интенсивность турбулентности 5 % "
                         "и длина смешения 7 % гидравлического диаметра. Сетка у стенок по y⁺ не проверена.")
        if compare:
            # Переход от равномерного сгущения к локальному удвоил бы
            # шаг в глубине и сделал бы его больше исходного в 2/1,5 раза.
            fine = solve(replace(d, step=quality["step_mm"]/1.5), ranks, allow_local=quality["local"])
            change = (fine["inlet_m3h"]/result["inlet_m3h"]-1)
            split = max(abs(p[k]-q[k]) for p, q in zip(result["ports"], fine["ports"])
                        for k in ("in_share", "out_share"))
            fine_sections = {name: flux(fine["mesh"], fine["phi"], bounds) for name, bounds in d.sections.items()}
            stats["comparison"] = dict(step_mm=fine["attempts"][-1]["step_mm"],
                                       momentum_scheme=d.momentum_scheme, iterations=fine["iterations"],
                                       cells=fine["attempts"][-1]["cells"], attempts=fine["attempts"],
                                       flow_change=change, max_share_change=split, drop_pa=fine["drop_pa"],
                                       ports=fine["ports"], balance=fine["balance"], sections=fine_sections,
                                       inlet_m3h=fine["inlet_m3h"], notes=fine["notes"])
            flow_delta = "<0.01%" if abs(change) < .0001 else f"{change:+.2%}"
            share_delta = "<0.01" if split < .0001 else f"{split*100:.2f}"
            notes.append(f"Шаг {stats['comparison']['step_mm']:.3g} мм. Изменение расхода {flow_delta}, "
                         f"максимальное изменение доли порта {share_delta} п.п., перепад {fine['drop_pa']:.5g} Па.")
            notes.extend(f"Мелкая сетка. {note}" for note in fine["notes"] if note != d.scheme_warning)
        else:
            notes.append("Расчёт на одной сетке. Чувствительность к шагу не проверена.")
        pic = _volume(pr, None, d, result, "streamlines", None, step_override=step)
        lines = [f"{d.model} · {d.momentum_scheme} · итераций SIMPLE: {result['iterations']}.",
                 f"Шаг {quality['step_mm']:g} мм, {quality['cells']} ячеек. Дисбаланс {result['balance']:.3g}.",
                 f"Расход {result['inlet_m3h']:.5g} м³/ч. Перепад {result['drop_pa']:.5g} Па."]
        for port in result["ports"]:
            side = "приток" if port["net_m3h"] < 0 else "отток"
            head = f", напор {port['fan_head_pa']:.4g} Па" if "fan_head_pa" in port else ""
            source = "заданный " if port["kind"] == "flow" else ""
            lines.append(f"{port['name']} · {source}{side} {abs(port['net_m3h']):.5g} м³/ч "
                         f"({max(port['in_share'], port['out_share']):.1%}){head}")
        for name, q in sections.items():
            line = f"{name} · {q['net_m3h']:+.5g} м³/ч по {q['axis'] or q['normal']}"
            if compare:
                line += f" (мелкая сетка {fine_sections[name]['net_m3h']:+.5g} м³/ч)"
            lines.append(line)
        lines.extend(notes)
        summary = "\n".join(lines)
        # Расчёт мог запустить агент. Окно получает тот же отчёт вместе с полем.
        pic["events"][0]["cfd_summary"] = summary
        report = f"{_summary(d)}\n{summary}\n{pic['report']} Поле: {pic['field']}"
        return {**stats, **pic, "ok": True, "model": d.model, "cells": quality["cells"], "step_mm": quality["step_mm"],
                "sections": sections, "summary": summary, "report": report}
    return _preview(project, run)


@op("cfd_section", cli_name="cfd-section", group="симуляция", isolate=True,
    title="Срез поля обдува",
    summary="Плоский срез скорости или статического давления произвольной ориентации из готового расчёта.")
async def cfd_section(project: Project, field: Digest,
                      z: Annotated[float, Arg(help="смещение от начала вдоль единичной нормали, мм (по умолчанию Z)")],
                      quantity: Literal["speed", "pressure"] = "speed",
                      normal: Annotated[list[float] | None, Arg(help="нормаль XYZ")] = None) -> dict[str, Any]:
    def run(pr):
        from datum.cfd.results import load
        from datum.cfd.pictures import section
        d, data = load(pr, field)
        png, glb, info = section(d, data, z, quantity, normal)
        pic = _publish(pr, field, png, glb, dict(**info, cfd_ports=[p.name for p in d.ports]))
        text = f"Срез {info['cfd_legend'][2]} {d.scheme_warning}".rstrip()
        return {**pic, "momentum_scheme": d.momentum_scheme, "summary": text,
                "report": f"{text} {pic['image']['path']}"}
    return _preview(project, run)


@op("cfd_probe", cli_name="cfd-probe", group="замеры", isolate=True,
    title="Измерить скорость воздуха",
    summary="Вектор скорости и статическое давление в ячейке по координатам XYZ в мм из готового расчёта CFD.")
async def cfd_probe(project: Project, field: Digest,
                    point: Annotated[list[float], Arg(help="точка X,Y,Z в мм")]) -> dict[str, Any]:
    def run():
        from datum.cfd.results import cell, load
        d, data = load(open_project(project), field)
        row = cell(data["mesh"], point)
        u, p = data["velocity"][row], float(data["pressure"][row])
        center = data["mesh"].centers[row].tolist()
        return dict(center_mm=center, velocity_m_s=u.tolist(), pressure_pa=p, momentum_scheme=d.momentum_scheme,
                    report=f"Центр ячейки {center} мм, скорость {u.round(6)} м/с, давление {p:.5g} Па. {d.scheme_warning}".rstrip())
    return _guard(run)


@op("cfd_flux", cli_name="cfd-flux", group="замеры", isolate=True,
    title="Расход через сечение",
    summary="Измерить прямой, обратный и суммарный расход через внутренний прямоугольник на гранях сетки CFD.")
async def cfd_flux(project: Project, field: Digest,
                   bounds: Annotated[list[float], Arg(help="XYZ в мм, два противоположных угла или угол A и соседи B, C")],
                   ) -> dict[str, Any]:
    def run():
        from datum.cfd.results import flux, load
        d, data = load(open_project(project), field)
        q = flux(data["mesh"], data["phi"], bounds)
        return {**q, "momentum_scheme": d.momentum_scheme,
                "report": f"Нормаль {q['normal']}, открыто {q['area_mm2']:g} мм². "
                f"Расход {q['net_m3h']:.6g} м³/ч "
                f"({q['positive_m3h']:+.6g} и {q['negative_m3h']:+.6g}). {d.scheme_warning}".rstrip()}
    return _guard(run)


@op("cfd_volume", cli_name="cfd-volume", group="симуляция", isolate=True,
    title="Объёмное поле обдува",
    summary=("Показать 3D-линии тока от входа или из точки seed, либо поле векторов во всём объёме. "
             "Использует поле cfd_run без повторного запуска решателя."))
async def cfd_volume(project: Project, field: Digest,
                     mode: Literal["streamlines", "vectors"] = "streamlines",
                     seed: Annotated[list[float] | None, Arg(help="начало одной линии X,Y,Z в мм")] = None,
                     color_by: Literal["speed", "source", "destination"] = "speed",
                     port: Annotated[str | None, Arg(help="оставить линии выбранного порта")] = None,
                     ) -> dict[str, Any]:
    def run(pr):
        from datum.cfd.results import load
        d, data = load(pr, field)
        return _volume(pr, field, d, data, mode, seed, color_by, port)
    return _preview(project, run)
