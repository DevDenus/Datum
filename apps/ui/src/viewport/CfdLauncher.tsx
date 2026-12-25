// Все виды и замеры используют одно поле из кеша сервера.
import { Wind } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { cfdOverlay, useDoc } from "../store/doc";
import { useUi } from "../store/ui";
import { runOp } from "../transport/client";
import { applyShow } from "./show";

function coordinates(text: string): number[] {
  const values = text.split(",");
  return values.some((x) => !x.trim() || !Number.isFinite(Number(x))) ? [] : values.map(Number);
}

export function CfdLauncher({ opacity, setOpacity, displaced }: {
  opacity: number;
  setOpacity: (value: number) => void;
  displaced: boolean;
}) {
  const enabled = useDoc((s) => s.info?.has_cfd);
  const project = useDoc((s) => s.project);
  const overlay = useDoc((s) => cfdOverlay(s.parts));
  const field = overlay?.cfdField;
  const hidden = useUi((s) => overlay && s.hidden.includes(overlay.name));
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [height, setHeight] = useState("");
  const [normal, setNormal] = useState("0,0,1");
  const [point, setPoint] = useState("");
  const [bounds, setBounds] = useState("");
  const [colorBy, setColorBy] = useState("speed");
  const [port, setPort] = useState("");
  const [compare, setCompare] = useState(false);
  const summary = overlay?.cfdSummary;
  const box = useRef<HTMLDivElement>(null);
  const response = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (message && !busy) response.current?.scrollIntoView({ block: "nearest" });
  }, [message, busy]);

  useEffect(() => {
    if (displaced) setOpen(false);
  }, [displaced]);

  useEffect(() => {
    setPort("");
    setMessage("");
    setColorBy("speed");
  }, [field, project]);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("mousedown", close);
    return () => window.removeEventListener("mousedown", close);
  }, [open]);

  if (!enabled) return null;
  const run = async (op: string, args: Record<string, unknown> = {}) => {
    setBusy(true);
    setMessage("");
    const failure = (reason: string) => {
      setMessage(op === "cfd_run" && field ? reason + " Сохранено поле предыдущего расчёта." : reason);
    };
    try {
      const { result } = await runOp<{ error?: string; summary?: string; report: string; overlay?: string }>(
        op, { project, ...args });
      const doc = useDoc.getState();
      if (doc.project !== project || (args.field && cfdOverlay(doc.parts)?.cfdField !== args.field)) return;
      if (result.error) {
        failure(result.error);
        return;
      }
      const ui = useUi.getState();
      if (result.overlay && ui.hidden.includes(result.overlay)) ui.toggleHidden(result.overlay);
      if (op === "cfd_run") {
        setPort("");
        setColorBy("speed");
      } else {
        setMessage(result.summary ?? result.report);
      }
    } catch (e) {
      failure(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="sim-launch cfd-launch" ref={box}>
      <button className="icon-button" disabled={displaced} data-action="cfd-launch"
        title={displaced ? "Для обдува верните детали в собранное положение" : "Обдув корпуса · OpenFOAM"}
        aria-label="Обдув корпуса" aria-expanded={open} aria-pressed={open} onClick={() => setOpen(!open)}>
        <Wind size={16} />
      </button>
      {open && (
        <div className="sim-menu cfd-menu" role="group" aria-label="Поле воздуха">
          <div className="sim-menu-title">Обдув корпуса · CPU</div>
          <div className="sim-menu-group">
            <button disabled={busy} data-cfd="mesh" onClick={() => void run("cfd_mesh", field ? { field } : {})}>
              {field ? "Показать расчётную сетку" : "Проверить и показать сетку"}
            </button>
            <label className="cfd-option">
              <input type="checkbox" checked={compare} disabled={busy}
                onChange={(e) => setCompare(e.target.checked)} />
              Сравнить с более мелкой сеткой
            </label>
            <button disabled={busy} data-cfd="run" onClick={() => void run("cfd_run", { compare })}>
              {field ? "Пересчитать в OpenFOAM" : "Рассчитать в OpenFOAM"}
            </button>
            {field && <>
              <div className="cfd-option">
                <select aria-label="Цвет линий тока" value={colorBy} onChange={(e) => setColorBy(e.target.value)}>
                  <option value="speed">Скорость</option>
                  <option value="source">По входу</option>
                  <option value="destination">По выходу</option>
                </select>
                <select aria-label="Порт" value={port} onChange={(e) => setPort(e.target.value)}>
                  <option value="">Все порты</option>
                  {overlay.cfdPorts?.map((name) => <option key={name} value={name}>{name}</option>)}
                </select>
              </div>
              <button data-cfd="lines" disabled={busy}
                onClick={() => void run("cfd_volume", { field, color_by: colorBy, ...(port && { port }) })}>
                Показать линии тока в 3D
              </button>
              <button data-cfd="vectors" disabled={busy}
                onClick={() => void run("cfd_volume", { field, mode: "vectors" })}>Стрелки по объёму</button>
              <label className="cfd-option">Нормаль среза
                <input aria-label="Нормаль среза" value={normal} placeholder="0,0,1"
                  onChange={(e) => setNormal(e.target.value)} />
              </label>
              <div className="cfd-section">
                <input type="number" step="any" placeholder={normal === "0,0,1" ? "Z, мм" : "d, мм"} aria-label="Смещение среза, мм"
                  value={height} onChange={(e) => setHeight(e.target.value)} />
                {(["speed", "pressure"] as const).map((quantity) =>
                  <button key={quantity} data-cfd={quantity} disabled={busy || !height || coordinates(normal).length !== 3}
                    onClick={() => void run("cfd_section", { field, z: Number(height), normal: coordinates(normal), quantity })}>
                    {quantity === "speed" ? "Скорость" : "Давление"}
                  </button>)}
              </div>
              <details className="cfd-measure">
                <summary>Замеры по координатам</summary>
                <label className="cfd-option">Точка XYZ, мм
                  <input aria-label="Точка зонда, мм" placeholder="10, 20, 5" value={point} disabled={busy}
                    onChange={(e) => { setPoint(e.target.value); setMessage(""); }} />
                </label>
                <button data-cfd="probe" disabled={busy || coordinates(point).length !== 3}
                  onClick={() => void run("cfd_probe", { field, point: coordinates(point) })}>
                  Измерить скорость и давление
                </button>
                <label className="cfd-option">Углы XYZ, мм
                  <input aria-label="Углы сечения, мм" placeholder="0, 0, 5, 80, 80, 5" value={bounds} disabled={busy}
                    onChange={(e) => { setBounds(e.target.value); setMessage(""); }} />
                </label>
                <div className="dim">Два противоположных угла осевого сечения или угол и два соседних для наклонного.</div>
                <button data-cfd="flux" disabled={busy || ![6, 9].includes(coordinates(bounds).length)}
                  onClick={() => void run("cfd_flux", { field, bounds: coordinates(bounds) })}>
                  Измерить расход через сечение
                </button>
              </details>
            </>}
            {overlay && <>
              <button data-cfd="visibility" disabled={busy} onClick={() => {
                const doc = useDoc.getState();
                if (!hidden && doc.selected === overlay.name) doc.select(null);
                useUi.getState().toggleHidden(overlay.name);
              }}>{hidden ? "Показать поле" : "Скрыть поле"}</button>
              <label className="cfd-opacity">
                Непрозрачность деталей
                <input type="range" min="5" max="100" step="1" value={opacity} disabled={hidden}
                  onChange={(e) => setOpacity(e.target.valueAsNumber)} />
                {opacity} %
              </label>
              <button data-cfd="isolate" onClick={() => {
                applyShow({ parts: [overlay.name], isolate: true, section: null, joint: null, note: "Поле воздуха" });
                setOpen(false);
              }}>Показать только поток</button>
            </>}
          </div>
          {busy ? <div className="dim">Считаю… Отмена в ленте.</div> :
            message && <div className="cfd-report" role="status" ref={response}>{message}</div>}
          {!busy && summary && <div className="cfd-report">{summary}</div>}
        </div>
      )}
    </div>
  );
}
