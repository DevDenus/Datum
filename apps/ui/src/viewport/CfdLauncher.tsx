// Поле живёт в кеше сервера. При пересборке вместе с наложением исчезает
// отпечаток, и кнопки измерения скрываются до следующего расчёта.
import { Wind } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { useDoc } from "../store/doc";
import { useUi } from "../store/ui";
import { runOp } from "../transport/client";
import { applyShow } from "./show";

export const CFD_OVERLAY = "CFD · воздух";

export function CfdLauncher({ opacity, setOpacity }: {
  opacity: number;
  setOpacity: (value: number) => void;
}) {
  const enabled = useDoc((s) => s.info?.has_cfd);
  const project = useDoc((s) => s.project);
  const field = useDoc((s) => s.parts[CFD_OVERLAY]?.cfdField);
  const hidden = useUi((s) => s.hidden.includes(CFD_OVERLAY));
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [height, setHeight] = useState("");
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!field) setMessage("");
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
    try {
      const { result } = await runOp<{ error?: string; summary: string }>(op, { project, ...args });
      const ui = useUi.getState();
      if (!result.error && ui.hidden.includes(CFD_OVERLAY)) ui.toggleHidden(CFD_OVERLAY);
      setMessage(result.error ?? result.summary);
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="sim-launch" ref={box}>
      <button className="icon-button" title="Обдув корпуса · OpenFOAM" data-action="cfd-launch"
        aria-label="Обдув корпуса" aria-expanded={open} aria-pressed={open} onClick={() => setOpen(!open)}>
        <Wind size={16} />
      </button>
      {open && (
        <div className="sim-menu cfd-menu" role="group" aria-label="Поле воздуха">
          <div className="sim-menu-title">Обдув корпуса · CPU</div>
          <div className="sim-menu-group">
            <button disabled={busy} data-cfd="run" onClick={() => void run("cfd_run")}>
              {field ? "Пересчитать в OpenFOAM" : "Рассчитать в OpenFOAM"}
            </button>
            {field && <>
              <button data-cfd="lines" disabled={busy}
                onClick={() => void run("cfd_volume", { field })}>Линии тока в 3D</button>
              <button data-cfd="vectors" disabled={busy}
                onClick={() => void run("cfd_volume", { field, mode: "vectors" })}>Стрелки по объёму</button>
              <button data-cfd="visibility" disabled={busy} onClick={() => {
                const doc = useDoc.getState();
                if (!hidden && doc.selected === CFD_OVERLAY) doc.select(null);
                useUi.getState().toggleHidden(CFD_OVERLAY);
              }}>{hidden ? "Показать поле" : "Скрыть поле"}</button>
              <label className="cfd-opacity">
                Непрозрачность деталей
                <input type="range" min="5" max="100" step="1" value={opacity} disabled={hidden}
                  onChange={(e) => setOpacity(e.target.valueAsNumber)} />
                {opacity} %
              </label>
              <button data-cfd="isolate" onClick={() => {
                applyShow({ parts: [CFD_OVERLAY], isolate: true, section: null, joint: null, note: "Поле воздуха" });
                setOpen(false);
              }}>Показать только поток</button>
              <div className="cfd-section">
                <input type="number" step="any" placeholder="Z, мм" aria-label="Высота среза, мм"
                  value={height} onChange={(e) => setHeight(e.target.value)} />
                {(["speed", "pressure"] as const).map((quantity) =>
                  <button key={quantity} data-cfd={quantity} disabled={busy || !height}
                    onClick={() => void run("cfd_section", { field, z: Number(height), quantity })}>
                    {quantity === "speed" ? "Скорость" : "Давление"}
                  </button>)}
              </div>
            </>}
          </div>
          {busy ? <div className="dim">Считаю… Отмена в ленте.</div> :
            message && <div className="cfd-report">{message}</div>}
        </div>
      )}
    </div>
  );
}
