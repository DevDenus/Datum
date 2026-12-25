/**
 * От запроса cfd_run через сервер до объёмных линий в живом окне.
 * По сценарию airflow.cjs автора @LborV (HelpFreedom/Datum#19, 3c4b0a4).
 * Запуск на копии examples/airflow-3d командой make cfd-ui.
 */
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const sleep = (t) => new Promise((r) => setTimeout(r, t));

const OVERLAY = 'CFD · воздух';

module.exports = async function run({ win, app }) {
  const out = process.env.DATUM_OUT || '/tmp/cfd_run.png';
  const project = process.argv.find((a) => fs.existsSync(path.join(a, 'datum.toml')));
  const root = path.resolve(__dirname, '..', '..');
  const js = (code) => win.webContents.executeJavaScript(code);
  const fail = (why) => {
    console.error('ПРОВАЛ: ' + why);
    return app.exit(1);
  };
  const shot = async (suffix) => {
    const file = out.replace(/\.png$/, '') + suffix + '.png';
    const image = await win.webContents.capturePage();
    fs.writeFileSync(file, image.toPNG());
    console.log(`  снимок: ${file}`);
    return image;
  };
  // Цветные пиксели поля: красный заметно сильнее синего — тёплые, наоборот —
  // холодные. Серая деталь и фон не дают ни тех, ни других.
  const colours = (image) => {
    const { width, height } = image.getSize();
    const px = image.toBitmap();                    // BGRA
    let warm = 0;
    let cold = 0;
    for (let i = 0; i < width * height * 4; i += 4) {
      const b = px[i];
      const r = px[i + 2];
      if (r - b > 80) warm++;
      else if (b - r > 80) cold++;
    }
    return { warm, cold, total: width * height };
  };
  if (!project) return fail('проект не передан');
  await sleep(Number(process.env.DATUM_WAIT_MS ?? 9000));

  const started = Date.now();
  const answer = await js(`(async () => {
    const ep = await window.datum.endpoint();
    const r = await fetch('/api/ops/cfd_run', {
      method: 'POST',
      headers: { 'X-Datum-Token': ep.token, 'X-Datum-Client': '1', 'X-Datum-Actor': 'agent',
                 'Content-Type': 'application/json' },
      body: JSON.stringify({ project: ${JSON.stringify(project)}, step: 2 }),
    });
    const body = await r.json();
    const res = body.result ?? {};
    return { status: r.status, error: res.error ?? null, ok: res.ok ?? null,
             balance: res.balance ?? null, volume: res.volume, field: res.field,
             glb: res.glb?.url ?? null };
  })()`);
  console.log(`  cfd_run (${Math.round((Date.now() - started) / 1000)} с):`, JSON.stringify(answer));
  if (answer.status !== 200 || answer.error) return fail('cfd_run отказал: ' + JSON.stringify(answer));
  if (!answer.ok || !answer.glb) return fail('поля нет: ' + JSON.stringify(answer));
  if (answer.volume?.outlet !== 24) return fail("линии не дошли до выхода");

  const waitWindow = async (test) => {
    const file = path.join(project, '.datum', 'window.json');
    for (let i = 0; i < 80; i++) {
      await sleep(250);
      if (fs.existsSync(file)) {
        const state = JSON.parse(fs.readFileSync(file, 'utf-8'));
        if (test(state)) return state;
      }
    }
    throw new Error('Окно не подтвердило показ CFD за 20 секунд');
  };
  await waitWindow((state) => state.parts.includes(OVERLAY));
  await shot('-1');

  try {
    execFileSync(path.join(root, '.venv', 'bin', 'python'),
      ['-m', 'datum.cli', 'show', project, '--parts', OVERLAY, '--isolate',
       '--note', 'поле воздуха'],
      { cwd: path.join(root, 'py'), encoding: 'utf-8', timeout: 60000 });
  } catch (e) {
    return fail('datum show отказал: ' + (e.stderr || e.message));
  }
  const seen = await waitWindow((state) => state.selected === OVERLAY);
  console.log('  окно:', JSON.stringify({ selected: seen.selected ?? null, hidden: seen.hidden ?? [] }));
  const image = await shot('-2');
  const c = colours(image);
  console.log(`  цвет: тёплых ${c.warm}, холодных ${c.cold} из ${c.total}`);
  if (c.warm < 200 || c.cold < 200) return fail('наложение без цвета поля');
  console.log('Поле воздуха видно в окне.');
  execFileSync(path.join(root, '.venv', 'bin', 'python'),
    ['-m', 'datum.cli', 'show', project, '--parts', OVERLAY, '--parts', 'каналы',
     '--isolate', '--note', 'Поток поднимается через обе полки и опускается к выходу'],
    { cwd: path.join(root, 'py'), encoding: 'utf-8', timeout: 60000 });
  await waitWindow((state) => !state.hidden.includes('каналы') && state.hidden.includes('корпус'));
  await shot('-3');
  await js(`document.querySelector('[data-action="cfd-launch"]').click()`);
  await sleep(250);
  let solidPixels;
  for (const opacity of [100, 30]) {
    await js(`(() => {
      const el = document.querySelector('.cfd-opacity input');
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, '${opacity}');
      el.dispatchEvent(new Event('input', { bubbles: true }));
    })()`);
    await sleep(500);
    if (!(await js(`document.querySelector('.cfd-opacity').textContent.includes('${opacity} %')`))) {
      return fail('Не изменилась прозрачность деталей');
    }
    const warm = colours(await shot('-opacity-' + opacity)).warm;
    if (opacity === 100) solidPixels = warm;
    else if (warm >= solidPixels * 0.8) return fail('Полки не просвечивают на снимке');
  }
  for (const [mode, label, suffix] of [
    ['vectors', 'Векторы скорости', '-4'], ['pressure', 'Па', '-5'], ['lines', 'Линии тока', '-6'],
  ]) {
    if (mode === 'pressure') {
      await js(`(() => {
        const el = document.querySelector('.cfd-section input');
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, '40');
        el.dispatchEvent(new Event('input', { bubbles: true }));
      })()`);
    }
    await js(`document.querySelector('[data-cfd="${mode}"]').click()`);
    const switched = () => js(`document.querySelector('.cfd-legend')?.textContent?.includes('${label}')`);
    for (let i = 0; i < 80 && !(await switched()); i++) await sleep(250);
    if (!(await switched())) return fail('Не появилось поле ' + label + ' — ' +
      await js(`document.querySelector('.cfd-report')?.textContent`));
    await sleep(900);
    await shot(suffix);
  }
  for (const hidden of [true, false]) {
    await js(`document.querySelector('[data-cfd="visibility"]').click()`);
    await waitWindow((state) => state.hidden.includes(OVERLAY) === hidden);
    if (await js(`!!document.querySelector('.cfd-legend')`) === hidden) return fail('Легенда не следует за полем');
    const warm = colours(await shot(hidden ? '-hidden' : '-shown')).warm;
    if ((warm > solidPixels * 0.8) !== hidden) return fail('Не вернулась непрозрачность деталей');
  }
};
