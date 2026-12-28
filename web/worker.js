// The OCR engine, off the page's main thread: Python (Pyodide) runs aksara_ocr, models.js runs the models.
// Everything is downloaded once and then computed here; the image is never sent anywhere.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const say = (stage) => postMessage({ stage });
const bytes = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};

const models = new Worker("models.js"), waiting = new Map();
let calls = 0;
models.onmessage = ({ data }) => {
  const [done, fail] = waiting.get(data.id);
  waiting.delete(data.id);
  if (data.error) fail(new Error(data.error)); else done(data.result);
};
models.onerror = (e) => { for (const [, fail] of waiting.values()) fail(new Error(e.message || "models.js")); };
const ask = (job, data) => new Promise((done, fail) => {
  waiting.set(++calls, [done, fail]);
  models.postMessage({ id: calls, job, ...data });
});

async function init() {
  say("Menyiapkan Python…");
  const manifest = await (await fetch("manifest.json")).json();
  const py = await loadPyodide();
  say("Menyiapkan OpenCV…");
  await py.loadPackage(["numpy", "opencv-python"]);
  say("Mengunduh model aksara…");
  py.unpackArchive(await bytes(manifest.code), "zip", { extractDir: "/app" });
  const dir = `/app/models/${manifest.set}`;
  py.FS.mkdirTree(dir);
  for (const name of manifest.files) {
    const data = await bytes(`model/${name}`);
    py.FS.writeFile(`${dir}/${name}`, data);
    const script = name.match(/^aksara_(\w+)_ocr\.tflite$/);
    if (script) await ask("load", { script: script[1], model: data });
  }
  py.runPython("import os, sys; os.chdir('/app'); sys.path.insert(0, '/app')");
  const engine = py.pyimport("engine");
  say("");
  return engine;
}

async function ocr(engine, request) {
  engine.start(request);
  for (let round = 1; round <= 12; round++) {
    const answer = engine.step();
    if (answer !== undefined && answer !== null) return answer;
    const wanted = engine.wanted(), groups = {};
    for (let i = 0; i < wanted.length; i++) {
      const item = wanted.get(i), array = item.get(1), view = array.getBuffer("f32");
      const group = groups[item.get(0)] ||= { at: [], xs: [] };
      group.at.push(i);
      group.xs.push(view.data.slice());
      view.release(); array.destroy(); item.destroy();
    }
    wanted.destroy();
    for (const [script, { at, xs }] of Object.entries(groups))
      (await ask("run", { script, xs })).forEach((y, k) => engine.give(at[k], y));
  }
  throw new Error("OCR tidak selesai");
}

const ready = init();
ready.catch((e) => postMessage({ failed: String(e.message || e) }));
let queue = Promise.resolve();
onmessage = ({ data: { id, path, body } }) => {
  queue = queue.then(async () => {
    try {
      const engine = await ready;
      postMessage({ id, ok: true, body: path === "/api/models" ? engine.models() : await ocr(engine, body) });
    } catch (e) {
      // Python tracebacks end with "Type: message"
      postMessage({ id, ok: false, body: JSON.stringify({ error: String(e.message || e).trim().split("\n").pop() }) });
    }
  });
};
