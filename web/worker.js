// The OCR engine, off the page's main thread: Python (Pyodide) runs aksara_ocr, models.js runs the models.
// Everything is downloaded once and then computed here; nothing here sends the image anywhere.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const say = (stage) => postMessage({ stage });  // a key of TEXTS in lens/index.html, "" when ready
const bytes = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};

// One worker runs the models from the start; more join once they are ready, so that several lines are read at the
// same time. (Threads inside one worker would need special headers from the host.)
class Runner {
  constructor() {
    this.waiting = new Map();
    this.calls = 0;
    this.worker = new Worker("models.js");
    this.worker.onmessage = ({ data }) => {
      const [done, fail] = this.waiting.get(data.id);
      this.waiting.delete(data.id);
      if (data.error) fail(new Error(data.error)); else done(data.result);
    };
    this.worker.onerror = (e) => { for (const [, fail] of this.waiting.values()) fail(new Error(e.message || "models.js")); };
  }
  ask(job, data) {
    return new Promise((done, fail) => {
      this.waiting.set(++this.calls, [done, fail]);
      this.worker.postMessage({ id: this.calls, job, ...data });
    });
  }
}
const runners = [new Runner()], loaded = [];

async function addRunners() {
  const most = navigator.deviceMemory && navigator.deviceMemory < 4 ? 1 : Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2));
  while (runners.length < most) {
    const extra = new Runner();
    try {
      for (const model of loaded) await extra.ask("load", model);
    } catch (e) {  // not enough memory, say: the ones there are will do
      extra.worker.terminate();
      return;
    }
    runners.push(extra);
  }
}

// Each runner takes the next line as soon as it is free.
async function runAll(jobs, give) {
  let next = 0;
  await Promise.all(runners.slice(0, jobs.length).map(async (runner) => {
    while (next < jobs.length) {
      const k = next++, { script, x } = jobs[k];
      give(k, await runner.ask("run", { script, x }));
    }
  }));
}

async function init() {
  say("loadPython");
  const manifest = JSON.parse(new TextDecoder().decode(await bytes("manifest.json")));
  const py = await loadPyodide();
  say("loadOpenCV");
  await py.loadPackage(["numpy", "opencv-python"]);
  say("loadModels");
  py.unpackArchive(await bytes(manifest.code), "zip", { extractDir: "/app" });
  const dir = `/app/models/${manifest.set}`;
  py.FS.mkdirTree(dir);
  for (const name of manifest.files) {
    const data = await bytes(`model/${name}`);
    py.FS.writeFile(`${dir}/${name}`, data);
    const script = name.match(/^aksara_(\w+)_ocr\.tflite$/);
    if (script) {
      loaded.push({ script: script[1], model: data });
      await runners[0].ask("load", loaded.at(-1));
    }
  }
  py.runPython("import os, sys; os.chdir('/app'); sys.path.insert(0, '/app')");
  const engine = py.pyimport("engine");
  say("");
  addRunners();
  return engine;
}

async function ocr(engine, request) {
  engine.start(request);
  for (let round = 1; round <= 12; round++) {
    const answer = engine.step();
    if (answer !== undefined && answer !== null) return answer;
    const wanted = engine.wanted(), jobs = [];
    for (let i = 0; i < wanted.length; i++) {
      const item = wanted.get(i), array = item.get(1), view = array.getBuffer("f32");
      jobs.push({ script: item.get(0), x: view.data.slice() });
      view.release(); array.destroy(); item.destroy();
    }
    wanted.destroy();
    await runAll(jobs, (k, y) => engine.give(k, y));
  }
  throw Object.assign(new Error("OCR did not finish"), { text: "ocrUnfinished" });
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
      // Python tracebacks end with "Type: message"; text: our own message, which the page shows in its language
      postMessage({ id, ok: false, body: JSON.stringify({ error: String(e.message || e).trim().split("\n").pop(), text: e.text }) });
    }
  });
};
