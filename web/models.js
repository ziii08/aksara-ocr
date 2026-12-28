// Runs the .tflite models with LiteRT.js. In its own classic worker because LiteRT.js loads its WebAssembly with
// importScripts, while Pyodide (worker.js) needs a module worker, where importScripts does not exist.
const LITERT = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/";
// Inside a worker LiteRT.js looks for its .wasm file next to this script; it is next to its own code.
const plainFetch = self.fetch.bind(self);
self.fetch = (url, options) => plainFetch(String(url).replace(/^.*\/(litert_wasm_\w+\.wasm)$/, LITERT + "wasm/$1"), options);
const runtime = import(LITERT + "+esm").then(async (m) => { await m.loadLiteRt(LITERT + "wasm/"); return m; });
const nets = {};

const jobs = {
  async load({ script, model }) {
    nets[script] = await (await runtime).loadAndCompile(model, { accelerator: "wasm" });
  },
  async run({ script, xs }) {
    const { Tensor } = await runtime, ys = [];
    for (const data of xs) {
      const x = new Tensor(data, [1, 64, 512, 1]);
      const [y] = await nets[script].run(x);
      ys.push(y.toTypedArray().slice());
      x.delete();
      y.delete();
    }
    return ys;
  },
};
let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(() => jobs[data.job](data)).then(
    (result) => postMessage({ id: data.id, result }),
    (e) => postMessage({ id: data.id, error: String(e.message || e) }));
};
