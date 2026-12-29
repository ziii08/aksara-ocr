// Answers the Lens page's /api/ calls from the worker instead of a server, and shows how far loading is.
// Texts come from TEXTS in lens/index.html, through tr(); the worker sends their keys.
(() => {
  const PAUSES = [1, 3, 8];  // seconds before each new attempt when a download fails
  const waiting = new Map();
  let next = 0, tries = 0, loaded = false, status, worker;
  function start() {
    const mine = worker = new Worker("worker.js", { type: "module" });
    worker.onmessage = ({ data }) => { if (mine === worker) receive(data); };
    worker.onerror = (e) => { if (mine === worker) failed(e.message || "worker"); };
    for (const { message } of waiting.values()) worker.postMessage(message);
  }
  // A phone loses its connection for a moment now and then. Start again: what was downloaded is in the browser's
  // cache, and requests made meanwhile are asked again. A file that is not there (404) will not come back.
  function failed(why) {
    if (loaded || /: 4\d\d$/.test(why) || tries >= PAUSES.length) {
      status = { failed: why };
      for (const id of [...waiting.keys()]) answer(id, false, JSON.stringify({ error: why }));
      return show();
    }
    worker.terminate();
    worker = null;
    status = { stage: "reconnecting" };
    show();
    setTimeout(start, PAUSES[tries++] * 1000);
  }
  function receive(data) {
    if (data.failed) return failed(data.failed);
    if ("stage" in data) {
      status = data;
      loaded = !data.stage;
      return show();
    }
    answer(data.id, data.ok, data.body);
  }
  function answer(id, ok, body) {
    if (!waiting.has(id)) return;
    waiting.get(id).done(new Response(body, { status: ok ? 200 : 400, headers: { "Content-Type": "application/json" } }));
    waiting.delete(id);
  }
  function show() {
    const el = document.getElementById("loading");
    if (!el) return;
    el.classList.toggle("bad", !!(status && status.failed));
    el.parentElement.classList.toggle("wait", !status || !!status.stage || !!status.failed);
    el.textContent = !status ? tr("loading") : status.failed ? tr("loadFailed", { error: status.failed })
      : status.stage ? tr("firstVisit", { stage: tr(status.stage), mb: window.DOWNLOAD_MB }) : window.RECEIVER ? tr("readySend") : tr("ready");
  }
  document.addEventListener("DOMContentLoaded", show);
  window.addEventListener("languagechange", show);  // the ID / EN button
  const real = window.fetch.bind(window);
  window.fetch = (url, options) => typeof url === "string" && url.startsWith("/api/")
    ? new Promise((done) => {
      const message = { id: ++next, path: url, body: options && options.body };
      waiting.set(next, { done, message });
      if (worker) worker.postMessage(message);
    })
    : real(url, options);
  start();
})();
