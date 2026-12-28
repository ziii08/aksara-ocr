// Answers the Lens page's /api/ calls from the worker instead of a server, and shows how far loading is.
(() => {
  const worker = new Worker("worker.js", { type: "module" });
  const waiting = new Map();
  let next = 0, status;
  worker.onmessage = ({ data }) => {
    if ("stage" in data || data.failed) {
      status = data;
      return show();
    }
    waiting.get(data.id)(new Response(data.body, { status: data.ok ? 200 : 400, headers: { "Content-Type": "application/json" } }));
    waiting.delete(data.id);
  };
  worker.onerror = (e) => { status = { failed: e.message || "worker" }; show(); };
  function show() {
    const el = document.getElementById("loading");
    if (!el || !status) return;
    el.classList.toggle("bad", !!status.failed);
    el.textContent = status.failed ? `Gagal memuat: ${status.failed}. Coba muat ulang halaman ini.`
      : status.stage ? `${status.stage} (hanya saat pertama dibuka, sekitar ${window.DOWNLOAD_MB} MB)` : "Siap. Foto diproses di perangkat ini, tidak dikirim ke mana pun.";
  }
  document.addEventListener("DOMContentLoaded", show);
  const real = window.fetch.bind(window);
  window.fetch = (url, options) => typeof url === "string" && url.startsWith("/api/")
    ? new Promise((done) => { waiting.set(++next, done); worker.postMessage({ id: next, path: url, body: options && options.body }); })
    : real(url, options);
})();
