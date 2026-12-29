// "Send correction" on the public page: asks first, showing exactly the photo that would go, then sends it to the
// receiver (receiver/). Without a receiver this file is not part of the page and nothing can be sent.
(() => {
  const LONGEST = 2000;
  // Drawn anew: no location or other camera data, and only the selected area if there is one.
  function redraw(body) {
    const img = document.getElementById("img"), a = body.crop || { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight };
    const k = Math.min(1, LONGEST / Math.max(a.w, a.h)), cv = document.createElement("canvas");
    cv.width = Math.round(a.w * k); cv.height = Math.round(a.h * k);
    cv.getContext("2d").drawImage(img, a.x, a.y, a.w, a.h, 0, 0, cv.width, cv.height);
    const lines = body.lines.map((l) => ({ ...l, box: [(l.box[0] - a.x) * k, (l.box[1] - a.y) * k, l.box[2] * k, l.box[3] * k] }));
    return { cv, entry: { script: body.script, model_set: body.model_set, read: body.read, truth: body.truth, lines } };
  }
  function ask(cv) {
    const box = document.createElement("dialog");
    box.className = "send";
    box.innerHTML = `<h2>${tr("sendTitle")}</h2><p>${tr("sendWhat")}</p><p>${tr("sendWhy")}</p><p>${tr("sendNot")}</p>
      <form method="dialog"><button class="pill" value="">${tr("cancel")}</button><button class="pill primary" value="yes">${tr("sendYes")}</button></form>`;
    box.querySelector("h2").after(cv);
    document.body.appendChild(box);
    box.showModal();
    return new Promise((done) => { box.onclose = () => { box.remove(); done(box.returnValue === "yes"); }; });
  }
  // null when the visitor decides not to send
  window.sendCorrection = async (body) => {
    const { cv, entry } = redraw(body);
    if (!(await ask(cv))) return null;
    const form = new FormData();
    form.append("entry", JSON.stringify(entry));
    form.append("image", await new Promise((done) => cv.toBlob(done, "image/jpeg", 0.85)), "photo.jpg");
    const r = await fetch(`${window.RECEIVER}/correction`, { method: "POST", body: form });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    return j;
  };
})();
