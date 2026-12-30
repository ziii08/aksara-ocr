// Receives corrections from the public Aksara Lens page and keeps them in Workers KV (see README.md).
// One value per correction: a line of JSON, then the photo. There is no way to read them back through this address.
const MAX_IMAGE = 3_000_000, MAX_TEXT = 6000, MAX_LINES = 300, KEEP_DAYS = 180;
const LETTERS = /[\uA980-\uA9DF\u1B00-\u1BBF]/;

// Only the fields that are needed, each of the kind it should be; null when something is wrong.
export function checked(entry) {
  const text = (t) => typeof t === "string" && t.length <= MAX_TEXT;
  if (!entry || !["jawa", "sunda", "bali"].includes(entry.script) || !text(entry.read) || !text(entry.truth) || !LETTERS.test(entry.truth)) return null;
  if (!Array.isArray(entry.lines) || entry.lines.length > MAX_LINES) return null;
  const lines = [];
  for (const l of entry.lines) {
    if (!l || !text(l.text) || !Array.isArray(l.box) || l.box.length !== 4 || !l.box.every(Number.isFinite)) return null;
    lines.push({ box: l.box.map(Math.round), text: l.text, turn: Number.isFinite(l.turn) ? l.turn : 0 });
  }
  return { script: entry.script, read: entry.read, truth: entry.truth, lines, model_set: String(entry.model_set || "").slice(0, 20) };
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin"), known = env.ORIGINS.split(" ").includes(origin);
    const answer = (status, body) => Response.json(body, { status, headers: known ? { "Access-Control-Allow-Origin": origin, Vary: "Origin" } : {} });
    if (request.method !== "POST" || new URL(request.url).pathname !== "/correction") return answer(404, { error: "not found" });
    if (!known) return answer(403, { error: "unknown page" });
    const size = Number(request.headers.get("Content-Length"));
    if (!size || size > MAX_IMAGE + 100_000) return answer(413, { error: "photo too large" });
    // the address of the sender is only counted for a minute, never stored
    if (env.LIMIT && !(await env.LIMIT.limit({ key: request.headers.get("CF-Connecting-IP") || "none" })).success)
      return answer(429, { error: "too many at once, try again in a minute" });
    let entry, image;
    try {
      const form = await request.formData();
      entry = checked(JSON.parse(form.get("entry")));
      image = new Uint8Array(await form.get("image").arrayBuffer());
    } catch { return answer(400, { error: "not a correction" }); }
    if (!entry || image.length > MAX_IMAGE || image[0] !== 0xff || image[1] !== 0xd8 || image[2] !== 0xff) return answer(400, { error: "not a correction" });
    const time = new Date().toISOString();
    const id = `${time.slice(0, 10)}-${crypto.randomUUID().slice(0, 8)}`;
    const head = new TextEncoder().encode(JSON.stringify({ id, time, ...entry }) + "\n");
    const value = new Uint8Array(head.length + image.length);
    value.set(head); value.set(image, head.length);
    try {
      await env.CORRECTIONS.put(id, value.buffer, { expirationTtl: KEEP_DAYS * 86400 });
    } catch { return answer(503, { error: "the store is full for today" }); }  // free plan: refused, not billed
    return answer(200, { id });
  },
};
