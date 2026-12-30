// Asks receiver/worker.js for one good and many bad corrections; run by test_receiver.py.
import { readFileSync } from "node:fs";
const { default: worker } = await import("data:text/javascript;base64," + readFileSync("receiver/worker.js").toString("base64"));
const photo = Buffer.from(process.argv[2], "base64"), page = "https://page.example";
const entry = { script: "sunda", read: "ᮃᮊ", truth: "ᮃᮊ᮪", model_set: "v2.9", lines: [{ box: [1.4, 2, 30, 10], text: "ᮃᮊ", turn: 11.5 }], secret: "x" };
const kept = [];
const env = { ORIGINS: "https://other.example " + page, CORRECTIONS: { put: async (k, v, o) => { kept.push([k, Buffer.from(v).toString("base64"), o]); } } };
async function send({ e = entry, image = photo, origin = page, path = "/correction", method = "POST", length, use = env } = {}) {
  const form = new FormData();
  form.append("entry", typeof e === "string" ? e : JSON.stringify(e));
  if (image) form.append("image", new Blob([image]), "photo.jpg");
  const whole = new Request("https://r.example" + path, { method: "POST", body: form }), body = await whole.arrayBuffer();
  const headers = { "Content-Type": whole.headers.get("Content-Type"), "Content-Length": String(length ?? body.byteLength), ...(origin && { Origin: origin }) };
  const r = await worker.fetch(new Request("https://r.example" + path, method === "POST" ? { method, body, headers } : { method, headers }), use);
  return [r.status, r.headers.get("Access-Control-Allow-Origin"), await r.json()];
}
const out = {
  good: await send(), get: await send({ method: "GET" }), path: await send({ path: "/" }), stranger: await send({ origin: "https://evil.example" }),
  nowhere: await send({ origin: null }), big: await send({ length: 9e6 }), nojson: await send({ e: "{" }), noimage: await send({ image: null }),
  notjpeg: await send({ image: Buffer.from("<html>") }), latin: await send({ e: { ...entry, truth: "abc" } }), script: await send({ e: { ...entry, script: "latin" } }),
  box: await send({ e: { ...entry, lines: [{ box: [1, 2, "x", 4], text: "" }] } }), long: await send({ e: { ...entry, truth: "ᮃ".repeat(7000) } }),
  fast: await send({ use: { ...env, LIMIT: { limit: async () => ({ success: false }) } } }),
  full: await send({ use: { ...env, CORRECTIONS: { put: async () => { throw new Error("limit"); } } } }),
};
console.log(JSON.stringify({ out, kept }));
