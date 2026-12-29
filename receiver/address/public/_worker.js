// The public address of the receiver: passes everything on to the Worker (../worker.js).
export default { fetch: (request, env) => env.RECEIVER.fetch(request) };
