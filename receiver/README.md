# Receiver for corrections

The public Lens page reads photos in the browser and sends nothing. A visitor who corrected a text can choose to send
that one photo with its text; this small [Cloudflare Worker](https://developers.cloudflare.com/workers/) receives it.

- **Sent only after a question** that shows the photo and says what happens with it (`web/send.js`).
- **What is sent**: the photo, drawn anew (at most 2,000 px, so without location or other camera data; only the
  selected area if there is one), the text that was read, the corrected text and where the lines are.
- **What is kept**: just that, for 180 days, in a private KV namespace. No name, account or network address. The
  Worker cannot give anything back; only the owner of the Cloudflare account can read the store.
- **Taking it back**: the visitor gets a code, which is the key of the entry.
- **Cost**: made for the free plan (1 GB, 1,000 entries a day). Beyond that Cloudflare refuses, and so does the Worker.

```bash
cd receiver
npx wrangler@4 login     # once
npx wrangler@4 deploy    # the Worker, without an address of its own
cd address && npx wrangler@4 pages deploy   # its address: python web/build.py --receiver https://<project>.pages.dev
cd ../.. && python tools/fetch_corrections.py            # -> outputs/received/
python tools/export_corrections.py --src outputs/received --out outputs/received/lines
```

The address is a Pages project because some Indonesian providers block `*.workers.dev`.

Look at every photo before using it: what arrives was written by strangers.
