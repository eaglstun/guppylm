// One model per worker: worker.js?dir=v6 or ?dir=k3. Same engine and settings as the live page (web/worker.js).
import { Tokenizer, Guppy, lowercaseChat, fitChat } from "./guppy.js";

const MAX_NEW = 80, dir = new URL(self.location).searchParams.get("dir");
let tok, model;

async function load() {
  const get = async f => { const r = await fetch(`${dir}/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r; };
  const [tj, wb] = await Promise.all([get("tokenizer.json").then(r => r.json()), get("guppy.bin").then(r => r.arrayBuffer())]);
  tok = new Tokenizer(tj); model = new Guppy(wb);
  postMessage({ type: "ready" });
}

onmessage = ({ data }) => {
  try {
    const input = lowercaseChat(data.system, data.turns);
    const fit = fitChat(tok, input.system, input.turns, model.c.max_seq_len - MAX_NEW);
    const ids = [];
    for (const id of model.generate(fit.ids, { maxNew: MAX_NEW, temperature: data.temperature })) {
      ids.push(id);
      postMessage({ type: "token", chat: data.chat, text: tok.decode(ids) });
    }
    postMessage({ type: "done", chat: data.chat, text: tok.decode(ids) });
  } catch (e) { postMessage({ type: "error", message: String(e) }); }
};

load().catch(e => postMessage({ type: "error", message: String(e) }));
