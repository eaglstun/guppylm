// Loads the fish once, then streams replies back to the page token by token.
import { Tokenizer, Guppy, lowercaseChat, fitChat } from "./guppy.js?v=6.0";

const MAX_NEW = 80;
let tok, model;
let skip = 0, seenTurns = 0, seenSystem = null;  // how far the current chat has been trimmed

async function load() {
  const [tj, wb] = await Promise.all([
    fetch("model/tokenizer.json").then(r => r.json()),
    fetch("model/guppy.bin?v=6.0").then(r => r.arrayBuffer()),
  ]);
  tok = new Tokenizer(tj);
  model = new Guppy(wb);
  postMessage({ type: "ready", bytes: wb.byteLength });
}

onmessage = ({ data }) => {
  if (data.type !== "chat") return;
  const input = lowercaseChat(data.system, data.turns);
  if (input.system !== seenSystem || input.turns.length < seenTurns) skip = 0;  // a new chat
  const fit = fitChat(tok, input.system, input.turns, model.c.max_seq_len - MAX_NEW, skip);
  skip = fit.skip; seenTurns = input.turns.length; seenSystem = input.system;
  const ids = [], t0 = performance.now();
  for (const id of model.generate(fit.ids, { maxNew: MAX_NEW, temperature: data.temperature })) {
    ids.push(id);
    postMessage({ type: "token", text: tok.decode(ids) });
  }
  const ms = performance.now() - t0;
  postMessage({ type: "done", text: tok.decode(ids), tokens: ids.length, ms });
};

load().catch(e => postMessage({ type: "error", message: String(e) }));
