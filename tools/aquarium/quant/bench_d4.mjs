// Parity and timing for the d4 browser format, from the repository root:
//   node tools/aquarium/quant/bench_d4.mjs runs/quant-d4/guppy_d4.bin runs/quant-d4/ref.json
// Loads the file through the real web/guppy.js, steps the reference's 32 tokens one at a time,
// compares every logit with export_d4_web.py's numpy decode, and times the one-time expansion.
import { readFileSync } from "fs";
import { Guppy } from "../../../web/guppy.js";

const [bin, refPath] = process.argv.slice(2);
const raw = readFileSync(bin);
const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const ref = JSON.parse(readFileSync(refPath, "utf8"));

let t0 = performance.now();
const m = new Guppy(buf);
const loadMs = performance.now() - t0;
for (let r = 0; r < 2; r++) new Guppy(buf);  // warm the JIT, then time once more
t0 = performance.now();
new Guppy(buf);
const warmMs = performance.now() - t0;

let worst = 0;
ref.ids.forEach((id, pos) => {
  const logits = m.step(id, pos, true);
  for (let i = 0; i < logits.length; i++) worst = Math.max(worst, Math.abs(logits[i] - ref.logits[pos][i]));
});
console.log(`${bin}: ${raw.byteLength.toLocaleString()} bytes`);
console.log(`expand at load: ${loadMs.toFixed(0)} ms cold, ${warmMs.toFixed(0)} ms warm`);
console.log(`max |logit difference| vs Python decode over ${ref.ids.length} tokens: ${worst.toExponential(2)}`);
