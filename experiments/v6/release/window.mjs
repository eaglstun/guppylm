// Check fitChat against the old left-trim over one long chat, the way worker.js drives it.
//   node experiments/v6/release/window.mjs
// Writes experiments/v6/release/window.json: per turn, prompt length, turns dropped, and how
// many tokens prefill had to run (the rest came from the KV cache), for both strategies.
import fs from 'node:fs';
import assert from 'node:assert/strict';
const { Tokenizer, Guppy, lowercaseChat, fitChat } = await import('data:text/javascript;base64,' + fs.readFileSync('web/guppy.js').toString('base64'));
const tok = new Tokenizer(JSON.parse(fs.readFileSync('web/model/tokenizer.json', 'utf8')));
const b = fs.readFileSync('web/model/guppy.bin'); const w = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const P = JSON.parse(fs.readFileSync('web/model/personas.json', 'utf8')), p = P.personas.dolphin;
const system = P.template.replace('{name}', 'Echo').replace('{species}', p.species).replace('{habitat}', p.habitat).replace('{traits}', p.traits);
const MAX_NEW = 80, room = 1024 - MAX_NEW;
const header = sys => [1, ...tok.encode('system\n' + sys), 2, ...tok.encode('\n')];

// 1. Short chats are untouched: same ids as tok.chat, nothing dropped.
{
  const turns = [{ role: 'user', content: 'hi echo!' }, { role: 'assistant', content: 'hello!' }, { role: 'user', content: 'what is that?' }];
  const f = fitChat(tok, system, turns, room, 0);
  assert.deepEqual(f.ids, tok.chat(system, turns)); assert.equal(f.skip, 0);
}
// 2. One turn too long for the window keeps the system prompt and the end of the turn.
{
  const huge = [{ role: 'user', content: 'bubbles and shells and waves. '.repeat(200) + 'what do you think?' }];
  const f = fitChat(tok, system, huge, room, 0), head = header(system);
  assert.equal(f.ids.length, room); assert.deepEqual(f.ids.slice(0, head.length), head);
  assert.deepEqual(f.ids.slice(-6), tok.chat(system, huge).slice(-6));
}

// 3. A 30-exchange chat, replayed with each strategy on its own model (same sampled replies).
const lines = ['hi! my name is rosalind.', 'i brought a green umbrella today.', 'what do you do when it gets dark?',
  'do you have friends in your pod?', 'what is your favorite game?', 'can you tell me a little story?',
  'what sound does the sea make?', 'what would you like to learn?', 'how fast can you swim?', 'do you ever sleep?'];
let seed = 6;
const random = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const common = (a, c) => { let i = 0; while (i < a.length && i < c.length - 1 && a[i] === c[i]) i++; return i; };

const fresh = new Guppy(w), old = new Guppy(w), turns = [], rows = [];
let skip = 0, prevSkip = 0;
const headIds = header(system.toLowerCase());
for (let n = 0; n < 30; n++) {
  turns.push({ role: 'user', content: lines[n % lines.length] });
  const input = lowercaseChat(system, turns);
  const f = fitChat(tok, input.system, input.turns, room, skip);
  assert.ok(f.skip >= prevSkip, 'skip moved backwards'); prevSkip = skip = f.skip;
  assert.ok(f.ids.length <= room); assert.deepEqual(f.ids.slice(0, headIds.length), headIds, 'system prompt lost');
  assert.equal(input.turns[f.skip].role, 'user');
  const newWork = f.ids.length - common(fresh.ids, f.ids);
  let t0 = performance.now();
  const reply = [...fresh.generate(f.ids, { maxNew: MAX_NEW, temperature: 0.7, random })];
  const ms = performance.now() - t0;

  let oldPrompt = tok.chat(input.system, input.turns); if (oldPrompt.length > room) oldPrompt = oldPrompt.slice(oldPrompt.length - room);
  const oldWork = oldPrompt.length - common(old.ids, oldPrompt);
  t0 = performance.now(); [...old.generate(oldPrompt, { maxNew: MAX_NEW, temperature: 0, })]; const oldMs = performance.now() - t0;

  turns.push({ role: 'assistant', content: tok.decode(reply) });
  rows.push({ turn: n + 1, full: tok.chat(input.system, input.turns).length, kept: f.ids.length, dropped_turns: f.skip,
    prefill: newWork, ms: Math.round(ms), old_prefill: oldWork, old_system_kept: oldPrompt[0] === headIds[0] && oldPrompt[1] === headIds[1], old_ms: Math.round(oldMs) });
}
const over = rows.filter(r => r.full > room);
const sum = (k, rs = over) => rs.reduce((n, r) => n + r[k], 0);
const report = { room, turns: rows.length, turns_over_window: over.length,
  prefill_tokens_over_window: { fitChat: sum('prefill'), old: sum('old_prefill') },
  ms_over_window: { fitChat: sum('ms'), old: sum('old_ms') },
  old_turns_without_system_prompt: rows.filter(r => !r.old_system_kept).length, rows, passed: true };
fs.writeFileSync('experiments/v6/release/window.json', JSON.stringify(report, null, 1) + '\n');
console.table(rows); console.log(JSON.stringify({ ...report, rows: undefined }, null, 1));
