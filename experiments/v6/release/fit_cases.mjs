// Cases for fit_check.py: fitChat (browser) output over long synthetic chats, skip carried
// turn to turn as worker.js does.  node experiments/v6/release/fit_cases.mjs
import fs from 'node:fs';
const { Tokenizer, lowercaseChat, fitChat } = await import('data:text/javascript;base64,' + fs.readFileSync('web/guppy.js').toString('base64'));
const tok = new Tokenizer(JSON.parse(fs.readFileSync('web/model/tokenizer.json', 'utf8')));
const system = 'You are Echo, a bottlenose dolphin who lives in the open sea. You are Brilliant and FUNNY.';
const words = 'Sea shell WAVE bubble pod Click whistle 🐬 coral tide moon Élodie sand'.split(' ');
let seed = 1; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const say = () => Array.from({ length: 4 + Math.floor(rnd() * 60) }, () => words[Math.floor(rnd() * words.length)]).join(' ') + '?';
const cases = [];
for (const room of [944, 432, 200]) {
  const turns = []; let skip = 0;
  for (let n = 0; n < 40; n++) {
    turns.push({ role: 'user', content: say() });
    const input = lowercaseChat(system, turns), skipIn = skip;
    const f = fitChat(tok, input.system, input.turns, room, skip); skip = f.skip;
    cases.push({ room, turns: structuredClone(turns), skip_in: skipIn, ids: f.ids, skip: f.skip });
    turns.push({ role: 'assistant', content: say() });
  }
}
const huge = [{ role: 'user', content: 'Bubbles and shells. '.repeat(300) }];
cases.push({ room: 944, turns: huge, skip_in: 0, ...(({ ids, skip }) => ({ ids, skip }))(fitChat(tok, system.toLowerCase(), lowercaseChat(system, huge).turns, 944, 0)) });
fs.writeFileSync('runs/v6-release/fit_cases.json', JSON.stringify({ system, cases }));
console.log(cases.length, 'cases; max skip', Math.max(...cases.map(c => c.skip)), '; drops', new Set(cases.map(c => c.room + ':' + c.skip)).size);
