// Sample chats from the browser runtime the way the page does (temperature 0.7, top-k 40),
// with a seeded random so the sheet can be regenerated.
//   node experiments/v7/release/read.mjs > experiments/v7/release/read.md
import fs from 'node:fs';
const { Tokenizer, Guppy, lowercaseChat } = await import('data:text/javascript;base64,' + fs.readFileSync('web/guppy.js').toString('base64'));
const tok = new Tokenizer(JSON.parse(fs.readFileSync('web/model/tokenizer.json', 'utf8')));
const b = fs.readFileSync('web/model/guppy.bin'); const model = new Guppy(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const P = JSON.parse(fs.readFileSync('web/model/personas.json', 'utf8'));
const html = fs.readFileSync('web/index.html', 'utf8');
const NAMES = eval('(' + html.match(/const NAMES = (\{[\s\S]*?\});/)[1] + ')');
const STARTERS = eval('(' + html.match(/const STARTERS = (\{[\s\S]*?\});/)[1] + ')');

let seed = 6;  // mulberry32
const random = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const system = (k, name) => P.template.replace('{name}', name).replace('{species}', P.personas[k].species)
  .replace('{habitat}', P.personas[k].habitat).replace('{traits}', P.personas[k].traits);

function chat(k, lines) {
  const sys = system(k, NAMES[k]), turns = [], out = [];
  for (const line of lines) {
    turns.push({ role: 'user', content: line });
    const input = lowercaseChat(sys, turns), ids = tok.chat(input.system, input.turns);
    const gen = [...model.generate(ids, { temperature: 0.7, random })];
    const reply = tok.decode(gen);
    turns.push({ role: 'assistant', content: reply });
    out.push(`> **visitor:** ${line}\n>\n> **${NAMES[k].toLowerCase()}:** ${reply || '(says nothing, blows a bubble)'}\n>`);
    if (line === lines.at(-1)) out.push(`_prompt ${ids.length} tokens_`);
  }
  return out.join('\n');
}

console.log(`# v7 read sheet\n\nBrowser runtime, \`guppy.bin\` ${JSON.parse(fs.readFileSync('web/model/release.json')).model_sha256.slice(0, 8)}…, temperature 0.7, top-k 40, seed 6. One sample per chat: a read, not a score.\n`);
console.log('## Every room: starter and three follow-ups\n');
for (const k of Object.keys(P.personas)) {
  console.log(`### ${k}${P.held_out.includes(k) ? ' (held out)' : ''}\n`);
  console.log(chat(k, [STARTERS[k], 'wow! tell me more about that.', 'what is the most wonderful thing you have ever seen?', 'i had a bad day.']) + '\n');
}
console.log('## Long memory chats\n');
const filler = ['what do you do when it gets dark?', 'do you have any friends nearby?', 'what is your favorite food?',
  'can you tell me a little story?', 'what sound does the water make?', 'what would you like to learn?'];
for (const k of ['dolphin', 'guppy']) {
  console.log(`### ${k}\n`);
  console.log(chat(k, [`hi! my name is rosalind.`, 'i brought a green umbrella with me today.', ...filler,
    'do you remember my name?', 'what color was my umbrella?']) + '\n');
}
