#!/usr/bin/env node
// Train word vectors in the terminal, with the same engine the web app runs.
//
//   node train.js                          # Royal & everyday stories, D = 24
//   node train.js --corpus alice           # Alice's Adventures in Wonderland
//   node train.js --file my-notes.txt      # any plain-text file
//   node train.js --dim 2                  # train straight in 2D: the map *is* the vectors
//   node train.js --trace                  # one training step in slow motion
//   node train.js --seed 3 --epochs 10 --window 2 --negatives 8

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { PRESETS, coloredWords, labelWordsForText, optionsForText } from "./engine/presets.js";
import { LiveProjection } from "./engine/projection.js";
import { analogy, averageCosine, groupScore, groupScoreChance, nearestNeighbours, unitVectors } from "./engine/similarity.js";
import { Word2VecTrainer } from "./engine/word2vec.js";
import { tokenize } from "./engine/corpus.js";

const HERE = dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const args = { corpus: "royal", file: null, trace: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const val = () => argv[++i];
    if (a === "--corpus") args.corpus = val();
    else if (a === "--file") args.file = val();
    else if (a === "--trace") args.trace = true;
    else if (a === "--dim") args.dim = Number(val());
    else if (a === "--epochs") args.epochs = Number(val());
    else if (a === "--seed") args.seed = Number(val());
    else if (a === "--window") args.window = Number(val());
    else if (a === "--negatives") args.negatives = Number(val());
    else if (a === "--lr") args.learningRate = Number(val());
    else if (a === "--help" || a === "-h") {
      console.log(readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(1, 10).join("\n"));
      process.exit(0);
    } else throw new Error(`Unknown option ${a}`);
  }
  return args;
}

const args = parseArgs(process.argv.slice(2));
const preset = args.file ? null : PRESETS[args.corpus];
if (!args.file && !preset) throw new Error(`--corpus must be one of: ${Object.keys(PRESETS).join(", ")}`);
const text = readFileSync(args.file ?? join(HERE, "corpora", preset.file), "utf8");
const base = preset ? preset.options : optionsForText(tokenize(text).length);
const options = { ...base };
for (const k of ["dim", "epochs", "seed", "window", "negatives", "learningRate"]) if (args[k] !== undefined) options[k] = args[k];

const trainer = new Word2VecTrainer(text, options);
const { vocab, model } = trainer;
const o = trainer.options;
const V = vocab.size;
const D = o.dim;
const name = (id) => vocab.words[id];
const signed = (x, digits = 4) => `${x >= 0 ? "+" : ""}${x.toFixed(digits)}`;

console.log(`Text: ${preset ? preset.name : args.file} | ${trainer.tokens.length.toLocaleString("en-US")} words | vocabulary ${V} | D = ${D} | ${model.parameterCount.toLocaleString("en-US")} numbers to learn`);
console.log(`Settings: window ±${o.window}${o.dynamicWindow ? " (random 1…window)" : ""}, ${o.negatives} noise words, ${o.epochs} epochs, learning rate ${o.learningRate} → ${(o.learningRate * (1 - (0.75 * (o.epochs - 1)) / o.epochs)).toFixed(4)}, seed ${o.seed}\n`);

// ------------------------------------------------------------ slow motion --
if (args.trace) {
  const center = preset ? vocab.id(preset.probe[0]) : -1;
  const s = trainer.stepDetailed({ centerWord: center });
  console.log(`Trained ${s.skipped} pairs normally, then stopped at the first pair whose center word is "${name(s.center)}".\n`);
  console.log(`Sentence: ${s.sentence.map((t) => (t.role === "center" ? `[${t.word}]` : t.role === "context" ? `<${t.word}>` : t.word)).join(" ")}`);
  console.log(`          [center]  <real neighbour, ${s.offset > 0 ? "+" : ""}${s.offset} words away>\n`);
  console.log("Word         | target | dot before | sigmoid | blame (p − y) | dot after | sigmoid after");
  console.log("-------------+--------+------------+---------+---------------+-----------+--------------");
  s.before.rows.forEach((r, i) => {
    const a = s.after.rows[i];
    console.log(
      `${name(r.word).padEnd(12)} |   ${r.target}    | ${signed(r.dot).padStart(10)} | ${r.p.toFixed(4)}  | ${signed(r.blame).padStart(13)} | ${signed(a.dot).padStart(9)} | ${a.p.toFixed(4)}`,
    );
  });
  console.log(`\nLoss for this example: ${s.before.loss.toFixed(4)} → ${s.after.loss.toFixed(4)} (learning rate ${s.lr})`);
  process.exit(0);
}

// ----------------------------------------------------------------- report --
const colored = preset ? coloredWords(preset, vocab) : null;
const projection = new LiveProjection();

function measure() {
  const unit = unitVectors(model.Win, V, D);
  const row = { avgCos: averageCosine(unit, V, D) };
  if (colored) {
    row.score = groupScore(colored.ids, colored.groups, (i, j) => {
      let s = 0;
      for (let d = 0; d < D; d++) s += unit[i * D + d] * unit[j * D + d];
      return s;
    });
    const xy = projection.project(model.Win, V, D);
    row.mapScore = groupScore(colored.ids, colored.groups, (i, j) => -Math.hypot(xy[2 * i] - xy[2 * j], xy[2 * i + 1] - xy[2 * j + 1]));
  }
  return { unit, row };
}

const probes = preset ? preset.probe.filter((w) => vocab.id(w) >= 0) : labelWordsForText(vocab, 4);
function showNeighbours(unit, title) {
  console.log(title);
  for (const w of probes) {
    const nn = nearestNeighbours(unit, V, D, vocab.id(w), 5);
    console.log(`  ${w.padEnd(9)} → ${nn.map((n) => `${name(n.id)} ${signed(n.cos, 2)}`).join(", ")}`);
  }
}

const start = measure();
if (colored) {
  console.log(`Coloured words: ${colored.ids.length} in ${preset.groups.length} groups. "Grouped right" = the share whose nearest coloured word has the same colour (chance ≈ ${(groupScoreChance(colored.groups) * 100).toFixed(0)}%).\n`);
}
showNeighbours(start.unit, "Before training (random vectors):");
console.log("");

const header = colored ? "Epoch |   Pairs | Learn rate | Loss   | Avg cos | Grouped right (D numbers) | (on the map)" : "Epoch |   Pairs | Learn rate | Loss   | Avg cos";
console.log(header);
console.log("-".repeat(header.length));
const fmtRow = (epoch, pairs, lr, loss, m) => {
  let line = `${String(epoch).padStart(5)} | ${String(pairs).padStart(7)} | ${lr.toFixed(4).padStart(10)} | ${loss === null ? "  --  " : loss.toFixed(4)} | ${signed(m.avgCos, 3).padStart(7)}`;
  if (m.score) line += ` | ${`${m.score.right}/${m.score.total} (${(m.score.rate * 100).toFixed(0)}%)`.padStart(25)} | ${m.mapScore.right}/${m.mapScore.total} (${(m.mapScore.rate * 100).toFixed(0)}%)`;
  return line;
};
console.log(fmtRow(0, 0, o.learningRate, null, start.row));
const t0 = performance.now();
let last = start;
trainer.trainEpochs(Infinity, (h) => {
  last = measure();
  const lr = o.learningRate * (1 - (0.75 * (h.epoch - 1)) / o.epochs);
  console.log(fmtRow(h.epoch, h.pairs, lr, h.loss, last.row));
});
const seconds = (performance.now() - t0) / 1000;
console.log(`\nTrained ${trainer.pairsTrained.toLocaleString("en-US")} pairs in ${seconds.toFixed(1)} s.\n`);

showNeighbours(last.unit, "After training:");
if (preset) {
  console.log("\nAnalogies (a is to b as c is to ?  →  words nearest to b − a + c):");
  for (const [a, b, c] of preset.analogies) {
    if ([a, b, c].some((w) => vocab.id(w) < 0)) continue;
    const res = analogy(last.unit, V, D, vocab.id(a), vocab.id(b), vocab.id(c), 3);
    console.log(`  ${a} : ${b} :: ${c} : ?   → ${res.map((r) => `${name(r.id)} ${signed(r.cos, 2)}`).join(", ")}`);
  }
}
