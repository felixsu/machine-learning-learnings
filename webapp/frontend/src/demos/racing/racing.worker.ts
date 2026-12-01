/// <reference lib="webworker" />
// Turbo training off the main thread (ported from game-simple-racing/public/js/ai-worker.js).
// The page keeps its own trainer for live swarms and replays; the worker gets a
// checkpoint of it, runs whole generations headlessly, and sends back each
// generation's summary plus a new checkpoint so both stay in sync.

import { RACE_MODES, SeparableCmaTrainer, TRACK_PRESETS } from "./engine";

const ALLOWED_COMMANDS = new Set(["init", "start", "pause", "stepOne", "reset", "syncCheckpoint"]);

let trainer = new SeparableCmaTrainer();
let running = false;
let runToken = 0;

function sanitizeConfig(msg: Record<string, unknown> = {}) {
  const out: { trackId?: string; mode?: string; populationSize?: number; seed?: number } = {};
  if (typeof msg.trackId === "string" && Object.hasOwn(TRACK_PRESETS, msg.trackId)) out.trackId = msg.trackId;
  if (typeof msg.mode === "string" && Object.hasOwn(RACE_MODES, msg.mode)) out.mode = msg.mode;
  const pop = msg.populationSize;
  if (Number.isInteger(pop) && (pop as number) >= 12 && (pop as number) <= 160) out.populationSize = pop as number;
  if (Number.isInteger(msg.seed)) out.seed = (msg.seed as number) >>> 0;
  return out;
}

function postIteration() {
  const summary = trainer.runIteration();
  self.postMessage({ type: "iteration", summary, checkpoint: trainer.exportCheckpoint() });
}

async function turboLoop(token: number) {
  while (running && token === runToken) {
    postIteration();
    // Yield so a "pause" or "syncCheckpoint" message can arrive between generations.
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

self.addEventListener("message", (event: MessageEvent) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== "string" || !ALLOWED_COMMANDS.has(msg.type)) return;

  if (msg.type === "init" || msg.type === "reset") {
    running = false;
    runToken += 1;
    trainer = new SeparableCmaTrainer(sanitizeConfig(msg));
    self.postMessage({ type: "resetAck", trackId: trainer.trackId, mode: trainer.mode });
  } else if (msg.type === "syncCheckpoint") {
    running = false;
    runToken += 1;
    if (msg.checkpoint && typeof msg.checkpoint === "object") trainer.importCheckpoint(msg.checkpoint);
  } else if (msg.type === "pause") {
    running = false;
    runToken += 1;
    self.postMessage({ type: "paused" });
  } else if (msg.type === "stepOne") {
    running = false;
    runToken += 1;
    postIteration();
  } else if (msg.type === "start" && !running) {
    running = true;
    runToken += 1;
    void turboLoop(runToken);
  }
});
