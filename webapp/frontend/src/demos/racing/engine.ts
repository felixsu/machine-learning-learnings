// The race car's engine lives in the practical example's own folder
// (practical/p1-racing-neuroevolution/engine) and is imported as-is, so the
// browser runs exactly the code `npm run train` runs in the terminal.
// This file is the one place the web app reaches into it, plus the few types
// the UI needs (the engine is plain JavaScript).

export { CAR_CONFIG } from "@practical/p1-racing-neuroevolution/engine/car.js";
export { TRACK_PRESETS } from "@practical/p1-racing-neuroevolution/engine/tracks.js";
export { FIXED_DT, RACE_MODES, RaceSimulation } from "@practical/p1-racing-neuroevolution/engine/simulation.js";
export {
  FEATURE_METADATA,
  OBSERVATION_DIM,
  extractPolicyFeatures,
} from "@practical/p1-racing-neuroevolution/engine/ai/features.js";
export {
  LAYER_SIZES,
  PARAMETER_COUNT,
  createInitialMeanWeights,
  deserializeWeights,
  inspectPolicyForward,
  selectControls,
} from "@practical/p1-racing-neuroevolution/engine/ai/mlp.js";
export { SeparableCmaTrainer } from "@practical/p1-racing-neuroevolution/engine/ai/trainer.js";

export type TrackId = "circuit" | "circle" | "oval";
export type RaceMode = "1-lap" | "3-lap" | "endless";

export interface Controls {
  accelerate: boolean;
  brake: boolean;
  turnLeft: boolean;
  turnRight: boolean;
}

export interface Pt {
  x: number;
  y: number;
}

export interface SensorRay {
  hitX: number;
  hitY: number;
  normalized: number;
}

export interface CarState extends Pt {
  heading: number;
  speed: number;
  drifting: boolean;
  braking: boolean;
  throttling: boolean;
  steerInput: number;
}

/** RaceSimulation.getState() */
export interface RaceState {
  status: "running" | "crashed" | "finished";
  mode: RaceMode;
  targetLaps: number;
  tickCount: number;
  elapsedMs: number;
  currentLapElapsedMs: number;
  maxProgress: number;
  lapProgress: number;
  completedLaps: number;
  bestLapMs: number | null;
  solveTimeMs: number | null;
  crashPoint: Pt | null;
  car: CarState;
  sensors: { rays: SensorRay[] } | null;
}

export interface Track {
  id: TrackId;
  name: string;
  worldWidth: number;
  worldHeight: number;
  halfWidth: number;
  segmentCount: number;
  centerline: Pt[];
  normals: Pt[];
  innerWall: Pt[];
  outerWall: Pt[];
  spawn: Pt & { heading: number };
}

export interface TrajectoryPoint extends Pt {
  action: "accel" | "coast" | "brake" | "crash" | "finish";
}

export interface GhostCar extends Pt {
  heading: number;
  status: RaceState["status"];
  isChampionSeed: boolean;
  isLeader: boolean;
}

/** One generation's summary (SeparableCmaTrainer.commitCohort). */
export interface IterationSummary {
  iteration: number;
  isNewRecord: boolean;
  bestOutcome: string;
  solved: boolean;
  bestProgressPct: number;
  bestTimeMs: number | null;
  solveTimeMs: number | null;
  bestLapMs: number | null;
  allTimeBestTimeMs: number | null;
  firstSolvedIteration: number | null;
  firstSolvedTimeMs: number | null;
  deltaTimeMs: number | null;
  deltaProgressPct: number | null;
  solvedCount: number;
  populationSize: number;
  avgSpeedKmh: number;
  medianProgressPct: number;
  medianTimeMs: number | null;
  sigma: number;
  bestWeights: number[];
  bestTrajectory: TrajectoryPoint[] | null;
  prevBestTrajectory: TrajectoryPoint[] | null;
}

interface Layer {
  z: Float64Array;
  a: Float64Array;
  biases: Float64Array;
  weights: Float64Array[];
}

/** inspectPolicyForward(): every number of one forward pass. */
export interface PolicyTrace {
  features: Float64Array;
  hidden1: Layer;
  hidden2: Layer;
  output: Layer;
  controls: Controls & { rawLong: number; rawSteer: number };
}

export interface FeatureMeta {
  index: number;
  code: string;
  group: "Kinematics" | "Curb Alignment" | "Wall Rays" | "Lookahead";
  formula: string;
  description: string;
}
