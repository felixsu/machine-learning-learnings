// Types and fetch helpers for the backend API (webapp/backend/app/main.py).

export interface Module {
  id: string;
  folder: string | null;
  title: string;
  year: string;
  status: "done" | "planned";
  demo: string | null;
  summary: string;
  planSection: string | null;
}

/** A practical example: a bigger project that puts several modules to work. */
export interface Practical extends Module {
  /** The modules it builds on, and what it uses from each. */
  builtOn: { id: string; why: string }[];
}

export interface Curriculum {
  title: string;
  /** Base URL for repo files that aren't part of a lesson, e.g. ".../blob/main". */
  repoUrl?: string;
  modules: Module[];
  practicals?: Practical[];
  /** Set by the server: on the public site, heavy demos only serve runs trained in advance. */
  site?: { publicMode: boolean; pretrained: Record<string, string[]> };
}

export type DocName = "README" | "HISTORY" | "HOW_IT_WORKS";

export interface Point {
  x: [number, number];
  label: number;
  split: "train" | "test";
}

export interface View {
  x: [number, number];
  y: [number, number];
}

// ---- lesson 01 -------------------------------------------------------------
export interface PerceptronState {
  w: number[];
  b: number;
}

export interface PerceptronStep {
  i: number;
  epoch: number;
  k: number;
  x: number[];
  target: number;
  sum: number;
  prediction: number;
  error: number;
  before: PerceptronState;
  delta: PerceptronState;
  after: PerceptronState;
}

export interface PerceptronTrace {
  kind: "perceptron";
  params: Record<string, unknown> & { lr: number; dataset: string };
  featureNames: string[];
  classNames: string[];
  view: View;
  points: Point[];
  trainSize: number;
  initial: PerceptronState;
  steps: PerceptronStep[];
  epochs: {
    epoch: number;
    mistakes: number;
    w: number[];
    b: number;
    trainAccuracy: number | null;
    testAccuracy: number | null;
  }[];
  converged: boolean;
}

// ---- lesson 02 -------------------------------------------------------------
export interface MlpTrace {
  kind: "mlp";
  params: Record<string, unknown> & { lr: number; dataset: string; hidden: number };
  inputNames: string[];
  classNames: string[];
  view: View;
  trueRadius: number | null;
  points: Point[];
  trainSize: number;
  hidden: number;
  paramNames: string[];
  initial: number[];
  resolution: "step" | "epoch";
  totalSteps: number;
  steps: { i: number; epoch: number; k: number; out: number; loss: number; w: number[] }[];
  epochs: {
    epoch: number;
    loss: number;
    trainAccuracy: number | null;
    testAccuracy: number | null;
    w: number[];
  }[];
}

export interface MlpWeights {
  wHidden: number[][];
  bHidden: number[];
  wOut: number[];
  bOut: number;
}

export interface MlpStepDetail {
  i: number;
  epoch: number;
  k: number;
  x: number[];
  target: number;
  lr: number;
  before: MlpWeights;
  after: MlpWeights;
  hidden: number[];
  out: number;
  loss: number;
  deltaOut: number;
  deltaHidden: number[];
  outAfter: number;
}

// ---- lesson 03 (multi-class softmax & mini-batches) ------------------------
export interface SoftmaxTrace {
  kind: "softmax";
  params: {
    dataset: "iris" | "zones";
    loss_mode: "cross_entropy" | "mse";
    init_mode: "scaled" | "wide";
    hidden: number;
    batch_size: 1 | 4 | 16 | 120;
    lr: number;
    epochs: number;
    seed: number;
  };
  inputNames: [string, string];
  classNames: string[];
  view: View;
  guideRadii: number[];
  points: Point[];
  trainSize: number;
  testSize: number;
  hidden: number;
  batchesPerEpoch: number;
  totalUpdates: number;
  paramNames: string[];
  initial: number[];
  initialStats: {
    loss: number;
    trainAccuracy: number;
    testAccuracy: number;
    confusion: number[][];
  };
  resolution: "step" | "epoch";
  steps: {
    i: number;
    epoch: number;
    batchIndex: number;
    batchIds: number[];
    batchSize: number;
    loss: number;
    w: number[];
  }[];
  epochs: {
    epoch: number;
    loss: number;
    trainAccuracy: number | null;
    testAccuracy: number | null;
    confusion: number[][];
    w: number[];
  }[];
}

export interface SoftmaxWeights {
  wHidden: number[][];
  bHidden: number[];
  wOut: number[][];
  bOut: number[];
}

export interface SoftmaxStepDetail {
  i: number;
  epoch: number;
  batchIndex: number;
  batchesPerEpoch: number;
  batchSize: number;
  batchIds: number[];
  k: number;
  x: number[];
  target: number;
  oneHot: number[];
  lr: number;
  lossMode: "cross_entropy" | "mse";
  before: SoftmaxWeights;
  after: SoftmaxWeights;
  hidden: number[];
  zOut: number[];
  probs: number[];
  exampleLoss: number;
  deltaOut: number[];
  avgDeltaOut: number[];
  deltaHidden: number[];
  batchLossBefore: number;
  batchLossAfter: number;
  probsAfter: number[];
  batchPreview: {
    k: number;
    x: number[];
    target: number;
    probs: number[];
    deltaOut: number[];
  }[];
}

export interface TinyGridSnapshot {
  epoch: number;
  trainLoss: number;
  testLoss: number;
  trainAccuracy: number;
  testAccuracy: number;
  confusion: number[][];
  wHidden: number[][];
  bHidden: number[];
  wOut: number[][];
  bOut: number[];
}

export interface TinyGridTrace {
  kind: "tiny_grid";
  params: {
    hidden: number;
    train_size: 6 | 18 | 60 | 180;
    batch_size: 6 | 16 | 60;
    lr: number;
    epochs: number;
    seed: number;
  };
  hidden: number;
  trainSize: number;
  testSize: number;
  effectiveBatchSize: number;
  parameterCount: number;
  prototypes: number[][];
  samples: {
    testIndex: number;
    label: number;
    pixels: number[];
  }[];
  snapshots: TinyGridSnapshot[];
}

// ---- background jobs + lesson 04 -------------------------------------------
export interface JobStatus {
  jobId: string;
  status: "queued" | "running" | "done" | "failed";
  phase: string;
  epoch: number;
  totalEpochs: number;
  batch: number;
  totalBatches: number;
  progress: number;
  message: string;
  cached: boolean;
  error: string | null;
}

export interface PackedTensor {
  shape: number[];
  scale: number;
  b64: string;
}

export interface DigitsLinearPacked {
  W: PackedTensor;
  b: PackedTensor;
}

export interface DigitsMlpPacked {
  wHidden: PackedTensor;
  bHidden: PackedTensor;
  wOut: PackedTensor;
  bOut: PackedTensor;
}

export interface DigitsSnapshot {
  epoch: number;
  trainLoss: number;
  evalTrainLoss: number;
  testLoss: number;
  trainAccuracy: number;
  testAccuracy: number;
  confusion: number[][];
  weights: DigitsLinearPacked | DigitsMlpPacked;
}

export interface DigitsSample {
  testIndex: number;
  label: number;
  pixelsB64: string;
}

export interface DigitsWorkedStep {
  imageIndex: number;
  batchSize: number;
  target: number;
  lr: number;
  nonZeroPixels: number;
  pixelsB64: string;
  hiddenPreview: number[];
  zOut: number[];
  probsBefore: number[];
  blame: number[];
  lossBefore: number;
  batchLossBefore: number;
  probsAfter: number[];
  lossAfter: number;
  batchLossAfter: number;
}

export interface DigitsTrace {
  kind: "digits";
  params: {
    model: "mlp" | "linear";
    hidden: number;
    lr: number;
    epochs: number;
    batch_size: number;
    train_size: number;
    seed: number;
  };
  model: "mlp" | "linear";
  hidden: number;
  trainSize: number;
  testSize: number;
  batchesPerEpoch: number;
  totalUpdates: number;
  parameterCount: number;
  snapshots: DigitsSnapshot[];
  samples: DigitsSample[];
  workedStep: DigitsWorkedStep;
}

// ---- lesson 05 (convolutional neural networks) -----------------------------
export interface CnnWeightsPacked {
  conv1W: PackedTensor;
  conv1B: PackedTensor;
  conv2W: PackedTensor;
  conv2B: PackedTensor;
  fcW: PackedTensor;
  fcB: PackedTensor;
}

export interface CnnSnapshot {
  epoch: number;
  trainLoss: number;
  evalTrainLoss: number;
  testLoss: number;
  trainAccuracy: number;
  testAccuracy: number;
  confusion: number[][];
  weights: CnnWeightsPacked;
}

export interface CnnHandFilter {
  name: string;
  short: string;
  description: string;
  kernel: number[]; // length 25 (5x5 row-major)
}

export interface CnnShiftPoint {
  dx: number;
  cnnAcc: number;
  mlpAcc: number;
}

export interface CnnWorkedStep {
  imageIndex: number;
  batchSize: number;
  target: number;
  lr: number;
  nonZeroPixels: number;
  pixelsB64: string;
  filterIndex: number;
  patchRow: number;
  patchCol: number;
  patch: number[];
  filter: number[];
  bias: number;
  dotSum: number;
  zVal: number;
  reluVal: number;
  poolRow: number;
  poolCol: number;
  poolBlock: number[];
  poolVal: number;
  conv1ActivePct: number;
  conv2ActivePct: number;
  zOut: number[];
  probsBefore: number[];
  blame: number[];
  lossBefore: number;
  batchLossBefore: number;
  probsAfter: number[];
  lossAfter: number;
  batchLossAfter: number;
}

export interface CnnTrace {
  kind: "cnn";
  params: {
    train_size: number;
    epochs: number;
    lr: number;
    batch_size: number;
    seed: number;
  };
  trainSize: number;
  testSize: number;
  batchesPerEpoch: number;
  totalUpdates: number;
  parameterCount: number;
  mlpParameterCount: number;
  layerParams: { conv1: number; conv2: number; fc: number; total: number };
  handFilters: CnnHandFilter[];
  shiftCurve: CnnShiftPoint[];
  snapshots: CnnSnapshot[];
  samples: DigitsSample[];
  workedStep: CnnWorkedStep;
}

export type { RnnTrace } from "./lib/rnn";
export type { EmbeddingsTrace } from "./lib/embeddings";
export type { TransformerTrace } from "./lib/transformer";

// ---- fetch helpers -----------------------------------------------------------
async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* keep the status text */
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  curriculum: () => request<Curriculum>("/api/modules"),
  doc: (id: string, name: DocName) => request<{ markdown: string }>(`/api/modules/${id}/docs/${name}`),
  plan: () => request<{ markdown: string }>("/api/plan"),
  fileText: async (id: string, path: string) => {
    const response = await fetch(fileUrl(id, path));
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.text();
  },
  trace: <T>(id: string, params: object) => request<T>(`/api/modules/${id}/demo/trace`, post(params)),
  mlpStep: (id: string, params: object, i: number) =>
    request<MlpStepDetail>(`/api/modules/${id}/demo/step`, post({ params, i })),
  softmaxStep: (id: string, params: object, i: number) =>
    request<SoftmaxStepDetail>(`/api/modules/${id}/demo/step`, post({ params, i })),
  softmaxGrid: (id: string, params: object) =>
    request<TinyGridTrace>(`/api/modules/${id}/demo/grid`, post(params)),
  startJob: (id: string, params: object) =>
    request<JobStatus>(`/api/modules/${id}/demo/jobs`, post(params)),
  jobStatus: (id: string, jobId: string) =>
    request<JobStatus>(`/api/modules/${id}/demo/jobs/${encodeURIComponent(jobId)}`),
  jobResult: <T>(id: string, jobId: string) =>
    request<T>(`/api/modules/${id}/demo/jobs/${encodeURIComponent(jobId)}/result`),
};

export function fileUrl(id: string, path: string) {
  return `/api/modules/${id}/files/${path.split("/").map(encodeURIComponent).join("/")}`;
}
