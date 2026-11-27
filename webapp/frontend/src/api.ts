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

export interface Curriculum {
  title: string;
  /** Base URL for repo files that aren't part of a lesson, e.g. ".../blob/main". */
  repoUrl?: string;
  modules: Module[];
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
};

export function fileUrl(id: string, path: string) {
  return `/api/modules/${id}/files/${path.split("/").map(encodeURIComponent).join("/")}`;
}
