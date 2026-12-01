# Learning web app

An interactive website for the lessons in this repository. Every finished
module (see [curriculum.json](../curriculum.json) and
[LEARNING_PLAN.md](../LEARNING_PLAN.md)) gets four tabs:

| Tab | Content |
|-----|---------|
| **Overview** | The lesson's `README.md` |
| **History** | `docs/HISTORY.md`, with its Mermaid timeline and diagrams |
| **How it works** | `docs/HOW_IT_WORKS.md`, with diagrams, images and links to the code |
| **Demo** | Train the model in the browser and step through it one weight update at a time |

Planned modules appear on the home page and link to their section of the
learning plan.

**Practical examples** (the `practicals` list in `curriculum.json`, folders in
`practical/`) get their own sidebar section and three tabs: **Overview**,
**How it works** and **Lab**. Their page shows "Built on" cards for the modules
they use, and each of those modules shows a "Used in practice" link back.

## Run it

You need Docker. From the repository root:

```bash
docker compose up --build
```

Open **http://localhost:8080**. Stop it with `Ctrl+C`, or `docker compose down`
if it runs in the background (`-d`).

The repository is mounted read-only into the backend container, so edits to
lesson markdown, images or data show up on the next page load without a
rebuild. Changes to the web app's own code need `--build`.

## What the demos show

The demos run the **lessons' own Python code** (`01-perceptron-1958/perceptron.py`,
`02-multilayer-backprop-1986/mlp.py`, `03-multiclass-softmax-1989/softmax_mlp.py`,
`04-handwritten-digits-1998/network.py`, `05-convolutional-networks-1998/cnn.py`,
`06a-recurrent-networks-1997/rnn.py`, `06b-word-embeddings-2013/word2vec.py`,
`06c-transformer-2017/gpt.py`, `07-evolution-strategies-2001/es.py`),
so every number matches the docs and the command-line scripts.

The practical example **P1 Self-driving race car** runs entirely in the
browser: the frontend imports the example's own JavaScript engine
(`practical/p1-racing-neuroevolution/engine/`) through the Vite alias
`@practical`, draws the race on a canvas at 60 fps, and trains in a Web Worker
in Turbo mode. The backend only serves its markdown and code files.

**P2 Meaning map** works the same way: the frontend imports
`practical/p2-meaning-map/engine/` (word2vec, the live PCA map, search and
analogies) and loads its two texts on demand with Vite's `?raw` imports.
Training runs on the main thread in small chunks between animation frames
(a full run is about a million pairs, under a second of work), so the map can
redraw after every chunk. Pasted text never leaves the browser.

- **Playback:** play, pause, step forward or back one iteration or one epoch,
  change the speed, or drag the slider. Keyboard: ← → for one step, Shift+← →
  for an epoch, Space to play or pause.
- **Plane plot:** the data points, the example used in the current step, and the
  model's lines (the perceptron's decision line, or each hidden neuron's line),
  plus the region where the model answers 1.
- **Network diagram:** one edge per weight. Thickness shows the weight's size and
  colour its sign. Edges changed by the current step glow.
- **Weight table:** every weight before and after the current step, with the change.
- **Step inspector:** the update written out with real numbers, exactly like the
  docs (e.g. `w1: 0.1394 + 0.1 × (−1) × 4.5 = −0.3106`). For lesson 02 it shows the
  full forward pass and backpropagation of that step.
- **Charts:** every weight over time, and mistakes (lesson 01) or loss (lesson 02)
  per epoch. Click a chart to jump there.

## Architecture

```mermaid
flowchart LR
    B["Browser<br/>React app"] -->|"/ and /api"| N["frontend container<br/>nginx :8080"]
    N -->|"/api"| A["backend container<br/>FastAPI :8000"]
    A -->|"reads markdown, images, data"| R[("repository<br/>mounted read-only")]
    A -->|"imports and runs"| L["perceptron.py, mlp.py<br/>(the lessons' own code)"]
    P["practical/*/engine<br/>(JavaScript)"] -.->|"bundled at build time"| B
```

- **No database.** The content is the repository's markdown, and a demo result
  depends only on its parameters, so the backend keeps an in-memory cache of
  recent results.
- **Backend** (`backend/`): FastAPI. `app/content.py` serves the curriculum,
  markdown and lesson files (only from inside a lesson or practical folder, and only
  `.svg .png .py .js .json .csv .txt .md`; code is served as plain text). `app/demos/*.py` turn a training run into a **trace**: the
  weights after every iteration.
- **Frontend** (`frontend/`): React + TypeScript + Vite. `src/components/Markdown.tsx`
  renders the lesson docs, including Mermaid diagrams and `$...$` / `$$` LaTeX
  formulas (KaTeX, set up in `src/lib/markdownPlugins.ts`). It rewrites GitHub-style relative
  links, so `../mlp.py` opens the code viewer and `images/x.svg` loads from the API.
  `src/viz/` holds the shared visualisation components, and `src/demos/` the
  per-lesson demo pages.
- **PyTorch:** Lesson 06c trains a PyTorch model, so the backend image installs the
  CPU-only build (from PyTorch's CPU wheel index, much smaller than the default CUDA one).

### API

| Endpoint | Returns |
|----------|---------|
| `GET /api/modules` | `curriculum.json` |
| `GET /api/modules/{id}/docs/{README,HISTORY,HOW_IT_WORKS}` | the markdown |
| `GET /api/modules/{id}/files/{path}` | an image, code or data file from the lesson folder |
| `GET /api/plan` | `LEARNING_PLAN.md` |
| `POST /api/modules/{id}/demo/trace` | a training trace for the given parameters (`{}` = the lesson's defaults) |
| `POST /api/modules/02/demo/step` | every number of one learning step: `{"params": {...}, "i": 1}` |
| `POST /api/modules/{id}/demo/jobs` | start (or load from `/cache` volume) a background training job for Lesson 04+ |
| `GET /api/modules/{id}/demo/jobs/{jobId}` | live progress (`epoch`, `batch`, `progress`, `message`) |
| `GET /api/modules/{id}/demo/jobs/{jobId}/result` | the completed compressed trace from `/cache` |

### Docker build contexts

The backend image is built from `webapp/backend`. The frontend image is built
from the **repository root** (`docker-compose.yml` sets `context: .` and
`dockerfile: webapp/frontend/Dockerfile`), because the bundle includes code from
`practical/`. The root `.dockerignore` sends only `webapp/frontend` and
`practical` to that build. Without Compose:

```bash
docker build -t ml-history-frontend -f webapp/frontend/Dockerfile .   # from the repo root
docker build -t ml-history-backend webapp/backend
```

## The public site

[ml-learnings.lixionary.com](https://ml-learnings.lixionary.com) runs on a
small shared VPS, so it starts in **public mode** (`docker-compose.public.yml`
on top of `docker-compose.yml`):

| Demo | Where it trains | On the public site |
|------|-----------------|--------------------|
| Practical examples P1, P2 | the visitor's browser | fully live |
| Lessons 01, 02, 03, 07 | the server, under a second | fully live |
| Lessons 04, 05, 06a, 06b, 06c | the server, 2–30 s and up to ~1 GB | only the runs trained in advance |

With `PUBLIC_MODE=1`, the heavy demos serve the runs listed in
`webapp/backend/app/public.py` (each page's starting settings and the variants
its main switch offers) and answer any other settings with a 403 and a short
explanation, which the page shows next to its controls. Everything a visitor
does with a loaded run (stepping, charts, drawing a digit, generating text)
happens in the browser.

Deploy or update (on the server, in `/app/ml-learnings`):

```bash
git pull --ff-only
docker compose -f docker-compose.yml -f docker-compose.public.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.public.yml exec backend python -m app.warm
```

`app.warm` trains the pre-built runs one at a time (a few minutes) and skips the
ones already cached, so re-running it after a pull only retrains lessons whose
code changed. The containers are capped at 2 GB / 2 CPUs (backend) and 128 MB
(frontend). The frontend listens on `127.0.0.1:9450`; the host's nginx
terminates HTTPS for the subdomain, proxies to it, and rate-limits `/api/` per
visitor.

## Develop without Docker

```bash
# backend (from webapp/backend); requirements include PyTorch for Lesson 06c's demo
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/uvicorn app.main:app --reload --port 8000

# frontend (from webapp/frontend), in a second terminal
npm install
npm run dev          # http://localhost:5173, forwards /api to :8000
```

Tests:

```bash
cd webapp/backend && .venv/bin/python -m pytest   # API + numbers match the lesson docs
cd webapp/frontend && npm test                    # link rewriting, forward pass matches Python, doc math rules
cd practical/p1-racing-neuroevolution && npm test  # the race car's physics and training (Node.js 20+)
cd practical/p2-meaning-map && npm test             # word2vec, the live map and the docs' numbers
```

## Adding a practical example

1. Create `practical/pN-topic/` with `README.md` (including a **Built on these
   modules** table) and `docs/HOW_IT_WORKS.md`. If it uses an idea no module
   explains, add that module first.
2. In `curriculum.json`, add it to `practicals` with `id` (`"pN"`), `folder`,
   `title`, `summary`, `"status": "done"`, a `demo` key and
   `builtOn: [{ "id": "07", "why": "..." }]`.
3. Lab: add `src/demos/<demo>/` and register it in `src/demos/registry.ts`.
   If the example ships its own browser code, import it through
   `@practical/pN-topic/...` rather than copying it. If its code is Python,
   add a trace builder in `backend/app/demos/` exactly like a lesson's.
4. Check it in the browser in light and dark mode, and at phone width.

## Adding a new module's demo

1. In `curriculum.json`, set the module's `folder`, `"status": "done"` and a `demo` key.
2. Backend: add `app/demos/<demo>.py` with a pydantic `Params` model and a
   `trace(params)` function. Load the lesson's code with
   `lesson_loader.load(folder, "file.py")` and record the state at every
   iteration through the lesson's training callbacks. Register it in `DEMOS` in
   `app/main.py`, and add tests that reproduce numbers from the lesson's docs.
3. Frontend: add `src/demos/<demo>/<Name>Demo.tsx`, built from the components in
   `src/viz`, and register it in `src/demos/registry.ts`.
4. Check it in the browser in light and dark mode.
