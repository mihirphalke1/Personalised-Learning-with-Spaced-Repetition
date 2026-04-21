# PRISM — Personalised Learning with Spaced Repetition

A full-stack adaptive learning system that learns **when and what** to review.
Combines a per-concept Ebbinghaus/ACT-R memory model, a GNN encoder over a
concept knowledge graph, and a PPO policy trained against a simulated learner.

## Data pipeline

1. Install dependencies:
   - `pip install -r requirements.txt`
   - For the ML/RL stack: `pip install -e '.[ml]'`
2. Put your ASSISTments CSV in `data/raw/assistments/`.
3. Run the pipeline:
   - `python scripts/run_pipeline.py --assistments-only --no-synthetic-if-missing`

Optional flags:

- `--calibrate-memory` — fits population memory stability on Duolingo SLAM data
  and writes `data/processed/memory_params.json`.
- `--build-graph` — constructs the concept knowledge graph and writes
  `data/graph/knowledge_graph.gpickle`, `data/graph/pyg_graph.pt`,
  `data/graph/graph_meta.json`, and `data/processed/graph_data.json`.

Explicit paths:

- `python scripts/run_pipeline.py --assistments-only --assistments_csv "data/raw/assistments/your_file.csv" --no-synthetic-if-missing`

## Training the PRISM policy

```
python scripts/run_training.py --total_timesteps 200000 --n_concepts 30 --use-artefacts
```

## Evaluating against baselines

```
python scripts/run_evaluation.py --n_learners 50 --n_concepts 30 --prism_checkpoint checkpoints/prism_ppo_none_best.pt
```

## Serving the API

```
pip install -e '.[api]'
python scripts/run_api.py --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for the interactive OpenAPI browser.

## Running the frontend

```
cd frontend
cp .env.example .env
npm install
npm run dev   # http://localhost:5173
```

## Repository layout

```
src/prism/
├── pipeline.py        # data pipeline entry point
├── data/              # ASSISTments + Duolingo loaders
├── eda/               # EDA plots
├── memory/            # forgetting curves + calibration
├── graph/             # knowledge graph construction + JSON export
├── models/            # GNN encoder + actor-critic policy
├── envs/              # simulated learner + Gymnasium env
├── training/          # PPO loop + curriculum manager
├── baselines/         # SM-2, FSRS, HLR, random
├── evaluation/        # unified baseline vs PRISM evaluation
└── api/               # FastAPI backend (phase 4)
frontend/              # React (Vite + TS + Tailwind) dashboard (phase 5)
```
