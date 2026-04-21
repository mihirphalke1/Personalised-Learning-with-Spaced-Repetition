# PRISM Frontend

Vite + React 18 + TypeScript + Tailwind SPA for the PRISM adaptive-learning
backend. Uses TanStack Query for data fetching, Zustand for persisted learner
state, Recharts for analytics, and Framer Motion + lucide-react for the UI
polish.

## Setup

```
cd frontend
cp .env.example .env      # VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev
```

Make sure the PRISM API is running:

```
python scripts/run_api.py   # from the repo root
```

## Pages

- **Dashboard** (`/dashboard`) — headline stats, health badge for the policy /
  graph, CTA into the session.
- **Session** (`/session`) — PRISM recommends one action per step; you tell it
  whether you recalled correctly and it advances through the Gymnasium env.
- **Knowledge Graph** (`/graph`) — concept nodes coloured by the live
  p(recall) for the active learner.
- **Analytics** (`/analytics`) — weakest-concepts chart and the full per-concept
  memory-state table.

## Build

```
npm run build      # tsc -b && vite build -> dist/
npm run preview    # serve dist/
```
