# AdaptLearn Monorepo

This repository is now a neutral shell for a future knowledge graph pipeline.

It contains:
* `backend/`: FastAPI service with minimal startup + health check
* `frontend/`: Next.js dummy UI shell

No prototype-specific vocabulary routes, models, or data tables are active.

## Prerequisites

* Node.js (v18+)
* npm
* Python (v3.10+)

## Environment Configuration

Create environment files from the provided examples:

* `backend/.env.example`
* `frontend/.env.example`

Fill in values appropriate for your environment.

## Backend Setup

1. Install dependencies:
   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create env file:
   ```bash
   cp .env.example .env
   ```

3. Start backend:
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

## Frontend Setup

1. Install dependencies:
   ```bash
   cd frontend
   npm install
   ```

2. Create env file:
   ```bash
   cp .env.example .env.local
   ```

3. Start frontend:
   ```bash
   npm run dev
   ```

## Notes

* Backend CORS configuration is env-driven (`CORS_ALLOW_ORIGINS`).
* Backend database configuration is env-driven (`DATABASE_URL`).
* Frontend API base URL is env-driven (`NEXT_PUBLIC_API_URL`).
