# Personalised Learning with Spaced Repetition

A robust, adaptive learning platform utilizing Spaced Repetition (SM-2 Algorithm) and Knowledge Graphs. This repository is structured as a monorepo containing a FastAPI backend and a Next.js React frontend.

## Architecture

* `backend/`: Contains the Python backend powered by FastAPI. It handles the SQLite database, SM-2 scheduling logic, graph computations, and API routing.
* `frontend/`: Contains the Next.js frontend application. It handles the user interface, study flashcard interactions, and D3-based graph visualisations.

## Prerequisites

* Node.js (v18 or higher)
* npm or yarn
* Python (v3.10 or higher)

## Backend Setup

The backend serves the API on port 8000 and manages the SQLite database (`gre_vocab.db`).

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Create and activate a virtual environment:
   ```bash
   # On macOS/Linux
   python -m venv venv
   source venv/bin/activate
   
   # On Windows
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize and Seed the Database:**
   Since the SQLite database is ignored by Git, you must initialize it locally on a fresh clone. Run this from the root directory:
   ```bash
   python3 -m backend.seed_data
   ```

5. Run the development server:
   ```bash
   python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

## Frontend Setup

The frontend runs a Next.js development server on port 3000. It expects the backend API to be running concurrently at `http://localhost:8000`.

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Install the necessary packages:
   ```bash
   npm install
   ```

3. Start the Next.js development server:
   ```bash
   npm run dev
   ```

4. Open your browser and navigate to `http://localhost:3000`.

## Key Features

* Adaptive Flashcards: Implements the SM-2 spaced repetition algorithm to optimise study intervals.
* Knowledge Graph: Visualises relationships between concepts, words, and their synonyms/antonyms using an interactive D3.js force-directed graph.
* Guided Learning: Recommends study sequences based on node clusters and mastery levels.

## Routing and Imports

Due to the monorepo restructuring, ensure you follow these rules when developing:
* Frontend code must strictly remain inside the `frontend/` directory. All absolute path aliases (like `@/components/`) resolve relative to `frontend/src/`.
* Backend code must remain inside the `backend/` directory. 
* Avoid circular dependencies or accessing files outside of the respective application roots unless explicitly exported through an API.
