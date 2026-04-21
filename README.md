# Personalised-Learning-with-Spaced-Repitition

## Run ASSISTments-only pipeline

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Put your ASSISTments CSV in `data/raw/assistments/`.
3. Run:
   - `python scripts/run_phase1.py --assistments-only --no-synthetic-if-missing`

Optional explicit path:
- `python scripts/run_phase1.py --assistments-only --assistments_csv "data/raw/assistments/your_file.csv" --no-synthetic-if-missing`