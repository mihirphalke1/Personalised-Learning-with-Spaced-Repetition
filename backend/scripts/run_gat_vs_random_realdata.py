#!/usr/bin/env python
"""
v5 — does the GAT similarity structure matter on REAL data?

The simulation ablations found GAT-vs-random transfer non-significant.  This
script runs the decisive real-data version: it drives the MemoryModel's
cross-concept transfer from three different similarity sources and measures
held-out R-prediction quality (AUC-ROC) on the disjoint 20% of students.

Similarity sources (same MemoryModel, same λ, same held-out students):
  GAT          cosine similarity of trained GAT embeddings  (the proposed encoder)
  Random       cosine similarity of random Gaussian embeddings  (null)
  Co-occurrence trivial baseline: student co-occurrence similarity
                 s[i,j] = c[i,j] / sqrt(c[i,i]·c[j,j])         (no encoder at all)
  None         λ=0 reference (transfer disabled)

For the GAT encoder to justify its place in the method it must beat BOTH the
random null and the trivial co-occurrence baseline on held-out AUC.  Compared
via paired bootstrap over the shared held-out interactions.

Outputs
-------
  results/gat_vs_random_realdata_v5.csv
      columns: sim_source, lambda, AUC-ROC, Log-Loss, Brier, ...
  results/final/tables/gat_vs_random_bootstrap_v5.csv
      columns: comparison, lambda, auc_diff, ci_lower, ci_upper, p_le_0

Usage (from backend/ with venv active):
    python scripts/run_gat_vs_random_realdata.py
"""

from __future__ import annotations

import logging
import sys
from itertools import combinations
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

OUT_DIR = _BACKEND / "results/per_interaction_gat_vs_random_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# λ values: 0.05 = fitted (argmax held-out AUC in lambda_sweep_v5);
#           0.3  = published value used in the simulator/scheduler.
LAMBDAS = [0.05, 0.3]
RANDOM_EMB_SEED = 20260709
N_BOOTSTRAP = 2000
BOOT_SEED = 42


def _cooccurrence_sim(train_df: pd.DataFrame, labels: list[str]) -> np.ndarray:
    """Student co-occurrence similarity: s[i,j] = c[i,j]/sqrt(c[i,i]·c[j,j])
    where c[i,j] = number of students who interacted with both concepts."""
    idx = {lbl: i for i, lbl in enumerate(labels)}
    n = len(labels)
    C = np.zeros((n, n), dtype=np.float64)
    for _sid, grp in train_df.groupby("student_id", sort=False):
        seen = sorted({idx[l] for l in grp["concept_label"].unique() if l in idx})
        for a in seen:
            C[a, a] += 1.0
        for a, b in combinations(seen, 2):
            C[a, b] += 1.0
            C[b, a] += 1.0
    diag = np.sqrt(np.clip(np.diag(C), 1.0, None))
    S = C / np.outer(diag, diag)
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32)


def _metrics(path: Path) -> dict:
    d = pd.read_csv(path)
    R = d["R_pred"].to_numpy(float)
    y = d["correct"].to_numpy(int)
    Rc = np.clip(R, 1e-6, 1 - 1e-6)
    return {"AUC-ROC": float(roc_auc_score(y, R)),
            "Log-Loss": float(log_loss(y, Rc)),
            "Brier": float(np.mean((R - y) ** 2))}


def _run_harness(concept_stats, test_df, embeddings, label_to_idx,
                 lam, sim_matrix, tag) -> Path:
    mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=lam))
    if lam > 0.0:
        mm.attach_transfer_graph(embeddings, label_to_idx, sim_matrix=sim_matrix)
    out = OUT_DIR / f"{tag}.csv"
    EvaluationHarness(mm, scheduler_name=tag).evaluate(
        test_df, warmup_frac=0.8, output_path=out)
    return out


def _paired_boot(a_csv: Path, b_csv: Path, rng) -> tuple[float, float, float, float]:
    a = pd.read_csv(a_csv); b = pd.read_csv(b_csv)
    assert (a["correct"].values == b["correct"].values).all()
    y = a["correct"].to_numpy(int)
    ra = a["R_pred"].to_numpy(float); rb = b["R_pred"].to_numpy(float)
    n = len(y); diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, ra[idx]) - roc_auc_score(yb, rb[idx]))
    diffs = np.array(diffs)
    point = roc_auc_score(y, ra) - roc_auc_score(y, rb)
    return (point, float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)), float(np.mean(diffs <= 0)))


def main() -> None:
    results_dir = _BACKEND / "results"

    log.info("Loading interactions …")
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    students = np.sort(df["student_id"].unique())
    n_train  = max(1, int(len(students) * 0.8))
    train_students = set(students[:n_train])
    train_df = df[df["student_id"].isin(train_students)].copy()
    test_df  = df[~df["student_id"].isin(train_students)].copy()
    concept_stats = _build_concept_stats(train_df)   # train-only stats (no leakage)

    log.info("Loading GAT checkpoint …")
    ckpt         = torch.load(_BACKEND / "results/gat_encoder.pt",
                              map_location="cpu", weights_only=False)
    embeddings   = ckpt["embeddings"].numpy()
    node_labels  = list(ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}

    # Similarity sources ------------------------------------------------------
    en = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
    gat_sim = (en @ en.T).astype(np.float32)

    rng_e = np.random.default_rng(RANDOM_EMB_SEED)
    rnd = rng_e.standard_normal(embeddings.shape).astype(np.float32)
    rnd /= (np.linalg.norm(rnd, axis=1, keepdims=True) + 1e-9)
    rnd_sim = (rnd @ rnd.T).astype(np.float32)

    log.info("Building co-occurrence similarity (train students) …")
    cooc_sim = _cooccurrence_sim(train_df, node_labels)

    SOURCES = {"GAT": gat_sim, "Random": rnd_sim, "Co-occurrence": cooc_sim}

    # Run harness for each (source, λ) ---------------------------------------
    rows: list[dict] = []
    csv_paths: dict[tuple[str, float], Path] = {}
    for lam in LAMBDAS:
        # λ=0 reference (transfer disabled) — identical regardless of source
        ref = _run_harness(concept_stats, test_df, embeddings, label_to_idx,
                            0.0, None, f"none_lambda0_ref_{lam}")
        csv_paths[("None (λ=0)", lam)] = ref
        m = _metrics(ref)
        rows.append({"sim_source": "None (λ=0)", "lambda": lam, **m})

        for name, sim in SOURCES.items():
            tag = f"{name.replace('-', '')}_lambda_{lam}"
            path = _run_harness(concept_stats, test_df, embeddings, label_to_idx,
                                lam, sim, tag)
            csv_paths[(name, lam)] = path
            m = _metrics(path)
            rows.append({"sim_source": name, "lambda": lam, **m})
            log.info("  λ=%.2f  %-14s AUC=%.4f  LogLoss=%.4f  Brier=%.4f",
                     lam, name, m["AUC-ROC"], m["Log-Loss"], m["Brier"])

    res_df = pd.DataFrame(rows)
    for c in ("AUC-ROC", "Log-Loss", "Brier"):
        res_df[c] = res_df[c].round(4)
    out = results_dir / "gat_vs_random_realdata_v5.csv"
    res_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print("\nHeld-out R-prediction by transfer similarity source")
    print(res_df.to_string(index=False))

    # Paired bootstrap: GAT vs each alternative -------------------------------
    rng = np.random.default_rng(BOOT_SEED)
    boot_rows: list[dict] = []
    print(f"\nPaired bootstrap of AUC differences (n={N_BOOTSTRAP})")
    print(f"{'Comparison':<34}{'λ':>6}{'ΔAUC':>10}{'95% CI':>22}{'P(Δ≤0)':>10}")
    print("-" * 82)
    for lam in LAMBDAS:
        for other in ("Random", "Co-occurrence", "None (λ=0)"):
            pt, lo, hi, ple = _paired_boot(
                csv_paths[("GAT", lam)], csv_paths[(other, lam)], rng)
            comp = f"GAT vs {other}"
            print(f"{comp:<34}{lam:>6}{pt:>+10.4f}"
                  f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}{ple:>10.4f}")
            boot_rows.append({"comparison": comp, "lambda": lam,
                              "auc_diff": round(pt, 4),
                              "ci_lower": round(lo, 4), "ci_upper": round(hi, 4),
                              "p_le_0": round(ple, 4)})

    out_dir = results_dir / "final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    bpath = out_dir / "gat_vs_random_bootstrap_v5.csv"
    pd.DataFrame(boot_rows).to_csv(bpath, index=False)
    print(f"\nSaved → {bpath}")

    # Verdict -----------------------------------------------------------------
    gat_beats = {}
    for other in ("Random", "Co-occurrence"):
        rows_o = [r for r in boot_rows if r["comparison"] == f"GAT vs {other}"]
        gat_beats[other] = all(r["ci_lower"] > 0 for r in rows_o)
    print("\nVERDICT")
    print(f"  GAT > Random         (both λ, CI>0): {gat_beats['Random']}")
    print(f"  GAT > Co-occurrence  (both λ, CI>0): {gat_beats['Co-occurrence']}")
    if gat_beats["Random"] and gat_beats["Co-occurrence"]:
        print("  → GAT encoder is empirically justified on real data.")
    elif gat_beats["Random"]:
        print("  → Transfer helps and GAT beats random, but NOT a trivial "
              "co-occurrence baseline: the encoder is not justified over a "
              "cheap similarity source.")
    else:
        print("  → GAT does not beat the null on real data: reframe the "
              "contribution as transfer-aware utility + spacing, not the graph.")


if __name__ == "__main__":
    main()
